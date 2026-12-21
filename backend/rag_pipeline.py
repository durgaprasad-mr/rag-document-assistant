import os
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

load_dotenv()

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")

# Heavy model libraries (torch via sentence-transformers, Chroma, OpenAI)
# are imported lazily inside the getters below so importing this module —
# for the API, tests, or tooling — stays fast and does not require them.
_embeddings = None
_reranker = None


class AnswerUnavailableError(RuntimeError):
    """Raised when answer generation is not configured (e.g. no API key)."""


def get_embeddings():
    global _embeddings
    if _embeddings is None:
        from langchain_huggingface import HuggingFaceEmbeddings

        _embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return _embeddings


@lru_cache(maxsize=128)
def get_vector_store(workspace: str):
    from langchain_chroma import Chroma

    return Chroma(
        collection_name="documents",
        embedding_function=get_embeddings(),
        persist_directory=str(Path(CHROMA_PATH) / "users" / workspace),
    )


def get_llm():
    """Build the chat model, failing clearly when no OpenAI key is set."""
    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if not api_key:
        raise AnswerUnavailableError(
            "Answer generation is not configured: set OPENAI_API_KEY in the "
            "backend environment. Uploads and document listing work without "
            "it, but answering questions needs an OpenAI API key."
        )
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0,
        api_key=api_key,
    )


def add_documents(workspace: str, document_id: str, chunks: list[Document]) -> int:
    ids = [f"{document_id}:{index}" for index in range(len(chunks))]
    for chunk in chunks:
        chunk.metadata["document_id"] = document_id
    store = get_vector_store(workspace)
    try:
        store.add_documents(chunks, ids=ids)
    except Exception:
        store.delete(ids=ids)
        raise
    return len(ids)


def list_documents(workspace: str) -> list[dict]:
    metadatas = get_vector_store(workspace).get(include=["metadatas"])["metadatas"] or []
    counts = Counter()
    for item in metadatas:
        # Chunks indexed by older versions may lack document metadata; skip
        # them instead of crashing the whole listing with a KeyError. They
        # cannot be listed or deleted by ID, so re-upload to manage them.
        if not item:
            continue
        document_id = item.get("document_id")
        if not document_id:
            continue
        filename = item.get("document_name") or item.get("source") or "Unknown document"
        counts[(document_id, filename)] += 1
    return [
        {"document_id": document_id, "filename": filename, "chunks_indexed": count}
        for (document_id, filename), count in sorted(counts.items())
    ]


def delete_document(workspace: str, document_id: str) -> bool:
    store = get_vector_store(workspace)
    ids = store.get(where={"document_id": document_id}, include=[])["ids"]
    if not ids:
        return False
    store.delete(ids=ids)
    return True


def tokenize(text: str) -> list[str]:
    return re.findall(r"[\w]+", text.lower())


def hybrid_retrieve(query: str, workspace: str, k: int = 12) -> list[Document]:
    """Combine Chroma semantic search with BM25 keyword search."""
    store = get_vector_store(workspace)
    try:
        collection = store._collection
        corpus = collection.get(include=["documents", "metadatas"])
    except Exception:
        return store.similarity_search(query, k=k)

    documents = corpus.get("documents") or []
    metadatas = corpus.get("metadatas") or []
    if not documents:
        return []

    candidates = [
        Document(
            page_content=text,
            metadata=(metadatas[index] if index < len(metadatas) else None) or {},
        )
        for index, text in enumerate(documents)
    ]
    tokenized_corpus = [tokenize(doc.page_content) for doc in candidates]
    bm25 = BM25Okapi(tokenized_corpus)
    keyword_scores = bm25.get_scores(tokenize(query))

    # Only chunks that actually match a query term are keyword candidates:
    # a chunk sharing no term with the query scores exactly 0 and would
    # otherwise crowd the reranker with irrelevant context. (Matching
    # chunks can score slightly negative in a tiny corpus where the term
    # appears in most documents, so the test is != 0, not > 0.)
    keyword_ranked = sorted(
        (i for i in range(len(candidates)) if keyword_scores[i] != 0),
        key=lambda i: keyword_scores[i],
        reverse=True,
    )[:k]
    semantic = store.similarity_search(query, k=k)

    def dedupe_key(doc: Document):
        # BM25 and semantic copies of one chunk can carry slightly
        # different metadata dicts, so key on identity fields only.
        return (
            doc.page_content,
            doc.metadata.get("document_id"),
            doc.metadata.get("document_name") or doc.metadata.get("source"),
            doc.metadata.get("page", doc.metadata.get("page_number")),
        )

    combined = {}
    for index in keyword_ranked:
        doc = candidates[index]
        combined[dedupe_key(doc)] = doc
    for doc in semantic:
        combined.setdefault(dedupe_key(doc), doc)

    return list(combined.values())[: k * 2]


def rerank(query: str, documents: list[Document], top_n: int = 3) -> list[Document]:
    global _reranker
    if not documents:
        return []
    if _reranker is None:
        from sentence_transformers import CrossEncoder

        _reranker = CrossEncoder(RERANKER_MODEL)
    pairs = [(query, doc.page_content) for doc in documents]
    scores = _reranker.predict(pairs)
    ranked = sorted(zip(documents, scores), key=lambda item: item[1], reverse=True)
    return [doc for doc, _ in ranked[:top_n]]


def generate_answer(query: str, workspace: str) -> dict:
    retrieved = hybrid_retrieve(query, workspace)
    relevant = rerank(query, retrieved)

    if not relevant:
        return {
            "answer": "I do not have enough information in the provided documents.",
            "sources": [],
        }

    context_parts = []
    sources = []
    for index, doc in enumerate(relevant, start=1):
        name = doc.metadata.get("document_name") or doc.metadata.get("source") or "Unknown document"
        page = doc.metadata.get("page", doc.metadata.get("page_number"))
        page_label = str(int(page) + 1) if isinstance(page, (int, float)) else str(page or "unknown")
        snippet = doc.page_content.strip()
        context_parts.append(f"[Source {index}: {name}, page {page_label}]\n{snippet}")
        sources.append({"document": name, "page": page_label, "snippet": snippet})

    system_prompt = """Answer the user's question using ONLY the provided context.
If the answer is not in the context, state exactly: 'I do not have enough information in the provided documents.'
Always cite the document name and page number for factual claims.
Do not invent or use information outside the retrieved context."""

    llm = get_llm()

    context = "\n\n".join(context_parts)
    response = llm.invoke([
        ("system", system_prompt),
        ("human", f"Context:\n{context}\n\nQuestion: {query}"),
    ])

    return {"answer": response.content, "sources": sources}
