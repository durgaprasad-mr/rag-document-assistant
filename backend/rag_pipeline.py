import os
import re

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

load_dotenv()

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")

_embeddings = None
_vector_store = None
_reranker = None


def get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return _embeddings


def get_vector_store():
    global _vector_store
    if _vector_store is None:
        _vector_store = Chroma(
            collection_name="documents",
            embedding_function=get_embeddings(),
            persist_directory=CHROMA_PATH,
        )
    return _vector_store


def add_documents(chunks: list[Document]) -> int:
    if not chunks:
        return 0
    get_vector_store().add_documents(chunks)
    return len(chunks)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[\w]+", text.lower())


def hybrid_retrieve(query: str, k: int = 12, store=None) -> list[Document]:
    """Combine Chroma semantic search with BM25 keyword search."""
    store = store if store is not None else get_vector_store()
    try:
        collection = store._collection
        corpus = collection.get(include=["documents", "metadatas"])
    except Exception:
        return store.similarity_search(query, k=k)

    documents = corpus.get("documents") or []
    metadatas = corpus.get("metadatas") or []
    if not documents:
        return []

    candidates = [Document(page_content=text, metadata=meta or {}) for text, meta in zip(documents, metadatas)]
    tokenized_corpus = [tokenize(doc.page_content) for doc in candidates]
    bm25 = BM25Okapi(tokenized_corpus)
    keyword_scores = bm25.get_scores(tokenize(query))

    keyword_ranked = sorted(range(len(candidates)), key=lambda i: keyword_scores[i], reverse=True)[:k]
    semantic = store.similarity_search(query, k=k)

    combined = {}
    for index in keyword_ranked:
        doc = candidates[index]
        combined[(doc.page_content, str(doc.metadata))] = doc
    for rank, doc in enumerate(semantic):
        combined.setdefault((doc.page_content, str(doc.metadata)), doc)

    return list(combined.values())[:k * 2]


def rerank(query: str, documents: list[Document], top_n: int = 3) -> list[Document]:
    global _reranker
    if not documents:
        return []
    if _reranker is None:
        _reranker = CrossEncoder(RERANKER_MODEL)
    pairs = [(query, doc.page_content) for doc in documents]
    scores = _reranker.predict(pairs)
    ranked = sorted(zip(documents, scores), key=lambda item: item[1], reverse=True)
    return [doc for doc, _ in ranked[:top_n]]



def generate_answer(query: str, store=None) -> dict:
    """Local extractive answers, scoped to the supplied workspace store."""
    store = store if store is not None else get_vector_store()
    corpus = store.get(include=["documents", "metadatas"])
    docs = corpus.get("documents") or []
    metas = corpus.get("metadatas") or [{} for _ in docs]
    stop = set("a an the is are was were of in on to for and or what which who how when where does do did this that document documents please tell me about can you it".split())
    terms = set(tokenize(query)) - stop
    summary = bool(re.search(r"\b(summari[sz]e|summary|overview|summarisation|summarization)\b", query.lower()))
    candidates = []
    seen = set()
    for index, (content, meta) in enumerate(zip(docs, metas)):
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", content):
            sentence = " ".join(sentence.split())
            words = set(tokenize(sentence))
            if not words or sentence.casefold() in seen:
                continue
            seen.add(sentence.casefold())
            overlap = len(terms & words)
            if summary or overlap:
                candidates.append((overlap, index, sentence, meta or {}))
    if not candidates:
        return {"answer": "I do not have enough information in the provided documents.", "sources": []}
    if summary:
        # Prefer one substantive excerpt per chunk before filling remaining slots.
        ranked = sorted(candidates, key=lambda c: (-len(c[2].split()), c[1]))
        selected = []
        used = set()
        for item in ranked:
            if item[1] not in used:
                selected.append(item)
                used.add(item[1])
            if len(selected) == 5:
                break
        selected.sort(key=lambda c: c[1])
    else:
        selected = sorted(candidates, key=lambda c: (-c[0], c[1]))[:3]
    sources = []
    lines = []
    for _, _, sentence, meta in selected:
        name = meta.get("document_name") or meta.get("source") or "Unknown document"
        page = meta.get("page", meta.get("page_number"))
        page_label = str(page + 1) if isinstance(page, int) else str(page or "unknown")
        sources.append({"document": name, "page": page_label, "snippet": sentence})
        lines.append(f"- {sentence} [{name}, page {page_label}]")
    heading = "Extractive summary:" if summary else "Relevant excerpts:"
    return {"answer": heading + "\n" + "\n".join(lines), "sources": sources}
