import hashlib
import logging
import os
import re
import threading
from collections import Counter
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from .retrieval import reciprocal_rank_fusion, tokenize

logger = logging.getLogger(__name__)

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

    try:
        timeout = float(os.getenv("OPENAI_TIMEOUT_S", "30"))
    except ValueError:
        timeout = 30.0
    return ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0,
        timeout=max(1.0, timeout),
        max_retries=2,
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
    finally:
        _invalidate_corpus(workspace)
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
    _invalidate_corpus(workspace)
    return True


# BM25 corpus cache: rebuilding the index meant fetching every chunk from
# Chroma and re-tokenising the whole workspace on every question. The
# cache is keyed by a fingerprint of the chunk ids, so it is reused only
# while the workspace is unchanged, and add/delete invalidate it eagerly.
_corpus_cache: dict[str, tuple[str, list[Document], BM25Okapi, list[set]]] = {}
_corpus_lock = threading.Lock()


def _invalidate_corpus(workspace: str) -> None:
    with _corpus_lock:
        _corpus_cache.pop(workspace, None)


def _workspace_corpus(store, workspace: str):
    """(candidate documents, BM25 index) for a workspace, cached by ids."""
    try:
        ids = store._collection.get(include=[])["ids"]
    except Exception:
        ids = None
    fingerprint = None
    if ids is not None:
        fingerprint = hashlib.sha256("\x00".join(sorted(ids)).encode()).hexdigest()
        with _corpus_lock:
            cached = _corpus_cache.get(workspace)
        if cached and cached[0] == fingerprint:
            return cached[1], cached[2], cached[3]

    corpus = store._collection.get(include=["documents", "metadatas"])
    documents = corpus.get("documents") or []
    metadatas = corpus.get("metadatas") or []
    candidates = [
        Document(
            page_content=text,
            metadata=(metadatas[index] if index < len(metadatas) else None) or {},
        )
        for index, text in enumerate(documents)
    ]
    if not candidates:
        return [], None, []
    tokenized = [tokenize(doc.page_content) for doc in candidates]
    index = BM25Okapi(tokenized)
    token_sets = [set(tokens) for tokens in tokenized]
    if fingerprint is not None:
        with _corpus_lock:
            _corpus_cache[workspace] = (fingerprint, candidates, index, token_sets)
    return candidates, index, token_sets


def _dedupe_key(doc: Document):
    # BM25 and semantic copies of one chunk can carry slightly different
    # metadata dicts, so key on identity fields only.
    return (
        doc.page_content,
        doc.metadata.get("document_id"),
        doc.metadata.get("document_name") or doc.metadata.get("source"),
        doc.metadata.get("page", doc.metadata.get("page_number")),
    )


def hybrid_retrieve(query: str, workspace: str, k: int = 12) -> list[Document]:
    """Combine Chroma semantic search with BM25 keyword search.

    The two rankings are merged with reciprocal rank fusion: BM25 scores
    and vector similarities are not on a comparable scale, and a chunk
    found by both retrievers should outrank one found by only one.
    """
    if k <= 0:
        return []
    store = get_vector_store(workspace)
    try:
        candidates, index, token_sets = _workspace_corpus(store, workspace)
    except Exception:
        logger.exception("BM25 corpus unavailable; falling back to semantic search")
        return store.similarity_search(query, k=k)
    if not candidates:
        return []

    keyword_ranked: list[int] = []
    query_tokens = tokenize(query)
    if query_tokens and index is not None:
        scores = index.get_scores(query_tokens)
        # Only chunks sharing a query term are keyword candidates, so
        # non-matches cannot crowd the reranker. Candidacy is overlap,
        # not score sign: in a tiny corpus a matching chunk can score
        # exactly 0 (term in half the chunks) or negative.
        query_set = set(query_tokens)
        keyword_ranked = sorted(
            (i for i in range(len(candidates)) if query_set & token_sets[i]),
            key=lambda i: scores[i],
            reverse=True,
        )[:k]
    semantic = store.similarity_search(query, k=k)

    by_key: dict = {}
    for i in keyword_ranked:
        by_key.setdefault(_dedupe_key(candidates[i]), candidates[i])
    for doc in semantic:
        by_key.setdefault(_dedupe_key(doc), doc)

    fused = reciprocal_rank_fusion(
        [
            [_dedupe_key(candidates[i]) for i in keyword_ranked],
            [_dedupe_key(doc) for doc in semantic],
        ]
    )
    return [by_key[key] for key, _ in fused[: k * 2]]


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
    # Optional abstention gate: if even the best chunk scores below
    # RERANK_MIN_SCORE, return nothing so the caller answers "not in the
    # documents" instead of grounding an answer in irrelevant context.
    # Unset by default because the right threshold depends on the corpus;
    # calibrate it on your own questions before enabling.
    raw_threshold = os.getenv("RERANK_MIN_SCORE", "").strip()
    if raw_threshold:
        try:
            threshold = float(raw_threshold)
        except ValueError:
            logger.warning("Ignoring non-numeric RERANK_MIN_SCORE=%r", raw_threshold)
        else:
            if ranked and float(ranked[0][1]) < threshold:
                return []
    return [doc for doc, _ in ranked[:top_n]]


def generate_answer(query: str, workspace: str, top_k: int = 3) -> dict:
    retrieved = hybrid_retrieve(query, workspace)
    relevant = rerank(query, retrieved, top_n=top_k)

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
Cite every factual claim with the source marker it came from, like [1] or [2].
Do not invent or use information outside the retrieved context."""

    llm = get_llm()

    context = "\n\n".join(context_parts)
    response = llm.invoke([
        ("system", system_prompt),
        ("human", f"Context:\n{context}\n\nQuestion: {query}"),
    ])

    return {"answer": enforce_citations(str(response.content), sources), "sources": sources}


ABSTENTION = "I do not have enough information in the provided documents."


def enforce_citations(answer: str, sources: list[dict]) -> str:
    """Make sure a grounded answer actually points at its sources.

    The prompt asks for [n] markers, but models sometimes omit them or
    invent markers beyond the retrieved set. Invalid markers are removed;
    if no valid marker remains (and the answer is not the abstention),
    a deterministic source list is appended so the reader can still
    verify the answer against document + page.
    """
    if not sources or ABSTENTION in answer:
        return answer

    def _keep(match: re.Match) -> str:
        return match.group(0) if 1 <= int(match.group(1)) <= len(sources) else ""

    cleaned = re.sub(r"\[(\d+)\]", _keep, answer)
    if re.search(r"\[\d+\]", cleaned):
        return cleaned
    listing = "; ".join(
        f"[{i}] {source['document']}, page {source['page']}"
        for i, source in enumerate(sources, start=1)
    )
    return f"{cleaned.rstrip()}\n\nSources: {listing}"
