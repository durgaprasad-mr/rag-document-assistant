"""RRF fusion, tokenisation, citations, abstention gate, chunk cleaning,
corpus caching, API bounds, and the offline retrieval evaluation."""

import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from backend import rag_pipeline
from backend.app import app
from backend.ingest import _clean_chunks
from backend.retrieval import (
    bm25_rank,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
    reciprocal_rank_fusion,
    tokenize,
)
from backend.retrieval_eval import evaluate

ALICE = {"Authorization": "Bearer " + "a" * 43}


def test_tokenize_folds_accents_and_drops_stopwords():
    assert tokenize("What does the Café serve?") == ["cafe", "serve"]
    assert tokenize("Résumé") == ["resume"]
    assert tokenize("the and of") == []


def test_rrf_chunk_found_by_both_retrievers_wins():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "d"]])
    assert fused[0][0] == "b"  # rank 2 + rank 1 beats rank 1 alone
    assert [key for key, _ in fused] == ["b", "a", "d", "c"]


def test_rrf_counts_one_vote_per_retriever():
    fused = dict(reciprocal_rank_fusion([["a", "a", "b"]]))
    assert fused["a"] == pytest.approx(1 / 61)


def test_bm25_rank_excludes_zero_score_chunks():
    corpus = [tokenize("alpha beta"), tokenize("gamma delta")]
    ranked = bm25_rank("alpha", corpus, k=5)
    assert [i for i, _ in ranked] == [0]
    assert bm25_rank("the and", corpus, k=5) == []  # stopword-only query


def test_metrics_on_known_ranking():
    ranked = ["x", "a", "b"]
    relevant = {"a", "b"}
    assert recall_at_k(ranked, relevant, 1) == 0.0
    assert recall_at_k(ranked, relevant, 3) == 1.0
    assert reciprocal_rank(ranked, relevant) == 0.5
    assert ndcg_at_k(["a", "b", "x"], relevant, 3) == 1.0
    assert 0 < ndcg_at_k(ranked, relevant, 3) < 1.0


def test_offline_evaluation_current_tokenizer_not_worse():
    from backend.retrieval_eval import _old_tokenize

    old, new = evaluate(_old_tokenize), evaluate(tokenize)
    assert new["queries"] == 20
    assert new["recall_at_3"] >= old["recall_at_3"]
    assert new["mrr"] >= old["mrr"]


def test_hybrid_retrieve_fuses_instead_of_concatenating():
    # Keyword ranking: [keyword-only, both]; semantic: [both, semantic-only].
    # Concatenation would return keyword-only first; RRF must put the chunk
    # both retrievers found first.
    store = Mock()
    store._collection.get.side_effect = [
        {"ids": ["1", "2"]},
        {
            "documents": ["alpha alpha alpha beta", "alpha gamma"],
            "metadatas": [{"page": 0}, {"page": 1}],
        },
    ]
    store.similarity_search.return_value = [
        Document(page_content="alpha gamma", metadata={"page": 1}),
        Document(page_content="semantic only", metadata={"page": 2}),
    ]
    rag_pipeline._corpus_cache.clear()
    with patch("backend.rag_pipeline.get_vector_store", return_value=store):
        results = rag_pipeline.hybrid_retrieve("alpha", "ws-fusion", k=2)
    assert results[0].page_content == "alpha gamma"
    assert {d.page_content for d in results} == {
        "alpha alpha alpha beta",
        "alpha gamma",
        "semantic only",
    }


def test_corpus_cache_reused_until_invalidated():
    store = Mock()
    store._collection.get.side_effect = [
        {"ids": ["1"]},
        {"documents": ["alpha beta"], "metadatas": [{"page": 0}]},
        {"ids": ["1"]},  # second query: fingerprint hit, no document fetch
    ]
    store.similarity_search.return_value = []
    rag_pipeline._corpus_cache.clear()
    with patch("backend.rag_pipeline.get_vector_store", return_value=store):
        rag_pipeline.hybrid_retrieve("alpha", "ws-cache", k=2)
        rag_pipeline.hybrid_retrieve("alpha", "ws-cache", k=2)
    assert store._collection.get.call_count == 3
    rag_pipeline._invalidate_corpus("ws-cache")
    assert "ws-cache" not in rag_pipeline._corpus_cache


def test_rerank_abstention_gate(monkeypatch):
    docs = [Document(page_content="a"), Document(page_content="b")]
    fake = SimpleNamespace(predict=lambda pairs: [-4.0, -6.0])
    monkeypatch.setattr(rag_pipeline, "_reranker", fake)
    monkeypatch.delenv("RERANK_MIN_SCORE", raising=False)
    assert rag_pipeline.rerank("q", docs) == docs  # gate off by default
    monkeypatch.setenv("RERANK_MIN_SCORE", "0")
    assert rag_pipeline.rerank("q", docs) == []  # best score below gate
    monkeypatch.setenv("RERANK_MIN_SCORE", "-5")
    assert rag_pipeline.rerank("q", docs) == [docs[0], docs[1]][:3]
    monkeypatch.setenv("RERANK_MIN_SCORE", "not-a-number")
    assert rag_pipeline.rerank("q", docs)  # invalid config ignored, not fatal


def test_enforce_citations():
    sources = [
        {"document": "a.pdf", "page": "2", "snippet": "..."},
        {"document": "b.pdf", "page": "5", "snippet": "..."},
    ]
    assert rag_pipeline.enforce_citations("Fees are due in June [1].", sources) == (
        "Fees are due in June [1]."
    )
    appended = rag_pipeline.enforce_citations("Fees are due in June.", sources)
    assert appended.endswith("Sources: [1] a.pdf, page 2; [2] b.pdf, page 5")
    # Invented marker beyond the retrieved set is stripped, then real
    # sources appended.
    fixed = rag_pipeline.enforce_citations("Fees are due in June [9].", sources)
    assert "[9]" not in fixed and "a.pdf" in fixed
    abstention = rag_pipeline.ABSTENTION
    assert rag_pipeline.enforce_citations(abstention, sources) == abstention


def test_clean_chunks_drops_duplicates_and_blank():
    chunks = [
        Document(page_content="Header\nFees are due in June.", metadata={"page": 0}),
        Document(page_content="  header fees are due in june. ", metadata={"page": 4}),
        Document(page_content="   \n  ", metadata={"page": 5}),
        Document(page_content="Library opens at eight.", metadata={"page": 6}),
    ]
    cleaned = _clean_chunks(chunks)
    assert [c.metadata["page"] for c in cleaned] == [0, 6]  # first copy cited


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("DOCINTEL_USERS", json.dumps({"alice": "a" * 43}))
    return TestClient(app)


def test_ask_rejects_oversized_query_and_bad_top_k(client):
    assert client.post(
        "/ask", headers=ALICE, json={"query": "x" * 2001}
    ).status_code == 422
    assert client.post(
        "/ask", headers=ALICE, json={"query": "fees?", "top_k": 0}
    ).status_code == 422
    assert client.post(
        "/ask", headers=ALICE, json={"query": "fees?", "top_k": 11}
    ).status_code == 422


def test_ask_upstream_failure_is_502_without_details(client, monkeypatch):
    def boom(query, workspace, top_k=3):
        raise RuntimeError("provider secret detail")

    monkeypatch.setattr("backend.app.generate_answer", boom)
    response = client.post("/ask", headers=ALICE, json={"query": "fees?"})
    assert response.status_code == 502
    assert "secret" not in response.text
