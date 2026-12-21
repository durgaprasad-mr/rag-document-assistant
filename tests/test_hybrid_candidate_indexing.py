from unittest.mock import Mock, patch

from backend.rag_pipeline import hybrid_retrieve
from langchain_core.documents import Document


def make_store(documents, semantic):
    store = Mock()
    store._collection.get.return_value = {
        "documents": documents,
        "metadatas": [{"page": index} for index in range(len(documents))],
    }
    store.similarity_search.return_value = semantic
    return store


def test_hybrid_retrieval_resolves_keyword_indices():
    store = make_store(
        ["alpha beta", "gamma alpha"],
        [Document(page_content="alpha beta", metadata={"page": 0})],
    )
    with patch("backend.rag_pipeline.get_vector_store", return_value=store):
        results = hybrid_retrieve("alpha", "test-workspace", k=2)
    assert {doc.page_content for doc in results} == {"alpha beta", "gamma alpha"}


def test_zero_score_bm25_chunks_are_not_sent_to_reranker():
    # "gamma delta" shares no term with the query, so BM25 scores it 0.
    # It must not become a keyword candidate; only the semantic result and
    # the real keyword match may come back.
    store = make_store(
        ["alpha beta", "gamma delta"],
        [Document(page_content="alpha beta", metadata={"page": 0})],
    )
    with patch("backend.rag_pipeline.get_vector_store", return_value=store):
        results = hybrid_retrieve("alpha", "test-workspace", k=2)
    assert [doc.page_content for doc in results] == ["alpha beta"]


def test_semantic_results_still_included_without_keyword_match():
    store = make_store(
        ["alpha beta", "gamma delta"],
        [Document(page_content="gamma delta", metadata={"page": 1})],
    )
    with patch("backend.rag_pipeline.get_vector_store", return_value=store):
        results = hybrid_retrieve("unrelated", "test-workspace", k=2)
    assert [doc.page_content for doc in results] == ["gamma delta"]
