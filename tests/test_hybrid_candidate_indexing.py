from unittest.mock import Mock, patch

from backend.rag_pipeline import hybrid_retrieve
from langchain_core.documents import Document


def test_hybrid_retrieval_resolves_keyword_indices():
    store = Mock()
    store._collection.get.return_value = {
        "documents": ["alpha beta", "gamma delta"],
        "metadatas": [{"page": 0}, {"page": 1}],
    }
    store.similarity_search.return_value = [
        Document(page_content="alpha beta", metadata={"page": 0})
    ]
    with patch("backend.rag_pipeline.get_vector_store", return_value=store):
        results = hybrid_retrieve("alpha", "test-workspace", k=2)
    assert len(results) == 2
    assert {doc.page_content for doc in results} == {"alpha beta", "gamma delta"}
