from backend.rag_pipeline import generate_answer

class Store:
    def __init__(self, texts):
        self.texts = texts

    def get(self, include):
        return {"documents": self.texts, "metadatas": [
            {"document_name": "sample.pdf", "page": i}
            for i in range(len(self.texts))
        ]}

def test_summary_without_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    result = generate_answer("Summarize the document", Store([
        "Revenue increased by ten percent.", "Operating expenses decreased."
    ]))
    assert "Revenue increased" in result["answer"]
    assert "Operating expenses" in result["answer"]
    assert {s["page"] for s in result["sources"]} == {"1", "2"}

def test_extractive_question_without_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    result = generate_answer("What is revenue?", Store(["Revenue is 100 dollars.", "Employees work remotely."]))
    assert "100 dollars" in result["answer"]
    assert "remotely" not in result["answer"]

def test_unrelated_and_empty_queries():
    for store in (Store([]), Store(["Revenue is 100 dollars."])):
        result = generate_answer("Where are penguins?", store)
        assert not result["sources"]

def test_workspace_scope():
    first = Store(["Revenue is 100 dollars."])
    second = Store(["Revenue is 900 dollars."])
    assert "900" not in generate_answer("What is revenue?", first)["answer"]
    assert "100" not in generate_answer("What is revenue?", second)["answer"]
