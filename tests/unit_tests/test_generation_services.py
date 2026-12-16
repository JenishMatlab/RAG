import importlib
from unittest.mock import Mock



def load_services(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "unit-test-key")
    import llm

    importlib.reload(llm)
    import app.services.generation_services as services

    return importlib.reload(services)


def test_retrieve_chunks_reranks_and_returns_top_five(monkeypatch):
    services = load_services(monkeypatch)
    results = [
        {"content": f"chunk {index}", "source": "doc.pdf", "chunk_id": index}
        for index in range(7)
    ]
    calls = {}

    class FakeEmbeddingStore:
        model = "embedding-model"

    class FakeRetriever:
        def __init__(self, model, use_reranker):
            calls["retriever_init"] = (model, use_reranker)

        def search(self, query, user_id, top_k):
            calls["search"] = (query, user_id, top_k)
            return results

    class FakeReranker:
        model_name = "fake-reranker"

        def rerank(self, query, candidates):
            calls["rerank"] = (query, candidates)
            return list(reversed(candidates))

    monkeypatch.setattr(services, "EmbeddingStore", FakeEmbeddingStore)
    monkeypatch.setattr(services, "Retriever", FakeRetriever)
    monkeypatch.setattr(services, "CrossEncoderReranker", FakeReranker)

    content, metadata = services.retrieve_chunks("question", 7)

    assert calls["retriever_init"] == ("embedding-model", False)
    assert calls["search"] == ("question", 7, 20)
    assert calls["rerank"] == ("question", results)
    assert content == [f"chunk {index}" for index in reversed(range(7))][:5]
    assert metadata == list(reversed(results))[:5]


def test_generate_answer_returns_answer_and_aligned_sources(monkeypatch):
    services = load_services(monkeypatch)
    metadata = [
        {"source": "one.pdf", "chunk_id": 4, "content": "First"},
        {"source": "one.pdf", "chunk_id": 9, "content": "Second"},
    ]
    monkeypatch.setattr(
        services,
        "retrieve_chunks",
        lambda query, user_id: (["First", "Second"], metadata),
    )
    monkeypatch.setattr(services, "generator", lambda content, query: "Answer")

    monkeypatch.setattr(services, "save_chat", lambda *args: None)
    result = services.generate_answer("question", 7)

    assert result.Answer == "Answer"
    assert result.Source == ["one.pdf"]

