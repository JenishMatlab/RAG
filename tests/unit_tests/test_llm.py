import importlib
from types import SimpleNamespace
from unittest.mock import Mock


def load_llm(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "unit-test-key")
    import llm

    return importlib.reload(llm)


def test_generator_returns_fallback_without_calling_provider(monkeypatch):
    llm = load_llm(monkeypatch)
    create = Mock()
    llm.client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )

    answer = llm.generator([], "question")

    assert answer == "I cannot answer because the retrieved context is empty."
    create.assert_not_called()


def test_generator_sends_joined_context_and_returns_provider_answer(monkeypatch):
    llm = load_llm(monkeypatch)
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Generated answer"))]
    )
    create = Mock(return_value=response)
    llm.client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )

    answer = llm.generator(["First context", "Second context"], "What happened?")

    assert answer == "Generated answer"
    request = create.call_args.kwargs
    assert request["messages"][0] == {"role": "system", "content": llm.SYSTEM_PROMPT}
    assert "First context\n\n---\n\nSecond context" in request["messages"][1]["content"]
    assert "What happened?" in request["messages"][1]["content"]
