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
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"Answer":"Generated answer"}'))]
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
    assert request["response_format"] == {"type": "json_object"}


def test_generator_retries_fixed_delay_after_timeout(monkeypatch):
    llm = load_llm(monkeypatch)

    class TimeoutError(Exception):
        pass

    timeout_error = TimeoutError("request timed out")
    success = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"Answer":"Recovered answer"}'))]
    )
    create = Mock(side_effect=[timeout_error, success])
    llm.client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    sleep = Mock()
    monkeypatch.setattr(llm.time, "sleep", sleep)

    answer = llm.generator(["Context"], "Question")

    assert answer == "Recovered answer"
    assert create.call_count == 2
    sleep.assert_called_once_with(5)


def test_generator_retries_malformed_json(monkeypatch):
    llm = load_llm(monkeypatch)
    malformed = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="landlord"))]
    )
    success = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"Answer":"Valid answer"}'))]
    )
    create = Mock(side_effect=[malformed, success])
    llm.client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    monkeypatch.setenv("RETRY_DELAY_SECONDS", "0")

    answer = llm.generator(["Context"], "Question")

    assert answer == "Valid answer"
    assert create.call_count == 2


def test_generator_stops_after_five_attempts(monkeypatch):
    llm = load_llm(monkeypatch)

    class APIError(Exception):
        status_code = 500

    create = Mock(side_effect=APIError("server error"))
    llm.client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    sleep = Mock()
    monkeypatch.setattr(llm.time, "sleep", sleep)

    try:
        llm.generator(["Context"], "Question")
    except RuntimeError as exc:
        assert "after 5 attempts" in str(exc)
    else:
        raise AssertionError("Expected RuntimeError")

    assert create.call_count == 5
    assert sleep.call_count == 4
