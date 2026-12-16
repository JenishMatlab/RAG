from unittest.mock import Mock

import pytest

from utils.retry_utils import (
    RetryExhausted,
    is_database_retryable,
    is_groq_retryable,
    is_model_retryable,
    retry_sync,
)


def test_retry_sync_succeeds_after_fixed_delay(monkeypatch):
    monkeypatch.setenv("MAX_ATTEMPTS", "5")
    monkeypatch.setenv("RETRY_DELAY_SECONDS", "5")

    operation = Mock(side_effect=[TimeoutError("timeout"), "success"])
    sleep = Mock()

    result = retry_sync(operation, lambda exc: True, "Test service", sleep=sleep)

    assert result == "success"
    assert operation.call_count == 2
    sleep.assert_called_once_with(5)


def test_retry_sync_stops_after_configured_attempts(monkeypatch):
    monkeypatch.setenv("MAX_ATTEMPTS", "5")
    monkeypatch.setenv("RETRY_DELAY_SECONDS", "5")

    operation = Mock(side_effect=TimeoutError("timeout"))
    sleep = Mock()

    with pytest.raises(RetryExhausted) as exc:
        retry_sync(operation, lambda exc: True, "Test service", sleep=sleep)

    assert exc.value.max_attempts == 5
    assert operation.call_count == 5
    assert sleep.call_count == 4


def test_retry_sync_does_not_retry_permanent_failure(monkeypatch):
    monkeypatch.setenv("MAX_ATTEMPTS", "5")
    operation = Mock(side_effect=ValueError("invalid input"))
    sleep = Mock()

    with pytest.raises(ValueError, match="invalid input"):
        retry_sync(operation, lambda exc: False, "Test service", sleep=sleep)

    assert operation.call_count == 1
    sleep.assert_not_called()


def test_groq_classifier_covers_transient_and_permanent_errors():
    class APIError(Exception):
        status_code = 500

    class BadRequest(Exception):
        status_code = 400

    assert is_groq_retryable(APIError("server error")) is True
    assert is_groq_retryable(TimeoutError("timeout")) is True
    assert is_groq_retryable(BadRequest("bad request")) is False


def test_model_classifier_retries_transient_but_not_invalid_input():
    assert is_model_retryable(ConnectionError("model download failed")) is True
    assert is_model_retryable(TimeoutError("model timeout")) is True
    assert is_model_retryable(ValueError("invalid model input")) is False


def test_database_classifier_retries_operational_but_not_integrity_errors():
    class OperationalError(Exception):
        pass

    class IntegrityError(Exception):
        pass

    assert is_database_retryable(OperationalError("connection lost")) is True
    assert is_database_retryable(IntegrityError("duplicate key violates constraint")) is False
    assert is_database_retryable(OperationalError("authentication failed")) is False
