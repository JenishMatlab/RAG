import logging
import os
import time


logger = logging.getLogger(__name__)


class RetryExhausted(RuntimeError):
    def __init__(self, service_name, max_attempts, original_exception):
        self.service_name = service_name
        self.max_attempts = max_attempts
        self.original_exception = original_exception
        super().__init__(
            f"{service_name} failed after {max_attempts} attempts: "
            f"{type(original_exception).__name__}: {str(original_exception)[:300]}"
        )


def get_retry_config():
    max_attempts = int(os.getenv("MAX_ATTEMPTS", "5"))
    retry_delay = float(os.getenv("RETRY_DELAY_SECONDS", "5"))

    if max_attempts < 1:
        raise ValueError("MAX_ATTEMPTS must be at least 1")
    if retry_delay < 0:
        raise ValueError("RETRY_DELAY_SECONDS cannot be negative")

    return max_attempts, retry_delay


def retry_sync(operation, is_retryable, service_name, sleep=time.sleep, on_retry=None):
    """Run a synchronous operation with fixed-delay retries."""
    max_attempts, retry_delay = get_retry_config()

    for attempt in range(1, max_attempts + 1):
        try:
            return operation()
        except Exception as exc:
            if not is_retryable(exc):
                raise
            if attempt >= max_attempts:
                raise RetryExhausted(service_name, max_attempts, exc) from exc

            logger.warning(
                "%s failed (%s) on attempt %s/%s; retrying in %.1f seconds",
                service_name,
                type(exc).__name__,
                attempt,
                max_attempts,
                retry_delay,
            )
            if on_retry:
                on_retry(attempt, retry_delay, exc)
            sleep(retry_delay)
    return None


def is_groq_retryable(exc):
    status = getattr(exc, "status_code", None)
    message = str(exc).lower()
    exception_name = type(exc).__name__.lower()

    if "tokens per day" in message or "requests per day" in message:
        return False

    return (
        status == 429
        or status == 408
        or (status or 0) >= 500
        or "connection" in exception_name
        or "timeout" in exception_name
    )


def is_model_retryable(exc):
    if isinstance(exc, (ValueError, TypeError, KeyError)):
        return False

    return isinstance(exc, (OSError, ConnectionError, TimeoutError, RuntimeError))


def is_database_retryable(exc):
    permanent_names = (
        "IntegrityError",
        "ProgrammingError",
        "SyntaxError",
        "DataError",
        "UnauthorizedError",
    )
    if type(exc).__name__ in permanent_names:
        return False

    message = str(exc).lower()
    permanent_markers = (
        "authentication failed",
        "invalid password",
        "permission denied",
        "does not exist",
        "duplicate key",
        "violates",
    )
    if any(marker in message for marker in permanent_markers):
        return False

    retryable_names = (
        "OperationalError",
        "InterfaceError",
        "ConnectionException",
        "DatabaseError",
    )
    return type(exc).__name__ in retryable_names
