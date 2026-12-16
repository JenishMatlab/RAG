from types import SimpleNamespace
from unittest.mock import Mock

import psycopg

import app.services.document_services as document_services


def test_check_db_connection_retries_transient_connection_failure(monkeypatch):
    monkeypatch.setenv("MAX_ATTEMPTS", "2")
    monkeypatch.setenv("RETRY_DELAY_SECONDS", "0")

    connection = SimpleNamespace(execute=lambda statement: 1)
    connect = Mock()

    class ContextConnection:
        def __enter__(self):
            return connection

        def __exit__(self, *args):
            return False

    connect.side_effect = [
        psycopg.OperationalError("connection lost"),
        ContextConnection(),
    ]
    monkeypatch.setattr(document_services.psycopg, "connect", connect)

    document_services.check_db_connection()

    assert connect.call_count == 2


def test_check_db_connection_does_not_retry_authentication_failure(monkeypatch):
    monkeypatch.setenv("MAX_ATTEMPTS", "5")
    monkeypatch.setenv("RETRY_DELAY_SECONDS", "0")

    connect = Mock(side_effect=psycopg.OperationalError("authentication failed"))
    monkeypatch.setattr(document_services.psycopg, "connect", connect)

    try:
        document_services.check_db_connection()
    except Exception:
        pass

    assert connect.call_count == 1
