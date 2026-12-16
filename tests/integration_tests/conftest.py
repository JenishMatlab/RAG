import os

import pytest

import configs.database as database_config
import embed
import retrival
import app.services.document_services as document_services

from tests.integration_tests.test_db_helper import (
    RAGTestDatabase,
    TEST_DB_CONFIG,
    initialize_test_database,
    reset_test_database,
)


@pytest.fixture
def rag_test_database():
    config = {
        **TEST_DB_CONFIG,
        "host": os.getenv("TEST_DB_HOST", TEST_DB_CONFIG["host"]),
        "port": int(os.getenv("TEST_DB_PORT", TEST_DB_CONFIG["port"])),
        "dbname": os.getenv("TEST_DB_NAME", TEST_DB_CONFIG["dbname"]),
        "user": os.getenv("TEST_DB_USER", TEST_DB_CONFIG["user"]),
        "password": os.getenv("TEST_DB_PASSWORD", TEST_DB_CONFIG["password"]),
    }

    initialize_test_database(config)

    database_config.DB_CONFIG.clear()
    database_config.DB_CONFIG.update(config)
    embed.DB_CONFIG.clear()
    embed.DB_CONFIG.update(config)
    retrival.DB_CONFIG.clear()
    retrival.DB_CONFIG.update(config)
    document_services.DB_CONFIG.clear()
    document_services.DB_CONFIG.update(config)

    database = RAGTestDatabase(config)
    database.reset()
    retrival._fts_ready = False
    yield database
    database.reset()
    retrival._fts_ready = False
