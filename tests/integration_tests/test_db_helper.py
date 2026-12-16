import os
from contextlib import contextmanager

import psycopg
from psycopg import sql
from dotenv import load_dotenv
from sqlalchemy import select

from app.models.models import UserRecord
from configs.database import ensure_auth_schema, ensure_embedding_schema
from configs.database import get_db_session

load_dotenv()


TEST_DB_CONFIG = {
    "host": os.getenv("TEST_DB_HOST") or os.getenv("DB_HOST", "localhost"),
    "port": int(os.getenv("TEST_DB_PORT") or os.getenv("DB_PORT", "5432")),
    "dbname": os.getenv("TEST_DB_NAME", "rag_test"),
    "user": os.getenv("TEST_DB_USER") or os.getenv("DB_USER") or os.getenv("POSTGRES_USER", "postgres"),
    "password": os.getenv("TEST_DB_PASSWORD") or os.getenv("DB_PASSWORD") or os.getenv("POSTGRES_PASSWORD", ""),
}


def admin_config():
    admin_database = (
        os.getenv("TEST_DB_ADMIN_DB")
        or os.getenv("POSTGRES_DB")
        or os.getenv("DB_NAME")
        or "postgres"
    )
    return {**TEST_DB_CONFIG, "dbname": admin_database}


def connect(config=None, **kwargs):
    connection_config = dict(config or TEST_DB_CONFIG)
    connection_config.update(kwargs)
    return psycopg.connect(**connection_config)


def ensure_test_database(config=None):
    config = dict(config or TEST_DB_CONFIG)
    database_name = config["dbname"]

    admin_connection_config = admin_config()
    admin_connection_config.update({key: config[key] for key in ("host", "port", "user", "password")})

    with psycopg.connect(**admin_connection_config, autocommit=True) as connection:
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1 FROM pg_database WHERE datname = %s", (database_name,))
            if cursor.fetchone():
                return
            cursor.execute(sql.SQL("CREATE DATABASE {} WITH OWNER {}").format(
                sql.Identifier(database_name),
                sql.Identifier(config["user"]),
            ))


def initialize_test_database(config=None):
    ensure_test_database(config)
    ensure_auth_schema(config)
    ensure_embedding_schema(384, config)
    with connect(config) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO app_users (username, hashed_password)
                VALUES ('test-user', 'test-hash')
                ON CONFLICT (username) DO NOTHING
                """
            )


def reset_test_database(config=None):
    with connect(config) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "TRUNCATE TABLE document_embeddings, chat_history, documents "
                "RESTART IDENTITY CASCADE"
            )


def get_test_user_id(config=None, username="test-user"):
    with get_db_session(config) as session:
        return session.scalar(
            select(UserRecord.id).where(UserRecord.username == username)
        )


@contextmanager
def test_database(config=None):
    initialize_test_database(config)
    reset_test_database(config)
    try:
        yield config or TEST_DB_CONFIG
    finally:
        reset_test_database(config)


class RAGTestDatabase:
    """Reusable setup for pytest and unittest runners."""

    def __init__(self, config=None):
        self.config = dict(config or TEST_DB_CONFIG)

    def setup(self):
        initialize_test_database(self.config)
        reset_test_database(self.config)

    def reset(self):
        reset_test_database(self.config)

    def teardown(self):
        reset_test_database(self.config)
