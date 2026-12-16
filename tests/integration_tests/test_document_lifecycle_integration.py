import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector

from app.services.document_services import (
    create_document_record,
    delete_document,
    get_all_documents,
)
from configs.database import DB_CONFIG, get_db_session
from app.models.models import DocumentRecord
from tests.integration_tests.test_db_helper import get_test_user_id


def test_delete_document_cascades_to_its_vector_rows(rag_test_database):
    user_id = get_test_user_id(rag_test_database.config)
    document = create_document_record("delete-me.pdf", user_id)
    with get_db_session() as session:
        document_record = session.get(DocumentRecord, document.id)
        document_record.status = "ready"
        session.commit()

    with psycopg.connect(**DB_CONFIG) as connection:
        register_vector(connection)
        with connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO document_embeddings
                    (chunk_id, content, embedding, document_id)
                VALUES (%s, %s, %s, %s)
                """,
                (1, "delete this chunk", Vector([0.0] * 384), document.id),
            )

    result = delete_document("delete-me.pdf", user_id)

    assert result["deleted_chunks"] == 1
    assert get_all_documents(user_id)["documents"] == []
    with psycopg.connect(**DB_CONFIG) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT count(*) FROM document_embeddings WHERE document_id = %s",
                (document.id,),
            )
            assert cursor.fetchone()[0] == 0


def test_account_and_ownership_foreign_keys_use_numeric_ids(rag_test_database):
    with psycopg.connect(**DB_CONFIG) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT pg_get_constraintdef(oid)
                FROM pg_constraint
                WHERE conrelid = 'app_users'::regclass AND contype = 'p'
                """
            )
            assert cursor.fetchone()[0] == "PRIMARY KEY (id)"

            for table_name in ("chat_history", "documents"):
                cursor.execute(
                    """
                    SELECT pg_get_constraintdef(oid)
                    FROM pg_constraint
                    WHERE conrelid = %s::regclass AND contype = 'f'
                    """,
                    (table_name,),
                )
                foreign_keys = cursor.fetchall()
                assert any("FOREIGN KEY (user_id) REFERENCES app_users(id)" in row[0]
                           for row in foreign_keys)