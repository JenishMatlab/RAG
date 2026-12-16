import os
import unittest
from pathlib import Path

import psycopg
import pytest
from dotenv import load_dotenv
load_dotenv()

import configs.database as database_config
import embed
import llm
import retrival
import app.services.generation_services as generation_services
from app.services.document_processing import process_document
from app.services.document_services import create_document_record, mark_document_ready
from tests.integration_tests.test_db_helper import (
    RAGTestDatabase,
    TEST_DB_CONFIG,
    get_test_user_id,
)


pytestmark = pytest.mark.integration
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

class FakeGroqResponse:
    choices = [
        type(
            "Choice",
            (),
            {"message": type("Message", (), {"content": "The test answer is lease notice."})()},
        )()
    ]


class FakeChatCompletions:
    def create(self, **kwargs):
        return FakeGroqResponse()


class FakeGroqClient:
    chat = type("Chat", (), {"completions": FakeChatCompletions()})()


@pytest.mark.integration
@pytest.mark.live
@pytest.mark.skipif(
    not os.getenv("GROQ_API_KEY"),
    reason="GROQ_API_KEY is required for the live Groq pipeline test",
)
def test_live_generate_answer_pipeline(rag_test_database):
    document = next(Path("documents").glob("*.pdf"), None)
    if document is None:
        pytest.skip("No PDF document is available for the live pipeline test")

    user_id = get_test_user_id(rag_test_database.config)
    document_record = create_document_record(document.name, user_id)
    process_document(document, document_record.id)
    mark_document_ready(document_record.id, user_id)
    answer = generation_services.generate_answer(
        "What is the notice period?", user_id=user_id
    )

    assert answer.Answer
    assert answer.Source


@pytest.mark.integration
def test_real_document_processing_retrieval_and_answer(rag_test_database, monkeypatch):
    document = next(Path("documents").glob("*.pdf"), None)
    if document is None:
        pytest.skip("No PDF document is available for the offline pipeline test")

    monkeypatch.setattr(llm, "client", FakeGroqClient())

    class NoOpReranker:
        model_name = "offline-no-reranker"

        def rerank(self, query, candidates):
            return candidates

    monkeypatch.setattr(generation_services, "CrossEncoderReranker", NoOpReranker)

    user_id = get_test_user_id(rag_test_database.config)
    document_record = create_document_record(document.name, user_id)
    assert process_document(document, document_record.id) == "Embedding Processed"
    mark_document_ready(document_record.id, user_id)

    store = embed.EmbeddingStore()
    retriever = retrival.Retriever(store.model, use_reranker=False)
    results = retriever.search(
        "lease notice", user_id=user_id, top_k=5, candidates=20
    )

    assert results
    assert all("content" in result for result in results)

    answer = generation_services.generate_answer(
        "What does the lease say?", user_id=user_id
    )

    assert answer.Answer == "The test answer is lease notice."
    assert answer.Source


@pytest.mark.integration
def test_hybrid_search_storage_and_rrf(rag_test_database):
    store = embed.EmbeddingStore()
    user_id = get_test_user_id(rag_test_database.config)
    document_record = create_document_record("integration-lease.pdf", user_id)
    mark_document_ready(document_record.id, user_id)
    chunks = [
        {
            "chunk_id": 1,
            "text": "The landlord may terminate the lease with 30 days notice.",
            "page_start": 1,
            "page_end": 1,
        },
        {
            "chunk_id": 2,
            "text": "Unrelated parking and building maintenance policy.",
            "page_start": 2,
            "page_end": 2,
        },
    ]
    store.store_chunks(
        chunks,
        document_id=document_record.id,
    )

    retriever = retrival.Retriever(store.model, use_reranker=False)
    results = retriever.search(
        "landlord lease termination notice",
        user_id=user_id,
        top_k=2,
        candidates=10,
    )

    assert results
    assert results[0]["source"] == "integration-lease.pdf"
    assert results[0]["content"] .startswith("The landlord")
    assert results[0]["score"] >= 0


class RAGPipelineUnittest(unittest.TestCase):
    """A unittest-compatible smoke test for the real database and RRF pipeline."""

    def setUp(self):
        self.database = RAGTestDatabase(TEST_DB_CONFIG)
        self.database.setup()

        database_config.DB_CONFIG.clear()
        database_config.DB_CONFIG.update(self.database.config)
        embed.DB_CONFIG.clear()
        embed.DB_CONFIG.update(self.database.config)
        retrival.DB_CONFIG.clear()
        retrival.DB_CONFIG.update(self.database.config)

        retrival._fts_ready = False

    def tearDown(self):
        retrival._fts_ready = False
        self.database.teardown()

    def test_rrf_and_database_round_trip(self):
        store = embed.EmbeddingStore()
        user_id = get_test_user_id(self.database.config)
        document_record = create_document_record("unittest-lease.pdf", user_id)
        mark_document_ready(document_record.id, user_id)
        store.store_chunks(
            [{
                "chunk_id": 7,
                "text": "Thirty day written notice is required for a lease ending.",
                "page_start": 1,
                "page_end": 1,
            }],
            document_id=document_record.id,
        )

        with psycopg.connect(**self.database.config) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT embedding.chunk_id, document.filename, embedding.content
                    FROM document_embeddings AS embedding
                    JOIN documents AS document ON document.id = embedding.document_id
                    """
                )
                row = cursor.fetchone()

        self.assertIsNotNone(row)
        self.assertEqual(row[0], 7)
        self.assertEqual(row[1], "unittest-lease.pdf")

        retriever = retrival.Retriever(store.model, use_reranker=False)
        results = retriever.search(
            "lease written notice",
            user_id=user_id,
            top_k=1,
            candidates=5,
        )
        self.assertTrue(results)


if __name__ == "__main__":
    unittest.main()
