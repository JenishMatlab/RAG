import os
import unittest
from pathlib import Path

import psycopg
import pytest
from dotenv import load_dotenv
load_dotenv()

import configs.db_config as db_config
import embed
import llm
import retrival
import app.services.generation_services as generation_services
from app.services.document_processing import process_document
from tests.integration_tests.test_db_helper import RAGTestDatabase, TEST_DB_CONFIG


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

    process_document(document)
    answer, sources, chunk_ids, chunks = generation_services.generate_answer(
        "What is the notice period?"
    )

    assert isinstance(answer, str)
    assert answer
    assert sources
    assert chunk_ids
    assert chunks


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

    assert process_document(document) == "Embedding Processed"

    store = embed.EmbeddingStore()
    retriever = retrival.Retriever(store.model, use_reranker=False)
    results = retriever.search("lease notice", top_k=5, candidates=20)

    assert results
    assert all("content" in result for result in results)

    answer, sources, chunk_ids, chunks = generation_services.generate_answer(
        "What does the lease say?"
    )

    assert answer == "The test answer is lease notice."
    assert sources
    assert chunk_ids
    assert chunks


@pytest.mark.integration
def test_hybrid_search_storage_and_rrf(rag_test_database):
    store = embed.EmbeddingStore()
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
    store.store_chunks(chunks, source="/documents/integration-lease.pdf")

    retriever = retrival.Retriever(store.model, use_reranker=False)
    results = retriever.search("landlord lease termination notice", top_k=2, candidates=10)

    assert results
    assert results[0]["content"] .startswith("The landlord")
    assert results[0]["score"] >= 0


class RAGPipelineUnittest(unittest.TestCase):
    """A unittest-compatible smoke test for the real database and RRF pipeline."""

    def setUp(self):
        self.database = RAGTestDatabase(TEST_DB_CONFIG)
        self.database.setup()

        db_config.DB_CONFIG.clear()
        db_config.DB_CONFIG.update(self.database.config)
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
        store.store_chunks(
            [{
                "chunk_id": 7,
                "text": "Thirty day written notice is required for a lease ending.",
                "page_start": 1,
                "page_end": 1,
            }],
            source="/documents/unittest-lease.pdf",
        )

        with psycopg.connect(**self.database.config) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "SELECT chunk_id, source, content FROM document_embeddings"
                )
                row = cursor.fetchone()

        self.assertIsNotNone(row)
        self.assertEqual(row[0], 7)
        self.assertEqual(row[1], "/documents/unittest-lease.pdf")

        retriever = retrival.Retriever(store.model, use_reranker=False)
        results = retriever.search("lease written notice", top_k=1, candidates=5)
        self.assertTrue(results)


if __name__ == "__main__":
    unittest.main()
