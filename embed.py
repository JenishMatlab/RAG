
import logging
import os
import time

import psycopg
from sentence_transformers import SentenceTransformer
from pgvector.psycopg import register_vector
from pgvector import Vector
from utils.retry_utils import retry_sync, is_model_retryable, is_database_retryable
from dotenv import load_dotenv
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode
load_dotenv()

logger = logging.getLogger(__name__)
tracer = trace.get_tracer("rag")

MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME")

DB_CONFIG = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": int(os.getenv("DB_PORT", "5432")),
    "dbname": os.getenv("DB_NAME") or os.getenv("POSTGRES_DB", "postgres"),
    "user": os.getenv("DB_USER") or os.getenv("POSTGRES_USER", "postgres"),
    "password": os.getenv("DB_PASSWORD") or os.getenv("POSTGRES_PASSWORD", ""),
}
class EmbeddingStore:

    def __init__(self):

        logger.info("Loading embedding model: %s", MODEL_NAME)

        self.model = retry_sync(
            lambda: SentenceTransformer(MODEL_NAME),
            is_model_retryable,
            "Embedding model loading",
        )

        self.dimension = self.model.get_sentence_embedding_dimension()

        logger.info(
            "Embedding model loaded | Dimensions: %d",
            self.dimension
        )

    def store_chunks(self, chunks, source):

        pipeline_start = time.perf_counter()

        if not chunks:
            logger.warning("No chunks received for embedding")
            return

        try:
            # Prepare chunk text
            texts = [chunk["text"] for chunk in chunks]

            # Generate embeddings
            with tracer.start_as_current_span("rag.embedding.encode") as embedding_span:
                embedding_start = time.perf_counter()
                embeddings = retry_sync(
                    lambda: self.model.encode(
                        texts,
                        convert_to_numpy=True,
                        normalize_embeddings=True,
                        show_progress_bar=False,
                    ),
                    is_model_retryable,
                    "Embedding inference",
                )
                embedding_latency = time.perf_counter() - embedding_start
                embedding_span.set_attribute("embedding.chunk_count", len(texts))
                embedding_span.set_attribute(
                    "embedding.latency_seconds",
                    round(embedding_latency, 2),
                )
                if len(embeddings):
                    embedding_span.set_attribute(
                        "embedding.dimensions",
                        int(embeddings.shape[1]),
                    )

            logger.info(
                "Embeddings generated | Chunks: %d | Dimensions: %d",
                len(embeddings),
                embeddings.shape[1]
            )

            logger.info(
                "Embedding generation latency: %.3f seconds",
                embedding_latency
            )

            # Validate dimensions
            if embeddings.shape[1] != self.dimension:
                raise ValueError(
                    f"Expected {self.dimension} dimensions, "
                    f"got {embeddings.shape[1]}"
                )

            # Connect to PostgreSQL
            db_start = time.perf_counter()
            storage_span = tracer.start_span("rag.embedding.persist")

            try:
                def persist_once():
                    with psycopg.connect(**DB_CONFIG) as conn:
                        with conn.cursor() as cursor:
                            cursor.execute("CREATE EXTENSION IF NOT EXISTS vector;")

                        register_vector(conn)

                        with conn.cursor() as cursor:
                            cursor.execute(
                                f"""
                                CREATE TABLE IF NOT EXISTS document_embeddings (
                                    id BIGSERIAL PRIMARY KEY,
                                    chunk_id INTEGER NOT NULL,
                                    source VARCHAR(500),
                                    content TEXT NOT NULL,
                                    page_start INTEGER,
                                    page_end INTEGER,
                                    embedding VECTOR({self.dimension}) NOT NULL,
                                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                                );
                                """
                            )
                            cursor.execute(
                                """
                                ALTER TABLE document_embeddings 
                                ADD COLUMN IF NOT EXISTS page_start INTEGER,
                                ADD COLUMN IF NOT EXISTS page_end INTEGER;
                                """
                            )

                            records = [
                                (
                                    chunk["chunk_id"],
                                    source,
                                    chunk["text"],
                                    chunk.get("page_start"),
                                    chunk.get("page_end"),
                                    Vector(embedding.tolist()),
                                )
                                for chunk, embedding in zip(chunks, embeddings)
                            ]

                            cursor.executemany(
                                """
                                INSERT INTO document_embeddings
                                (chunk_id, source, content, page_start, page_end, embedding)
                                VALUES (%s, %s, %s, %s, %s, %s)
                                """,
                                records,
                            )

                retry_sync(
                    persist_once,
                    is_database_retryable,
                    "PostgreSQL embedding persistence",
                )

                db_latency = time.perf_counter() - db_start
                storage_span.set_attribute("storage.record_count", len(chunks))
                storage_span.set_attribute(
                    "storage.latency_seconds",
                    round(db_latency, 2),
                )
            except Exception as exc:
                storage_span.record_exception(exc)
                storage_span.set_status(Status(StatusCode.ERROR))
                storage_span.end()
                raise
            else:
                storage_span.end()

            total_latency = time.perf_counter() - pipeline_start

            logger.info(
                "Database insertion completed | Records: %d",
                len(chunks)
            )

            logger.info(
                "Database insertion latency: %.3f seconds",
                db_latency
            )

            logger.info(
                "Total embedding and storage latency: %.3f seconds",
                total_latency
            )

        except Exception:
            logger.exception("Embedding or database storage failed")
            raise
