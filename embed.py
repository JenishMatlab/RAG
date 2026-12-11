
import logging
import os
import time

import psycopg
from sentence_transformers import SentenceTransformer
from pgvector.psycopg import register_vector
from pgvector import Vector
from dotenv import load_dotenv
load_dotenv()
from db_config import DB_CONFIG

logger = logging.getLogger(__name__)

EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME")

DB_CONFIG = DB_CONFIG

class EmbeddingStore:

    def __init__(self):

        logger.info("Loading embedding model: %s", EMBEDDING_MODEL_NAME)

        self.model = SentenceTransformer(EMBEDDING_MODEL_NAME,device="cpu")

        self.dimension = self.model.get_sentence_embedding_dimension()

        logger.info(
            "Embedding model loaded | Dimensions: %d",
            self.dimension
        )

    def store_chunks(self, chunks, source):
        source = str(source)
        pipeline_start = time.perf_counter()

        if not chunks:
            logger.warning("No chunks received for embedding")
            return

        try:
            # Prepare chunk text
            texts = [chunk["text"] for chunk in chunks]

            # Generate embeddings
            embedding_start = time.perf_counter()

            embeddings = self.model.encode(
                texts,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False
            )

            embedding_latency = (
                time.perf_counter() - embedding_start
            )

            logger.info(
                "Embeddings generated | Chunks: %d | Dimensions: %d",
                len(embeddings),
                embeddings.shape[1]
            )
            #
            # for chunk, embedding in zip(chunks, embeddings):
            #     logger.info(
            #         "Chunk embedded | ID: %s | Text characters: %d | "
            #         "Embedding dimensions: %d",
            #         chunk["chunk_id"],
            #         len(chunk["text"]),
            #         embedding.shape[0],
            #     )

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

            with psycopg.connect(**DB_CONFIG) as conn:
                with conn.cursor() as cursor:
                    cursor.execute(
                        """
                        CREATE EXTENSION IF NOT EXISTS vector;
                        """
                    )

                register_vector(conn)

                with conn.cursor() as cursor:
                    cursor.execute(
                        f"""
                        CREATE TABLE IF NOT EXISTS document_embeddings (
                            id BIGSERIAL PRIMARY KEY,
                            chunk_id INTEGER NOT NULL,
                            source VARCHAR(500),
                            content TEXT NOT NULL,
                            embedding VECTOR({self.dimension}) NOT NULL,
                            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                        );
                        """
                    )

                    records = [
                        (
                            chunk["chunk_id"],
                            source,
                            chunk["text"],
                            Vector(embedding.tolist())
                        )
                        for chunk, embedding in zip(chunks, embeddings)
                    ]

                    cursor.executemany(
                        """
                        INSERT INTO document_embeddings
                        (chunk_id, source, content, embedding)
                        VALUES (%s, %s, %s, %s)
                        """,
                        records
                    )

                # Commit handled by connection context

            db_latency = time.perf_counter() - db_start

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
