
import logging
import time
import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from embed import DB_CONFIG

logger = logging.getLogger(__name__)

class Retriever:

    def __init__(self, embedding_model):
        # Reuse the model already loaded by EmbeddingStore
        self.model = embedding_model

        logger.info("Retriever initialized")

    def search(self, query, top_k=5):

        start_time = time.perf_counter()

        try:
            if not query or not query.strip():
                raise ValueError("Search query cannot be empty")

            # 1. Generate query embedding
            query_embedding = self.model.encode(
                query,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False
            )

            query_vector = Vector(query_embedding.tolist())

            # 2. Connect to PostgreSQL
            with psycopg.connect(**DB_CONFIG) as conn:

                register_vector(conn)

                with conn.cursor() as cursor:

                    # 3. Perform cosine similarity search
                    cursor.execute(
                        """
                        SELECT
                            id,
                            chunk_id,
                            source,
                            content,
                            embedding <=> %s AS distance
                        FROM document_embeddings
                        ORDER BY embedding <=> %s
                        LIMIT %s
                        """,
                        (query_vector, query_vector, top_k)
                    )

                    rows = cursor.fetchall()

            # 4. Format results
            results = []

            for row in rows:
                results.append({
                    "id": row[0],
                    "chunk_id": row[1],
                    "source": row[2],
                    "content": row[3],
                    "similarity": round(1 - row[4], 4)
                })

            latency = time.perf_counter() - start_time

            logger.info(
                "Retrieval completed | Results: %d | Latency: %.3f seconds",
                len(results),
                latency
            )

            return results

        except Exception:
            logger.exception("Document retrieval failed")
            raise
