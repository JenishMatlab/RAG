import logging
import re
import time
import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode
from configs.database import DB_CONFIG, ensure_auth_schema, ensure_retrieval_schema
from components.reranker import CrossEncoderReranker
from utils.retry_utils import retry_sync, is_model_retryable, is_database_retryable

logger = logging.getLogger(__name__)
tracer = trace.get_tracer("rag")

# Reciprocal Rank Fusion constant (60 is the standard value)
RRF_K = 60

_fts_ready = False


def build_tsquery(query):
    """
    Turn a natural-language question into an OR tsquery string.
    "What can the landlord do?" -> "What | can | the | landlord | do"
    Postgres drops stop-words (what, can, the, do) itself, so only the
    meaningful words are matched. OR is used so one missing word
    does not return zero results.
    """
    words = [w for w in re.findall(r"[A-Za-z0-9]+", query) if len(w) > 1]
    seen, unique = set(), []
    for word in words:
        key = word.lower()
        if key not in seen:
            seen.add(key)
            unique.append(word)
    return " | ".join(unique)


def reciprocal_rank_fusion(vector_ids, keyword_ids, k=RRF_K):
    """
    Merge two ranked lists of ids. An id ranked high in either list (or
    in both) gets a high fused score. Returns [(id, score), ...] best first.
    """
    scores = {}
    for ranked in (vector_ids, keyword_ids):
        for rank, item_id in enumerate(ranked, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)


def ensure_fts_column(conn):
    """One-time setup: full-text column + GIN index on existing table."""
    global _fts_ready
    if _fts_ready:
        return
    _fts_ready = ensure_retrieval_schema(conn)


class Retriever:

    def __init__(self, embedding_model, use_reranker=True, reranker=None):
        # Reuse the model already loaded by EmbeddingStore
        self.model = embedding_model
        self.reranker = (
            reranker or CrossEncoderReranker()
            if use_reranker else None
        )

        logger.info("Retriever initialized")

    def search(self, query, user_id, top_k=5, candidates=20):
        """
        Hybrid search = semantic (pgvector) + keyword (Postgres full-text),
        merged with Reciprocal Rank Fusion.
        """

        start_time = time.perf_counter()
        search_span = tracer.start_span("rag.retrieval.search")

        try:
            if not query or not query.strip():
                raise ValueError("Search query cannot be empty")

            # 1. Generate query embedding
            with tracer.start_as_current_span("rag.retrieval.query_embedding") as embedding_span:
                query_embedding = retry_sync(
                    lambda: self.model.encode(
                        query,
                        convert_to_numpy=True,
                        normalize_embeddings=True,
                        show_progress_bar=False,
                    ),
                    is_model_retryable,
                    "Retrieval query embedding",
                )
                embedding_span.set_attribute(
                    "embedding.query_dimensions",
                    int(len(query_embedding)),
                )

            query_vector = Vector(query_embedding.tolist())
            tsquery = build_tsquery(query)

            def search_once():
                with psycopg.connect(**DB_CONFIG) as conn:
                    register_vector(conn)
                    ensure_fts_column(conn)

                    with conn.cursor() as cursor:
                        cursor.execute(
                            """
                            SELECT embedding.id, embedding.chunk_id, document.filename,
                                embedding.content, embedding.page_start, embedding.page_end,
                                embedding.embedding <=> %s AS distance
                            FROM document_embeddings AS embedding
                            JOIN documents AS document ON document.id = embedding.document_id
                            WHERE document.user_id = %s
                              AND document.status = 'ready'
                            ORDER BY embedding.embedding <=> %s
                            LIMIT %s
                            """,
                            (query_vector, user_id, query_vector, candidates),
                        )
                        vector_rows = cursor.fetchall()

                        keyword_rows = []
                        if tsquery:
                            cursor.execute(
                                """
                                    SELECT embedding.id, embedding.chunk_id, document.filename,
                                        embedding.content, embedding.page_start, embedding.page_end,
                                        embedding.embedding <=> %s AS distance
                                    FROM document_embeddings AS embedding
                                    JOIN documents AS document ON document.id = embedding.document_id
                                    WHERE document.user_id = %s
                                      AND document.status = 'ready'
                                      AND embedding.content_tsv @@ to_tsquery('english', %s)
                                ORDER BY ts_rank_cd(
                                     embedding.content_tsv, to_tsquery('english', %s)
                                ) DESC
                                LIMIT %s
                                """,
                                (query_vector, user_id, tsquery, tsquery, candidates),
                            )
                            keyword_rows = cursor.fetchall()

                    return vector_rows, keyword_rows

            vector_rows, keyword_rows = retry_sync(
                search_once,
                is_database_retryable,
                "PostgreSQL hybrid retrieval",
            )

            # 3. Fuse the two rankings
            rows_by_id = {row[0]: row for row in vector_rows}
            rows_by_id.update({row[0]: row for row in keyword_rows})

            vector_ids = [row[0] for row in vector_rows]
            keyword_ids = [row[0] for row in keyword_rows]
            fused = reciprocal_rank_fusion(vector_ids, keyword_ids)[:candidates]
            search_span.set_attribute(
                "retrieval.vector_candidate_count",
                len(vector_rows),
            )
            search_span.set_attribute(
                "retrieval.keyword_candidate_count",
                len(keyword_rows),
            )
            search_span.set_attribute("retrieval.fused_candidate_count", len(fused))

            # 4. Format the fused candidate pool
            results = []
            for item_id, score in fused:
                row = rows_by_id[item_id]
                results.append({
                    "id": row[0],
                    "chunk_id": row[1],
                    "source": row[2],
                    "content": row[3],
                    "page_start": row[4],
                    "page_end": row[5],
                    "similarity": round(1 - row[6], 4),
                    "score": round(score, 5),
                    "vector_rank": (
                        vector_ids.index(item_id) + 1
                        if item_id in vector_ids else None
                    ),
                    "keyword_rank": (
                        keyword_ids.index(item_id) + 1
                        if item_id in keyword_ids else None
                    ),
                })

            if self.reranker:
                results = self.reranker.rerank(query, results)[:top_k]
            else:
                results = results[:top_k]

            latency = time.perf_counter() - start_time
            search_span.set_attribute("retrieval.returned_count", len(results))
            search_span.set_attribute(
                "retrieval.search_latency_seconds",
                round(latency, 2),
            )

            logger.info(
                "Hybrid retrieval completed | Semantic: %d | Keyword: %d | "
                "Results: %d | Latency: %.3f seconds",
                len(vector_rows),
                len(keyword_rows),
                len(results),
                latency
            )

            search_span.end()
            return results

        except Exception as exc:
            search_span.record_exception(exc)
            search_span.set_status(Status(StatusCode.ERROR))
            search_span.end()
            logger.exception("Document retrieval failed")
            raise