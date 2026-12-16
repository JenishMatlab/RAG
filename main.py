import logging
import os
import time
from pprint import pprint
from configs.logging_config import setup_logging
from embed import EmbeddingStore
from retrival import Retriever
from app.services.document_services import get_all_documents
from app.services.auth_services import get_user
from reranker import CrossEncoderReranker
ce=CrossEncoderReranker()

setup_logging()

logger = logging.getLogger(__name__)
logger.info("RAG pipeline started")

if __name__ == "__main__":
    pipeline_start = time.perf_counter()

    logger.info("=" * 60)
    logger.info("RAG PIPELINE STARTED")
    logger.info("=" * 60)

    try:
        owner_username = os.getenv("RAG_OWNER_USERNAME")
        owner = get_user(owner_username) if owner_username else None
        if owner is None:
            raise RuntimeError("Set RAG_OWNER_USERNAME to an existing account")
        if not get_all_documents(owner.id)["documents"]:
            raise RuntimeError(f"No processed documents found for {owner_username}")

        embedding_store = EmbeddingStore()
        retriever = Retriever(embedding_store.model)
        query = input("User:")
        results = retriever.search(query, user_id=owner.id)
        logger.info("Retrieval done")
        results = ce.rerank(query, results)
        logger.info("RERANK done")
        pprint(results)
        logger.info("Pipeline completed successfully")

    except Exception:
        logger.exception("RAG pipeline failed")
        raise

    finally:
        logger.info(
            "Total pipeline execution time: %.2f seconds",
            time.perf_counter() - pipeline_start
        )

        logger.info("RAG PIPELINE FINISHED")