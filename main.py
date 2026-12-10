
import logging
import time

from logging_config import setup_logging
from doc_loader import load_document, clean_text
from chunking import chunk_document


setup_logging()

logger = logging.getLogger(__name__)
logger.info("RAG pipeline started")

if __name__ == "__main__":

    pipeline_start = time.perf_counter()

    file_path = (
        "documents/2021.03.05 - Part 7th Fl, "
        "RSH - Licence to Underlet.pdf"
    )

    logger.info("=" * 60)
    logger.info("RAG PIPELINE STARTED")
    logger.info("=" * 60)

    try:

        # Step 1: PDF Loading
        content = load_document(file_path)

        # Step 2: Text Cleaning
        cleaned_content = clean_text(content)

        # Step 3: Text Chunking
        chunks = chunk_document(
            cleaned_content,
            chunk_size=1000,
            overlap=150
        )

        logger.info("Pipeline completed successfully")
        logger.info("Final chunk count: %d", len(chunks))

    except Exception:
        logger.exception("RAG pipeline failed")
        raise

    finally:

        logger.info(
            "Total pipeline execution time: %.2f seconds",
            time.perf_counter() - pipeline_start
        )

        logger.info("RAG PIPELINE FINISHED")
