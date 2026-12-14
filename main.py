import logging
import sys
import time
from unittest import result
from pathlib import Path
from pprint import pprint
from logging_config import setup_logging
from doc_loader import load_document,clean_text
from chunking import chunk_document
from embed import EmbeddingStore
from retrival import Retriever
from app.services.document_services import _file_path,get_all_documents
from llm import generator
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
        for file_name in get_all_documents()["documents"]:
            file_path = _file_path(file_name)
            # Step 1: PDF Loading
            # content = load_document(file_path)
            #
            # # Step 2: Text Cleaning
            # cleaned_content = clean_text(content)
            #
            # # Step 3: Text Chunking
            # chunks = chunk_document(
            #     cleaned_content,
            #     chunk_size=1000,
            #     overlap=150
            # )
            #
            # logger.info("Final chunk count: %d", len(chunks))

        # Step 4: Embed chunks and persist them to PostgreSQL/pgvector
            embedding_store = EmbeddingStore()
        #     embedding_store.store_chunks(chunks, source=file_path)
            #logger.info("Chunk embeddings stored in PostgreSQL")
            retriever = Retriever(embedding_store.model)
            query= input("User:")
            results=retriever.search(query)
            logger.info("Retrieval done")
            results=ce.rerank(query,results)
            logger.info("RERANK done")
            pprint(results)

            logger.info("Pipeline completed successfully")
            # content = [item["content"] for item in results]
            # answer= generator(content,query)
            # logger.info("Answer generated")
            # print(answer)

    except Exception:
        logger.exception("RAG pipeline failed")
        raise

    finally:
        logger.info(
            "Total pipeline execution time: %.2f seconds",
            time.perf_counter() - pipeline_start
        )

        logger.info("RAG PIPELINE FINISHED")