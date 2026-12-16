from multipart import file_path

from doc_loader import load_document,clean_text
from chunking import chunk_document
from embed import EmbeddingStore
from logging_config import setup_logging
import logging

setup_logging()
logger = logging.getLogger(__name__)

def process_document(document):
    text = load_document(document,page_markers=True)
    cleaned_text = clean_text(text)
    logger.info("Document Processed")

    cleaned_text = clean_text(text)
    logger.info("Cleaned Text Processed")

    chunks=chunk_document(cleaned_text)
    if not chunks:
        raise ValueError("No text could be extracted from the document")
    logger.info("Chunks Processed")

    embedding = EmbeddingStore()
    embedding.store_chunks(chunks,source=str(document))
    logger.info("Embedding Processed")
    return "Embedding Processed"