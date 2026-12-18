import time
from pathlib import Path
from opentelemetry import trace

from components.doc_loader import load_document,clean_text
from components.chunking import chunk_document
from components.embed import EmbeddingStore
from configs.logging_config import setup_logging
import logging
from utils.retry_utils import retry_sync, is_model_retryable

setup_logging()
logger = logging.getLogger(__name__)
tracer = trace.get_tracer("rag")

def process_document(document, document_id):
    process_start = time.perf_counter()
    with tracer.start_as_current_span("rag.document.process") as process_span:
        process_span.set_attribute("document.filename", Path(document).name)
        text = retry_sync(
            lambda: load_document(document, page_markers=True),
            is_model_retryable,
            "Document loading",
        )
        cleaned_text = clean_text(text)
        logger.info("Document Processed")

        cleaned_text = clean_text(text)
        logger.info("Cleaned Text Processed")

        chunk_start = time.perf_counter()
        with tracer.start_as_current_span("rag.document.chunk") as chunk_span:
            chunks=chunk_document(cleaned_text)
            chunk_lengths = [len(chunk["text"]) for chunk in chunks]
            chunk_span.set_attribute("chunk.count", len(chunks))
            if chunk_lengths:
                chunk_span.set_attribute("chunk.min_length_chars", min(chunk_lengths))
                chunk_span.set_attribute("chunk.max_length_chars", max(chunk_lengths))
                chunk_span.set_attribute(
                    "chunk.avg_length_chars",
                    round(sum(chunk_lengths) / len(chunk_lengths), 2),
                )
            chunk_span.set_attribute(
                "chunking.latency_seconds",
                round(time.perf_counter() - chunk_start, 2),
            )

        if not chunks:
            raise ValueError("No text could be extracted from the document")
        with tracer.start_as_current_span("rag.document.embedding_and_storage") as embedding_span:
            embedding = EmbeddingStore()
            embedding.store_chunks(
                chunks,
                document_id=document_id,
            )
            embedding_span.set_attribute("embedding.chunk_count", len(chunks))
        logger.info("Embedding Processed")
        process_span.set_attribute(
            "document.process_latency_seconds",
            round(time.perf_counter() - process_start, 2),
        )
        return "Embedding Processed"