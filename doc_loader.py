import logging
import re
import time
from pathlib import Path

from configs.logging_config import setup_logging
from opentelemetry import trace
tracer = trace.get_tracer("rag")

setup_logging()

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    OcrMacOptions,
)

logger = logging.getLogger(__name__)


def create_converter():
    options = PdfPipelineOptions()

    # Enable OCR for scanned PDF pages
    options.do_ocr = True

    # Force OCR on the complete page
    options.ocr_options = OcrMacOptions(
        force_full_page_ocr=True,
        lang=["en-US"],
        recognition="accurate",
    )

    # Enable table extraction
    options.do_table_structure = True

    # Disable image generation and descriptions
    options.do_picture_description = False
    options.generate_picture_images = False

    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=options
            )
        }
    )


# Initialize converter once and reuse it
converter = create_converter()


def load_document(file_path, page_markers=False):
    """
    Convert a PDF to Markdown text.
    page_markers=True puts a <!--page:N--> marker at the start of every page so the
    chunker can record which page(s) each chunk came from.
    """
    start_time = time.perf_counter()

    try:
        file_path = str(file_path)

        logger.info("Starting PDF processing: %s", file_path)
        with tracer.start_as_current_span("rag.document.load") as span:
            # Process the entire PDF
            result = converter.convert(file_path)

            document = result.document

        # Export extracted content as Markdown
            if page_markers:
                # Export page by page and mark where each page starts
                parts = []
                for page_no in sorted(document.pages):
                    page_md = document.export_to_markdown(page_no=page_no)
                    parts.append(f"<!--page:{page_no}-->\n\n{page_md}")
                content = "\n\n".join(parts)
            else:
                content = document.export_to_markdown()

            logger.info("Total pages processed: %d", len(document.pages))
            logger.info("Tables detected: %d", len(document.tables))
            logger.info("Images detected: %d", len(document.pictures))
            logger.info("Extracted text length: %d characters", len(content))

            # Clean extracted text
            content = clean_text(content)

            logger.info("Final cleaned text length: %d characters", len(content))
            logger.info(
                "PDF processing completed in %.2f seconds",
                time.perf_counter() - start_time
            )
            span.set_attribute("document.filename", Path(file_path).name)
            span.set_attribute("document.page_count", len(document.pages))
            span.set_attribute("document.table_count", len(document.tables))
            span.set_attribute("document.image_count", len(document.pictures))
            span.set_attribute("document.content_chars", len(content))
            span.set_attribute(
                "document.load_latency_seconds",
                round(time.perf_counter() - start_time, 2),
            )
        return content

    except Exception:
        logger.exception("Failed to process PDF: %s", file_path)
        raise


def clean_text(text):
    start_time = time.perf_counter()
    original_length = len(text)

    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove null characters
    text = text.replace("\x00", "")

    # Remove image placeholders
    image_count = len(
        re.findall(r"<!--\s*image\s*-->", text)
    )

    text = re.sub(
        r"<!--\s*image\s*-->",
        "",
        text
    )

    # Remove trailing whitespace from lines
    lines = [line.rstrip() for line in text.split("\n")]
    text = "\n".join(lines)

    # Reduce excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove leading and trailing whitespace
    text = text.strip()

    logger.info("Text cleaning completed")
    logger.info("Original characters: %d", original_length)
    logger.info("Cleaned characters: %d", len(text))
    logger.info("Image placeholders removed: %d", image_count)
    logger.info(
        "Cleaning completed in %.2f seconds",
        time.perf_counter() - start_time
    )

    return text