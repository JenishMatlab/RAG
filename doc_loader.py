from time import time
from logging_config import setup_logging
from docling.document_converter import DocumentConverter
import re
import logging
import time
setup_logging()
logger = logging.getLogger(__name__)
def load_document(file_path):
    start_time = time.perf_counter()

    logger.info("Starting PDF loading: %s", file_path)
    try:
        converter = DocumentConverter()

        logger.info("Docling converter initialized")

        result = converter.convert(file_path)

        logger.info("PDF conversion completed")

        document = result.document

        page_count = len(document.pages)

        content = document.export_to_markdown()

        logger.info("Total pages extracted: %d", page_count)
        logger.info("Extracted text length: %d characters", len(content))

        logger.info(
            "PDF loading completed in %.2f seconds",
            time.perf_counter() - start_time
        )

        return content

    except Exception:
        logger.exception("Failed to load PDF: %s", file_path)
        raise


def clean_text(text):

    start_time = time.perf_counter()

    original_length = len(text)

    logger.info("Starting text cleaning")

    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove null characters
    text = text.replace("\x00", "")

    # Count image placeholders
    image_count = len(
        re.findall(r"<!--\s*image\s*-->", text)
    )

    # Remove image placeholders
    text = re.sub(r"<!--\s*image\s*-->", "", text)

    # Remove trailing spaces
    lines = [line.rstrip() for line in text.split("\n")]
    text = "\n".join(lines)

    # Remove excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    text = text.strip()

    logger.info("Original text length: %d", original_length)
    logger.info("Cleaned text length: %d", len(text))
    logger.info("Image placeholders removed: %d", image_count)

    logger.info(
        "Characters removed: %d",
        original_length - len(text)
    )

    logger.info(
        "Text cleaning completed in %.2f seconds",
        time.perf_counter() - start_time
    )

    return text