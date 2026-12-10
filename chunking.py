import logging
import time
import re

logger = logging.getLogger(__name__)

def split_large_text(text, chunk_size):
    """Split oversized text into smaller sentence-based pieces."""
    sentences = re.split(r'(?<=[.!?])\s+', text)
    pieces = []
    current = ""

    for sentence in sentences:
        if len(current) + len(sentence) + 1 <= chunk_size:
            current = f"{current} {sentence}".strip()
        else:
            if current:
                pieces.append(current)
            current = sentence
    if current:
        pieces.append(current)
    return pieces

def extract_sections(text):
    """Extract Markdown sections and their content."""
    sections = []
    current_heading = "Introduction"
    current_content = []

    for line in text.splitlines():
        if re.match(r"^#{1,6}\s+", line):
            if current_content:
                sections.append({
                    "heading": current_heading,
                    "content": "\n".join(current_content).strip()
                })
            current_heading = line.strip()
            current_content = []
        else:
            current_content.append(line)
    if current_content:
        sections.append({
            "heading": current_heading,
            "content": "\n".join(current_content).strip()
        })
    return sections

def validate_chunks(chunks):

    valid_chunks = []
    for chunk in chunks:
        text = chunk["text"].strip()
        # Skip empty chunks
        if not text:
            continue
        # Skip image-only chunks
        if not re.sub(
            r"<!--\s*image\s*-->",
            "",
            text
        ).strip():
            continue
        valid_chunks.append(chunk)
    return valid_chunks


def chunk_document(text, chunk_size=1000, overlap=150):

    start_time = time.perf_counter()

    logger.info("Starting document chunking")

    try:
        sections = extract_sections(text)
        logger.info("Sections detected: %d", len(sections))

        chunks = []

        for section in sections:

            content = section["content"]

            if not content:
                continue

            paragraphs = re.split(r"\n\s*\n", content)
            current_chunk = ""

            for paragraph in paragraphs:

                paragraph = paragraph.strip()

                if not paragraph:
                    continue

                is_table = "|" in paragraph

                if len(paragraph) > chunk_size and not is_table:

                    if current_chunk:
                        chunks.append(current_chunk)
                        current_chunk = ""

                    pieces = split_large_text(paragraph, chunk_size)
                    chunks.extend(pieces)
                    continue

                if len(current_chunk) + len(paragraph) + 2 <= chunk_size:

                    current_chunk += (
                        "\n\n" if current_chunk else ""
                    ) + paragraph

                else:

                    if current_chunk:
                        chunks.append(current_chunk)

                    current_chunk = paragraph

            if current_chunk:
                chunks.append(current_chunk)

        result = [
            {
                "chunk_id": index + 1,
                "text": chunk
            }
            for index, chunk in enumerate(chunks)
        ]

        result = validate_chunks(result)

        logger.info("Total chunks generated: %d", len(result))

        if result:
            sizes = [len(chunk["text"]) for chunk in result]

            logger.info(
                "Chunk size range: %d-%d characters",
                min(sizes),
                max(sizes)
            )

        logger.info(
            "Chunking completed in %.2f seconds",
            time.perf_counter() - start_time
        )

        return result

    except Exception:
        logger.exception("Document chunking failed")
        raise
