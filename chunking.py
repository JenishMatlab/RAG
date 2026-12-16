import logging
import time
import re

logger = logging.getLogger(__name__)

# Page markers inserted by doc_loader.load_document(page_markers=True)
PAGE_MARKER = re.compile(r"<!--\s*page:(\d+)\s*-->")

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


def strip_page_markers(raw, current_page):
    """
    Remove page markers from a raw chunk and work out which pages its text sits on.
    Returns (clean_text, page_start, page_end, page_in_effect_after_this_chunk).
    page_start/page_end are None when the text has no page information.
    """
    parts = PAGE_MARKER.split(raw)          # [text, page, text, page, text, ...]
    pages = []
    if parts[0].strip() and current_page is not None:
        pages.append(current_page)
    for i in range(1, len(parts), 2):
        current_page = int(parts[i])
        if parts[i + 1].strip():
            pages.append(current_page)
    clean = re.sub(r"\n{3,}", "\n\n", PAGE_MARKER.sub("", raw)).strip()
    if not pages:
        return clean, None, None, current_page
    return clean, min(pages), max(pages), current_page


def get_overlap_text(text, overlap):
    """Return the last `overlap` characters of text, starting at a word boundary."""
    if overlap <= 0 or not text:
        return ""
    if len(text) <= overlap:
        return text.strip()

    tail = text[-overlap:]
    # If the cut landed mid-word, drop the partial word at the start
    if not text[-overlap - 1].isspace():
        parts = tail.split(None, 1)
        tail = parts[1] if len(parts) > 1 else ""
    return tail.strip()


def add_overlap(section_chunks, overlap):
    """Prefix each chunk with the tail of the previous chunk (same section only)."""
    if overlap <= 0 or len(section_chunks) < 2:
        return section_chunks

    result = [section_chunks[0]]
    for previous, current in zip(section_chunks, section_chunks[1:]):
        tail = get_overlap_text(previous, overlap)
        result.append(f"{tail}\n\n{current}" if tail else current)
    return result


def chunk_document(text, chunk_size=1000, overlap=150):

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    start_time = time.perf_counter()

    logger.info("Starting document chunking")

    try:
        sections = extract_sections(text)
        logger.info("Sections detected: %d", len(sections))

        chunks = []
        current_page = None   # page in effect while walking through the document

        for section in sections:

            content = section["content"]

            if not content:
                continue

            paragraphs = re.split(r"\n\s*\n", content)
            current_chunk = ""
            section_chunks = []

            for paragraph in paragraphs:

                paragraph = paragraph.strip()

                if not paragraph:
                    continue

                is_table = "|" in paragraph

                if len(paragraph) > chunk_size and not is_table:

                    if current_chunk:
                        section_chunks.append(current_chunk)
                        current_chunk = ""

                    pieces = split_large_text(paragraph, chunk_size)
                    section_chunks.extend(pieces)
                    continue

                if len(current_chunk) + len(paragraph) + 2 <= chunk_size:

                    current_chunk += (
                        "\n\n" if current_chunk else ""
                    ) + paragraph

                else:

                    if current_chunk:
                        section_chunks.append(current_chunk)

                    current_chunk = paragraph

            if current_chunk:
                section_chunks.append(current_chunk)

            # Work out the page(s) of each chunk, then drop the page markers
            annotated = []
            for raw in section_chunks:
                clean, page_start, page_end, current_page = strip_page_markers(raw, current_page)
                if clean:
                    annotated.append((clean, page_start, page_end))

            # Carry context across chunk boundaries inside this section
            texts = add_overlap([a[0] for a in annotated], overlap)
            for text_with_overlap, (_, page_start, page_end) in zip(texts, annotated):
                chunks.append({
                    "text": text_with_overlap,
                    "page_start": page_start,
                    "page_end": page_end,
                })

        result = [
            {
                "chunk_id": index + 1,
                "text": chunk["text"],
                "page_start": chunk["page_start"],
                "page_end": chunk["page_end"],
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