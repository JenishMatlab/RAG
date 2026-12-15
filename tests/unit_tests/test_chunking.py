import logging

import pytest

from chunking import (
    add_overlap,
    chunk_document,
    extract_sections,
    get_overlap_text,
    split_large_text,
    strip_page_markers,
    validate_chunks,
)


def test_chunk_document_returns_empty_for_empty_or_marker_only_text():
    assert chunk_document("") == []
    assert chunk_document("<!--page:4-->") == []


def test_chunk_document_groups_paragraphs_and_numbers_chunks():
    text = "# Overview\nFirst paragraph.\n\nSecond paragraph."

    chunks = chunk_document(text, chunk_size=100, overlap=0)

    assert chunks == [
        {
            "chunk_id": 1,
            "text": "First paragraph.\n\nSecond paragraph.",
            "page_start": None,
            "page_end": None,
        }
    ]


def test_chunk_document_keeps_chunks_separate_across_sections():
    text = "# First\nalpha beta gamma.\n# Second\ndelta epsilon zeta."

    chunks = chunk_document(text, chunk_size=10, overlap=5)

    assert [chunk["text"] for chunk in chunks] == [
        "alpha beta gamma.",
        "delta epsilon zeta.",
    ]
    assert [chunk["chunk_id"] for chunk in chunks] == [1, 2]


def test_chunk_document_skips_empty_sections():
    text = "# Empty\n\n# Filled\nSome text."

    chunks = chunk_document(text, overlap=0)

    assert [chunk["text"] for chunk in chunks] == ["Some text."]


def test_chunk_document_tracks_page_metadata_and_strips_markers():
    text = "<!--page:1-->\n\nAlpha text.\n\n<!--page:2-->\n\nBeta text."

    chunks = chunk_document(text, chunk_size=10, overlap=0)

    assert [chunk["text"] for chunk in chunks] == ["Alpha text.", "Beta text."]
    assert [(chunk["page_start"], chunk["page_end"]) for chunk in chunks] == [
        (1, 1),
        (2, 2),
    ]
    assert all("<!--page:" not in chunk["text"] for chunk in chunks)


def test_chunk_document_rejects_invalid_overlap():
    with pytest.raises(ValueError, match="overlap"):
        chunk_document("content", chunk_size=10, overlap=-1)

    with pytest.raises(ValueError, match="overlap"):
        chunk_document("content", chunk_size=10, overlap=10)

    with pytest.raises(ValueError, match="overlap"):
        chunk_document("content", chunk_size=0, overlap=0)


def test_get_overlap_text_starts_at_a_word_boundary():
    assert get_overlap_text("alpha beta gamma", 10) == "beta gamma"
    assert get_overlap_text("alpha", 10) == "alpha"
    assert get_overlap_text("alpha", 0) == ""


def test_add_overlap_prefixes_only_following_chunks():
    chunks = ["first chunk", "second chunk", "third chunk"]

    assert add_overlap(chunks, 5) == ["first chunk", "chunk\n\nsecond chunk", "chunk\n\nthird chunk"]


def test_split_large_text_handles_sentence_overflow_and_accumulates_words():
    pieces = split_large_text("Short sentence. Another sentence. Final sentence.", 24)

    assert pieces == [
        "Short sentence.",
        "Another sentence.",
        "Final sentence.",
    ]


def test_extract_sections_returns_introduction_and_named_sections():
    text = "Plain introduction text.\n\n# Terms\nTerm text.\n# Fees\nFee text."

    assert extract_sections(text) == [
        {"heading": "Introduction", "content": "Plain introduction text."},
        {"heading": "# Terms", "content": "Term text."},
        {"heading": "# Fees", "content": "Fee text."},
    ]


def test_strip_page_markers_tracks_marker_followed_by_text():
    clean, page_start, page_end, current_page = strip_page_markers(
        "<!--page:7-->\nLease text.",
        None,
    )

    assert clean == "Lease text."
    assert (page_start, page_end, current_page) == (7, 7, 7)


def test_get_overlap_text_handles_cut_inside_a_word():
    assert get_overlap_text("abcdefghij", 4) == ""


def test_chunk_document_skips_blank_paragraphs(monkeypatch):
    monkeypatch.setattr("chunking.re.split", lambda pattern, text: ["", ""])

    chunks = chunk_document("# Section\nalpha", chunk_size=100, overlap=0)

    assert chunks == []


def test_chunk_document_flushes_current_chunk_before_oversized_paragraph():
    text = "# Section\nshort.\n\nThis paragraph contains substantially more text."

    chunks = chunk_document(text, chunk_size=10, overlap=0)

    assert [chunk["text"] for chunk in chunks] == [
        "short.",
        "This paragraph contains substantially more text.",
    ]


def test_chunk_document_flushes_current_chunk_when_next_paragraph_overflows():
    text = "# Section\nalpha.\n\nbeta text."

    chunks = chunk_document(text, chunk_size=10, overlap=0)

    assert [chunk["text"] for chunk in chunks] == ["alpha.", "beta text."]


def test_validate_chunks_drops_empty_and_image_only_chunks():
    chunks = [
        {"text": "  "},
        {"text": "<!-- image -->"},
        {"text": "Useful text"},
    ]

    assert validate_chunks(chunks) == [{"text": "Useful text"}]


def test_chunk_document_logs_and_reraises_unexpected_failures(monkeypatch, caplog):
    def fail_to_extract(text):
        raise RuntimeError("unexpected chunking failure")

    monkeypatch.setattr("chunking.extract_sections", fail_to_extract)

    with caplog.at_level(logging.ERROR, logger="chunking"):
        with pytest.raises(RuntimeError, match="unexpected chunking failure"):
            chunk_document("# Section\ntext")

    assert "Document chunking failed" in caplog.text


def test_chunking_logs_total_count_without_chunk_contents(caplog):
    with caplog.at_level(logging.INFO, logger="chunking"):
        chunks = chunk_document(
            "# Section\nalpha content.\n\nbeta content.",
            chunk_size=12,
            overlap=0,
        )

    assert len(chunks) == 2
    assert "Total chunks generated: 2" in caplog.text
    assert "alpha content" not in caplog.text
    assert "beta content" not in caplog.text
