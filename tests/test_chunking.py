import logging

import pytest

from chunking import (
    add_overlap,
    chunk_document,
    get_overlap_text,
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


def test_validate_chunks_drops_empty_and_image_only_chunks():
    chunks = [
        {"text": "  "},
        {"text": "<!-- image -->"},
        {"text": "Useful text"},
    ]

    assert validate_chunks(chunks) == [{"text": "Useful text"}]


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
