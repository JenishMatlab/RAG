import pytest

import app.services.document_processing as document_processing


def test_process_document_loads_chunks_and_stores_them(monkeypatch, tmp_path):
    document = tmp_path / "sample.pdf"
    observed = {}
    chunks = [{"chunk_id": 1, "text": "Document text"}]

    def fake_chunk_document(text):
        observed["chunk_input"] = text
        return chunks

    monkeypatch.setattr(document_processing, "load_document", lambda path, page_markers: " Document text ")
    monkeypatch.setattr(document_processing, "clean_text", lambda text: text.strip())
    monkeypatch.setattr(document_processing, "chunk_document", fake_chunk_document)

    class FakeEmbeddingStore:
        def store_chunks(self, actual_chunks, document_id):
            observed["stored"] = (actual_chunks, document_id)

    monkeypatch.setattr(document_processing, "EmbeddingStore", FakeEmbeddingStore)

    result = document_processing.process_document(document, 42)

    assert result == "Embedding Processed"
    assert observed["chunk_input"] == "Document text"
    assert observed["stored"] == (chunks, 42)


def test_process_document_retries_transient_document_load(monkeypatch, tmp_path):
    monkeypatch.setenv("MAX_ATTEMPTS", "2")
    monkeypatch.setenv("RETRY_DELAY_SECONDS", "0")
    calls = 0

    def flaky_load(path, page_markers):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("temporary file read failure")
        return "Document text"

    monkeypatch.setattr(document_processing, "load_document", flaky_load)
    monkeypatch.setattr(document_processing, "clean_text", lambda text: text)
    monkeypatch.setattr(document_processing, "chunk_document", lambda text: [{"chunk_id": 1, "text": text}])

    class FakeEmbeddingStore:
        def store_chunks(self, chunks, document_id):
            pass

    monkeypatch.setattr(document_processing, "EmbeddingStore", FakeEmbeddingStore)

    result = document_processing.process_document(tmp_path / "sample.pdf", 42)

    assert result == "Embedding Processed"
    assert calls == 2


def test_process_document_rejects_documents_with_no_chunks(monkeypatch, tmp_path):
    monkeypatch.setattr(document_processing, "load_document", lambda path, page_markers: "empty")
    monkeypatch.setattr(document_processing, "clean_text", lambda text: text)
    monkeypatch.setattr(document_processing, "chunk_document", lambda text: [])

    with pytest.raises(ValueError, match="No text could be extracted"):
        document_processing.process_document(tmp_path / "empty.pdf", 42)
