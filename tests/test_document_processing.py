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
        def store_chunks(self, actual_chunks, source):
            observed["stored"] = (actual_chunks, source)

    monkeypatch.setattr(document_processing, "EmbeddingStore", FakeEmbeddingStore)

    result = document_processing.process_document(document)

    assert result == "Embedding Processed"
    assert observed["chunk_input"] == "Document text"
    assert observed["stored"] == (chunks, str(document))


def test_process_document_rejects_documents_with_no_chunks(monkeypatch, tmp_path):
    monkeypatch.setattr(document_processing, "load_document", lambda path, page_markers: "empty")
    monkeypatch.setattr(document_processing, "clean_text", lambda text: text)
    monkeypatch.setattr(document_processing, "chunk_document", lambda text: [])

    with pytest.raises(ValueError, match="No text could be extracted"):
        document_processing.process_document(tmp_path / "empty.pdf")
