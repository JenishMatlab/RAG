import pytest

import doc_loader


class FakeDocument:
    pages = {2: object(), 1: object()}
    tables = []
    pictures = []

    def export_to_markdown(self, page_no=None):
        if page_no is None:
            return "Combined document"
        return f"Page {page_no} content"


class FakeConverter:
    def __init__(self, document=None, error=None):
        self.document = document or FakeDocument()
        self.error = error
        self.paths = []

    def convert(self, file_path):
        self.paths.append(file_path)
        if self.error:
            raise self.error
        return type("ConversionResult", (), {"document": self.document})()


def test_clean_text_normalizes_line_endings_and_removes_artifacts():
    raw = "  First\r\n\x00line  \r\n\r\n\r\n<!-- image -->\r\n  Last  "

    assert doc_loader.clean_text(raw) == "First\nline\n\n  Last"


@pytest.mark.parametrize("raw", ["", " \n  ", "<!-- image -->", "<!--image-->"])
def test_clean_text_handles_empty_or_image_only_content(raw):
    assert doc_loader.clean_text(raw) == ""


def test_load_document_exports_markdown_without_page_markers(monkeypatch, tmp_path):
    converter = FakeConverter()
    monkeypatch.setattr(doc_loader, "converter", converter)
    path = tmp_path / "sample.pdf"

    result = doc_loader.load_document(path)

    assert result == "Combined document"
    assert converter.paths == [str(path)]


def test_load_document_exports_pages_in_order_with_markers(monkeypatch, tmp_path):
    monkeypatch.setattr(doc_loader, "converter", FakeConverter())

    result = doc_loader.load_document(tmp_path / "sample.pdf", page_markers=True)

    assert result == (
        "<!--page:1-->\n\nPage 1 content\n\n"
        "<!--page:2-->\n\nPage 2 content"
    )


def test_load_document_propagates_converter_errors(monkeypatch, tmp_path):
    error = RuntimeError("conversion failed")
    monkeypatch.setattr(doc_loader, "converter", FakeConverter(error=error))

    with pytest.raises(RuntimeError, match="conversion failed"):
        doc_loader.load_document(tmp_path / "broken.pdf")
