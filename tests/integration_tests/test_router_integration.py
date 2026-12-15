import pytest
import httpx
from fastapi import HTTPException

from app.routers import router

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def client(monkeypatch):
    monkeypatch.setattr(router, "check_db_connection", lambda: None)
    transport = httpx.ASGITransport(app=router.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


async def test_home_endpoint(client):
    response = await client.get("/")

    assert response.status_code == 200
    assert response.json() == {"message": "RAG Document API is running"}


async def test_list_documents_endpoint(client, monkeypatch):
    monkeypatch.setattr(
        router,
        "get_all_documents",
        lambda: {"total_documents": 2, "documents": ["one.pdf", "two.pdf"]},
    )

    response = await client.get("/documents")

    assert response.status_code == 200
    assert response.json() == {
        "total_documents": 2,
        "documents": ["one.pdf", "two.pdf"],
    }


async def test_upload_document_processes_saved_file(client, monkeypatch):
    calls = {}

    monkeypatch.setattr(router, "upload_documents", lambda document: "lease.pdf")
    monkeypatch.setattr(router, "_file_path", lambda filename: f"/documents/{filename}")

    def fake_process(document):
        calls["processed"] = document
        return "Embedding Processed"

    monkeypatch.setattr(router, "process_document", fake_process)

    response = await client.post(
        "/documents_upload",
        files={"document": ("lease.pdf", b"%PDF-test", "application/pdf")},
    )

    assert response.status_code == 200
    assert response.json() == "Embeddings are successfully stored"
    assert calls["processed"] == "/documents/lease.pdf"


async def test_upload_processing_failure_rolls_back(client, monkeypatch):
    calls = []

    monkeypatch.setattr(router, "upload_documents", lambda document: "broken.pdf")
    monkeypatch.setattr(router, "_file_path", lambda filename: f"/documents/{filename}")
    monkeypatch.setattr(
        router,
        "process_document",
        lambda document: (_ for _ in ()).throw(RuntimeError("invalid PDF")),
    )
    monkeypatch.setattr(router, "delete_document", lambda filename: calls.append(filename))

    response = await client.post(
        "/documents_upload",
        files={"document": ("broken.pdf", b"not a pdf", "application/pdf")},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Failed to process broken.pdf; file was not saved. Error: invalid PDF"
    assert calls == ["broken.pdf"]


async def test_upload_service_http_error_is_preserved(client, monkeypatch):
    def reject_duplicate(document):
        raise HTTPException(status_code=400, detail="File already exists")

    monkeypatch.setattr(router, "upload_documents", reject_duplicate)

    response = await client.post(
        "/documents_upload",
        files={"document": ("lease.pdf", b"%PDF-test", "application/pdf")},
    )

    assert response.status_code == 400
    assert response.json() == {"detail": "File already exists"}


async def test_generate_answer_accepts_form_query_and_returns_answer_and_sources(client, monkeypatch):
    monkeypatch.setattr(
        router,
        "generate_answer",
        lambda query: (
            "The notice period is 30 days.",
            ["lease.pdf", "policy.pdf"],
            [12, 28],
            ["A 30-day notice is required.", "Policies require written notice."],
        ),
    )

    response = await client.post("/generate_answer", data={"query": "What is the notice period?"})

    assert response.status_code == 200
    assert response.json() == [
        "The notice period is 30 days.",
        ["lease.pdf", "policy.pdf"],
    ]


async def test_generate_answer_requires_query(client):
    response = await client.post("/generate_answer", data={})

    assert response.status_code == 422


async def test_delete_document_endpoint(client, monkeypatch):
    monkeypatch.setattr(
        router,
        "delete_document",
        lambda filename: {
            "message": f"{filename} deleted",
            "deleted_chunks": 3,
        },
    )

    response = await client.delete("/documents_delete/lease.pdf")

    assert response.status_code == 200
    assert response.json() == {
        "message": "lease.pdf deleted",
        "deleted_chunks": 3,
    }


async def test_database_outage_returns_503(monkeypatch):
    def unavailable():
        raise HTTPException(
            status_code=503,
            detail="Database is not connected. File was not uploaded.",
        )

    monkeypatch.setattr(router, "check_db_connection", unavailable)

    transport = httpx.ASGITransport(app=router.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/documents")

    assert response.status_code == 503
    assert response.json()["detail"] == "Database is not connected. File was not uploaded."
