import pytest
import httpx
from fastapi import HTTPException
from datetime import datetime, UTC

from app.routers import router
from configs.auth_config import ChatHistoryEntry, User, UserInDB

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def client(monkeypatch):
    monkeypatch.setattr(router, "check_db_connection", lambda: None)
    router.app.dependency_overrides[router.get_current_active_user] = lambda: UserInDB(
        id=1, username="test-user", hashed_password="unused"
    )
    transport = httpx.ASGITransport(app=router.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client
    router.app.dependency_overrides.clear()


async def test_home_endpoint(client):
    response = await client.get("/")

    assert response.status_code == 200
    assert response.json() == {"message": "RAG Document API is running"}


async def test_list_documents_endpoint(client, monkeypatch):
    monkeypatch.setattr(
        router,
        "get_all_documents",
        lambda user_id: {"total_documents": 2, "documents": ["one.pdf", "two.pdf"]},
    )

    response = await client.get("/documents")

    assert response.status_code == 200
    assert response.json() == {
        "total_documents": 2,
        "documents": ["one.pdf", "two.pdf"],
    }


async def test_upload_document_processes_temp_file_and_marks_metadata_ready(client, monkeypatch):
    calls = {}

    record = type("Document", (), {"id": 42, "filename": "lease.pdf"})()

    def fake_create_document(filename, user_id):
        calls["created"] = (filename, user_id)
        return record

    monkeypatch.setattr(
        router,
        "create_document_record",
        fake_create_document,
    )
    monkeypatch.setattr(router, "save_upload_to_temp", lambda document: "/tmp/upload.pdf")
    monkeypatch.setattr(
        router,
        "mark_document_ready",
        lambda document_id, owner: calls.setdefault("ready", (document_id, owner)),
    )
    monkeypatch.setattr(
        router,
        "cleanup_temp_upload",
        lambda path: calls.setdefault("cleaned", path),
    )

    def fake_process(document, document_id):
        calls["processed"] = (document, document_id)
        return "Embedding Processed"

    monkeypatch.setattr(router, "process_document", fake_process)

    response = await client.post(
        "/documents_upload",
        files={"document": ("lease.pdf", b"%PDF-test", "application/pdf")},
    )

    assert response.status_code == 200
    assert response.json() == "Embeddings are successfully stored"
    assert calls["created"] == ("lease.pdf", 1)
    assert calls["processed"] == ("/tmp/upload.pdf", 42)
    assert calls["ready"] == (42, 1)
    assert calls["cleaned"] == "/tmp/upload.pdf"


async def test_upload_processing_failure_rolls_back(client, monkeypatch):
    calls = []

    record = type("Document", (), {"id": 43, "filename": "broken.pdf"})()
    monkeypatch.setattr(router, "create_document_record", lambda filename, user_id: record)
    monkeypatch.setattr(router, "save_upload_to_temp", lambda document: "/tmp/broken.pdf")
    monkeypatch.setattr(router, "cleanup_temp_upload", lambda path: calls.append(("cleaned", path)))
    monkeypatch.setattr(
        router,
        "process_document",
        lambda document, document_id: (_ for _ in ()).throw(RuntimeError("invalid PDF")),
    )
    monkeypatch.setattr(router, "delete_document", lambda filename, user_id: calls.append((filename, user_id)))

    response = await client.post(
        "/documents_upload",
        files={"document": ("broken.pdf", b"not a pdf", "application/pdf")},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Failed to process broken.pdf; document was not saved. Error: invalid PDF"
    assert calls == [("broken.pdf", 1), ("cleaned", "/tmp/broken.pdf")]


async def test_upload_service_http_error_is_preserved(client, monkeypatch):
    def reject_duplicate(filename, user_id):
        raise HTTPException(status_code=400, detail="File already exists")

    monkeypatch.setattr(router, "create_document_record", reject_duplicate)

    response = await client.post(
        "/documents_upload",
        files={"document": ("lease.pdf", b"%PDF-test", "application/pdf")},
    )

    assert response.status_code == 400
    assert response.json() == {"detail": "File already exists"}


async def test_generate_answer_accepts_form_query_and_returns_answer_and_sources(client, monkeypatch):
    calls = {}

    def fake_generate(query, user_id):
        calls["identity"] = user_id
        return router.AnswerResponse(
            Answer="The notice period is 30 days.",
            Source=["lease.pdf", "policy.pdf"],
        )

    monkeypatch.setattr(
        router,
        "generate_answer",
        fake_generate,
    )

    response = await client.post("/generate_answer", data={"query": "What is the notice period?"})

    assert response.status_code == 200
    assert response.json() == {
        "Answer": "The notice period is 30 days.",
        "Source": ["lease.pdf", "policy.pdf"],
    }
    assert calls["identity"] == 1


async def test_generate_answer_requires_query(client):
    response = await client.post("/generate_answer", data={})

    assert response.status_code == 422


async def test_delete_document_endpoint(client, monkeypatch):
    monkeypatch.setattr(
        router,
        "delete_document",
        lambda filename, user_id: {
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
    router.app.dependency_overrides[router.get_current_active_user] = lambda: UserInDB(
        id=1, username="test-user", hashed_password="unused"
    )
    def unavailable():
        raise HTTPException(
            status_code=503,
            detail="Database is not connected. File was not uploaded.",
        )

    monkeypatch.setattr(router, "check_db_connection", unavailable)

    transport = httpx.ASGITransport(app=router.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/documents")
    router.app.dependency_overrides.clear()

    assert response.status_code == 503
    assert response.json()["detail"] == "Database is not connected. File was not uploaded."


async def test_documents_require_bearer_token():
    transport = httpx.ASGITransport(app=router.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/documents")

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


async def test_login_returns_access_token(client, monkeypatch):
    user = UserInDB(id=1, username="test-user", hashed_password="hashed")
    monkeypatch.setattr(router, "authenticate_user", lambda username, password: user)
    monkeypatch.setattr(
        router,
        "create_access_token",
        lambda data, expires_delta: "signed-token",
    )

    response = await client.post("/token", data={"username": "test-user", "password": "password"})

    assert response.status_code == 200
    assert response.json() == {"access_token": "signed-token", "token_type": "bearer"}


async def test_register_user_returns_public_user(client, monkeypatch):
    monkeypatch.setattr(
        router,
        "create_user",
        lambda user_data: User(id=42, username=user_data.username, email=user_data.email),
    )

    response = await client.post(
        "/users/register",
        json={"username": "new-user", "password": "long-password"},
    )

    assert response.status_code == 201
    assert response.json() == {
        "id": 42,
        "username": "new-user",
        "email": None,
        "full_name": None,
        "disabled": None,
    }


async def test_chat_history_is_requested_for_current_user(client, monkeypatch):
    calls = {}

    def fake_history(user_id):
        calls["owner"] = user_id
        return [
            ChatHistoryEntry(
                id=1,
                query="question",
                answer="answer",
                sources=["owned.pdf"],
                created_at=datetime.now(UTC),
            )
        ]

    monkeypatch.setattr(
        router,
        "get_chat_history",
        fake_history,
    )

    response = await client.get("/chats")

    assert response.status_code == 200
    assert calls["owner"] == 1
