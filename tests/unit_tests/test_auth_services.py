import asyncio
from datetime import timedelta

import jwt
import pytest
from fastapi import HTTPException

from app.services import auth_services
from configs.auth_config import UserInDB


def test_passwords_are_hashed_and_verified():
    hashed_password = auth_services.get_password_hash("correct-password")

    assert hashed_password != "correct-password"
    assert auth_services.verify_password("correct-password", hashed_password)
    assert not auth_services.verify_password("incorrect-password", hashed_password)


def test_access_token_resolves_existing_user(monkeypatch):
    monkeypatch.setattr(auth_services, "SECRET_KEY", "unit-test-secret-with-at-least-32-bytes")
    monkeypatch.setattr(auth_services, "ALGORITHM", "HS256")
    user = UserInDB(id=7, username="alice", hashed_password="hashed")
    monkeypatch.setattr(auth_services, "get_user", lambda username: user)

    token = auth_services.create_access_token(
        {"sub": "alice"}, expires_delta=timedelta(minutes=5)
    )
    resolved_user = asyncio.run(auth_services.get_current_user(token))
    payload = jwt.decode(
        token,
        "unit-test-secret-with-at-least-32-bytes",
        algorithms=["HS256"],
    )

    assert payload["sub"] == "alice"
    assert resolved_user.username == "alice"


def test_expired_access_token_is_rejected(monkeypatch):
    monkeypatch.setattr(auth_services, "SECRET_KEY", "unit-test-secret-with-at-least-32-bytes")
    monkeypatch.setattr(auth_services, "ALGORITHM", "HS256")
    token = auth_services.create_access_token(
        {"sub": "alice"}, expires_delta=timedelta(seconds=-1)
    )

    with pytest.raises(HTTPException) as error:
        asyncio.run(auth_services.get_current_user(token))

    assert error.value.status_code == 401