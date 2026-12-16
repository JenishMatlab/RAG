import os
from datetime import UTC, datetime, timedelta
from typing import Annotated

import jwt
from dotenv import load_dotenv
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jwt.exceptions import InvalidTokenError
from pwdlib import PasswordHash
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from app.models.models import UserRecord
from configs.auth_config import TokenData, User, UserCreate, UserInDB
from configs.database import ensure_auth_schema, get_db_session

load_dotenv()

SECRET_KEY = os.getenv("SECRET_KEY")
ALGORITHM = os.getenv("ALGORITHM", "HS256")
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "30"))

password_hash = PasswordHash.recommended()
DUMMY_HASH = password_hash.hash("dummypassword")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    return password_hash.verify(plain_password, hashed_password)


def get_password_hash(password: str) -> str:
    return password_hash.hash(password)


def get_user(username: str) -> UserInDB | None:
    with get_db_session() as session:
        record = session.scalar(
            select(UserRecord).where(UserRecord.username == username)
        )
        if record is None:
            return None
        return UserInDB(
            id=record.id,
            username=record.username,
            email=record.email,
            full_name=record.full_name,
            disabled=record.disabled,
            hashed_password=record.hashed_password,
        )


def get_user_by_id(user_id: int) -> UserInDB | None:
    with get_db_session() as session:
        record = session.get(UserRecord, user_id)
        if record is None:
            return None
        return UserInDB(
            id=record.id,
            username=record.username,
            email=record.email,
            full_name=record.full_name,
            disabled=record.disabled,
            hashed_password=record.hashed_password,
        )


def create_user(user_data: UserCreate) -> User:
    try:
        ensure_auth_schema()
        with get_db_session() as session:
            record = UserRecord(
                username=user_data.username,
                email=user_data.email,
                full_name=user_data.full_name,
                hashed_password=get_password_hash(user_data.password),
            )
            session.add(record)
            session.commit()
            return User(
                id=record.id,
                username=record.username,
                email=record.email,
                full_name=record.full_name,
                disabled=record.disabled,
            )
    except IntegrityError as exc:
        raise HTTPException(status_code=409, detail="Username already exists") from exc
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication database is unavailable",
        ) from exc


def authenticate_user(username: str, password: str) -> UserInDB | bool:
    try:
        ensure_auth_schema()
        user = get_user(username)
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication database is unavailable",
        ) from exc
    if user is None:
        verify_password(password, DUMMY_HASH)
        return False
    if not verify_password(password, user.hashed_password):
        return False
    return user


def create_access_token(
    data: dict, expires_delta: timedelta | None = None
) -> str:
    if not SECRET_KEY:
        raise RuntimeError("SECRET_KEY must be configured to issue access tokens")
    to_encode = data.copy()
    expire = datetime.now(UTC) + (expires_delta or timedelta(minutes=15))
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


async def get_current_user(
    token: Annotated[str, Depends(oauth2_scheme)],
) -> UserInDB:
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    if not SECRET_KEY:
        raise RuntimeError("SECRET_KEY must be configured to validate access tokens")
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username = payload.get("sub")
        user_id = payload.get("uid")
        if not isinstance(username, str) or not username:
            raise credentials_exception
        token_data = TokenData(
            user_id=user_id if type(user_id) is int and user_id > 0 else None,
            username=username,
        )
    except InvalidTokenError as exc:
        raise credentials_exception from exc
    try:
        user = (
            get_user_by_id(token_data.user_id)
            if token_data.user_id is not None
            else get_user(token_data.username)
        )
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication database is unavailable",
        ) from exc
    if user is None:
        raise credentials_exception
    return user


async def get_current_active_user(
    current_user: Annotated[UserInDB, Depends(get_current_user)],
) -> UserInDB:
    if current_user.disabled:
        raise HTTPException(status_code=400, detail="Inactive user")
    return current_user