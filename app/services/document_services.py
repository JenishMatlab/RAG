import logging
import shutil
import tempfile
from pathlib import Path

import psycopg
from fastapi import HTTPException
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from app.models.models import DocumentRecord
from configs.database import (
    DB_CONFIG,
    ensure_auth_schema,
    ensure_document_vector_schema,
    get_db_session,
)
from configs.logging_config import setup_logging
from utils.retry_utils import is_database_retryable, retry_sync

setup_logging()
logger = logging.getLogger(__name__)

def get_all_documents(user_id: int):
    ensure_auth_schema()
    with get_db_session() as session:
        documents = session.scalars(
            select(DocumentRecord.filename)
            .where(
                DocumentRecord.user_id == user_id,
                DocumentRecord.status == "ready",
            )
            .order_by(DocumentRecord.created_at.desc(), DocumentRecord.id.desc())
        ).all()
    return {
        "total_documents": len(documents),
        "documents": list(documents),
    }

def _validate_filename(filename):
    if not filename or Path(filename).name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    if len(filename) > 255:
        raise HTTPException(status_code=400, detail="Filename is too long")
    if Path(filename).suffix.lower() != ".pdf":
        raise HTTPException(status_code=400, detail="File type not supported")


def create_document_record(filename, user_id: int):
    _validate_filename(filename)
    ensure_auth_schema()
    try:
        with get_db_session() as session:
            record = DocumentRecord(
                filename=filename,
                user_id=user_id,
                status="processing",
            )
            session.add(record)
            session.commit()
            return record
    except IntegrityError as exc:
        raise HTTPException(status_code=409, detail="File already exists") from exc
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=503,
            detail="Document database is unavailable",
        ) from exc


def save_upload_to_temp(document):
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", suffix=Path(document.filename).suffix.lower(), delete=False
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            shutil.copyfileobj(document.file, temporary_file)
        return temporary_path
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def cleanup_temp_upload(temporary_path):
    if temporary_path is not None:
        Path(temporary_path).unlink(missing_ok=True)


def mark_document_ready(document_id, user_id: int):
    with get_db_session() as session:
        record = session.scalar(
            select(DocumentRecord).where(
                DocumentRecord.id == document_id,
                DocumentRecord.user_id == user_id,
            )
        )
        if record is None:
            raise HTTPException(status_code=404, detail="Document not found")
        record.status = "ready"
        session.commit()

def check_db_connection():
    """Fail fast (503) if the vector database is unreachable, before saving anything."""
    import psycopg
    from configs.database import DB_CONFIG
    try:
        def connect_once():
            with psycopg.connect(**DB_CONFIG, connect_timeout=5) as conn:
                conn.execute("SELECT 1")

        retry_sync(
            connect_once,
            is_database_retryable,
            "PostgreSQL connection",
        )
    except Exception as exc:
        logger.error(f"Database not reachable: {exc}")
        raise HTTPException(
            status_code=503,
            detail="Database is not connected. File was not uploaded.",
        )

def delete_document(filename, user_id: int):
    """Delete the metadata row and let PostgreSQL cascade to its vector rows."""
    ensure_auth_schema()
    ensure_document_vector_schema()
    with get_db_session() as session:
        record = session.scalar(
            select(DocumentRecord).where(
                DocumentRecord.filename == filename,
                DocumentRecord.user_id == user_id,
            )
        )
        if record is None:
            raise HTTPException(status_code=404, detail="Document not found")
        vector_table_exists = session.scalar(
            text("SELECT to_regclass('document_embeddings')")
        )
        deleted_chunks = 0
        if vector_table_exists is not None:
            deleted_chunks = session.scalar(
                text(
                    "SELECT count(*) FROM document_embeddings "
                    "WHERE document_id = :document_id"
                ),
                {"document_id": record.id},
            )
        session.delete(record)
        session.commit()
    logger.info("Deleted document %s and %s vector chunks", filename, deleted_chunks)
    return {
        "message": f"{filename} deleted",
        "deleted_chunks": deleted_chunks,
    }
