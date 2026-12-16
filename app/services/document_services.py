from pathlib import Path
import os
from fastapi import HTTPException
import shutil
from configs.logging_config import setup_logging
import logging
from configs.db_config import DB_CONFIG
import psycopg
from utils.retry_utils import retry_sync, is_database_retryable

setup_logging()
logger = logging.getLogger(__name__)

def _doc_directory():
    BASE_DIR = Path(__file__).resolve().parent.parent.parent
    DOCUMENTS_DIR = BASE_DIR / "documents"
    return DOCUMENTS_DIR

def _file_path(filename):
    doc_directory = _doc_directory()
    return Path(doc_directory) / filename

def get_all_documents():
    documents = []
    if not _doc_directory().exists():
        return {
            "total_documents": 0,
            "documents": []
        }
    for file in os.listdir(_doc_directory()):
        documents.append(file)
    return {
        "total_documents": len(documents),
        "documents": documents
    }

def _get_extensions():
    SUPPORTED_EXTENSIONS = {
        ".pdf",
    }
    return SUPPORTED_EXTENSIONS

def save_files(document):
    _doc_directory().mkdir(parents=True, exist_ok=True)
    file_path = _file_path(document.filename)
    with file_path.open("wb") as buffer:
        shutil.copyfileobj(document.file, buffer)
    logger.info(f"Saved {document.filename}")


def check_duplicate_files(document):
    if document.filename in get_all_documents()["documents"]:
        logger.error(f"File {document.filename} already exists")
        raise HTTPException(status_code=400, detail="File already exists")

def check_file_extension(document):
    if Path(document.filename).suffix.lower() not in _get_extensions():
        logger.error(f"File {document.filename} is not supported")
        raise HTTPException(status_code=400, detail="File type not supported")

def upload_documents(document):
    check_file_extension(document)
    check_duplicate_files(document)
    save_files(document)
    return document.filename

def check_db_connection():
    """Fail fast (503) if the vector database is unreachable, before saving anything."""
    import psycopg
    from configs.db_config import DB_CONFIG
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

def delete_embeddings(source):
    """Remove all stored chunks for a document. Returns number of rows deleted."""
    def delete_once():
        with psycopg.connect(**DB_CONFIG) as conn:
            with conn.cursor() as cursor:
                cursor.execute("SELECT to_regclass('document_embeddings')")
                if cursor.fetchone()[0] is None:
                    return 0
                cursor.execute(
                    "DELETE FROM document_embeddings WHERE source = %s",
                    (str(source),),
                )
                return cursor.rowcount

    return retry_sync(
        delete_once,
        is_database_retryable,
        "PostgreSQL embedding deletion",
    )


def delete_file(filename):
    """Delete a file from the documents folder only (no DB changes)."""
    # Block path traversal such as "../../etc/passwd"
    if not filename or Path(filename).name != filename:
        logger.error(f"Invalid filename: {filename}")
        raise HTTPException(status_code=400, detail="Invalid filename")

    file_path = _file_path(filename)
    if not file_path.is_file():
        logger.error(f"File {filename} not found")
        raise HTTPException(status_code=404, detail="File not found")

    file_path.unlink()
    logger.info(f"Deleted file {filename}")
    return file_path


def delete_document(filename):
    """Delete the file and its embeddings."""
    file_path = _file_path(filename)
    # Embeddings first; if this fails the file is kept and the call can be retried
    deleted_chunks = delete_embeddings(file_path) if file_path.is_file() else 0
    delete_file(filename)
    logger.info(f"Deleted {filename} and {deleted_chunks} embedding chunks")
    return {
        "message": f"{filename} deleted",
        "deleted_chunks": deleted_chunks,
    }

if __name__ == "__main__":
    print(upload_documents(get_all_documents()["documents"][2]))
