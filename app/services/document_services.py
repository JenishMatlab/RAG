from pathlib import Path
import os
from fastapi import HTTPException
import shutil
from logging_config import setup_logging
import logging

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

if __name__ == "__main__":
    print(upload_documents(get_all_documents()["documents"][2]))
