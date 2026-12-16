
from fastapi import File
from fastapi import FastAPI, UploadFile, Form, HTTPException
from app.services.document_services import get_all_documents,upload_documents, \
    _file_path,delete_document,check_db_connection
from app.services.document_processing import process_document
from app.services.generation_services import generate_answer
import logging
from configs.logging_config import setup_logging
from app.observability.tracing import setup_tracing

setup_logging()
logger = logging.getLogger(__name__)
app = FastAPI(title="RAG")

tracer_provider = setup_tracing()
@app.get("/")
def home():
    return {
        "message": "RAG Document API is running"
    }

@app.get("/documents")
def get_documents():
    check_db_connection()
    return get_all_documents()


@app.post("/documents_upload")
def upload_document(document: UploadFile = File(...)):
    check_db_connection()
    filename = upload_documents(document)
    logger.info("Starting PDF processing: %s", filename)
    try:
        process_document(_file_path(filename))
    except Exception as exc:
        # Embedding failed: don't keep the file or any partial embeddings
        logger.exception("Processing failed for %s, rolling back", filename)
        try:
            delete_document(filename)
        except Exception:
            logger.exception("Rollback failed for %s", filename)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to process {filename}; file was not saved. Error: {exc}",
        )
    return "Embeddings are successfully stored"


@app.post("/generate_answer")
def answer(query: str = Form(...)):
    check_db_connection()
    answer,source, chunks_id, chunks =generate_answer(query=query)

    return  answer,source

@app.delete("/documents_delete/{filename}")
def remove_document(filename: str):
    check_db_connection()
    return delete_document(filename)

