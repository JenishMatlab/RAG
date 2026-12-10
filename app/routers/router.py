import os
import shutil

from fastapi.exceptions import HTTPException
from fastapi import File
from fastapi import FastAPI, UploadFile
from app.services.document_services import get_all_documents,upload_documents
from pathlib import Path
import shutil
app = FastAPI(title="RAG")

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DOCUMENTS_DIR = BASE_DIR / "documents"
# Documents folder
@app.get("/")
def home():
    return {
        "message": "RAG Document API is running"
    }

@app.get("/documents")
def get_documents():
    print(get_all_documents()["supported_extensions"])
    return get_all_documents()


@app.post("/documents_upload",)
def upload_document(document: UploadFile = File(...)):
    document = upload_documents(document)
    return document
