
from fastapi import File
from fastapi import FastAPI, UploadFile
from app.services.document_services import get_all_documents,upload_documents,_doc_directory,_file_path,delete_document
from app.services.document_processing import process_document
from pathlib import Path
app = FastAPI(title="RAG")
#
# BASE_DIR = Path(__file__).resolve().parent.parent.parent
# DOCUMENTS_DIR = BASE_DIR / "documents"
# # Documents folder
@app.get("/")
def home():
    return {
        "message": "RAG Document API is running"
    }

@app.get("/documents")
def get_documents():
    return get_all_documents()


@app.post("/documents_upload",)
async def upload_document(document: UploadFile = File(...)):
    document = upload_documents(document)
    vector_db=process_document(_file_path(document))
    return vector_db

@app.delete("/documents_delete/{filename}")
def remove_document(filename: str):
    return delete_document(filename)

