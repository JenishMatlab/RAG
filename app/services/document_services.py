from pathlib import Path
import os
from fastapi import HTTPException
import shutil

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DOCUMENTS_DIR = BASE_DIR / "documents"
def get_all_documents():
    documents = []
    if not DOCUMENTS_DIR.exists():
        return {
            "total_documents": 0,
            "documents": []
        }
    for file in os.listdir(DOCUMENTS_DIR):
        documents.append(file)
    return {
        "total_documents": len(documents),
        "documents": documents
    }

def get_extensions():
    SUPPORTED_EXTENSIONS = {
        ".pdf",
    }
    return SUPPORTED_EXTENSIONS

def upload_documents(document):
    file_path = DOCUMENTS_DIR/Path(document.filename).name
    extension = get_extensions()
    filename= document.filename
    if Path(filename).suffix.lower() not in extension:
        raise HTTPException(status_code=400, detail="File type not supported")
    else:
        if filename in get_all_documents()["documents"]:
            raise HTTPException(status_code=400, detail="File already exists")
    with file_path.open("wb") as buffer:
        shutil.copyfileobj(document.file, buffer)
    return document.filename

if __name__ == "__main__":
    print(get_all_documents())
