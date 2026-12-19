import logging
from datetime import timedelta
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.security import OAuth2PasswordRequestForm
from opentelemetry import trace

from app.observability.tracing import setup_tracing
from app.services.auth_services import (
    ACCESS_TOKEN_EXPIRE_MINUTES,
    authenticate_user,
    create_access_token,
    create_user,
    get_current_active_user,
)
from app.services.chat_services import get_chat_history
from app.services.document_services import (
    check_db_connection,
    cleanup_temp_upload,
    create_document_record,
    delete_document,
    mark_document_ready,
    save_upload_to_temp,
)
from app.schemas.answer_schema import AnswerResponse
from app.services.document_processing import process_document
from configs.logging_config import setup_logging
from configs.auth_config import ChatHistoryEntry, Token, User, UserCreate, UserInDB
from app.services.tool_services import handle_query
from app.schemas.router_schema import QueryRequest

setup_logging()
logger = logging.getLogger(__name__)
app = FastAPI(title="RAG")

tracer_provider = setup_tracing()
tracer = trace.get_tracer("rag")
@app.get("/")
def home():
    return {
        "message": "RAG Document API is running"
    }
@app.get("/chats", response_model=list[ChatHistoryEntry])
def get_chats(
    current_user: Annotated[UserInDB, Depends(get_current_active_user)],
):
    return get_chat_history(current_user.id)

@app.get("/users/me/")
async def read_users_me(
    current_user: Annotated[UserInDB, Depends(get_current_active_user)],
) -> User:
    return User(
        id=current_user.id,
        username=current_user.username,
        email=current_user.email,
        full_name=current_user.full_name,
        disabled=current_user.disabled,
    )
# @app.get("/documents")
# def get_documents(
#     current_user: Annotated[UserInDB, Depends(get_current_active_user)],
# ):
#     with tracer.start_as_current_span("rag.documents.list") as span:
#         check_db_connection()
#         response = get_all_documents(current_user.id)
#         span.set_attribute("documents.total_count", response["total_documents"])
#         span.set_attribute(
#             "documents.response",
#             json.dumps(response, ensure_ascii=False),
#         )
#         return response

@app.post("/users/register", response_model=User, status_code=status.HTTP_201_CREATED)
def register_user(user_data: UserCreate):
    return create_user(user_data)

@app.post("/documents_upload")
def upload_document(
    current_user: Annotated[UserInDB, Depends(get_current_active_user)],
    document: UploadFile = File(...),
):
    check_db_connection()
    document_record = create_document_record(
        document.filename, current_user.id
    )
    temporary_path = None
    logger.info("Starting PDF processing: %s", document_record.filename)
    try:
        temporary_path = save_upload_to_temp(document)
        process_document(
            temporary_path,
            document_record.id,
        )
        mark_document_ready(document_record.id, current_user.id)
    except Exception as exc:
        logger.exception(
            "Processing failed for %s, rolling back", document_record.filename
        )
        try:
            delete_document(document_record.filename, current_user.id)
        except Exception:
            logger.exception(
                "Rollback failed for %s", document_record.filename
            )
        raise HTTPException(
            status_code=500,
            detail=(
                f"Failed to process {document_record.filename}; "
                f"document was not saved. Error: {exc}"
            ),
        )
    finally:
        try:
            cleanup_temp_upload(temporary_path)
        except OSError:
            logger.exception("Temporary upload cleanup failed")
    return "Embeddings are successfully stored"


# @app.post("/generate_answer", response_model=AnswerResponse)
# def answer(
#     current_user: Annotated[UserInDB, Depends(get_current_active_user)],
#     query: str = Form(...),
# ):
#     check_db_connection()
#     return generate_answer(query=query, user_id=current_user.id)

@app.delete("/documents_delete/{filename}")
def remove_document(
    filename: str,
    current_user: Annotated[UserInDB, Depends(get_current_active_user)],
):
    check_db_connection()
    return delete_document(filename, current_user.id)

@app.post("/token")
async def login_for_access_token(
    form_data: Annotated[OAuth2PasswordRequestForm, Depends()],
) -> Token:
    user = authenticate_user(form_data.username, form_data.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={"sub": user.username, "uid": user.id},
        expires_delta=access_token_expires,
    )
    return Token(access_token=access_token, token_type="bearer")

@app.post("/query")
def query_documents(request: QueryRequest, current_user: Annotated[UserInDB, Depends(get_current_active_user)]):
    result = handle_query(request.question,current_user.id)
    return result