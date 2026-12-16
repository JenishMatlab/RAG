# RAG

A document question-answering API that extracts text from PDFs, indexes chunks in PostgreSQL with pgvector, retrieves relevant passages using hybrid search, reranks them, and generates answers with Groq. Phoenix receives OpenTelemetry traces for the RAG workflow.

## Requirements

- Python 3.12
- Docker Engine with Docker Compose
- A Groq API key and configured model names

The API runs locally with Uvicorn. Docker Compose starts PostgreSQL and Phoenix; it does not start the FastAPI application.

## Setup

Create and activate a virtual environment, then install the development dependencies. `requirements-dev.txt` includes `requirements.txt`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

Create a `.env` file in the repository root. Do not commit this file or put real credentials in source control.

```dotenv
# PostgreSQL (these values match the Compose defaults; use a private password)
POSTGRES_DB=postgres
POSTGRES_USER=postgres
POSTGRES_PASSWORD=change-me

# OAuth2 bearer tokens (generate a unique secret with: openssl rand -hex 32)
SECRET_KEY=replace-with-a-random-secret
ALGORITHM=HS256
ACCESS_TOKEN_EXPIRE_MINUTES=30

# RAG models and Groq
GROQ_API_KEY=your-groq-api-key
GROQ_MODEL_NAME=your-groq-generation-model
EMBEDDING_MODEL_NAME=your-sentence-transformers-model
RERANKER_MODEL_NAME=your-cross-encoder-model

# Phoenix tracing (these are the application defaults)
PHOENIX_COLLECTOR_ENDPOINT=http://localhost:6006
PHOENIX_PROJECT_NAME=legal-rag

# Needed for eval/answer_eval.py, not for the API
GROQ_JUDGE_MODEL=your-groq-judge-model
```

`DB_HOST` and `DB_PORT` default to `localhost` and `5432`. The database name, user, and password are read from `DB_NAME`, `DB_USER`, and `DB_PASSWORD` when set; otherwise they fall back to `POSTGRES_DB`, `POSTGRES_USER`, and `POSTGRES_PASSWORD`. `JUDGE_REASONING_EFFORT` is an optional evaluation setting.

`SECRET_KEY` is required to issue and validate JWT access tokens. Keep it private and stable across application restarts. New accounts are stored in the `app_users` table with Argon2-hashed passwords.

## Start Services

Start PostgreSQL and Phoenix:

```bash
docker compose up -d postgres phoenix
docker compose ps
```

PostgreSQL is available on port `5432`. Phoenix UI and its HTTP trace collector are available at [http://localhost:6006](http://localhost:6006). Compose persists database and Phoenix data in named volumes.

Start the FastAPI app from the repository root in another terminal:

```bash
source .venv/bin/activate
uvicorn app.routers.router:app --reload
```

The API listens on [http://localhost:8000](http://localhost:8000). Interactive API documentation is at [http://localhost:8000/docs](http://localhost:8000/docs); the OpenAPI schema is at [http://localhost:8000/openapi.json](http://localhost:8000/openapi.json).

Stop the infrastructure services with:

```bash
docker compose down
```

The current `Dockerfile` runs `python main.py`, which is a separate interactive retrieval script; it does not run the FastAPI server. Use the Uvicorn command above for the API.

## API

All endpoints are served from `http://localhost:8000`.

### List uploaded documents

Register an account, then exchange its credentials for a bearer token. Registration is open in this starter API; add an approval or invite flow before exposing it publicly.

```bash
curl -X POST http://localhost:8000/users/register \
	-H "Content-Type: application/json" \
	-d '{"username":"alice","password":"a-long-password"}'

curl -X POST http://localhost:8000/token \
	-d "username=alice&password=a-long-password"
```

Use the returned `access_token` in the `Authorization` header for the document, chat, and answer endpoints below. The OAuth2 password flow is available in `/docs` as well.

```bash
curl http://localhost:8000/documents \
	-H "Authorization: Bearer $ACCESS_TOKEN"
```

Returns a JSON object with `total_documents` and a list of this user's document filenames.

### Upload a PDF

The multipart form field must be named `document`.

```bash
curl -X POST http://localhost:8000/documents_upload \
	-H "Authorization: Bearer $ACCESS_TOKEN" \
	-F "document=@/absolute/path/to/lease.pdf"
```

The API stages the PDF in a temporary file for extraction, then deletes that temporary file after processing. It stores document metadata and extracted chunks in PostgreSQL. Only PDF files are accepted. Duplicate filenames are rejected per user; document metadata and vector rows are isolated by user.

### Ask a question

The request uses URL-encoded form data with a `query` field.

```bash
curl -X POST http://localhost:8000/generate_answer \
	-H "Authorization: Bearer $ACCESS_TOKEN" \
	--data-urlencode "query=What are the tenant's repair responsibilities?"
```

The JSON response contains the generated answer and the source filenames used for it. Each question and answer is saved to that user's chat history.

### List chat history

```bash
curl http://localhost:8000/chats \
	-H "Authorization: Bearer $ACCESS_TOKEN"
```

### Delete a document

```bash
curl -X DELETE \
	"http://localhost:8000/documents_delete/lease.pdf" \
	-H "Authorization: Bearer $ACCESS_TOKEN"
```

This removes the document metadata and its indexed chunks. URL-encode spaces or other special characters in filenames.

## RAG Workflow

1. Docling extracts PDF content, including OCR and table structure, and the loader cleans the text.
2. The chunker groups text with a default target size of 1,000 characters and 150 characters of overlap.
3. Sentence Transformers creates normalized embeddings, which are stored with the chunk text and page metadata in PostgreSQL/pgvector.
4. Retrieval combines vector similarity and PostgreSQL full-text search using reciprocal-rank fusion. The default retriever returns up to five results from a pool of up to 20 candidates.
5. A cross-encoder reranks candidates; the answer workflow passes the top five chunks to the Groq generation model.

SQLAlchemy ORM manages users, document metadata, and chat history; pgvector tables and similarity queries use direct `psycopg` SQL. Database tables and indexes are created as needed by the application. Vector rows reference their document metadata record, and retrieval returns its filename as the source. Existing vector rows with an owner and source filename are backfilled to document metadata; rows without a known owner or filename remain inaccessible. Existing local PDF files are not imported automatically.

## Phoenix Observability

Phoenix is started by Docker Compose. The API exports traces to `PHOENIX_COLLECTOR_ENDPOINT` (default `http://localhost:6006`) under `PHOENIX_PROJECT_NAME` (default `legal-rag`). Groq calls are instrumented automatically; custom spans record document processing, chunking, embedding/storage, retrieval, reranking, and answer generation. `GET /documents` records its response and document count on a custom span.

Retrieved and reranked chunk attributes currently include full chunk text and metadata. Traces can therefore contain document content; use an appropriately protected Phoenix instance and consider this when handling confidential documents.

## Tests and Coverage

Run the unit tests:

```bash
python -m pytest -q
```

Generate a Markdown coverage report named `coverage.md`:

```bash
python -m pytest --cov --cov-report=markdown:coverage.md
```

To also print missing line numbers in the terminal:

```bash
python -m pytest --cov --cov-report=term-missing \
	--cov-report=markdown:coverage.md
```

Coverage settings are in `.coveragerc`. `pytest-cov` is included in `requirements-dev.txt`. The report measures statement coverage; it does not by itself establish test quality.

## RAG Evaluation

The separate evaluation script uses the dataset at `eval/rag_eval_dataset.json` and a Groq judge. Set `GROQ_API_KEY` and `GROQ_JUDGE_MODEL` in `.env` before running it. Evaluation sends model requests and may incur API usage or cost.

```bash
# Check the judge against two known cases
python eval/answer_eval.py --self-test

# Smoke test on three questions
python eval/answer_eval.py --limit 3

# Evaluate the full dataset
python eval/answer_eval.py

# Reuse saved RAG outputs and only evaluate missing/failed answers
python eval/answer_eval.py --skip-rag
```

Set `RAG_OWNER_USERNAME` to an existing account to scope evaluation and the interactive `main.py` retrieval script to that user's documents.

Results are written under `eval/results/` by default. Use `--help` to see options for output directories, retrieval depth, concurrency, rate limits, and caching. `PROMPT_VERSION` should be changed when the judge prompt changes so stale cached judgements are not reused.
