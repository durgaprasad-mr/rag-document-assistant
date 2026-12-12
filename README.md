# RAG Document Assistant

A grounded RAG assistant for college syllabi, policies, manuals, medical guides, and other PDF documents.

## Features

- Authenticated PDF upload, question answering, and document deletion
- PDF text extraction with preserved document/page metadata
- 700-character chunking with 100-character overlap
- Hugging Face embeddings stored locally in ChromaDB
- BM25 keyword retrieval combined with semantic retrieval
- Cross-Encoder re-ranking to select the strongest contexts
- Strict grounded generation with document and page citations
- Streamlit chat UI with source snippets
- Docker and Docker Compose support
- RAGAS evaluation scaffold

## Architecture

```text
PDF → PyPDFLoader → RecursiveChunking → Hugging Face Embeddings
                                      ↓
                                  ChromaDB
Query → Hybrid Retrieval (BM25 + Vector) → Cross-Encoder → Top 3
                                      ↓
                         Grounded LLM Answer + Source citations
```

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp env.example .env
```

Add `OPENAI_API_KEY` and `DOCINTEL_USERS` to the backend's `.env`. Generate a distinct access token for each user with `python -c 'import secrets; print(secrets.token_urlsafe(32))'`. Set `DOCINTEL_USERS` to a JSON object mapping stable usernames to those tokens, for example `DOCINTEL_USERS='{"alice":"ALICE_GENERATED_TOKEN","bob":"BOB_GENERATED_TOKEN"}'`. Replace the placeholders with the generated values. Users enter their own access token on the Streamlit sign-in screen.

### Run with Python

```bash
python -m uvicorn backend.app:app --reload
streamlit run frontend/ui.py
```

Open `http://localhost:8501` for the UI and `http://localhost:8000/docs` for API documentation.

### Run with Docker

```bash
docker compose up --build
```

## API

Set `DOCINTEL_TOKEN` in your shell to the access token for your workspace.

### Upload

```bash
curl -H "Authorization: Bearer $DOCINTEL_TOKEN" \
  -F "file=@data/example.pdf" http://localhost:8000/upload
```

### Ask

```bash
curl -X POST http://localhost:8000/ask \
  -H "Authorization: Bearer $DOCINTEL_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"query":"What is the main topic of this document?"}'
```

Response:

```json
{
  "answer": "...",
  "sources": [{"document":"example.pdf","page":"3","snippet":"..."}]
}

```

### List and delete documents

The upload response includes a `document_id`, and `GET /documents` lists the IDs in your workspace.

```bash
curl -H "Authorization: Bearer $DOCINTEL_TOKEN" http://localhost:8000/documents
curl -X DELETE -H "Authorization: Bearer $DOCINTEL_TOKEN" \
  "http://localhost:8000/documents/$DOCUMENT_ID"
```

Deletion returns HTTP 204 after the document is removed from the index. A missing document or an ID belonging to another workspace returns HTTP 404.

## Evaluation

Replace the placeholder entries in `backend/evaluate.py` with 15–20 real questions and reference answers from your PDFs, then run:

```bash
python -m backend.evaluate --user alice
```

The evaluation reports:

- Faithfulness
- Answer relevance
- Context precision

Do not claim a score until it is generated from a real test dataset.

## Security

- Keep the user token map, provider keys, and Chroma database out of source control. Use HTTPS when accessing the service over a network.
- Workspace data is stored under `CHROMA_PATH/users/`. Rotating a token for the same username keeps its workspace. Keep usernames stable and issue tokens over a private channel.
- Uploaded PDFs are copied temporarily to extract text. DocIntel keeps the indexed chunks until the document is deleted.
- Shared PDFs and indexes from older versions need to be re-uploaded to their owner's workspace. The API only reads the authenticated user's index. Manage existing shared copies separately.
