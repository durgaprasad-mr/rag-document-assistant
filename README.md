# DocIntel — RAG Document Assistant

[![Python 3.11](https://img.shields.io/badge/Python-3.11-2563eb)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-2563eb)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-2563eb)](https://streamlit.io/)
[![ChromaDB](https://img.shields.io/badge/Vector%20store-ChromaDB-2563eb)](https://www.trychroma.com/)
[![Hybrid search](https://img.shields.io/badge/Search-BM25%20%2B%20vector-2563eb)](#how-it-works)
[![Reranking](https://img.shields.io/badge/Rerank-cross--encoder-2563eb)](#how-it-works)
[![CI](https://github.com/durgaprasad-mr/rag-document-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/durgaprasad-mr/rag-document-assistant/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-2563eb)](LICENSE)

Ask questions over your own PDFs and get answers that cite the document and
page they came from. Each user gets a private workspace: you upload PDFs,
DocIntel indexes them, and questions are answered only from your documents —
if the answer is not in them, it says so instead of guessing.

Built for things like college syllabi, policies, manuals, and guides where
"which page says that?" matters as much as the answer.

## How it works

![How DocIntel works: upload a PDF, chunk and embed it, retrieve with hybrid BM25 + vector search, then rerank and answer with page citations](docs/how-it-works.gif)

1. **Upload** — a PDF is split into 700-character chunks (100 overlap) at
   paragraph/line/sentence boundaries where possible, keeping the document
   name and page number on every chunk. Exact-duplicate chunks (repeated
   headers/footers, boilerplate pages) are indexed once.
2. **Chunk & embed** — chunks are embedded locally with
   `BAAI/bge-small-en-v1.5` and stored in a per-user ChromaDB index.
3. **Retrieve** — a question is searched two ways at once: BM25 keyword
   matching (accent-folded, stopwords removed, so "cafe" matches "café")
   and vector similarity. The two rankings are merged with reciprocal
   rank fusion, so a chunk both retrievers found outranks one only a
   single retriever found. The BM25 index is cached per workspace and
   rebuilt only when its documents change, instead of re-fetching and
   re-tokenising every chunk on every question.
4. **Rerank & cite** — a cross-encoder (`ms-marco-MiniLM-L-6-v2`) re-ranks
   the candidates, and the top chunks go to the LLM with a strict
   "answer only from this context, cite [1]/[2]…" prompt. Citations are
   then checked in code: invented markers are stripped, and an answer
   with no valid marker gets a deterministic document + page source list
   appended. An optional `RERANK_MIN_SCORE` gate makes the system abstain
   when even the best chunk is a weak match.

## Quickstart

You need Python 3.11+ and an **OpenAI API key** for answering questions
(embeddings and reranking run locally; see [Limitations](#limitations)).

```bash
git clone https://github.com/durgaprasad-mr/rag-document-assistant.git
cd rag-document-assistant
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp env.example .env
```

Edit `.env`:

- `OPENAI_API_KEY` — your key. Without it, uploads and document listing
  still work, but `/ask` returns HTTP 503 explaining what is missing.
- `DOCINTEL_USERS` — a JSON map of username → access token. Generate one
  token per user with
  `python -c 'import secrets; print(secrets.token_urlsafe(32))'`, e.g.
  `DOCINTEL_USERS='{"alice":"ALICE_GENERATED_TOKEN","bob":"BOB_GENERATED_TOKEN"}'`.
  Each person signs in to the UI with their own token and only ever sees
  their own workspace.

Run the backend and the UI in two terminals:

```bash
python -m uvicorn backend.app:app --reload   # API on http://localhost:8000
streamlit run frontend/ui.py                 # UI on http://localhost:8501
```

API docs are at `http://localhost:8000/docs`. The first upload/question
downloads the embedding and reranker models, so it takes longer than the
rest.

### Run with Docker

```bash
cp env.example .env   # fill in OPENAI_API_KEY and DOCINTEL_USERS
docker compose up --build
```

Then open `http://localhost:8501`. Compose wires the frontend to the
backend service for you; the Chroma index persists in `./chroma_db`.

## Configuration

| Variable | Default | What it does |
| --- | --- | --- |
| `OPENAI_API_KEY` | — (required for `/ask`) | Key used to generate answers |
| `OPENAI_MODEL` | `gpt-4o-mini` | Chat model for answers |
| `DOCINTEL_USERS` | — (required) | JSON map of username → bearer token |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Local embedding model |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Local reranker model |
| `CHROMA_PATH` | `./chroma_db` | Where per-user indexes are stored |
| `MAX_UPLOAD_MB` | `25` | Largest PDF accepted by `/upload` (HTTP 413 above it) |
| `ALLOWED_ORIGINS` | local Streamlit UI only | Comma-separated CORS origins |
| `OPENAI_TIMEOUT_S` | `30` | LLM request timeout (2 retries) |
| `RERANK_MIN_SCORE` | unset (gate off) | Abstain if the best reranker score is below this; calibrate on your own questions first |
| `BACKEND_URL` | `http://localhost:8000` | Frontend → API address (Compose sets it) |

## API

Every endpoint except `/health` needs `Authorization: Bearer <your token>`.

```bash
export DOCINTEL_TOKEN=your-token

# Upload a PDF (returns a document_id)
curl -H "Authorization: Bearer $DOCINTEL_TOKEN" \
  -F "file=@data/example.pdf" http://localhost:8000/upload

# Ask a question (top_k = chunks grounding the answer, 1-10, default 3)
curl -X POST http://localhost:8000/ask \
  -H "Authorization: Bearer $DOCINTEL_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"query":"What is the main topic of this document?","top_k":3}'
# {"answer":"...","sources":[{"document":"example.pdf","page":"3","snippet":"..."}]}

# List and delete your documents
curl -H "Authorization: Bearer $DOCINTEL_TOKEN" http://localhost:8000/documents
curl -X DELETE -H "Authorization: Bearer $DOCINTEL_TOKEN" \
  "http://localhost:8000/documents/$DOCUMENT_ID"
```

Deletion returns HTTP 204; a missing document — or one belonging to another
workspace — returns HTTP 404.

## Evaluation

Two different things live here; do not confuse them.

**Measured, offline, lexical only.** `python -m backend.retrieval_eval`
scores BM25 ranking on `eval/retrieval_cases.json` — a small *synthetic*
labelled set (24 syllabus/policy-style chunks with confusable neighbours,
20 questions, one relevant chunk each). It compares the previous
tokenisation (lowercase split, stopwords kept, accents significant) with
the current one (accent folding + stopword removal). Measured 2026-12-21:

| Tokenisation | Recall@3 | MRR | nDCG@3 |
| --- | --- | --- | --- |
| Previous | 0.950 | 0.956 | 0.950 |
| Current | 1.000 | 0.975 | 0.982 |

That is a regression check on 20 synthetic questions, not a quality claim
about your documents: it says nothing about embeddings, the reranker, or
answer correctness. The same script times the BM25 cache: building the
index over 2,000 synthetic chunks took ~6 ms median vs ~0.8 ms for a
cached query (and the cache also skips fetching every chunk from Chroma,
which the timing does not count).

**Not measured yet.** `backend/evaluate.py` is a RAGAS scaffold for
end-to-end quality. It ships with one placeholder example and refuses to
run until you replace `TEST_CASES` with 15–20 real questions and reference
answers from your own PDFs:

```bash
python -m backend.evaluate --user alice
```

It then reports faithfulness, answer relevance, and context precision. No
RAGAS score is published here because none has been generated from a real
test dataset.

## Limitations

Honest scope, so you know what this is and is not:

- **Answers need a paid OpenAI key.** Embeddings and reranking are local
  and free, but answer generation calls OpenAI (`gpt-4o-mini` by default),
  so each question costs whatever that model charges.
- **It is FastAPI + Streamlit with local ChromaDB** — there is no
  Supabase, no React frontend, no hosted database, and no sign-up flow.
  You issue bearer tokens yourself via `DOCINTEL_USERS` and hand them out
  over a private channel.
- **Single-node storage.** Workspaces live under `CHROMA_PATH/users/` on
  the machine running the backend. There is no replication or multi-server
  deployment story yet.
- **Text PDFs only.** Scanned/image-only PDFs have no extractable text and
  are rejected; there is no OCR.
- **First run downloads models** (embedding + reranker) and needs disk and
  a few hundred MB of RAM for them; CPU inference is fine for small
  collections but not instant.
- **Uploads are capped** at `MAX_UPLOAD_MB` (25 MB by default).
- **No end-to-end evaluation scores are published**, because the RAGAS set
  is a placeholder until you supply real questions. The only measured
  numbers are the small synthetic lexical-retrieval ones above.
- **BM25 still scans the workspace.** The cached index avoids rebuilding
  per question, but keyword scoring is linear in the number of chunks;
  fine for personal collections, not a design for millions of documents.
- **The abstention gate is off by default.** `RERANK_MIN_SCORE` needs
  calibration on your own questions; a guessed threshold would either
  abstain on answerable questions or never fire.

## Security notes

- Keep `.env` (tokens + provider key) and the Chroma database out of
  source control; `.gitignore` and `.dockerignore` already exclude them so
  they are not committed or baked into Docker images.
- CORS defaults to the local Streamlit origin only. Set
  `ALLOWED_ORIGINS` explicitly if you serve the UI elsewhere — avoid `*`
  for anything reachable beyond your own machine, and use HTTPS over a
  network.
- Rotating a token for the same username keeps that user's workspace;
  keep usernames stable. Uploaded PDFs are copied to a temp file only to
  extract text; indexed chunks stay until the document is deleted.
- Documents indexed by older shared-index versions are not visible to any
  workspace; re-upload them to their owner's workspace.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). 39 tests run with `pytest` and do
not need an OpenAI key or model downloads: workspace isolation, auth,
upload limits, RRF fusion, corpus caching, the abstention gate, citation
enforcement, chunk de-duplication, API bounds, and the retrieval
evaluation. CI runs them on Python 3.11 and 3.12 with a lightweight
dependency subset (the model stack is imported lazily), plus
syntax/undefined-name checks and the retrieval evaluation.

## License

[MIT](LICENSE)
