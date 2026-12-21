# Contributing to DocIntel

Thanks for helping improve DocIntel. This is a small FastAPI + Streamlit
project, so contributions are kept simple and reviewable.

## Setup

```bash
git clone https://github.com/durgaprasad-mr/rag-document-assistant.git
cd rag-document-assistant
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp env.example .env
```

Fill in `OPENAI_API_KEY` and `DOCINTEL_USERS` in `.env` if you want to run
the full app (see the README quickstart). Never commit `.env` or real
tokens/keys.

## Run it

```bash
python -m uvicorn backend.app:app --reload   # API on http://localhost:8000
streamlit run frontend/ui.py                 # UI on http://localhost:8501
```

Or `docker compose up --build` for both together.

## Tests

```bash
pytest
```

The test suite uses fake embeddings and a fake LLM, so it needs no OpenAI
key and downloads no models. Please add or update tests for any behaviour
you change — especially around authentication/workspace isolation,
retrieval, and error responses (400/401/404/413/503).

## Guidelines

- Keep changes focused: one fix or feature per pull request, with a clear
  description of what changed and how you verified it.
- Preserve workspace isolation: an authenticated user must only ever read,
  list, ask over, or delete their own documents. Do not trust
  client-supplied user IDs.
- Fail clearly: missing configuration (e.g. no `OPENAI_API_KEY`) should
  produce an actionable error, not a stack trace or a silent wrong answer.
- Do not report evaluation numbers from the placeholder data in
  `backend/evaluate.py`; scores only count from a real question set.
- Match the existing style: plain functions, type hints where they help,
  and comments that explain *why*, not *what*.
- UI changes should stay in the light reference style: white/off-white
  ground, black bold headings, rounded cards, one blue accent — no dark
  sidebars or multi-colour gradients.

## Reporting issues

Include what you ran, what you expected, what happened instead, and any
error response body (with tokens/keys removed). For retrieval-quality
issues, a small example PDF or the exact question plus the cited sources
helps a lot.
