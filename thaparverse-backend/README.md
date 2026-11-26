# ThaparVerse — AI Backend (Search + Chatbot)

## What this is
FastAPI service with two endpoints:
- `POST /search` — natural-language location search (retrieval only, no LLM)
- `POST /chat` — retrieval-augmented chatbot (retrieval + Gemini)

## First-time setup

```bash
python3 -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

For local development and tests, install the development tools as well:

```bash
pip install -r requirements-dev.txt
```

The first `pip install` will download PyTorch and the embedding model's
dependencies — this is a few GB and takes a few minutes. It's one-time.

## Get a Gemini API key (free)
1. Go to https://aistudio.google.com
2. Sign in, generate an API key
3. Copy `.env.example` to `.env` and paste your key in:
   ```
   cp .env.example .env
   ```
4. Never commit `.env` to git — it's already something you should add to
   `.gitignore`.

## Build the search index
Run this once, and again any time `data/locations.json` changes:

```bash
python build_index.py
```

The document assistant index is rebuilt separately with:

```bash
python ingest.py
```

To collect official public HTML pages and linked PDFs from `thapar.edu` into `data/documents/` and auto-register them in `data/documents/manifest.json`:

```bash
# Preview what would be downloaded
python scripts/collect_thapar_docs.py --dry-run

# Download from data/thapar_sources.json (or pass specific --url flags) and re-index
python scripts/collect_thapar_docs.py --ingest
```

The backend resolves its data and Chroma paths from the project directory, so
these commands work even when launched from outside `thaparverse-backend`.
Set `ALLOWED_ORIGINS` in `.env` to a comma-separated list of frontend origins
when deploying.

This downloads the embedding model on first run (~80MB, one-time), then
embeds every campus record and stores it in `chroma_db/` (a local folder —
don't worry about understanding its contents, ChromaDB manages it).

## Run the API

```bash
uvicorn main:app --reload --port 8000
```

Run the automated checks with:

```bash
ruff check .
python -m pytest
```

Open http://localhost:8000/docs — FastAPI gives you a free interactive
tester for both endpoints, no frontend needed to try it out.

## Test it manually (optional, via curl)

```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "where can I get maggi"}'

curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "what events are happening at Thapar"}'
