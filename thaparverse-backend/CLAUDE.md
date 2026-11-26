# ThaparVerse — AI Bot Half (Claude Code handoff)

This file is context for Claude Code. Read this before making changes — it
covers what exists, what's working, what's not, and decisions already made
so you don't need to re-litigate them.

## Who's working on what

This repo covers the **AI bot** half of ThaparVerse (search bar + event
chatbot). A separate teammate owns the **3D modeling** half (Three.js scene,
Blender buildings) in a related `thaparverse-frontend` repo. The two
integrate over HTTP — the frontend calls this backend's `/search` and
`/chat` endpoints.

The person you're working with is an intermediate ML student, comfortable
with Python and general ML concepts, but new to FastAPI/backend work and
new to Windows-specific dev environment quirks. Explain *why*, not just
*what*, when making changes — that's been the working style so far.

## Project purpose (for context, not to re-derive)

ThaparVerse replaces Thapar Institute's static website with an interactive
3D campus. This half: users type natural-language queries ("where can I
get maggi") and get either (a) the matching location surfaced via
semantic search, or (b) a conversational, grounded answer via a RAG
chatbot for open-ended questions ("what's happening this weekend").

Course: UCS503P (Software Engineering), team of 3, evaluated partly on
measurable criteria — see the project proposal's evaluation section
(query resolution time ≤ 3s, groundedness rate, navigation success rate).

## Repo structure

```
thaparverse-backend/
├── data/
│   ├── locations.json      # campus records (3D half) -> collection campus_locations
│   ├── documents/          # official college PDFs/DOCX  -> collection college_docs
│   │   └── manifest.json   # per-document metadata: date, type, authority, url
│   ├── faqs/faqs.json      # hand-written VERIFIED answers (see below)
│   └── contacts.json       # escalation directory: intent -> which office to ask
├── rag/                    # the College AI Assistant pipeline
│   ├── extract.py          # PDF/DOCX/HTML -> clean text (+ scanned-PDF warning)
│   ├── chunk.py            # section-aware chunking (splits on headings)
│   ├── index.py            # embeds chunks -> Chroma + corpus.json sidecar
│   ├── retrieve.py         # HYBRID search: dense + BM25, fused with RRF
│   ├── intent.py           # 14-category classifier (keywords + embeddings)
│   └── answer.py           # grounded generation + Gemini model fallback
├── eval/
│   ├── questions.json      # fixed question set
│   └── run_eval.py         # recall@k, refusal correctness, latency
├── embeddings.py           # wraps sentence-transformers, embed_text()
├── build_index.py          # one-time: embeds data/locations.json into ChromaDB
├── ingest.py               # rebuild college_docs from data/documents/ + faqs
├── main.py                 # FastAPI: /search, /chat, /ask, /ask/status, /
├── list_models.py          # diagnostic: lists available Gemini models
├── requirements.txt
├── .env                    # GEMINI_API_KEY — gitignored, not in repo
└── chroma_db/              # generated; holds BOTH collections + corpus.json
```

Two independent vector collections, on purpose:
`campus_locations` (built by `build_index.py`) serves `/search` and `/chat`
for the 3D frontend. `college_docs` (built by `ingest.py`) serves `/ask`.
Rebuilding one never touches the other, so work on the assistant can't
regress your teammate's 3D integration.

## Current status — what works right now

- ✅ `/search` — fully working. Semantic search correctly ranks results
  (verified: "where can I get maggi" → Food Court ranks first).
- ✅ `/chat` — working as of the last fix (see "Known issues" — model name
  churn is ongoing, check this first if /chat throws a 404).
- ✅ Frontend integration — search bar flies the 3D camera to results,
  chat panel shows grounded answers with clickable source chips.
- ✅ `/ask` — the College AI Assistant. Ingests real PDFs, hybrid retrieval,
  inline `[S1]` citations, confidence thresholds, refuses out-of-scope
  questions, escalates to the right office when it can't answer. Verified
  end-to-end on the real 197-page AI-DS 2024 course scheme (244 chunks).
- ✅ `python eval/run_eval.py` — measures recall@5, refusal correctness and
  latency. Current: refusal correctness 3/3, retrieval p95 350 ms.
  Recall@5 is 2/6 ONLY because the corpus is one course-scheme PDF that has
  no leave/attendance/bonafide content. That is a data gap, not a code bug.
- ✅ Windows dev environment fully working: Python 3.12 (NOT 3.14 — see
  below), venv, all dependencies installed including chroma-hnswlib
  (required MS C++ Build Tools).

## Known issues / things to watch

1. **Gemini model names retire frequently.** `/ask` now handles this itself:
   `MODEL_CANDIDATES` in `rag/answer.py` is a fallback list, tried in order,
   with the first working name cached for the process. `/chat` still has a
   single hardcoded name in `main.py` and will still 404 — port it to
   `rag.answer.generate` when you next touch it.

2. **Gemini free tier is 5 requests/minute PER MODEL — this is the real
   limit, not the model names.** Measured 2026-09-04: `gemini-2.5-flash`
   returned 404 "no longer available to new users", while
   `gemini-flash-latest` and `gemini-3.8-flash` returned 429 quota and
   `gemini-3.6-flash` answered instantly — same key, same second. Two
   consequences already handled in `rag/answer.py`:
     - a 429 or 503 makes us try the NEXT model rather than giving up,
       because quota buckets are per-model;
     - every call is bounded (`PER_CALL_TIMEOUT_S`, `TOTAL_BUDGET_S`) and
       the SDK's internal retry is disabled. Without this the endpoint hung
       for over 2 minutes on a rate-limited chain.
   For a live demo, budget for this or get a paid key — a `/ask` call
   currently takes ~9-21 s end to end, well over the proposal's 3 s target.
   Retrieval alone is ~17 ms; the LLM call is the entire cost.

3. **Chunking heuristics were tuned against a real PDF, not in theory.**
   `rag/chunk.py` rejects two things that look exactly like numbered
   headings in college documents: bibliography entries ("4 Pandey, I. M.,
   Financial management, Vikas Publishing, 2015") and numbered learning
   outcomes ("3 Understand the nature of secure software development").
   Before these rules, a third of all citations pointed at textbook names
   instead of the course section. There are unit cases for this at the
   bottom of the heading logic — run them if you touch the regexes.

4. **Python version matters on Windows.** Must use Python 3.11 or 3.12.
   Python 3.14 breaks because `chroma-hnswlib` has no pre-built wheel for
   it and pip tries to compile from source. Always create venvs with
   `py -3.12 -m venv venv`, not bare `python -m venv venv`.

5. **chroma-hnswlib needs a C++ compiler on Windows.** It has no
   pre-built Windows wheel at all (only Mac/Linux). Requires Microsoft
   Visual Studio Build Tools with "Desktop development with C++" — already
   installed on this machine. If setting up on a new machine, this is a
   required step, not optional.

6. **ChromaDB telemetry errors in logs are harmless.** Lines like
   `Failed to send telemetry event ... capture() takes 1 positional
   argument but 3 were given` are a known ChromaDB/posthog version
   mismatch. They do not affect functionality. Don't spend time "fixing"
   these unless they start blocking actual requests.

7. **PowerShell ≠ Command Prompt.** This person uses PowerShell. Commands
   like `rmdir /s /q` (cmd syntax) fail — use `Remove-Item -Recurse -Force`
   instead. Venv activation is `.\venv\Scripts\Activate.ps1`, not
   `venv\Scripts\activate`.

## Data contract (do not break without updating the frontend)

`data/locations.json` records have this shape:
```json
{
  "id": "food-court",
  "name": "Food Court",
  "type": "Shop",
  "description": "...",
  "extra": { "menu": [...] }
}
```
The frontend's `LOCATIONS` array (in the other repo) uses matching `id`
values for physical buildings (academic-block, hostel-c, food-court,
sports-ground). `Event`-type records (saturnalia-2026, food-fest-2026)
intentionally have no frontend counterpart — the frontend handles this by
showing an info panel without moving the 3D camera when there's no
matching mesh. Keep new location `id`s consistent across both repos.

## Adding college documents (the main ongoing task)

The system's ceiling is set by what's in the knowledge base, not by the code.
To add a document:

```powershell
copy "C:\path\to\Academic Regulations 2024.pdf" data\documents\
# then add an entry to data\documents\manifest.json describing it
python ingest.py
```

The manifest entry matters. `effective_date` drives recency ranking,
`valid_until` marks a notice as EXPIRED (the answer will then warn the
student), and `source_url` becomes the "View source document" link.
A file with no manifest entry still gets indexed, but with none of that.

**`data/faqs/faqs.json` is the highest-value file in this repo.** Much of what
students actually need ("the portal calls it X but everyone calls it Y",
"you submit that form to the front desk, not the department") is not written
in any PDF — it lives in seniors' heads, and writing it down is what makes
this better than searching the college website. Every entry has a
`"verified"` flag and `ingest.py` SKIPS unverified ones by default. Keep it
that way: an unverified FAQ is a rumour, and a rumour delivered with an
official-looking citation is the one failure mode that makes this system
worse than asking a friend.

## Environment setup (if starting fresh)

```powershell
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env   # then paste in GEMINI_API_KEY from aistudio.google.com
python build_index.py
uvicorn main:app --reload --port 8000
```

## Roadmap / not yet done

**For `/ask` (the College AI Assistant), in priority order:**

- **Collect 10-20 real official documents.** This is the whole ballgame and
  nothing else moves the numbers as much. Academic regulations, the elective
  registration notice, hostel leave rules, the exam handbook, fee circulars.
  Re-run `python eval/run_eval.py` after each batch and watch recall@5 climb.
- Fill in `data/contacts.json` with real offices/emails (all TODO right now).
- Write and verify the five FAQ stubs in `data/faqs/faqs.json`.
- Roman-numeral gap: "semester 5" does not retrieve "SEMESTER-V" well. A tiny
  query-expansion step (map 1-8 to I-VIII and search both) would fix it.
- A reranker (cross-encoder, e.g. `ms-marco-MiniLM-L-6-v2`) after hybrid
  retrieval is the next real accuracy jump — but only once the corpus is big
  enough that there is something to rerank.
- Port `/chat` to use `rag.answer.generate` so it inherits the model fallback.
- Scanned/photographed circulars need OCR; `extract.py` warns but can't read
  them. `pytesseract` would close this if it becomes a blocker.

**For the 3D half:**

- Expand `data/locations.json` beyond the current 6 records (4 locations
  + 2 events) — this was always intended as a starter set, not the final
  dataset.
- No automated tests yet (the project proposal commits to CI with backend
  tests — this is a gap to close before that's true).
- No deployment yet — proposal targets Render/Railway for the backend.
- Consider adding a "no good match" threshold to `/search` using the
  `distance` field already returned, so irrelevant queries don't force a
  camera fly to a weak match.
- `generate_answer()`'s hardcoded model name will need updating again —
  consider whether a fallback list of model names (try each until one
  works) is worth the complexity, or if manual updates are fine for a
  course project's timeframe.

## Working style notes

- Prefers explanations of *why*, not just working code — this is a
  learning project, not just a deliverable.
- Windows machine, PowerShell, intermediate with ML/Python, new to
  FastAPI/backend and dev-environment troubleshooting.
- Has a teammate handling 3D/Blender separately — don't assume ownership
  of frontend changes without checking whether that's this person's lane.
