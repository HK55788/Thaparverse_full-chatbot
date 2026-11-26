"""
main.py
-------
The AI backend for ThaparVerse. Two endpoints:

  POST /search  -> natural-language location search (for the search bar,
                    moves the 3D camera to the best match)
  POST /chat    -> retrieval-augmented chatbot (for event/info questions)

Run locally with:
    uvicorn main:app --reload --port 8000

Then test in your browser at http://localhost:8000/docs (FastAPI's
auto-generated interactive API tester).
"""

import json
import os
import time
from typing import Literal

import chromadb
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, conint, constr

from config import (
    COLLECTION_NAME,
    CONTACTS_PATH,
    DB_PATH,
    SEARCH_MAX_DISTANCE,
    allowed_origins,
)
from embeddings import embed_text
from rag import answer as _answer
from rag import intent as _intent
from rag import retrieve as _retrieve
from rag.cache import ResponseCache, corpus_signature, make_cache_key
from rag.index import CORPUS_PATH

load_dotenv()  # reads GEMINI_API_KEY from a local .env file (never commit this file)

app = FastAPI(title="ThaparVerse AI Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins(),
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

_chroma_client = chromadb.PersistentClient(
    path=str(DB_PATH), settings=chromadb.Settings(anonymized_telemetry=False)
)


def get_collection():
    return _chroma_client.get_collection(COLLECTION_NAME)


# --- Request/response shapes -------------------------------------------
# Pydantic models: FastAPI uses these to validate incoming JSON automatically
# and to generate the interactive docs at /docs.

class HistoryTurn(BaseModel):
    role: Literal["user", "assistant"]
    text: constr(strip_whitespace=True, min_length=1, max_length=1000)


class SearchRequest(BaseModel):
    query: constr(strip_whitespace=True, min_length=2, max_length=300)
    top_k: conint(ge=1, le=20) = 3
    max_distance: float | None = Field(default=None, gt=0.0, le=2.0)


class ChatRequest(BaseModel):
    message: constr(strip_whitespace=True, min_length=2, max_length=300)
    history: list[HistoryTurn] = Field(default_factory=list, max_length=10)


_response_cache = ResponseCache()


# --- /search --------------------------------------------------------------

@app.post("/search")
def search(req: SearchRequest):
    """Embed the user's query, find the closest-matching campus records,
    return them ranked by relevance. No LLM call here — pure retrieval,
    which is why this endpoint is fast and cheap."""
    try:
        query_vector = embed_text(req.query)
        collection = get_collection()
        if collection.count() == 0:
            raise HTTPException(status_code=503, detail="Location index is empty")

        results = collection.query(
            query_embeddings=[query_vector],
            n_results=min(req.top_k, collection.count()),
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Location search is unavailable") from exc

    max_distance = SEARCH_MAX_DISTANCE if req.max_distance is None else req.max_distance
    matches = []
    for i in range(len(results["ids"][0])):
        distance = results["distances"][0][i]
        if distance > max_distance:
            continue
        meta = results["metadatas"][0][i]
        matches.append({
            "id": results["ids"][0][i],
            "name": meta["name"],
            "type": meta["type"],
            "description": results["documents"][0][i],
            "extra": json.loads(meta["extra_json"]),
            # distance: lower = more similar (squared L2 on unit vectors).
            "distance": distance,
        })

    return {"query": req.query, "results": matches, "matched": bool(matches)}


# --- /chat ------------------------------------------------------------------

SYSTEM_PROMPT = """You are the ThaparVerse campus assistant. Answer the
user's question using ONLY the campus data provided below. If the answer
isn't in the provided data, say you don't have that information yet —
never invent details about Thapar that aren't in the context.

Keep answers short and conversational, like you're a helpful student who
knows the campus well."""


@app.post("/chat")
def chat(req: ChatRequest):
    """Same retrieval as /search, but the matched records get handed to an
    LLM to compose a natural answer instead of returning raw records."""
    history_dicts = [t.model_dump() for t in req.history]
    effective_query = _answer.contextualize_query(req.message, history_dicts)

    try:
        collection = get_collection()
        loc_count = collection.count()
        if loc_count == 0:
            raise HTTPException(status_code=503, detail="Location index is empty")

        cache_key = make_cache_key("chat", req.message, history_dicts, extra=f"n={loc_count}")
        cached = _response_cache.get(cache_key)
        if cached is not None:
            cached["cached"] = True
            return cached

        query_vector = embed_text(effective_query)
        results = collection.query(
            query_embeddings=[query_vector],
            n_results=min(3, loc_count),
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Campus chat is unavailable") from exc

    context_blocks = []
    for i in range(len(results["ids"][0])):
        meta = results["metadatas"][0][i]
        context_blocks.append(
            f"- {meta['name']} ({meta['type']}): {results['documents'][0][i]}"
        )
    context_text = "\n".join(context_blocks)

    if history_dicts:
        answer = generate_answer(req.message, context_text, history=history_dicts)
    else:
        answer = generate_answer(req.message, context_text)

    response = {
        "message": req.message,
        "answer": answer,
        "sources": [
            results["metadatas"][0][i]["name"] for i in range(len(results["ids"][0]))
        ],
        "cached": False,
    }
    if _is_cacheable_chat_answer(answer):
        _response_cache.set(cache_key, response)
    return response


def _is_cacheable_chat_answer(answer_text: str) -> bool:
    if not os.getenv("GEMINI_API_KEY"):
        return False
    blocked_prefixes = (
        "[No GEMINI_API_KEY",
        "I'm being rate-limited",
        "The answer service is unavailable",
    )
    return bool(answer_text) and not answer_text.startswith(blocked_prefixes)


def generate_answer(
    question: str,
    context: str,
    history: list[dict] | None = None,
) -> str:
    """Calls the Gemini API with the retrieved context. This is the only
    function that talks to an external LLM — everything else in this file
    is local retrieval."""
    if not os.getenv("GEMINI_API_KEY"):
        # Lets you test /search and the retrieval half of /chat before you've
        # set up an API key at all.
        return f"[No GEMINI_API_KEY set — retrieved context was:]\n{context}"

    history_block = _answer.format_history(history)
    history_section = f"\n\nRecent conversation:\n{history_block}" if history_block else ""
    prompt = f"{SYSTEM_PROMPT}\n\nCampus data:\n{context}{history_section}\n\nQuestion: {question}"
    from rag.answer import generate_text

    text, _model = generate_text(prompt)
    return text


@app.get("/")
def health_check():
    return {"status": "ThaparVerse AI backend is running"}


# ==========================================================================
# /ask — the College AI Assistant
# ==========================================================================
# Kept separate from /chat on purpose. /chat answers campus/event questions
# from data/locations.json and drives your teammate's 3D frontend; /ask answers
# academic and administrative questions from the official document corpus.
# Different data, different failure modes, different tuning. Splitting them
# means improving one can never regress the other.

_CONTACTS = json.loads(CONTACTS_PATH.read_text(encoding="utf-8"))


class AskRequest(BaseModel):
    question: constr(strip_whitespace=True, min_length=2, max_length=500)
    top_k: conint(ge=1, le=20) = 5
    debug: bool = False
    history: list[HistoryTurn] = Field(default_factory=list, max_length=10)


@app.post("/ask")
def ask(req: AskRequest):
    started = time.perf_counter()

    def _elapsed():
        return round((time.perf_counter() - started) * 1000)

    history_dicts = [t.model_dump() for t in req.history]
    cache_key = make_cache_key(
        "ask",
        req.question,
        history_dicts,
        extra=f"k={req.top_k}:{corpus_signature(CORPUS_PATH)}",
    )
    if not req.debug:
        cached = _response_cache.get(cache_key)
        if cached is not None:
            cached["cached"] = True
            cached["latency_ms"] = _elapsed()
            return cached

    effective_query = _answer.contextualize_query(req.question, history_dicts)
    category, category_confidence = _intent.classify(effective_query)
    result = _retrieve.retrieve(effective_query, k=req.top_k)
    contact = _CONTACTS.get(category, _CONTACTS["GENERAL"])

    # --- Guard 0: is this even a college question? -----------------------
    # Found the hard way in eval/run_eval.py: "write me a python script to sort
    # a list" scored 0.42 similarity against the course-scheme PDF, because that
    # document genuinely contains the words python, sort and list. Word overlap
    # is NOT topical relevance, and no similarity threshold can separate the two.
    #
    # The intent classifier can. A real college question lands in one of the 14
    # categories; an off-topic one falls through to GENERAL. So we refuse
    # GENERAL questions unless retrieval is *strongly* confident. That is the
    # conservative direction: better to send a student to a human than to answer
    # a question this system was never built to handle.
    out_of_scope = category == "GENERAL" and result["confidence"] != "high"

    # --- Guard 1: nothing relevant retrieved -> never call the LLM --------
    # This is the strongest hallucination protection in the system. With no
    # context there is nothing to ground an answer in, so we don't ask.
    if out_of_scope or result["confidence"] in {"none", "empty_index"}:
        if result["confidence"] == "empty_index":
            reason = ("The knowledge base is empty - run `python ingest.py` "
                      "after adding documents to data/documents/.")
        elif out_of_scope:
            reason = ("I only answer questions about Thapar's academic and "
                      "administrative procedures, using the college's official "
                      "documents. This one looks outside that scope.")
        else:
            reason = ("I couldn't find anything in the official documents "
                      "that answers this.")
        return {
            "question": req.question,
            "answer": reason if out_of_scope else (
                f"{reason}\n\nThis looks like a "
                f"{category.replace('_', ' ').lower()} question, so the right "
                f"people to ask are the {contact['office']}."),
            "confidence": "out_of_scope" if out_of_scope else "none",
            "grounded": False,
            "intent": category,
            "sources": [],
            "escalation": contact,
            "cached": False,
            "latency_ms": _elapsed(),
        }

    generated = _answer.generate(req.question, result["hits"], history=history_dicts)

    sources = [{
        "n": i,
        "title": h.get("title", ""),
        "section": h.get("section", ""),
        "page": h.get("page", 1),
        "doc_type": h.get("doc_type", ""),
        "date": h.get("effective_date", ""),
        "expired": h.get("expired", False),
        "source_url": h.get("source_url", ""),
        "source_file": h.get("source_file", ""),
        "similarity": round(h.get("similarity", 0.0), 3),
    } for i, h in enumerate(result["hits"], start=1)]

    response = {
        "question": req.question,
        "answer": generated["text"],
        # 'low' means: we found something, but it's a loose match. The frontend
        # should show this with a visible "verify this" warning rather than as
        # a confirmed answer.
        "confidence": result["confidence"],
        "grounded": generated["grounded"],
        "intent": category,
        "sources": sources,
        # Always included: even a good answer benefits from "and if this doesn't
        # match your case, here's who to ask."
        "escalation": contact,
        "cached": False,
        "latency_ms": _elapsed(),
    }

    if generated["model"] is not None:
        _response_cache.set(cache_key, response)

    if req.debug:
        response["debug"] = {
            "effective_query": effective_query,
            "intent_confidence": category_confidence,
            "top_similarity": result["top_similarity"],
            "model": generated["model"],
            "retrieved_chunks": [
                {
                    "id": h["id"],
                    "score": round(h["score"], 5),
                    "similarity": round(h.get("similarity", 0.0), 3),
                    "rerank_score": h.get("rerank_score"),
                    "text": h["text"][:300],
                }
                for h in result["hits"]
            ],
        }

    return response


@app.get("/ask/status")
def ask_status():
    """Quick check that the document index exists — handy when /ask starts
    returning 'I couldn't find anything' and you're not sure whether the
    problem is retrieval quality or an index you forgot to build."""
    ready = _retrieve.is_ready()
    return {
        "index_ready": ready,
        "chunks": len(_retrieve._corpus or []),
        "hint": None if ready else "Run: python ingest.py",
    }
