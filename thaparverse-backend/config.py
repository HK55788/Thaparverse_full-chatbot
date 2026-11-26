"""Centralized runtime paths and environment-backed configuration."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
FAQ_PATH = DATA_DIR / "faqs" / "faqs.json"
CONTACTS_PATH = DATA_DIR / "contacts.json"

DB_PATH = Path(os.getenv("THAPARVERSE_DB_PATH", str(BASE_DIR / "chroma_db")))
COLLECTION_NAME = "campus_locations"

# Maximum squared-L2 distance accepted by POST /search.
# campus_locations uses Chroma's default L2 metric on unit-normalized vectors,
# where distance = 2 * (1 - cosine_similarity). A threshold of 1.45 corresponds
# to cosine similarity >= 0.275 — keeping short campus queries while dropping
# irrelevant queries so the 3D camera does not fly to a weak match.
SEARCH_MAX_DISTANCE = float(os.getenv("THAPARVERSE_SEARCH_MAX_DISTANCE", "1.45"))

# Cross-encoder reranker applied after hybrid RRF retrieval on /ask.
# Set THAPARVERSE_ENABLE_RERANKER=0 to disable and use pure RRF ranking.
ENABLE_RERANKER = os.getenv("THAPARVERSE_ENABLE_RERANKER", "1").strip().lower() not in {
    "0", "false", "no", "off",
}
RERANKER_MODEL = os.getenv("THAPARVERSE_RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# TTL (seconds) for in-memory response caching on /ask and /chat.
CACHE_TTL_S = int(os.getenv("THAPARVERSE_CACHE_TTL_S", "3600"))


def allowed_origins() -> list[str]:
    """Return explicitly configured browser origins.

    Local development remains convenient, while production must provide its
    own comma-separated ALLOWED_ORIGINS value.
    """
    configured = os.getenv("ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
    return [origin.strip() for origin in configured.split(",") if origin.strip()]
