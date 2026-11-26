"""
rag/cache.py
------------
Lightweight in-memory TTL + LRU cache for LLM responses (/ask and /chat).

WHY cache responses:
  - Free-tier Gemini calls take ~9-21 s and are limited to 5 RPM per model.
  - Students (and live demos) ask the same high-frequency questions repeatedly
    ("minimum attendance", "hostel timings", "how to apply for leave").
  - Keying the cache on the corpus file signature (mtime + size) means running
    `python ingest.py` automatically invalidates stale answers with zero manual
    cache busting.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path

from config import CACHE_TTL_S


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def corpus_signature(path: Path) -> str:
    """Return a fast change-detection token for corpus.json."""
    try:
        stat = path.stat()
        return f"{stat.st_mtime_ns}:{stat.st_size}"
    except OSError:
        return "empty"


def make_cache_key(
    endpoint: str,
    query: str,
    history: list[dict] | None = None,
    extra: str = "",
) -> str:
    """Build a deterministic SHA-256 key for a normalized request."""
    norm_history = [
        (t.get("role", ""), normalize_text(t.get("text", "")))
        for t in (history or [])[-4:]
    ]
    payload = json.dumps(
        {
            "endpoint": endpoint,
            "query": normalize_text(query),
            "history": norm_history,
            "extra": extra,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ResponseCache:
    """Thread-safe LRU + TTL cache returning defensive copies."""

    def __init__(self, ttl_seconds: int = CACHE_TTL_S, max_entries: int = 256):
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._lock = threading.Lock()
        self._store: OrderedDict[str, tuple[float, dict]] = OrderedDict()

    def get(self, key: str) -> dict | None:
        if self.ttl_seconds <= 0:
            return None
        now = time.monotonic()
        with self._lock:
            item = self._store.get(key)
            if item is None:
                return None
            expires_at, value = item
            if now >= expires_at:
                del self._store[key]
                return None
            self._store.move_to_end(key)
            return copy.deepcopy(value)

    def set(self, key: str, value: dict) -> None:
        if self.ttl_seconds <= 0:
            return
        expires_at = time.monotonic() + self.ttl_seconds
        with self._lock:
            self._store[key] = (expires_at, copy.deepcopy(value))
            self._store.move_to_end(key)
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def size(self) -> int:
        with self._lock:
            return len(self._store)
