"""
rag/retrieve.py
---------------
Step 4: given a student's question, find the passages most likely to answer it.

This is the part that separates a demo from something students would trust.
Three ideas stacked on top of each other:

1. HYBRID SEARCH (dense + keyword).
   Embeddings are great at meaning ("bro I need to go home" ~ "leave
   application") but bad at rare exact tokens. A student asking about
   "bonafide certificate" or "UCS503" or "Section 4.2" needs an EXACT match,
   and embeddings blur exactly those rare words. BM25 (classic keyword
   ranking) is the mirror image: literal-minded, terrible at paraphrase.
   Running both and merging covers each one's blind spot. On document corpora
   this typically beats either method alone by a wide margin.

2. RECIPROCAL RANK FUSION to merge them.
   The two rankers produce incomparable scores (cosine similarity vs. a BM25
   score with no fixed range), so you cannot just add them. RRF throws the
   raw scores away and uses only the RANK: score = sum of 1/(k + rank).
   No tuning, no normalisation, works well in practice.

3. RECENCY + AUTHORITY BOOST.
   A 2019 regulation and a notice published last week may both mention
   "elective registration". The notice should win. We nudge the fused score
   using document type and date, and we flag anything past its valid_until.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import re
from pathlib import Path

from config import ENABLE_RERANKER, RERANKER_MODEL
from embeddings import embed_text
from rag.index import COLLECTION_NAME, CORPUS_PATH, get_client

# --- tuning knobs (all in one place so they're easy to sweep in eval) ------
CANDIDATES_PER_RANKER = 25   # how deep each ranker looks before fusion
RERANK_CANDIDATES = 18       # top RRF candidates passed to the cross-encoder
RRF_K = 60                   # standard RRF constant; larger = flatter weighting
MIN_SIMILARITY = 0.30        # below this we assume we have NOTHING relevant.
                             # Raise it if the bot answers confidently from
                             # unrelated documents; lower it if it says "I
                             # don't know" for questions it should handle.
STRONG_SIMILARITY = 0.55     # above this we call the answer high-confidence

_corpus: list[dict] | None = None
_bm25 = None
_reranker = None
_reranker_failed = False

# College course schemes and notices commonly write "SEMESTER-V" or "Unit-IV",
# while students type "semester 5", "sem 5", or "5th semester". Expanding
# between Arabic (1-10) and Roman (I-X) numerals in academic label contexts
# bridges this mismatch without altering unrelated numbers (e.g. years like
# 2026) or the pronoun "I".
_ARABIC_TO_ROMAN = {
    "1": "I", "2": "II", "3": "III", "4": "IV", "5": "V",
    "6": "VI", "7": "VII", "8": "VIII", "9": "IX", "10": "X",
}
_ROMAN_TO_ARABIC = {v: k for k, v in _ARABIC_TO_ROMAN.items()}

_NUMERAL_LABELS = r"(?:semester|sem|unit|module|chapter|section|part|year|annexure|appendix)"
_LABEL_ARABIC_RE = re.compile(
    rf"\b({_NUMERAL_LABELS})([\s-]+)(10|[1-9])(?:st|nd|rd|th)?\b",
    re.IGNORECASE,
)
_ORDINAL_LABEL_RE = re.compile(
    rf"\b(10th|1st|2nd|3rd|[4-9]th)\s+({_NUMERAL_LABELS})\b",
    re.IGNORECASE,
)
_LABEL_ROMAN_RE = re.compile(
    rf"\b({_NUMERAL_LABELS})([\s-]+)(VIII|VII|III|VI|IV|IX|II|V|X|I)\b"
    r"(?!\s+(?:am|have|had|can|could|should|need|want|will|would|do|did|got|get|was|were)\b)",
    re.IGNORECASE,
)


def _normalize_label(label: str) -> str:
    return "semester" if label.lower() == "sem" else label


def _strip_ordinal(token: str) -> str:
    return re.sub(r"(?:st|nd|rd|th)$", "", token, flags=re.I)


def expand_query(query: str) -> list[str]:
    """Return [query, ...] with Arabic <-> Roman numeral variants when applicable.

    Always returns the original query first, followed by deduplicated variants.
    Queries without academic numeral patterns return a single-element list so
    retrieval pays zero extra cost on normal queries.
    """
    variants: list[str] = [query]

    def _add(candidate: str) -> None:
        cleaned = re.sub(r"\s+", " ", candidate).strip()
        if cleaned and cleaned.lower() not in {v.lower() for v in variants}:
            variants.append(cleaned)

    # 1. "5th semester" / "5th sem" -> "semester 5" and "semester V"
    if _ORDINAL_LABEL_RE.search(query):
        arabic_form = _ORDINAL_LABEL_RE.sub(
            lambda m: f"{_normalize_label(m.group(2))} {_strip_ordinal(m.group(1))}",
            query,
        )
        roman_form = _ORDINAL_LABEL_RE.sub(
            lambda m: (
                f"{_normalize_label(m.group(2))} "
                f"{_ARABIC_TO_ROMAN[_strip_ordinal(m.group(1))]}"
            ),
            query,
        )
        _add(arabic_form)
        _add(roman_form)

    # 2. "semester 5" / "sem 5" / "unit 4" -> "semester V" (and "semester 5" if "sem")
    if _LABEL_ARABIC_RE.search(query):
        arabic_norm = _LABEL_ARABIC_RE.sub(
            lambda m: f"{_normalize_label(m.group(1))}{m.group(2)}{m.group(3)}",
            query,
        )
        roman_form = _LABEL_ARABIC_RE.sub(
            lambda m: f"{_normalize_label(m.group(1))}{m.group(2)}{_ARABIC_TO_ROMAN[m.group(3)]}",
            query,
        )
        _add(arabic_norm)
        _add(roman_form)

    # 3. "SEMESTER-V" / "sem IV" / "Unit-II" -> "SEMESTER-5" / "semester 4" / "Unit-2"
    if _LABEL_ROMAN_RE.search(query):
        roman_norm = _LABEL_ROMAN_RE.sub(
            lambda m: f"{_normalize_label(m.group(1))}{m.group(2)}{m.group(3).upper()}",
            query,
        )
        arabic_form = _LABEL_ROMAN_RE.sub(
            lambda m: (
                f"{_normalize_label(m.group(1))}{m.group(2)}"
                f"{_ROMAN_TO_ARABIC[m.group(3).upper()]}"
            ),
            query,
        )
        _add(roman_norm)
        _add(arabic_form)

    return variants


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _load():
    """Load the corpus + build the BM25 index once, lazily, on first query."""
    global _corpus, _bm25
    if _corpus is not None:
        return
    if not Path(CORPUS_PATH).exists():
        _corpus, _bm25 = [], None
        return

    from rank_bm25 import BM25Okapi

    _corpus = json.loads(Path(CORPUS_PATH).read_text(encoding="utf-8"))
    # Index title + section + body so a query naming the document by name
    # ("what does the hostel leave rules pdf say") can find it.
    _bm25 = BM25Okapi([
        _tokenize(f"{c['title']} {c['section']} {c['text']}") for c in _corpus
    ]) if _corpus else None


def is_ready() -> bool:
    _load()
    return bool(_corpus)


def _freshness_boost(meta: dict) -> float:
    """Small multiplicative nudge. Deliberately gentle — retrieval relevance
    should still dominate; this only breaks near-ties between an old rule and
    a current notice."""
    boost = 1.0
    doc_type = (meta.get("doc_type") or "").lower()
    if doc_type == "notice":
        boost *= 1.10   # notices carry the current-semester specifics
    elif doc_type == "faq":
        boost *= 1.05   # human-verified, written to answer questions directly

    date_str = meta.get("effective_date") or ""
    if re.match(r"^\d{4}-\d{2}-\d{2}$", date_str):
        age_days = (dt.date.today() - dt.date.fromisoformat(date_str)).days
        # Half-life of ~2 years: a 2-year-old doc keeps ~95% of its score.
        boost *= 1.0 + 0.10 * math.exp(-max(0, age_days) / 730)
    return boost


def _get_reranker():
    """Lazy-load the cross-encoder reranker; fall back to RRF if unavailable."""
    global _reranker, _reranker_failed
    if not ENABLE_RERANKER or _reranker_failed:
        return None
    if _reranker is None:
        try:
            from sentence_transformers import CrossEncoder

            _reranker = CrossEncoder(RERANKER_MODEL)
        except Exception as exc:  # noqa: BLE001
            _reranker_failed = True
            print(f"  ~ Cross-encoder reranker unavailable ({exc}); falling back to RRF.")
            return None
    return _reranker


def _sigmoid(logit: float) -> float:
    clamped = max(-20.0, min(20.0, float(logit)))
    return 1.0 / (1.0 + math.exp(-clamped))


def _rerank_hits(query: str, candidates: list[dict]) -> list[dict]:
    """Rerank top RRF candidates jointly against the query using a cross-encoder.

    WHY: Bi-encoders embed the query and chunk separately, which misses fine
    word-level interactions across 500+ chunks. A cross-encoder scores each
    (query, passage) pair jointly, then we re-apply the freshness boost and
    expiry penalty so recent notices still outrank outdated rules.
    """
    reranker = _get_reranker()
    if reranker is None or len(candidates) <= 1:
        return candidates

    pairs = [
        (
            query,
            " > ".join(x for x in (h.get("title", ""), h.get("section", "")) if x)
            + f"\n{h['text']}",
        )
        for h in candidates
    ]
    try:
        raw_scores = reranker.predict(pairs)
    except Exception as exc:  # noqa: BLE001
        print(f"  ~ Reranker prediction failed ({exc}); keeping RRF order.")
        return candidates

    reranked = []
    for hit, logit in zip(candidates, raw_scores):
        prob = _sigmoid(float(logit))
        updated = dict(hit)
        updated["rerank_score"] = round(prob, 4)
        updated["score"] = prob * _freshness_boost(updated) * (0.6 if updated["expired"] else 1.0)
        reranked.append(updated)

    reranked.sort(key=lambda h: h["score"], reverse=True)
    return reranked


def _is_expired(meta: dict) -> bool:
    valid_until = meta.get("valid_until") or ""
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", valid_until):
        return False
    return dt.date.fromisoformat(valid_until) < dt.date.today()


def retrieve(query: str, k: int = 6) -> dict:
    """Returns {"hits": [...], "top_similarity": float, "confidence": str}."""
    _load()
    if not _corpus:
        return {"hits": [], "top_similarity": 0.0, "confidence": "empty_index"}

    by_id: dict[str, dict] = {}
    dense_rank: dict[str, int] = {}
    lexical_rank: dict[str, int] = {}
    queries = expand_query(query)

    # --- ranker 1: dense / semantic -------------------------------------
    # Run across the original query and any numeral-expanded variants, keep
    # each chunk's best cosine similarity across variants, then assign dense
    # ranks globally by that best similarity so a weak rank-0 hit from an
    # unexpanded variant cannot tie with a strong hit from an expanded one.
    collection = get_client().get_collection(COLLECTION_NAME)
    n_results = min(CANDIDATES_PER_RANKER, collection.count())
    dense_scores: dict[str, float] = {}
    for q in queries:
        res = collection.query(
            query_embeddings=[embed_text(q)],
            n_results=n_results,
        )
        for cid, doc, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            # cosine space -> similarity in 0..1, where 1 is identical
            similarity = max(0.0, 1.0 - dist)
            if cid not in by_id:
                by_id[cid] = {"id": cid, "text": doc, "similarity": similarity, **meta}
            elif similarity > by_id[cid]["similarity"]:
                by_id[cid]["similarity"] = similarity
            if cid not in dense_scores or similarity > dense_scores[cid]:
                dense_scores[cid] = similarity

    for rank, cid in enumerate(
        sorted(dense_scores, key=lambda item: dense_scores[item], reverse=True)
    ):
        dense_rank[cid] = rank

    # --- ranker 2: BM25 / keyword ---------------------------------------
    if _bm25 is not None:
        lexical_scores: dict[int, float] = {}
        for q in queries:
            scores = _bm25.get_scores(_tokenize(q))
            top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
            for idx in top[:CANDIDATES_PER_RANKER]:
                if scores[idx] <= 0:
                    break
                if idx not in lexical_scores or scores[idx] > lexical_scores[idx]:
                    lexical_scores[idx] = float(scores[idx])

        for rank, idx in enumerate(
            sorted(lexical_scores, key=lambda i: lexical_scores[i], reverse=True)[
                :CANDIDATES_PER_RANKER
            ]
        ):
            c = _corpus[idx]
            by_id.setdefault(c["id"], {**c, "similarity": 0.0})
            lexical_rank[c["id"]] = rank

    # --- fuse -------------------------------------------------------------
    fused = []
    for cid, hit in by_id.items():
        rrf = 0.0
        if cid in dense_rank:
            rrf += 1.0 / (RRF_K + dense_rank[cid])
        if cid in lexical_rank:
            rrf += 1.0 / (RRF_K + lexical_rank[cid])
        hit["expired"] = _is_expired(hit)
        hit["score"] = rrf * _freshness_boost(hit) * (0.6 if hit["expired"] else 1.0)
        fused.append(hit)

    fused.sort(key=lambda h: h["score"], reverse=True)
    pool = _rerank_hits(query, fused[:max(k, RERANK_CANDIDATES)])
    hits = pool[:k]

    # Confidence is judged on raw semantic similarity, NOT the fused score.
    # RRF scores are relative — the best of ten bad results still ranks first
    # and gets a decent RRF score. Only similarity tells us whether anything
    # in the corpus is genuinely about this question.
    top_sim = max((h["similarity"] for h in hits), default=0.0)
    if top_sim >= STRONG_SIMILARITY:
        confidence = "high"
    elif top_sim >= MIN_SIMILARITY:
        confidence = "low"
    else:
        confidence = "none"

    return {"hits": hits, "top_similarity": round(top_sim, 3), "confidence": confidence}
