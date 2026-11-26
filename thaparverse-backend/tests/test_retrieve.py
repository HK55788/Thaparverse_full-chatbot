import datetime as dt

from rank_bm25 import BM25Okapi

from rag import retrieve


class _FakeCollection:
    def __init__(self, responses_by_query: dict[str, list[tuple[dict, float]]]):
        self._responses = responses_by_query

    def count(self) -> int:
        return max((len(v) for v in self._responses.values()), default=0)

    def query(self, query_embeddings, n_results):
        # Tests pass a tagged fake vector [index] or string marker via embed_text.
        key = query_embeddings[0]
        items = self._responses.get(key, [])[:n_results]
        ids = [c["id"] for c, _ in items]
        docs = [c["text"] for c, _ in items]
        metas = [{k: v for k, v in c.items() if k not in {"id", "text"}} for c, _ in items]
        dists = [dist for _, dist in items]
        return {"ids": [ids], "documents": [docs], "metadatas": [metas], "distances": [dists]}


class _FakeClient:
    def __init__(self, collection):
        self._collection = collection

    def get_collection(self, _name: str):
        return self._collection


def test_expand_query_arabic_to_roman():
    variants = retrieve.expand_query("what courses are in semester 5")
    assert variants == [
        "what courses are in semester 5",
        "what courses are in semester V",
    ]


def test_expand_query_sem_and_ordinals():
    assert retrieve.expand_query("sem 5 syllabus") == [
        "sem 5 syllabus",
        "semester 5 syllabus",
        "semester V syllabus",
    ]
    assert retrieve.expand_query("5th semester subjects") == [
        "5th semester subjects",
        "semester 5 subjects",
        "semester V subjects",
    ]


def test_expand_query_roman_to_arabic():
    assert retrieve.expand_query("SEMESTER-V syllabus") == [
        "SEMESTER-V syllabus",
        "SEMESTER-5 syllabus",
    ]
    assert retrieve.expand_query("Unit-IV topics") == [
        "Unit-IV topics",
        "Unit-4 topics",
    ]


def test_expand_query_does_not_mangle_years_or_pronoun_i():
    assert retrieve.expand_query("Fee Structure Odd Semester 2026") == [
        "Fee Structure Odd Semester 2026"
    ]
    assert retrieve.expand_query("I need leave for 4 days") == [
        "I need leave for 4 days"
    ]
    assert retrieve.expand_query("which semester i should pick") == [
        "which semester i should pick"
    ]


def test_freshness_boost_and_expiry():
    today = dt.date.today().isoformat()
    past = (dt.date.today() - dt.timedelta(days=30)).isoformat()
    future = (dt.date.today() + dt.timedelta(days=30)).isoformat()

    notice_boost = retrieve._freshness_boost({"doc_type": "notice", "effective_date": today})
    faq_boost = retrieve._freshness_boost({"doc_type": "faq", "effective_date": today})
    reg_boost = retrieve._freshness_boost({"doc_type": "regulation", "effective_date": today})
    old_reg_boost = retrieve._freshness_boost(
        {"doc_type": "regulation", "effective_date": "2018-01-01"}
    )

    assert notice_boost > faq_boost > reg_boost > old_reg_boost
    assert retrieve._is_expired({"valid_until": past}) is True
    assert retrieve._is_expired({"valid_until": future}) is False
    assert retrieve._is_expired({"valid_until": ""}) is False


def test_retrieve_uses_roman_expansion_to_surface_semester_v(monkeypatch):
    corpus = [
        {
            "id": "scheme::1",
            "doc_id": "aids-course-scheme-2024",
            "title": "AI & Data Science Course Scheme 2024",
            "section": "SEMESTER-V",
            "text": "SEMESTER-V courses include Machine Learning and Operating Systems.",
            "doc_type": "regulation",
            "effective_date": "2024-07-01",
            "valid_until": "",
            "page": 12,
        },
        {
            "id": "scheme::2",
            "doc_id": "aids-course-scheme-2024",
            "title": "AI & Data Science Course Scheme 2024",
            "section": "SEMESTER-II",
            "text": "SEMESTER-II courses include Engineering Mathematics and Physics.",
            "doc_type": "regulation",
            "effective_date": "2024-07-01",
            "valid_until": "",
            "page": 4,
        },
        {
            "id": "scheme::3",
            "doc_id": "aids-course-scheme-2024",
            "title": "AI & Data Science Course Scheme 2024",
            "section": "SEMESTER-I",
            "text": "SEMESTER-I courses include Programming Fundamentals and Chemistry.",
            "doc_type": "regulation",
            "effective_date": "2024-07-01",
            "valid_until": "",
            "page": 2,
        },
    ]
    bm25 = BM25Okapi(
        [retrieve._tokenize(f"{c['title']} {c['section']} {c['text']}") for c in corpus]
    )
    fake_collection = _FakeCollection({
        "courses in semester 5": [(corpus[1], 0.72), (corpus[0], 0.75), (corpus[2], 0.80)],
        "courses in semester V": [(corpus[0], 0.25), (corpus[1], 0.70), (corpus[2], 0.78)],
    })

    monkeypatch.setattr(retrieve, "_corpus", corpus)
    monkeypatch.setattr(retrieve, "_bm25", bm25)
    monkeypatch.setattr(retrieve, "embed_text", lambda q: q)
    monkeypatch.setattr(retrieve, "get_client", lambda: _FakeClient(fake_collection))

    result = retrieve.retrieve("courses in semester 5", k=2)

    assert result["confidence"] == "high"
    assert result["top_similarity"] == 0.75
    assert result["hits"][0]["id"] == "scheme::1"
    assert result["hits"][0]["section"] == "SEMESTER-V"


def test_retrieve_handles_empty_index_and_low_similarity(monkeypatch):
    monkeypatch.setattr(retrieve, "_corpus", [])
    monkeypatch.setattr(retrieve, "_bm25", None)
    empty = retrieve.retrieve("attendance rules")
    assert empty["confidence"] == "empty_index"
    assert empty["hits"] == []

    corpus = [
        {
            "id": "doc::1",
            "doc_id": "doc-1",
            "title": "Old Notice",
            "section": "General",
            "text": "Completely unrelated text about campus parking.",
            "doc_type": "notice",
            "effective_date": "2022-01-01",
            "valid_until": "2022-12-31",
            "page": 1,
        }
    ]
    bm25 = BM25Okapi([retrieve._tokenize(corpus[0]["text"])])
    fake_collection = _FakeCollection({"quantum physics": [(corpus[0], 0.85)]})

    monkeypatch.setattr(retrieve, "_corpus", corpus)
    monkeypatch.setattr(retrieve, "_bm25", bm25)
    monkeypatch.setattr(retrieve, "embed_text", lambda q: q)
    monkeypatch.setattr(retrieve, "get_client", lambda: _FakeClient(fake_collection))

    low = retrieve.retrieve("quantum physics", k=3)
    assert low["confidence"] == "none"
    assert low["top_similarity"] == 0.15
    assert low["hits"][0]["expired"] is True


def test_rerank_hits_promotes_best_match_and_respects_expiry(monkeypatch):
    class _FakeCrossEncoder:
        def predict(self, pairs):
            # Give highest logit to the exact attendance rule passage.
            return [-1.0, 4.0, 3.0]

    monkeypatch.setattr(retrieve, "ENABLE_RERANKER", True)
    monkeypatch.setattr(retrieve, "_reranker", _FakeCrossEncoder())

    candidates = [
        {
            "id": "a",
            "title": "Campus Map",
            "section": "General",
            "text": "General campus info",
            "doc_type": "document",
            "effective_date": "",
            "expired": False,
            "score": 0.03,
        },
        {
            "id": "b",
            "title": "Academic Regulations",
            "section": "Attendance",
            "text": "Minimum 75% attendance is mandatory.",
            "doc_type": "regulation",
            "effective_date": "2026-07-01",
            "expired": False,
            "score": 0.02,
        },
        {
            "id": "c",
            "title": "Old Notice",
            "section": "Attendance",
            "text": "Old attendance notice.",
            "doc_type": "notice",
            "effective_date": "2022-07-01",
            "expired": True,
            "score": 0.025,
        },
    ]

    reranked = retrieve._rerank_hits("minimum attendance rule", candidates)
    assert reranked[0]["id"] == "b"
    assert reranked[0]["rerank_score"] > 0.95
    assert reranked[1]["id"] == "c"  # expired penalty keeps it below active regulation
    assert reranked[2]["id"] == "a"


def test_rerank_hits_falls_back_cleanly_on_error(monkeypatch):
    class _BrokenReranker:
        def predict(self, _pairs):
            raise RuntimeError("model error")

    monkeypatch.setattr(retrieve, "ENABLE_RERANKER", True)
    monkeypatch.setattr(retrieve, "_reranker", _BrokenReranker())

    candidates = [
        {"id": "first", "text": "one", "expired": False, "score": 0.5},
        {"id": "second", "text": "two", "expired": False, "score": 0.2},
    ]
    out = retrieve._rerank_hits("query", candidates)
    assert [c["id"] for c in out] == ["first", "second"]

