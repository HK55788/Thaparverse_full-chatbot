import json

from fastapi.testclient import TestClient

import main

client = TestClient(main.app)


class _FakeLocationCollection:
    def __init__(self, rows: list[dict]):
        self._rows = rows

    def count(self) -> int:
        return len(self._rows)

    def query(self, query_embeddings, n_results):
        sliced = self._rows[:n_results]
        return {
            "ids": [[r["id"] for r in sliced]],
            "documents": [[r["description"] for r in sliced]],
            "metadatas": [[
                {
                    "name": r["name"],
                    "type": r["type"],
                    "extra_json": json.dumps(r.get("extra", {})),
                }
                for r in sliced
            ]],
            "distances": [[r["distance"] for r in sliced]],
        }


def test_health_check():
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ThaparVerse AI backend is running"


def test_search_filters_out_weak_matches(monkeypatch):
    rows = [
        {
            "id": "food-court",
            "name": "Food Court",
            "type": "Shop",
            "description": "Maggi and noodles counter.",
            "extra": {"menu": ["Maggi"]},
            "distance": 0.65,
        },
        {
            "id": "sports-ground",
            "name": "Sports Ground",
            "type": "Ground",
            "description": "Football field.",
            "extra": {},
            "distance": 1.75,
        },
    ]
    monkeypatch.setattr(main, "embed_text", lambda _q: [0.1, 0.2])
    monkeypatch.setattr(main, "get_collection", lambda: _FakeLocationCollection(rows))

    resp = client.post("/search", json={"query": "where can I get maggi", "top_k": 3})
    assert resp.status_code == 200
    body = resp.json()
    assert body["matched"] is True
    assert len(body["results"]) == 1
    assert body["results"][0]["id"] == "food-court"
    assert body["results"][0]["extra"] == {"menu": ["Maggi"]}


def test_search_returns_empty_when_all_matches_exceed_threshold(monkeypatch):
    rows = [
        {
            "id": "food-court",
            "name": "Food Court",
            "type": "Shop",
            "description": "Maggi counter.",
            "extra": {},
            "distance": 1.82,
        }
    ]
    monkeypatch.setattr(main, "embed_text", lambda _q: [0.1, 0.2])
    monkeypatch.setattr(main, "get_collection", lambda: _FakeLocationCollection(rows))

    resp = client.post("/search", json={"query": "capital of australia"})
    assert resp.status_code == 200
    assert resp.json() == {
        "query": "capital of australia",
        "results": [],
        "matched": False,
    }

    # Caller can also supply a looser max_distance explicitly.
    relaxed = client.post(
        "/search", json={"query": "capital of australia", "max_distance": 1.9}
    )
    assert relaxed.status_code == 200
    assert relaxed.json()["matched"] is True
    assert len(relaxed.json()["results"]) == 1


def test_search_empty_index_returns_503(monkeypatch):
    monkeypatch.setattr(main, "embed_text", lambda _q: [0.1, 0.2])
    monkeypatch.setattr(main, "get_collection", lambda: _FakeLocationCollection([]))

    resp = client.post("/search", json={"query": "food court"})
    assert resp.status_code == 503


def test_chat_returns_answer_and_sources(monkeypatch):
    rows = [
        {
            "id": "saturnalia-2026",
            "name": "Saturnalia",
            "type": "Event",
            "description": "Annual cultural fest.",
            "extra": {},
            "distance": 0.4,
        }
    ]
    monkeypatch.setattr(main, "embed_text", lambda _q: [0.1, 0.2])
    monkeypatch.setattr(main, "get_collection", lambda: _FakeLocationCollection(rows))
    monkeypatch.setattr(
        main, "generate_answer", lambda q, ctx: f"Answer for {q} using {ctx}"
    )

    resp = client.post("/chat", json={"message": "what events are coming up"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["sources"] == ["Saturnalia"]
    assert "Saturnalia" in body["answer"]


def test_ask_refuses_out_of_scope_without_calling_llm(monkeypatch):
    called = False

    def _should_not_run(*_args, **_kwargs):
        nonlocal called
        called = True
        return {"text": "bad", "grounded": False, "model": None}

    monkeypatch.setattr(main._intent, "classify", lambda _q: ("GENERAL", 0.12))
    monkeypatch.setattr(
        main._retrieve,
        "retrieve",
        lambda _q, k=5: {
            "hits": [{"text": "irrelevant"}],
            "top_similarity": 0.42,
            "confidence": "low",
        },
    )
    monkeypatch.setattr(main._answer, "generate", _should_not_run)

    resp = client.post("/ask", json={"question": "Write me a python script to sort a list"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["confidence"] == "out_of_scope"
    assert body["grounded"] is False
    assert body["sources"] == []
    assert body["intent"] == "GENERAL"
    assert called is False


def test_ask_escalates_when_no_documents_match(monkeypatch):
    monkeypatch.setattr(main._intent, "classify", lambda _q: ("FEES", 1.0))
    monkeypatch.setattr(
        main._retrieve,
        "retrieve",
        lambda _q, k=5: {"hits": [], "top_similarity": 0.1, "confidence": "none"},
    )

    resp = client.post("/ask", json={"question": "Where is the fee challan?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["confidence"] == "none"
    assert body["grounded"] is False
    assert body["escalation"]["office"] == main._CONTACTS["FEES"]["office"]


def test_ask_grounded_answer_and_debug_payload(monkeypatch):
    hits = [
        {
            "id": "fee::0",
            "title": "Fee Structure Odd Semester 2026-27",
            "section": "Tuition Fee",
            "page": 2,
            "doc_type": "fee_schedule",
            "effective_date": "2026-07-01",
            "expired": False,
            "source_url": "https://thapar.edu/fees",
            "source_file": "fees.pdf",
            "similarity": 0.7812,
            "score": 0.033,
            "text": "Tuition fee for B.E. is listed in table 1.",
        }
    ]
    monkeypatch.setattr(main._intent, "classify", lambda _q: ("FEES", 1.0))
    monkeypatch.setattr(
        main._retrieve,
        "retrieve",
        lambda _q, k=5: {"hits": hits, "top_similarity": 0.781, "confidence": "high"},
    )
    monkeypatch.setattr(
        main._answer,
        "generate",
        lambda _q, _h, history=None: {
            "text": "ANSWER\nTuition fee is in table 1 [S1].",
            "grounded": True,
            "model": "gemini-2.5-flash-lite",
        },
    )

    resp = client.post("/ask", json={"question": "What is the odd sem fee?", "debug": True})
    assert resp.status_code == 200
    body = resp.json()
    assert body["confidence"] == "high"
    assert body["grounded"] is True
    assert body["intent"] == "FEES"
    assert len(body["sources"]) == 1
    assert body["sources"][0]["n"] == 1
    assert body["sources"][0]["similarity"] == 0.781
    assert body["debug"]["model"] == "gemini-2.5-flash-lite"
    assert body["debug"]["retrieved_chunks"][0]["id"] == "fee::0"


def test_ask_status_endpoint(monkeypatch):
    monkeypatch.setattr(main._retrieve, "is_ready", lambda: True)
    monkeypatch.setattr(main._retrieve, "_corpus", [{"id": "1"}, {"id": "2"}])
    ready = client.get("/ask/status")
    assert ready.status_code == 200
    assert ready.json() == {"index_ready": True, "chunks": 2, "hint": None}

    monkeypatch.setattr(main._retrieve, "is_ready", lambda: False)
    monkeypatch.setattr(main._retrieve, "_corpus", [])
    not_ready = client.get("/ask/status")
    assert not_ready.status_code == 200
    assert not_ready.json()["index_ready"] is False
    assert "ingest.py" in not_ready.json()["hint"]


def test_ask_caches_successful_answers_and_skips_outages(monkeypatch):
    calls = {"retrieve": 0, "generate": 0}
    hits = [
        {
            "id": "reg::1",
            "title": "TIET Academic Regulations",
            "section": "Attendance",
            "page": 5,
            "doc_type": "regulation",
            "effective_date": "2024-07-01",
            "expired": False,
            "source_url": "https://www.thapar.edu/upload/files/AcademicRegulations.pdf",
            "source_file": "AcademicRegulations.pdf",
            "similarity": 0.81,
            "score": 0.9,
            "text": "Minimum attendance is 75%.",
        }
    ]

    def _fake_retrieve(_q, k=5):
        calls["retrieve"] += 1
        return {"hits": hits, "top_similarity": 0.81, "confidence": "high"}

    def _fake_generate(_q, _h, history=None):
        calls["generate"] += 1
        return {
            "text": "ANSWER\nMinimum attendance is 75% [S1].",
            "grounded": True,
            "model": "gemini-2.5-flash-lite",
        }

    monkeypatch.setattr(main._intent, "classify", lambda _q: ("ATTENDANCE", 1.0))
    monkeypatch.setattr(main._retrieve, "retrieve", _fake_retrieve)
    monkeypatch.setattr(main._answer, "generate", _fake_generate)

    first = client.post("/ask", json={"question": "What is the minimum attendance?"})
    second = client.post("/ask", json={"question": "  what is the minimum attendance? "})
    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["cached"] is False
    assert second.json()["cached"] is True
    assert calls == {"retrieve": 1, "generate": 1}

    # Debug requests bypass cache so retrieval diagnostics stay fresh.
    dbg = client.post("/ask", json={"question": "What is the minimum attendance?", "debug": True})
    assert dbg.status_code == 200
    assert dbg.json()["cached"] is False
    assert calls["retrieve"] == 2


def test_ask_multi_turn_history_contextualizes_followup(monkeypatch):
    seen = {}

    def _fake_classify(q):
        seen["intent_query"] = q
        return ("HOSTEL", 1.0)

    def _fake_retrieve(q, k=5):
        seen["retrieve_query"] = q
        return {
            "hits": [
                {
                    "id": "hostel::1",
                    "title": "Hostel Retention Notice",
                    "section": "Deadline",
                    "page": 1,
                    "doc_type": "notice",
                    "effective_date": "2026-11-12",
                    "expired": False,
                    "source_url": "",
                    "source_file": "hostel.pdf",
                    "similarity": 0.77,
                    "score": 0.85,
                    "text": "Submit fee by December 10.",
                }
            ],
            "top_similarity": 0.77,
            "confidence": "high",
        }

    def _fake_generate(q, _h, history=None):
        seen["generate_question"] = q
        seen["history"] = history
        return {
            "text": "ANSWER\nThe deadline is December 10 [S1].",
            "grounded": True,
            "model": "gemini-2.5-flash-lite",
        }

    monkeypatch.setattr(main._intent, "classify", _fake_classify)
    monkeypatch.setattr(main._retrieve, "retrieve", _fake_retrieve)
    monkeypatch.setattr(main._answer, "generate", _fake_generate)

    resp = client.post(
        "/ask",
        json={
            "question": "What is the deadline for that?",
            "history": [
                {"role": "user", "text": "How does hostel retention work?"},
                {"role": "assistant", "text": "Apply via Webkiosk."},
            ],
        },
    )
    assert resp.status_code == 200
    assert "hostel retention" in seen["intent_query"].lower()
    assert "hostel retention" in seen["retrieve_query"].lower()
    assert seen["generate_question"] == "What is the deadline for that?"
    assert len(seen["history"]) == 2

