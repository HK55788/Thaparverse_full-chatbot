from rag import answer, cache, intent


def test_intent_keyword_fast_path():
    assert intent.classify("How do I get a bonafide certificate?") == ("ADMINISTRATION", 1.0)
    assert intent.classify("Can I change my open elective?") == ("ELECTIVES", 1.0)
    assert intent.classify("Is 75% attendance mandatory?") == ("ATTENDANCE", 1.0)
    assert intent.classify("How do I apply for re-evaluation?") == ("EXAMINATIONS", 1.0)
    assert intent.classify("What is the hostel retention fee?") == ("HOSTEL", 1.0)
    assert intent.classify("What is the tuition refund policy?") == ("FEES", 1.0)
    assert intent.classify("How does internship registration work?") == ("PLACEMENTS", 1.0)


def test_intent_embedding_fallback_and_general_threshold(monkeypatch):
    fake_centroids = {
        "LEAVE": [[1.0, 0.0]],
        "CAMPUS": [[0.0, 1.0]],
    }
    monkeypatch.setattr(intent, "_centroids", fake_centroids)

    monkeypatch.setattr(intent, "embed_text", lambda _q: [0.9, 0.1])
    cat, conf = intent.classify("need to go home for four days")
    assert cat == "LEAVE"
    assert conf == 0.9

    monkeypatch.setattr(intent, "embed_text", lambda _q: [0.1, 0.1])
    cat, conf = intent.classify("who wins the world cup")
    assert cat == "GENERAL"
    assert conf == 0.1


def test_build_context_includes_section_date_and_expired_flag():
    ctx = answer.build_context([
        {
            "title": "Hostel Notice",
            "section": "Retention Rules",
            "effective_date": "2025-07-01",
            "expired": True,
            "text": "Submit the form before July 15.",
        }
    ])

    assert "[S1] Hostel Notice > Retention Rules (dated 2025-07-01)" in ctx
    assert "[EXPIRED" in ctx
    assert "Submit the form before July 15." in ctx


def test_generate_without_api_key_returns_retrieved_sources(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    result = answer.generate(
        "What is the minimum attendance?",
        [{"title": "Attendance Policy", "text": "Minimum attendance is 75%."}],
    )

    assert result["grounded"] is False
    assert result["model"] is None
    assert "No GEMINI_API_KEY set" in result["text"]
    assert "Minimum attendance is 75%." in result["text"]


def test_generate_guard_3_checks_citations(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    hits = [{"title": "Attendance Policy", "text": "Minimum attendance is 75%."}]

    monkeypatch.setattr(
        answer, "_call_gemini", lambda _p: ("ANSWER\nMinimum attendance is 75% [S1].", "gemini-x")
    )
    cited = answer.generate("attendance?", hits)
    assert cited["grounded"] is True
    assert cited["model"] == "gemini-x"
    assert "could not be traced" not in cited["text"]

    monkeypatch.setattr(
        answer, "_call_gemini", lambda _p: ("ANSWER\nMinimum attendance is 75%.", "gemini-x")
    )
    uncited = answer.generate("attendance?", hits)
    assert uncited["grounded"] is False
    assert "could not be traced to a specific line" in uncited["text"]

    monkeypatch.setattr(answer, "_call_gemini", lambda _p: ("Rate limited right now.", None))
    outage = answer.generate("attendance?", hits)
    assert outage["grounded"] is False
    assert outage["model"] is None
    assert "could not be traced" not in outage["text"]


def test_retry_and_rate_limit_classification():
    assert answer._is_rate_limit(RuntimeError("429 ResourceExhausted")) is True
    assert answer._is_rate_limit(RuntimeError("quota exceeded")) is True
    assert answer._is_rate_limit(RuntimeError("404 model not found")) is False

    assert answer._should_try_next_model(RuntimeError("404 not found")) is True
    assert answer._should_try_next_model(RuntimeError("429 quota exceeded")) is True
    assert answer._should_try_next_model(RuntimeError("503 service unavailable")) is True
    assert answer._should_try_next_model(RuntimeError("401 invalid API key")) is False
    assert answer._should_try_next_model(RuntimeError("403 permission denied")) is False


def test_contextualize_query_expands_followups_only():
    history = [
        {"role": "user", "text": "What is the hostel retention process?"},
        {"role": "assistant", "text": "Pay the retention fee on Webkiosk."},
    ]

    assert answer.contextualize_query("What is the deadline for that?", history) == (
        "What is the hostel retention process? — What is the deadline for that?"
    )
    assert answer.contextualize_query("And what about PG students?", history) == (
        "What is the hostel retention process? — And what about PG students?"
    )
    # Full standalone question without pronouns/follow-up starter stays untouched.
    standalone = "What is the minimum attendance percentage required for B.Tech exams?"
    assert answer.contextualize_query(standalone, history) == standalone
    assert answer.contextualize_query("What is the deadline for that?", []) == (
        "What is the deadline for that?"
    )


def test_response_cache_ttl_lru_and_corpus_invalidation(tmp_path):
    c = cache.ResponseCache(ttl_seconds=60, max_entries=2)
    c.set("k1", {"answer": "one"})
    c.set("k2", {"answer": "two"})
    assert c.get("k1") == {"answer": "one"}  # refreshes k1 as most recent
    c.set("k3", {"answer": "three"})  # evicts k2
    assert c.get("k2") is None
    assert c.get("k1") == {"answer": "one"}
    assert c.get("k3") == {"answer": "three"}

    # Defensive copy: mutating returned dict does not corrupt cached entry.
    got = c.get("k1")
    got["answer"] = "mutated"
    assert c.get("k1")["answer"] == "one"

    corpus_file = tmp_path / "corpus.json"
    corpus_file.write_text("[]", encoding="utf-8")
    sig1 = cache.corpus_signature(corpus_file)
    corpus_file.write_text('[{"id": "1"}]', encoding="utf-8")
    sig2 = cache.corpus_signature(corpus_file)
    assert sig1 != sig2

