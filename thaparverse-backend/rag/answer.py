"""
rag/answer.py
-------------
Step 5: turn retrieved passages into an answer the student can act on.

Two jobs, and the second matters more than the first:

  A. Ask the LLM to write the answer using ONLY the passages we retrieved.
  B. Make it structurally impossible for a confident wrong answer to reach
     the student.

For (B) we use three independent guards, because prompt instructions alone
are NOT a safety mechanism — models ignore them under pressure:

  Guard 1 (in main.py): if retrieval confidence is 'none', we never call the
          LLM at all. No context, no answer, no chance to hallucinate.
  Guard 2 (prompt): numbered sources and a mandatory [S1]-style citation on
          every factual claim. Citing forces the model to point at a passage.
  Guard 3 (post-check): we verify the returned text actually contains a
          citation marker. An answer with zero citations means the model wrote
          from its own memory of some other college's rules — we downgrade it
          and warn the student rather than displaying it as verified.

Guard 3 is the one people skip, and it's the one that catches real failures.
"""

from __future__ import annotations

import os
import re
import time

# Per-attempt and whole-chain time limits, in seconds.
PER_CALL_TIMEOUT_S = 10
TOTAL_BUDGET_S = 35

# Gemini retires model names often (see CLAUDE.md, Known issue #1). Rather
# than hardcoding one name and getting a 404 every few weeks, we try a list
# in order and remember the first that works for the rest of the process.
# When ALL of these die, run `python list_models.py` and add the new name here.
# Prefer fast, low-latency flash-lite / flash models first so responses stay
# under the 3s target and avoid overloaded preview models.
MODEL_CANDIDATES = [
    "gemini-flash-lite-latest",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "gemini-flash-latest",
]

_working_model: str | None = None

SYSTEM_PROMPT = """You are the official student assistant for Thapar Institute
of Engineering & Technology. Students ask you about academics, exams, leave,
hostel, fees and administrative procedures.

ABSOLUTE RULES — these override everything else:
1. Answer ONLY from the numbered SOURCES below. Never use general knowledge
   about how other colleges work. Procedures differ between institutions and a
   plausible-sounding wrong answer is worse than no answer.
2. Cite every factual claim inline with its source marker, like [S1] or [S2].
3. If the sources do not fully answer the question, say exactly what IS covered
   and what is NOT. Do not fill the gap with assumptions.
4. Never invent deadlines, dates, fee amounts, room numbers, email addresses or
   names. If a specific value is not in the sources, say it is not stated.
5. If a source is marked EXPIRED or is old, say the student should confirm the
   current deadline from the latest notice.

FORMAT your reply as:

ANSWER
<two or three sentences, plain language, no jargon>

STEPS
<numbered steps, only if the sources describe a procedure — otherwise omit
this whole section>

DEADLINE
<only if a date appears in the sources — otherwise omit this whole section>

NOTE
<only if something is unclear, expired, or partially covered — otherwise omit>

Write like a helpful senior explaining it to a junior: direct, warm, concise.
Do not repeat the question back. Do not add a sources list — the interface
shows sources separately."""


_FOLLOWUP_STARTERS = re.compile(
    r"^\s*(?:and\b|also\b|what about\b|how about\b|what if\b|when is\b|when does\b|"
    r"where is\b|where do\b|who\b|is it\b|does it\b|can i\b|can we\b|why\b)",
    re.IGNORECASE,
)
_ANAPHORA_RE = re.compile(
    r"\b(?:it|its|that|this|those|these|they|them|their|same|above)\b",
    re.IGNORECASE,
)


def contextualize_query(question: str, history: list[dict] | None) -> str:
    """Attach the recent user topic when a message looks like a follow-up.

    WHY heuristic instead of an extra LLM rewrite call: on Gemini's free tier
    (5 RPM/model), doubling LLM calls halves effective quota and adds ~10s of
    latency. Combining the prior user question with short/anaphoric follow-ups
    gives both dense retrieval and BM25 the missing topic in <1 ms.
    """
    if not history:
        return question
    prior_users = [
        t["text"].strip()
        for t in history
        if t.get("role") == "user" and (t.get("text") or "").strip()
    ]
    if not prior_users:
        return question

    words = question.split()
    looks_like_followup = (
        bool(_FOLLOWUP_STARTERS.search(question))
        or bool(_ANAPHORA_RE.search(question))
        or len(words) <= 5
    )
    if not looks_like_followup:
        return question

    last_topic = prior_users[-1]
    if last_topic.lower() == question.strip().lower():
        return question
    combined = f"{last_topic} — {question}"
    return combined[:400]


def format_history(history: list[dict] | None, max_turns: int = 4) -> str:
    """Format the most recent conversation turns for LLM grounding context."""
    if not history:
        return ""
    lines = []
    for turn in history[-max_turns:]:
        text = (turn.get("text") or "").strip()
        if not text:
            continue
        speaker = "Student" if turn.get("role") == "user" else "Assistant"
        lines.append(f"{speaker}: {text[:300]}")
    return "\n".join(lines)


def build_context(hits: list[dict]) -> str:
    """Format the retrieved passages as numbered sources for the prompt."""
    blocks = []
    for i, h in enumerate(hits, start=1):
        label = h.get("title", "Untitled")
        if h.get("section"):
            label += f" > {h['section']}"
        if h.get("effective_date"):
            label += f" (dated {h['effective_date']})"
        if h.get("expired"):
            label += " [EXPIRED — validity date has passed]"
        blocks.append(f"[S{i}] {label}\n{h['text']}")
    return "\n\n".join(blocks)


def generate(
    question: str,
    hits: list[dict],
    history: list[dict] | None = None,
) -> dict:
    """Returns {"text": str, "grounded": bool, "model": str|None}."""
    context = build_context(hits)
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        # Lets you develop and evaluate the whole retrieval half with no API key.
        return {
            "text": "[No GEMINI_API_KEY set. Retrieved sources:]\n\n" + context,
            "grounded": False,
            "model": None,
        }

    history_block = format_history(history)
    history_section = (
        f"\n\nRECENT CONVERSATION (for resolving pronouns only — still answer "
        f"strictly from SOURCES):\n{history_block}"
        if history_block
        else ""
    )
    prompt = (
        f"{SYSTEM_PROMPT}\n\nSOURCES\n{context}{history_section}\n\n"
        f"STUDENT QUESTION: {question}"
    )
    text, model_used = _call_gemini(prompt)

    # --- Guard 3: did it actually cite anything? -------------------------
    grounded = bool(re.search(r"\[S\d+\]", text))
    # model is None means the LLM never answered — the text is our own error
    # message, so warning that it "could not be traced to a document" is just
    # confusing noise on top of an outage.
    if not grounded and hits and model_used is not None:
        text += ("\n\nNOTE\nThis answer could not be traced to a specific line in "
                 "the official documents. Please verify it against the sources listed "
                 "below before acting on it.")

    return {"text": text.strip(), "grounded": grounded, "model": model_used}


def generate_text(prompt: str) -> tuple[str, str | None]:
    """Generate arbitrary application-scoped text using the shared fallback.

    The caller owns the prompt and grounding policy. This keeps campus chat
    on the same model fallback, timeout, and quota behavior as /ask without
    forcing it to use the document assistant's prompt or response format.
    """
    if not os.getenv("GEMINI_API_KEY"):
        return "[No GEMINI_API_KEY set]", None
    return _call_gemini(prompt)


def _call_gemini(prompt: str) -> tuple[str, str | None]:
    """Try each candidate model until one answers, under a hard time budget.

    WHY the budget: the Google SDK retries a 429 internally with exponential
    backoff, so a single rate-limited call can block for ~40 seconds. Four of
    those in a fallback chain froze the endpoint for over two minutes during
    testing. A student staring at a spinner will assume the site is broken, and
    your proposal commits to answering in under 3 seconds — so we cap each
    attempt AND the chain as a whole, and fail fast with a useful message.
    """
    global _working_model
    import google.generativeai as genai
    from google.api_core import retry as gretry

    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
    order = ([_working_model] if _working_model else []) + [
        m for m in MODEL_CANDIDATES if m != _working_model
    ]

    # retry=Never means "don't sleep-and-retry inside the SDK" — we do our own
    # fallback across model names instead, which is faster and more useful.
    options = {"timeout": PER_CALL_TIMEOUT_S,
               "retry": gretry.Retry(predicate=lambda _exc: False)}

    deadline = time.monotonic() + TOTAL_BUDGET_S
    last_error, rate_limited = None, False

    for name in order:
        if time.monotonic() > deadline:
            break
        try:
            response = genai.GenerativeModel(name).generate_content(
                prompt, request_options=options)
            _working_model = name
            return response.text, name
        except Exception as exc:  # noqa: BLE001 - we want to try the next name
            last_error = exc
            if _working_model == name:
                # Drop a failing cached model (429, 503 high demand, 404, or
                # timeout) so later requests don't keep paying its failure first.
                _working_model = None
            if _is_rate_limit(exc):
                rate_limited = True
            if not _should_try_next_model(exc):
                break

    if rate_limited:
        return ("I'm being rate-limited by the answer service right now (the free "
                "Gemini tier allows only a few requests per minute, per model). "
                "The official sources for your question are listed below — please "
                "try again in a minute for the written answer."), None

    return (f"The answer service is unavailable right now ({last_error}). "
            "Run `python list_models.py` to see which model names your key can "
            "use, then update MODEL_CANDIDATES in rag/answer.py."), None


def _is_rate_limit(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        token in msg
        for token in ("429", "quota", "resource_exhausted", "rate limit")
    )


def _should_try_next_model(exc: Exception) -> bool:
    """Decide whether a DIFFERENT model name might succeed where this one failed.

    Two failure classes are worth retrying, and the second is counter-intuitive:

      404 / "no longer available"  the name is retired. Obvious retry.

      429 / quota exceeded         on Gemini's free tier each model has its OWN
                                   quota bucket - the error literally says
                                   "limit: 5, model: gemini-3.6-flash". We
                                   confirmed this by probing: gemini-flash-latest
                                   returned 429 while gemini-3.6-flash answered
                                   instantly on the same key in the same second.
                                   So a 429 is a reason to try the NEXT model,
                                   not to give up.

    An auth failure (401/403, bad key, API not enabled) is different: it fails
    identically on every model, so we stop immediately rather than burning four
    slow calls to learn the same thing four times.
    """
    msg = str(exc).lower()
    if any(k in msg for k in ("api key", "permission", "401", "403", "unauthenticated")):
        return False
    return any(k in msg for k in (
        "not found", "404", "is not supported", "no longer available",
        "deprecated", "429", "quota", "rate limit", "resource_exhausted",
        # 503: that specific model is overloaded right now. Another one may
        # well be free, so this is a retry-with-a-different-name case too.
        "503", "504", "deadline exceeded", "timed out", "timeout",
        "overloaded", "unavailable", "high demand",
    ))
