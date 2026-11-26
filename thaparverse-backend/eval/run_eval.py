"""
eval/run_eval.py
----------------
Measure whether the assistant is actually working, instead of guessing from a
handful of demo questions.

    python eval/run_eval.py            # retrieval only, no API key needed
    python eval/run_eval.py --answers  # also calls the LLM (costs quota, slower)

WHY this exists, beyond the marks: RAG systems fail silently. A change to
chunk size or the similarity threshold can improve three questions and quietly
break five, and you will not notice by clicking around. A fixed question set
turns "feels better" into a number you can compare across changes.

THREE METRICS, matching your proposal's evaluation criteria:

  Recall@k      Did the right document make it into the top k retrieved
                chunks? This is the CEILING on your answer quality — the LLM
                cannot cite a passage that retrieval never handed it. If this
                is low, fixing the prompt is wasted effort; fix retrieval.

  Refusal correctness
                On questions we KNOW aren't covered (marked expect_refusal),
                does it correctly say "I don't know"? A system that answers
                everything scores 100% here by cheating, so measure it
                alongside recall — you want both high, and the tension between
                them is exactly what MIN_SIMILARITY tunes.

  Latency       p50 and p95 in ms, against the <= 3s target.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag import intent, retrieve  # noqa: E402

QUESTIONS_PATH = Path(__file__).parent / "questions.json"
K = 5


def run(with_answers: bool = False) -> None:
    cases = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    if not retrieve.is_ready():
        print("Index is empty. Run `python ingest.py` first.")
        return

    hits_at_k, refusal_correct, refusal_total = 0, 0, 0
    scored_total, latencies, rows = 0, [], []

    for case in cases:
        started = time.perf_counter()
        result = retrieve.retrieve(case["question"], k=K)
        predicted_intent, _ = intent.classify(case["question"])

        if with_answers and result["confidence"] != "none":
            from rag import answer
            answer.generate(case["question"], result["hits"])
        latencies.append((time.perf_counter() - started) * 1000)

        # Mirror the two refusal guards in /ask exactly. If this drifts from
        # main.py the eval stops measuring the system you actually ship — which
        # is worse than having no eval, because the numbers look authoritative.
        out_of_scope = predicted_intent == "GENERAL" and result["confidence"] != "high"
        refused = out_of_scope or result["confidence"] in {"none", "empty_index"}

        if case.get("expect_refusal"):
            refusal_total += 1
            ok = refused
            refusal_correct += ok
            outcome = "REFUSED (correct)" if ok else "ANSWERED (should have refused)"
        else:
            scored_total += 1
            # A case passes if any expected doc_id appears in the top k, or —
            # for corpora still being assembled — if every expected keyword
            # shows up somewhere in the retrieved text.
            doc_ids = {h.get("doc_id", "") for h in result["hits"]}
            blob = " ".join(h["text"] for h in result["hits"]).lower()
            ok = bool(set(case.get("expect_doc_ids", [])) & doc_ids) or (
                bool(case.get("expect_keywords"))
                and all(kw.lower() in blob for kw in case["expect_keywords"])
            )
            hits_at_k += ok
            outcome = "HIT" if ok else "MISS"

        intent_ok = "" if not case.get("expect_intent") else (
            "ok" if predicted_intent == case["expect_intent"]
            else f"got {predicted_intent}")
        rows.append((case["question"][:52], outcome, result["top_similarity"], intent_ok))

    print(f"\n{'question':<54}{'outcome':<32}{'sim':<7}intent")
    print("-" * 104)
    for q, outcome, sim, intent_note in rows:
        print(f"{q:<54}{outcome:<32}{sim:<7}{intent_note}")

    print("\n" + "=" * 60)
    if scored_total:
        print(f"Recall@{K}            {hits_at_k}/{scored_total}  "
              f"({100 * hits_at_k / scored_total:.0f}%)")
    if refusal_total:
        print(f"Refusal correctness  {refusal_correct}/{refusal_total}  "
              f"({100 * refusal_correct / refusal_total:.0f}%)")
    if latencies:
        p95 = sorted(latencies)[max(0, int(len(latencies) * 0.95) - 1)]
        print(f"Latency p50          {statistics.median(latencies):.0f} ms")
        print(f"Latency p95          {p95:.0f} ms   (target: under 3000 ms)")
    print("=" * 60)
    print("\nA MISS means retrieval never surfaced the right passage — check that the")
    print("document is indexed and try lowering chunk size in rag/chunk.py.")
    print("A wrong REFUSAL means MIN_SIMILARITY in rag/retrieve.py is set too high.\n")


if __name__ == "__main__":
    run(with_answers="--answers" in sys.argv)
