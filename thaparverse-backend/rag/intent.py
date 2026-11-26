"""
rag/intent.py
-------------
Classify what the student is actually asking about.

WHY bother, when retrieval already works? Two concrete uses:

  1. ESCALATION. When we can't answer, "contact the Academic Section" is only
     possible if we know the question was academic. This is the single most
     valuable thing intent gives us — it turns a dead end into a useful answer.
  2. DEBUGGING + ANALYTICS. Logging intents tells you which topics your
     knowledge base is thin on. That's your roadmap for which PDF to add next,
     and it's exactly the "Most Asked Topics" panel in the README's Phase 5.

METHOD: nearest-neighbour over example phrases, not a trained classifier.
We embed a handful of example student questions per category ONCE, then
classify by cosine similarity. No training data to label, no model to
fine-tune, and adding a category means adding three example strings. For a
14-class problem with no labelled dataset, this is the right amount of
machinery — a trained classifier here would be a worse answer, not a better one.

The keyword table runs first because some words are decisive on their own:
nothing except a bonafide certificate question contains "bonafide".
"""

from __future__ import annotations

import re

from embeddings import embed_text

EXAMPLES: dict[str, list[str]] = {
    "ELECTIVES": ["how do I choose my elective", "can I change my elective now",
                  "which open electives are offered", "elective eligibility and prerequisites"],
    "COURSE_REGISTRATION": [
        "how do I register for courses",
        "add drop deadline",
        "how many credits do I need this semester",
        "course registration portal steps",
    ],
    "EXAMINATIONS": ["when is the mid semester exam", "how do I apply for re-evaluation",
                     "supplementary exam procedure", "what happens if I have a backlog"],
    "ATTENDANCE": ["what is the minimum attendance requirement", "I am short on attendance",
                   "does medical leave count towards attendance", "attendance detained rules"],
    "LEAVE": ["how do I apply for leave", "I need to go home for four days what do I do",
              "medical leave procedure", "who approves my leave application"],
    "FEES": ["how do I pay my fees", "fee payment deadline and late fine",
             "fee refund policy", "how do I get a fee receipt"],
    "HOSTEL": ["hostel room allotment process", "hostel night out and late entry rules",
               "how do I change my hostel room", "mess menu and mess fee"],
    "SCHOLARSHIP": ["how do I apply for a scholarship", "merit scholarship eligibility",
                    "financial aid for students", "scholarship deadline"],
    "ADMINISTRATION": ["how do I get a bonafide certificate", "I lost my ID card",
                       "how do I request an official transcript", "where do I submit this form"],
    "ACADEMICS": ["what is the CGPA calculation", "branch change rules",
                  "minor degree requirements", "academic regulations for my batch",
                  "what courses are in the curriculum", "course scheme for my branch",
                  "what is the syllabus of this subject", "how many credits is this course"],
    "CLUBS": ["how do I join a club", "which societies are recruiting",
              "how do I book a venue for an event", "student chapter activities"],
    "PLACEMENTS": ["placement eligibility criteria", "internship registration process",
                   "how does the placement cell work", "cgpa cutoff for companies"],
    "FACULTY": ["who is the head of the department", "how do I contact a professor",
                "faculty advisor for my batch", "which faculty teaches this course"],
    "CAMPUS": ["where is the food court", "library timings",
               "what facilities are on campus", "how do I get to the sports ground"],
}

KEYWORDS: list[tuple[str, str]] = [
    (r"\bbonafide\b", "ADMINISTRATION"),
    (r"\btranscript|migration certificate|character certificate\b", "ADMINISTRATION"),
    (r"\bid card\b", "ADMINISTRATION"),
    (r"\belective\b", "ELECTIVES"),
    (r"\battendance|detain|75\s*%", "ATTENDANCE"),
    (r"\bleave\b|\bnight out\b|\bgate pass\b", "LEAVE"),
    (r"\bre-?evaluation|re-?checking|supplementary|backlog|makeup exam\b", "EXAMINATIONS"),
    (r"\bhostel|mess\b", "HOSTEL"),
    (r"\bscholarship|freeship|financial aid\b", "SCHOLARSHIP"),
    (r"\bfee|fees|tuition|refund\b", "FEES"),
    (r"\bplacement|internship|intern\b", "PLACEMENTS"),
    (r"\badd\s*/?\s*drop|course registration|credits?\b", "COURSE_REGISTRATION"),
]

MIN_CONFIDENCE = 0.35   # below this we don't pretend to know the topic
_centroids: dict[str, list[list[float]]] | None = None


def _load():
    global _centroids
    if _centroids is None:
        _centroids = {cat: [embed_text(x) for x in xs] for cat, xs in EXAMPLES.items()}


def classify(question: str) -> tuple[str, float]:
    """Returns (category, confidence 0..1)."""
    lowered = question.lower()
    for pattern, category in KEYWORDS:
        if re.search(pattern, lowered):
            return category, 1.0

    _load()
    qv = embed_text(question)
    best, best_score = "GENERAL", 0.0
    for category, vectors in _centroids.items():
        # embed_text returns unit vectors, so the dot product IS cosine similarity.
        score = max(sum(a * b for a, b in zip(qv, v)) for v in vectors)
        if score > best_score:
            best, best_score = category, score

    rounded = round(best_score, 3)
    return (best, rounded) if best_score >= MIN_CONFIDENCE else ("GENERAL", rounded)
