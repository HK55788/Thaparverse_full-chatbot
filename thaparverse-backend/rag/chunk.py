"""
rag/chunk.py
------------
Step 2: split a document into retrievable pieces.

WHY chunking decides your accuracy more than your embedding model does:

  - Chunk too BIG (a whole 40-page regulation) and the vector becomes an
    average of forty unrelated topics. It matches everything weakly and
    nothing strongly.
  - Chunk too SMALL (one sentence) and you lose the context that makes the
    sentence meaningful — "It must be submitted within 7 days" is useless
    without knowing what "it" is.

The sweet spot for regulations is ONE PROCEDURE PER CHUNK. College documents
hand you that structure for free: they're already numbered ("4.2 Elective
Change"). So we split on headings FIRST and only fall back to fixed-size
windows for sections that are too long.

That's also what makes a citation like "Academic Regulations 2026, Section 4.2"
possible — we know which section a chunk came from because we split on it.
"""

from __future__ import annotations

import re

# Roughly 220 words ~= 300 tokens. Small enough to stay on-topic, big enough
# to contain a full procedure. Tune this if answers feel truncated.
TARGET_WORDS = 220
OVERLAP_WORDS = 50   # carried between windows so a procedure split across a
                     # boundary still appears whole in at least one chunk
MIN_CHUNK_WORDS = 25  # below this it's a stray heading, not useful content

_HEADING_PATTERNS = [
    # 4.2  Elective Change      /  4.2.1 Eligibility
    re.compile(r"^\s*(\d+(?:\.\d+){0,3})[.)]?\s+([A-Z][^\n]{2,90})$"),
    # SECTION 4 / CHAPTER II / ANNEXURE A / APPENDIX 1
    re.compile(r"^\s*((?:SECTION|Section|CHAPTER|Chapter|ANNEXURE|Annexure|APPENDIX|Appendix|CLAUSE|Clause)\s+[\dIVXA-Za-z.]+)[:.\s-]*(.{0,90})$"),
    # ALL CAPS TITLE LINE
    re.compile(r"^\s*()([A-Z][A-Z0-9 &(),.'/-]{6,80})\s*$"),
]


# Numbered *reference list* entries look exactly like numbered headings:
#   "4  Pandey, I. M., Financial management, Vikas Publishing, 2015"
# Found this in the real course-scheme PDF — every syllabus page ends with a
# numbered bibliography, so a third of the detected "sections" were book
# citations, and chunks got labelled with a textbook name instead of the
# course they belonged to. Citations are recognisable by author initials
# ("I. M.,"), a publication year, or simply having several commas.
_CITATION_SIGNS = [
    # "Pandey, I. M.," - author surname followed by initials
    re.compile(r"[A-Z]\.\s*[A-Z]?\.?\s*,"),
    # a publication year
    re.compile(r"(?:19|20)\d{2}"),
    # publisher names, which are distinctive enough not to need boundaries
    re.compile(
        r"(Press|Publishing|Publication|Wiley|Springer|McGraw|"
        r"Pearson|Elsevier|Prentice|Cengage|Oxford Univ)",
        re.I,
    ),
]


def _looks_like_citation(title: str) -> bool:
    if title.count(",") >= 2:
        return True
    return any(p.search(title) for p in _CITATION_SIGNS)


def _looks_like_title(title: str) -> bool:
    """Title Case / ALL CAPS reads as a heading; sentence case reads as prose."""
    words = title.split()
    if len(words) <= 3 or title.isupper():
        return True
    capitalised = sum(1 for w in words if w[:1].isupper())
    return capitalised / len(words) >= 0.5


def _heading(line: str) -> str | None:
    """Return a normalised heading string if this line looks like a heading."""
    stripped = line.strip()
    if not stripped or len(stripped) > 100:
        return None
    # A line ending in a full stop is almost always prose, not a heading.
    if stripped.endswith("."):
        return None
    for pattern in _HEADING_PATTERNS:
        m = pattern.match(stripped)
        if m:
            number, title = m.group(1).strip(), m.group(2).strip()
            # Real headings are short and name a topic. Anything long or
            # comma-heavy is a sentence or a citation that happens to start
            # with a number.
            if len(title.split()) > 10 or _looks_like_citation(title):
                return None
            # Course-outcome lists ("3. Understand the nature of secure
            # software development") are numbered sentences, not headings.
            # Headings are Title Case or ALL CAPS; sentences are not.
            if not _looks_like_title(title):
                return None
            return f"{number} {title}".strip() if number else title
    return None


def chunk_pages(pages: list[dict]) -> list[dict]:
    """pages -> [{"text", "section", "page"}]

    We flatten the pages into one line stream (so a section spanning a page
    break stays intact) while remembering which page each line came from,
    then re-attach the starting page number to each chunk for citation.
    """
    stream: list[tuple[str, int]] = []
    for p in pages:
        for line in p["text"].splitlines():
            stream.append((line, p["page"]))

    # --- pass 1: cut the line stream into sections at heading boundaries ---
    sections: list[dict] = []
    current = {"heading": "", "lines": []}
    for line, page in stream:
        h = _heading(line)
        if h:
            if current["lines"]:
                sections.append(current)
            current = {"heading": h, "lines": []}
        else:
            current["lines"].append((line, page))
    if current["lines"]:
        sections.append(current)

    # --- pass 2: window any section that's still too long ---
    chunks: list[dict] = []
    for sec in sections:
        text = "\n".join(ln for ln, _ in sec["lines"]).strip()
        if not text:
            continue
        start_page = sec["lines"][0][1]
        words = text.split()

        if len(words) <= TARGET_WORDS * 1.5:
            chunks.append({"text": text, "section": sec["heading"], "page": start_page})
            continue

        step = TARGET_WORDS - OVERLAP_WORDS
        for i in range(0, len(words), step):
            window = words[i:i + TARGET_WORDS]
            if len(window) < MIN_CHUNK_WORDS and chunks:
                break  # trailing scrap — it's already covered by the overlap
            # Approximate the page by how far through the section we are.
            frac = i / max(1, len(words))
            page_idx = min(len(sec["lines"]) - 1, int(frac * len(sec["lines"])))
            chunks.append({
                "text": " ".join(window),
                "section": sec["heading"],
                "page": sec["lines"][page_idx][1],
            })

    return [c for c in chunks if len(c["text"].split()) >= MIN_CHUNK_WORDS]
