"""
rag/extract.py
--------------
Step 1 of the pipeline: turn a file on disk into clean text.

WHY this is its own module: every downstream stage (chunking, embedding,
retrieval) assumes it's working with clean prose. Garbage in here — page
numbers glued to sentences, words split across line breaks — quietly wrecks
retrieval quality later in a way that's very hard to debug. Fix it once, here.

Returns a list of pages so we can cite "page 4" in the final answer. For
formats without real pages (docx, txt) we emit a single synthetic page.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path


def extract(path: str | Path) -> list[dict]:
    """Dispatch on file type. Returns [{"page": 1, "text": "..."}, ...]."""
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        pages = _from_pdf(path)
    elif suffix == ".docx":
        pages = _from_docx(path)
    elif suffix in {".txt", ".md"}:
        pages = _from_text(path)
    elif suffix in {".html", ".htm"}:
        pages = _from_html(path)
    else:
        raise ValueError(f"Unsupported file type: {suffix} ({path.name})")

    pages = _strip_repeating_lines(pages)
    return [{"page": p["page"], "text": _clean(p["text"])} for p in pages if p["text"].strip()]


def _from_pdf(path: Path) -> list[dict]:
    # PyMuPDF is the most accurate of the free extractors
    # for the kind of multi-column, table-heavy PDFs colleges publish.
    import pymupdf as fitz

    doc = fitz.open(path)
    pages = [{"page": i + 1, "text": page.get_text("text")} for i, page in enumerate(doc)]
    doc.close()

    # A scanned notice (a photo of a page) extracts as ~nothing. Warn loudly
    # rather than silently indexing an empty document — this is a very common
    # failure with college circulars, which are often scans of signed paper.
    chars = sum(len(p["text"].strip()) for p in pages)
    if chars < 200 * max(1, len(pages) // 10):
        print(f"  !! {path.name}: almost no extractable text ({chars} chars).")
        print("     This is probably a SCANNED pdf and needs OCR before it's useful.")
    return pages


def _from_docx(path: Path) -> list[dict]:
    import docx

    d = docx.Document(str(path))
    parts = [p.text for p in d.paragraphs]

    # Tables carry a lot of the real content in college documents (fee
    # structures, credit tables, deadline grids). Flatten them into pipe-
    # separated rows so the text stays searchable.
    for table in d.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))

    return [{"page": 1, "text": "\n".join(parts)}]


def _from_text(path: Path) -> list[dict]:
    return [{"page": 1, "text": path.read_text(encoding="utf-8", errors="replace")}]


def _from_html(path: Path) -> list[dict]:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="replace"), "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    return [{"page": 1, "text": soup.get_text("\n")}]


def _strip_repeating_lines(pages: list[dict]) -> list[dict]:
    """Remove running headers/footers ("Thapar Institute of Engineering &
    Technology", "Page 3 of 27") that appear on nearly every page.

    WHY: these repeat hundreds of times across the corpus. Left in, they make
    every chunk look slightly similar to every other chunk, which flattens the
    embedding space and hurts ranking. They also waste tokens in the LLM prompt.
    """
    if len(pages) < 4:
        return pages

    counts = Counter()
    for p in pages:
        for line in {ln.strip() for ln in p["text"].splitlines() if 3 < len(ln.strip()) < 90}:
            counts[line] += 1

    threshold = max(3, int(len(pages) * 0.6))
    boilerplate = {line for line, n in counts.items() if n >= threshold}
    if not boilerplate:
        return pages

    cleaned = []
    for p in pages:
        kept = [ln for ln in p["text"].splitlines() if ln.strip() not in boilerplate]
        cleaned.append({"page": p["page"], "text": "\n".join(kept)})
    return cleaned


# Page-number-only lines, e.g. "12" or "- 12 -" or "Page 12 of 40"
_PAGE_NUM = re.compile(r"^\s*(?:page\s+)?[-–\s]*\d+\s*(?:of\s+\d+)?[-–\s]*$", re.I)


def _clean(text: str) -> str:
    # Re-join words hyphenated across a line break: "regis-\ntration" -> "registration"
    text = re.sub(r"(\w)-\n\s*(\w)", r"\1\2", text)
    # Normalise the various unicode dashes/quotes PDFs love, so keyword search matches.
    text = text.translate(str.maketrans({"‘": "'", "’": "'", "“": '"',
                                         "”": '"', "–": "-", "—": "-",
                                         " ": " "}))
    lines = [ln.rstrip() for ln in text.splitlines()]
    lines = [ln for ln in lines if not _PAGE_NUM.match(ln)]
    text = "\n".join(lines)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
