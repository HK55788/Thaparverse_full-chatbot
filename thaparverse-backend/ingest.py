"""
ingest.py
---------
The one command you run whenever you add or update a college document:

    python ingest.py

It walks data/documents/, extracts text, chunks it, attaches metadata from
data/documents/manifest.json, folds in the hand-written FAQs, and rebuilds the
'college_docs' vector collection.

Add a new PDF in three steps:
  1. Drop the file into data/documents/
  2. Add an entry describing it to data/documents/manifest.json
  3. python ingest.py

A file with no manifest entry still gets indexed (so you can test quickly),
but WITHOUT a date it can't be prioritised over older documents and its
citation will be vague — so add the entry before you rely on it.
"""

from __future__ import annotations

import json
import sys

from config import DOCUMENTS_DIR, FAQ_PATH
from rag.chunk import chunk_pages
from rag.extract import extract
from rag.index import build

DOCS_DIR = DOCUMENTS_DIR
MANIFEST_PATH = DOCS_DIR / "manifest.json"
SUPPORTED = {".pdf", ".docx", ".txt", ".md", ".html", ".htm"}


def load_manifest() -> dict[str, dict]:
    if not MANIFEST_PATH.exists():
        return {}
    entries = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {e["file"]: e for e in entries}


def collect_document_chunks() -> list[dict]:
    manifest = load_manifest()
    chunks: list[dict] = []

    files = sorted(p for p in DOCS_DIR.iterdir()
                   if p.is_file() and p.suffix.lower() in SUPPORTED)
    if not files:
        print(f"No documents found in {DOCS_DIR}/ — add some PDFs there.")
        return chunks

    for path in files:
        entry = manifest.get(path.name)
        if entry is None:
            print(f"  ~ {path.name}: not in manifest.json, using defaults "
                  f"(no date = no recency ranking)")
            entry = {"title": path.stem.replace("_", " "), "doc_type": "document"}

        try:
            pages = extract(path)
        except Exception as exc:  # noqa: BLE001
            print(f"  !! {path.name}: extraction failed ({exc}) — skipping")
            continue

        doc_chunks = chunk_pages(pages)
        doc_id = entry.get("id") or path.stem.lower().replace(" ", "-")
        for c in doc_chunks:
            chunks.append({
                **c,
                "doc_id": doc_id,
                "title": entry.get("title", path.stem),
                "doc_type": entry.get("doc_type", "document"),
                "department": entry.get("department", ""),
                "effective_date": entry.get("effective_date", ""),
                "valid_until": entry.get("valid_until", ""),
                "authority": entry.get("authority", ""),
                "source_url": entry.get("source_url", ""),
                "source_file": path.name,
            })
        print(f"  + {path.name}: {len(pages)} pages -> {len(doc_chunks)} chunks")

    return chunks


def collect_faq_chunks(include_unverified: bool = False) -> list[dict]:
    """FAQs are the highest-value, lowest-effort content in the whole system.

    A lot of what students actually need ("who do I actually give the form to",
    "the portal calls it X but everyone calls it Y") is not written down in any
    PDF — it lives in seniors' heads. Writing those down as verified FAQ entries
    is how this project beats searching the college website.

    Which is exactly why the `verified` flag is enforced: an unverified FAQ is
    a rumour, and a rumour delivered with an official-looking citation is the
    one failure mode that would make this system worse than asking a friend.
    """
    if not FAQ_PATH.exists():
        return []

    faqs = json.loads(FAQ_PATH.read_text(encoding="utf-8"))
    chunks, skipped = [], 0
    for faq in faqs:
        if not faq.get("verified") and not include_unverified:
            skipped += 1
            continue
        chunks.append({
            "text": f"Question: {faq['question']}\nAnswer: {faq['answer']}",
            "section": faq["question"],
            "page": 1,
            "doc_id": faq["id"],
            "title": faq.get("title", "Verified Student FAQ"),
            "doc_type": "faq",
            "department": faq.get("department", ""),
            "effective_date": faq.get("verified_on", ""),
            "valid_until": faq.get("valid_until", ""),
            "authority": faq.get("source", ""),
            "source_url": faq.get("source_url", ""),
            "source_file": "faqs.json",
        })

    if skipped:
        print(f"  ~ skipped {skipped} unverified FAQ(s). Confirm them with the "
              f"relevant office, set \"verified\": true, and re-run.")
    print(f"  + faqs.json: {len(chunks)} verified entries")
    return chunks


def main() -> None:
    include_unverified = "--include-unverified" in sys.argv
    print("Ingesting college documents...")

    chunks = collect_document_chunks() + collect_faq_chunks(include_unverified)
    if not chunks:
        print("\nNothing to index. Add documents to data/documents/ or verified "
              "FAQs to data/faqs/faqs.json, then re-run.")
        return

    print(f"\nEmbedding {len(chunks)} chunks (first run downloads the model)...")
    count = build(chunks)
    print(f"\nDone. {count} chunks indexed into 'college_docs'.")
    print("Start the API with:  uvicorn main:app --reload --port 8000")


if __name__ == "__main__":
    main()
