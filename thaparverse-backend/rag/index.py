"""
rag/index.py
------------
Step 3: embed the chunks and store them.

Two things get written:
  1. A ChromaDB collection 'college_docs'  -> for DENSE (semantic) search.
  2. chroma_db/corpus.json                 -> the same chunks as plain text,
                                              so retrieve.py can build a
                                              keyword (BM25) index at startup.

WHY a separate collection from 'campus_locations': the two answer different
questions and are graded differently. A location search wants the single
nearest building; a regulation search wants several supporting passages, with
recency and document authority mattering. Keeping them apart also means
rebuilding one never risks breaking the other — /search keeps working for
your teammate's 3D frontend no matter what you do here.
"""

from __future__ import annotations

import json

import chromadb

from config import DB_PATH
from embeddings import embed_text

COLLECTION_NAME = "college_docs"
CORPUS_PATH = DB_PATH / "corpus.json"


def get_client():
    return chromadb.PersistentClient(
        path=str(DB_PATH), settings=chromadb.Settings(anonymized_telemetry=False)
    )


def embedding_input(chunk: dict) -> str:
    """What we actually feed the embedding model.

    We prepend the document title and section heading to the chunk body. WHY:
    a chunk that reads "The request must be approved by the Head of Department"
    is nearly meaningless on its own, but "Academic Regulations 2026 > 4.2
    Elective Change > The request must be approved..." embeds close to a
    student asking "who approves an elective change?". This one line is the
    cheapest retrieval-quality win in the whole pipeline.
    """
    header = " > ".join(x for x in [chunk["title"], chunk.get("section", "")] if x)
    return f"{header}\n{chunk['text']}"


def build(chunks: list[dict], reset: bool = True) -> int:
    """Write chunks into Chroma + the BM25 sidecar. Returns the count stored."""
    client = get_client()

    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        COLLECTION_NAME,
        # Cosine distance, so `similarity = 1 - distance` is a clean 0..1
        # number we can threshold on. Chroma's default is L2, which gives
        # unbounded distances that are much harder to reason about.
        metadata={"hnsw:space": "cosine"},
    )

    ids, vectors, documents, metadatas = [], [], [], []
    for i, c in enumerate(chunks):
        chunk_id = f"{c['doc_id']}::{i}"
        ids.append(chunk_id)
        vectors.append(embed_text(embedding_input(c)))
        documents.append(c["text"])
        # Chroma metadata values must be scalars (str/int/float/bool) — no
        # nested dicts or None, hence the `or ""` defaults.
        metadatas.append({
            "doc_id": c["doc_id"],
            "title": c["title"],
            "doc_type": c.get("doc_type", "document"),
            "department": c.get("department", "") or "",
            "effective_date": c.get("effective_date", "") or "",
            "valid_until": c.get("valid_until", "") or "",
            "authority": c.get("authority", "") or "",
            "source_url": c.get("source_url", "") or "",
            "source_file": c.get("source_file", "") or "",
            "section": c.get("section", "") or "",
            "page": int(c.get("page", 1)),
        })
        if (i + 1) % 50 == 0:
            print(f"  embedded {i + 1}/{len(chunks)} chunks...")

    # Chroma has a per-call batch ceiling; 200 is comfortably under it.
    for start in range(0, len(ids), 200):
        end = start + 200
        collection.add(
            ids=ids[start:end],
            embeddings=vectors[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )

    CORPUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    CORPUS_PATH.write_text(
        json.dumps(
            [{"id": i, "text": d, **m} for i, d, m in zip(ids, documents, metadatas)],
            indent=1,
        ),
        encoding="utf-8",
    )
    return len(ids)
