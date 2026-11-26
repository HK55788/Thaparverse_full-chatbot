"""
build_index.py
---------------
Run this whenever data/locations.json changes:

    python build_index.py

What it does:
  1. Reads every campus record from locations.json
  2. Embeds each record's description into a vector
  3. Stores (id, vector, original record) in a local ChromaDB collection
     persisted to disk under ./chroma_db/

After this runs once, main.py just *queries* the stored vectors — it never
re-embeds your whole dataset on every search, only the user's query text.
"""

import json

import chromadb

from config import COLLECTION_NAME, DATA_DIR, DB_PATH
from embeddings import embed_text

DATA_PATH = DATA_DIR / "locations.json"


def build():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        locations = json.load(f)

    client = chromadb.PersistentClient(
        path=str(DB_PATH), settings=chromadb.Settings(anonymized_telemetry=False)
    )

    # Wipe and rebuild the collection each time so this script is safe to
    # re-run after editing locations.json.
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION_NAME)

    ids, embeddings, documents, metadatas = [], [], [], []

    for loc in locations:
        # Embed name + type + description together so the vector captures
        # more context than the description alone.
        text_to_embed = f"{loc['name']} ({loc['type']}): {loc['description']}"
        vector = embed_text(text_to_embed)

        ids.append(loc["id"])
        embeddings.append(vector)
        documents.append(loc["description"])
        # Chroma metadata values must be str/int/float/bool, so we store the
        # 'extra' dict as a JSON string and parse it back out on retrieval.
        metadatas.append({
            "name": loc["name"],
            "type": loc["type"],
            "extra_json": json.dumps(loc.get("extra", {})),
        })

    collection.add(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)
    print(f"Indexed {len(ids)} locations into '{COLLECTION_NAME}' at {DB_PATH}/")


if __name__ == "__main__":
    build()
