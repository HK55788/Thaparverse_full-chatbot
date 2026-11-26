"""
embeddings.py
-------------
Wraps the sentence-embedding model. Kept in its own file so the rest of the
app doesn't care *how* text becomes a vector — it just calls embed_text().

Model: all-MiniLM-L6-v2
  - Small (~80MB), runs fine on CPU, no GPU needed.
  - Downloads automatically the first time you run this (needs internet once,
    then it's cached locally under ~/.cache/huggingface).
  - Good enough for a few hundred campus records; you do NOT need a bigger
    model for this project.
"""

from sentence_transformers import SentenceTransformer

_model = None


def get_model():
    """Lazy-load the model so importing this file doesn't trigger a download
    until it's actually needed (keeps app startup fast for routes that don't
    need it)."""
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def embed_text(text: str) -> list[float]:
    """Turn a string into a vector of numbers that captures its meaning.
    Two pieces of text with similar meaning end up with vectors that point
    in a similar direction — that's what 'semantic search' is built on."""
    model = get_model()
    vector = model.encode(text, normalize_embeddings=True)
    return vector.tolist()
