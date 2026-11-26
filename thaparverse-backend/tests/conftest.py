import pytest

import main
from rag import retrieve


@pytest.fixture(autouse=True)
def _isolate_runtime_state(monkeypatch):
    """Keep tests offline and deterministic across runs."""
    main._response_cache.clear()
    monkeypatch.setattr(retrieve, "ENABLE_RERANKER", False)
    monkeypatch.setattr(retrieve, "_reranker", None)
    monkeypatch.setattr(retrieve, "_reranker_failed", False)
