"""Fixtures for the MathE sync tests."""

import pytest

from dataset_recsys.workflows import mathe_sync_pipeline


@pytest.fixture
def qdrant(qdrant, monkeypatch):
    """The in-memory storage client from the root conftest, used by the pipeline."""
    monkeypatch.setattr(mathe_sync_pipeline, "_build_qdrant_client", lambda: qdrant)
    return qdrant
