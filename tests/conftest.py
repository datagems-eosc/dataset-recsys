"""Shared fixtures for the whole test suite.

Settings are validated when ``dataset_recsys`` is imported, so the required
variables get dummy values here, before any test module imports the package.
Values already set in the environment are kept.
"""

import os

for _name, _value in {
    "MATHE_PATH": "s3/test",
    "IdpClientSecret": "test-secret",
    "OIDC_ISSUER_URL": "https://idp.test/realms/test",
    "GATEWAY_API_URL": "https://gateway.test",
}.items():
    os.environ.setdefault(_name, _value)

import pytest  # noqa: E402


@pytest.fixture
def qdrant():
    """A QdrantStorageClient on Qdrant's in-memory mode (no server needed)."""
    from qdrant_client import QdrantClient

    from dataset_recsys.storage.qdrant_client import QdrantStorageClient

    return QdrantStorageClient(client=QdrantClient(":memory:"))


@pytest.fixture
def mathe_test_sources(monkeypatch):
    from dataset_recsys.api.routes import mathe
    from dataset_recsys.workflows.mathe_catalog_binding import MatheCatalogBinding

    sources = mathe.MatheDatasetSources(
        document_dataset_id="00000000-0000-0000-0000-000000000001",
        relational_dataset_id="00000000-0000-0000-0000-000000000002",
    )
    monkeypatch.setattr(mathe, "read_mathe_catalog_sources", lambda *_: MatheCatalogBinding(sources, "test"))
    return sources
