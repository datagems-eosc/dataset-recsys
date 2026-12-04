import pytest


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
