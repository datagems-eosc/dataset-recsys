from contextlib import closing
from types import SimpleNamespace

import pytest
from qdrant_client import QdrantClient

from dataset_recsys.errors import ServiceError
from dataset_recsys.ingestion import moma_dataset
from dataset_recsys.storage.qdrant_client import QdrantStorageClient
from dataset_recsys.workflows import mathe_catalog_binding as binding


@pytest.fixture
def catalog(monkeypatch, tmp_path, mathe_test_sources):
    root = tmp_path / "mount" / str(mathe_test_sources.document_dataset_id)
    monkeypatch.setenv("DMM_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("DB_DS_NAME", "test_mirror")
    monkeypatch.setenv("DATAGEMS_POSTGRES_SCHEMA", "test_schema")
    documents = str(mathe_test_sources.document_dataset_id)
    relational = str(mathe_test_sources.relational_dataset_id)
    graphs = {
        documents: [
            {"id": documents, "labels": ["sc:Dataset"], "properties": {"archivedAt": f"s3://mount/{documents}"}},
        ],
        relational: [
            {"id": relational, "labels": ["sc:Dataset"], "properties": {}},
            {"labels": ["RelationalDatabase"], "properties": {}},
            {"labels": ["cr:FileObject"], "properties": {"contentUrl": "test_mirror.test_schema.platform_materials"}},
            {"labels": ["cr:FileObject"], "properties": {"contentUrl": "test_mirror.test_schema.platform__sna__questions"}},
        ],
    }

    def get(url, *, headers, **kwargs):
        assert headers["Authorization"] == "Bearer test-token"
        graph = {"dataset": {"nodes": graphs[url.rsplit("/", 1)[-1]]}}
        return SimpleNamespace(status_code=200, json=lambda: graph)

    monkeypatch.setattr(moma_dataset.requests, "get", get)
    with closing(QdrantClient(":memory:")) as client:
        storage = QdrantStorageClient(client=client)
        yield storage, root, graphs


def test_verified_sources_are_published_only_after_successful_rebuild(
    catalog, monkeypatch, mathe_test_sources
):
    storage, root, _ = catalog
    with pytest.raises(ServiceError) as missing:
        binding.prepare_mathe_sync(storage, root, None, "test-token")
    assert missing.value.code == "MATHE_CATALOG_UNBOUND"

    prepared = binding.prepare_mathe_sync(storage, root, mathe_test_sources, "test-token")
    assert binding.read_mathe_catalog_sources(storage, root) is None

    def rebuild(syncer, *, qdrant_client, require_video_registry):
        assert qdrant_client is storage
        assert require_video_registry
        assert binding.read_mathe_catalog_sources(storage, root) is None
        storage.ensure_collection(storage.COLLECTION_MATHE, vector_size=3)
        return {"status": "completed"}

    monkeypatch.setattr(binding, "run_full_mathe_pipeline", rebuild)
    binding.run_bound_mathe_sync(object(), storage, root, prepared, full=True)
    assert binding.read_mathe_catalog_sources(storage, root) == prepared
    assert binding.prepare_mathe_sync(storage, root, None, "test-token") == prepared

    different = binding.MatheDatasetSources(
        document_dataset_id=mathe_test_sources.relational_dataset_id,
        relational_dataset_id=mathe_test_sources.document_dataset_id,
    )
    with pytest.raises(ServiceError) as conflict:
        binding.prepare_mathe_sync(storage, root, different, "test-token")
    assert conflict.value.code == "MATHE_CATALOG_SOURCE_CONFLICT"
    with pytest.raises(ServiceError) as drift:
        binding.read_mathe_catalog_sources(storage, root.parent / "other")
    assert drift.value.status_code == 503

    moved_root = root.parent.parent / "moved" / root.parent.name / root.name
    with pytest.raises(ServiceError) as stale:
        binding.prepare_mathe_sync(storage, moved_root, None, "test-token")
    assert stale.value.status_code == 503
    rebound = binding.prepare_mathe_sync(storage, moved_root, mathe_test_sources, "test-token")

    def rebuild_after_move(syncer, *, qdrant_client, require_video_registry):
        assert require_video_registry
        assert qdrant_client is storage
        return {"status": "completed"}

    monkeypatch.setattr(binding, "run_full_mathe_pipeline", rebuild_after_move)
    binding.run_bound_mathe_sync(object(), storage, moved_root, rebound, full=True)
    assert binding.read_mathe_catalog_sources(storage, moved_root) == rebound
    with pytest.raises(ServiceError):
        binding.read_mathe_catalog_sources(storage, root)


def test_failed_rebuild_does_not_authorize_an_existing_unbound_index(
    catalog, monkeypatch, mathe_test_sources
):
    storage, root, _ = catalog
    storage.ensure_collection(storage.COLLECTION_MATHE, vector_size=3)

    def fail(*args, **kwargs):
        raise RuntimeError("mirror unavailable")

    monkeypatch.setattr(binding, "run_full_mathe_pipeline", fail)
    sources = binding.prepare_mathe_sync(storage, root, mathe_test_sources, "test-token")
    with pytest.raises(RuntimeError, match="mirror unavailable"):
        binding.run_bound_mathe_sync(object(), storage, root, sources, full=True)
    assert binding.read_mathe_catalog_sources(storage, root) is None


@pytest.mark.parametrize("source", ["documents", "relational"])
def test_registration_rejects_moma_source_mismatch(catalog, mathe_test_sources, source):
    storage, root, graphs = catalog
    if source == "documents":
        graphs[str(mathe_test_sources.document_dataset_id)][0]["properties"]["archivedAt"] = "s3://other/path"
    else:
        graphs[str(mathe_test_sources.relational_dataset_id)].pop()
    with pytest.raises(ServiceError) as mismatch:
        binding.prepare_mathe_sync(storage, root, mathe_test_sources, "test-token")
    assert mismatch.value.status_code == 422
    assert binding.read_mathe_catalog_sources(storage, root) is None


def test_admin_can_re_register_after_source_locations_move(catalog, monkeypatch, mathe_test_sources):
    storage, root, _ = catalog
    storage.ensure_collection(storage.COLLECTION_MATHE, vector_size=3)
    storage.publish_mathe_source_binding(
        {**mathe_test_sources.model_dump(mode="json"), "source_key": "old-location"}
    )
    # Reads and plain syncs refuse a stale binding...
    with pytest.raises(ServiceError) as stale:
        binding.prepare_mathe_sync(storage, root, None, "test-token")
    assert stale.value.status_code == 503

    # ...but a rebuild that supplies verified sources replaces it.
    prepared = binding.prepare_mathe_sync(storage, root, mathe_test_sources, "test-token")
    monkeypatch.setattr(binding, "run_full_mathe_pipeline", lambda *a, **k: {"status": "completed"})
    binding.run_bound_mathe_sync(object(), storage, root, prepared, full=True)
    assert binding.read_mathe_catalog_sources(storage, root) == prepared


@pytest.mark.parametrize("keep_legacy", [True, False])
def test_upgrade_preserves_binding_and_reopens_without_legacy_path(catalog, monkeypatch, mathe_test_sources, keep_legacy):
    storage, root, graphs = catalog
    root.mkdir(parents=True)
    storage.ensure_collection(storage.COLLECTION_MATHE, vector_size=3)
    old = binding.prepare_mathe_sync(storage, root, mathe_test_sources, "test-token")
    storage.publish_mathe_source_binding({**old.sources.model_dump(mode="json"), "source_key": old.source_key})
    monkeypatch.setenv("MATHE_STORAGE_MOUNT", str(root.parent.parent))
    assert binding.read_mathe_catalog_sources(storage, root) == old
    legacy = root if keep_legacy else None
    if legacy is None:
        with pytest.raises(ServiceError) as unavailable:
            binding.prepare_mathe_sync(storage, None, None, "test-token")
        assert unavailable.value.status_code == 503
    prepared = binding.prepare_mathe_sync(storage, legacy, mathe_test_sources, "test-token")
    assert binding.document_directory(None, prepared.archive) == root
    monkeypatch.setattr(binding, "run_full_mathe_pipeline", lambda *a, **k: {"status": "failed"})
    binding.run_bound_mathe_sync(object(), storage, legacy, prepared, full=True)
    assert binding.read_mathe_catalog_sources(storage, root) == old
    monkeypatch.setattr(binding, "run_full_mathe_pipeline", lambda *a, **k: {"status": "completed"})
    binding.run_bound_mathe_sync(object(), storage, legacy, prepared, full=True)
    graphs.clear()
    assert binding.prepare_mathe_sync(storage, None, None, "test-token") == prepared


@pytest.mark.parametrize("archive", [
    "s3://../outside", "s3://bucket/%2e%2e/key", "s3://bucket/%252e%252e",
    "s3://bucket/%2fkey", "s3://bucket/a%5cb", "s3://user@bucket/key",
    "s3://bucket/key?token", "file:///etc", "s3://bucket/key#frag", "s3://bucket/link",
])
def test_mount_rejects_unsafe_archive(tmp_path, archive):
    mount = tmp_path / "mount"
    (mount / "bucket").mkdir(parents=True)
    (mount / "bucket/link").symlink_to(tmp_path)
    with pytest.raises(ServiceError):
        binding.mounted_document_directory(mount, archive)


def test_mount_only_registration_via_rebuild_route(catalog, monkeypatch, mathe_test_sources):
    import asyncio
    from fastapi import BackgroundTasks
    from dataset_recsys.api.routes import mathe

    storage, root, graphs = catalog
    root.mkdir(parents=True)
    monkeypatch.setenv("MATHE_STORAGE_MOUNT", str(root.parent.parent))
    monkeypatch.setattr(mathe, "MATHE_PATH", None)
    monkeypatch.setattr(mathe, "syncer", None)
    monkeypatch.setattr(mathe, "get_qdrant_client", lambda: storage)
    monkeypatch.setattr(mathe, "read_mathe_catalog_sources", binding.read_mathe_catalog_sources)
    monkeypatch.setattr(mathe.security, "has_privileged_read_role", lambda _: True)

    def rebuild(syncer, *, qdrant_client, require_video_registry):
        assert syncer.db_path == root / "syncer.db"
        assert require_video_registry
        storage.ensure_collection(storage.COLLECTION_MATHE, vector_size=3)
        return {"status": "completed"}

    monkeypatch.setattr(binding, "run_full_mathe_pipeline", rebuild)
    tasks = BackgroundTasks()
    response = asyncio.run(mathe.rebuild_catalog(tasks, {}, "test-token", mathe_test_sources))
    assert response["status"] == "Accepted"
    asyncio.run(tasks())
    graphs.clear()
    assert mathe._get_syncer().db_path == root / "syncer.db"


def test_upgrade_refuses_changed_mirror_fingerprint(catalog, monkeypatch, mathe_test_sources):
    storage, root, _ = catalog
    root.mkdir(parents=True)
    storage.ensure_collection(storage.COLLECTION_MATHE, vector_size=3)
    old = binding.prepare_mathe_sync(storage, root, mathe_test_sources, "test-token")
    metadata = {**old.sources.model_dump(mode="json"), "source_key": old.source_key}
    storage.publish_mathe_source_binding(metadata)
    monkeypatch.setenv("MATHE_STORAGE_MOUNT", str(root.parent.parent))
    monkeypatch.setenv("DATAGEMS_POSTGRES_HOST", "alternate.test")
    with pytest.raises(ServiceError) as conflict:
        binding.prepare_mathe_sync(storage, None, mathe_test_sources, "test-token")
    assert conflict.value.status_code == 409
    assert storage.get_mathe_source_binding() == metadata
