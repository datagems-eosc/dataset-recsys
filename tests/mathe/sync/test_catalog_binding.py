from contextlib import closing
from types import SimpleNamespace

import pytest
from qdrant_client import QdrantClient

from dataset_recsys.errors import ServiceError
from dataset_recsys.ingestion import moma_dataset
from dataset_recsys.storage import mathe_mirror_client
from dataset_recsys.storage.mathe_mirror_client import MirrorLocation
from dataset_recsys.storage.qdrant_client import QdrantStorageClient
from dataset_recsys.workflows import mathe_catalog_binding as binding


MOMA_LOCATION = MirrorLocation(host="mirror.test", port="30432", dbname="test_mirror", schema="test_schema")


@pytest.fixture
def catalog(monkeypatch, tmp_path, mathe_test_sources):
    root = tmp_path / "mount" / str(mathe_test_sources.document_dataset_id)
    monkeypatch.setenv("DMM_BASE_URL", "https://example.invalid")
    documents = str(mathe_test_sources.document_dataset_id)
    relational = str(mathe_test_sources.relational_dataset_id)
    graphs = {
        documents: [
            {"id": documents, "labels": ["sc:Dataset"], "properties": {"archivedAt": f"s3://mount/{documents}"}},
        ],
        relational: [
            {"id": relational, "labels": ["sc:Dataset"], "properties": {}},
            {
                "labels": ["RelationalDatabase", "Data", "dg:DatabaseConnection"],
                "properties": {"contentUrl": "postgresql://mirror.test:30432/test_mirror", "type": "dg:DatabaseConnection"},
            },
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
        {
            **mathe_test_sources.model_dump(mode="json"),
            "source_key": "old-location",
            "mirror": MOMA_LOCATION.as_dict(),
        }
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


def _connection_node(graphs, mathe_test_sources):
    relational = graphs[str(mathe_test_sources.relational_dataset_id)]
    return next(node for node in relational if "dg:DatabaseConnection" in node["labels"])


def test_registration_stores_the_moma_database_location(catalog, monkeypatch, mathe_test_sources):
    storage, root, _ = catalog
    prepared = binding.prepare_mathe_sync(storage, root, mathe_test_sources, "test-token")
    assert prepared.location == MOMA_LOCATION

    def rebuild(syncer, *, qdrant_client, require_video_registry):
        # The rebuild already reads the mirror at the MoMa location.
        assert mathe_mirror_client.mathe_mirror_location() == MOMA_LOCATION
        storage.ensure_collection(storage.COLLECTION_MATHE, vector_size=3)
        return {"status": "completed"}

    monkeypatch.setattr(binding, "run_full_mathe_pipeline", rebuild)
    binding.run_bound_mathe_sync(object(), storage, root, prepared, full=True)
    assert storage.get_mathe_source_binding()["mirror"] == MOMA_LOCATION.as_dict()

    # A fresh process learns the location from the stored binding.
    mathe_mirror_client.set_active_mirror_location(None)
    assert binding.read_mathe_catalog_sources(storage, root).location == MOMA_LOCATION
    assert mathe_mirror_client.mathe_mirror_location() == MOMA_LOCATION


def test_sync_picks_up_a_database_moved_in_moma(catalog, monkeypatch, mathe_test_sources):
    storage, root, graphs = catalog
    storage.ensure_collection(storage.COLLECTION_MATHE, vector_size=3)
    prepared = binding.prepare_mathe_sync(storage, root, mathe_test_sources, "test-token")
    monkeypatch.setattr(binding, "run_full_mathe_pipeline", lambda *a, **k: {"status": "completed"})
    binding.run_bound_mathe_sync(object(), storage, root, prepared, full=True)

    _connection_node(graphs, mathe_test_sources)["properties"]["contentUrl"] = "postgresql://moved.test:30499/test_mirror"
    moved = binding.prepare_mathe_sync(storage, root, None, "test-token")
    assert not moved.registering

    def incremental(syncer, *, qdrant_client):
        # Published before the sync runs, so the sync and the API both use it.
        assert storage.get_mathe_source_binding()["mirror"]["host"] == "moved.test"
        assert mathe_mirror_client.mathe_mirror_location().port == "30499"

    monkeypatch.setattr(binding, "run_incremental_mathe_pipeline", incremental)
    binding.run_bound_mathe_sync(object(), storage, root, moved, full=False)
    assert binding.read_mathe_catalog_sources(storage, root) == moved


def test_binding_without_a_location_is_upgraded_by_a_plain_sync(catalog, monkeypatch, mathe_test_sources):
    storage, root, _ = catalog
    storage.ensure_collection(storage.COLLECTION_MATHE, vector_size=3)
    legacy = {**mathe_test_sources.model_dump(mode="json"), "source_key": binding._legacy_source_key(root)}
    storage.publish_mathe_source_binding(legacy)

    # Without an override the API cannot know the database yet.
    with pytest.raises(ServiceError) as unknown:
        binding.read_mathe_catalog_sources(storage, root)
    assert unknown.value.status_code == 503

    # With the old environment settings it keeps serving during the rollout.
    monkeypatch.setenv("DATAGEMS_POSTGRES_HOST", "localhost")
    assert binding.read_mathe_catalog_sources(storage, root).sources == mathe_test_sources
    monkeypatch.delenv("DATAGEMS_POSTGRES_HOST")

    upgraded = binding.prepare_mathe_sync(storage, root, None, "test-token")
    assert not upgraded.registering
    monkeypatch.setattr(binding, "run_incremental_mathe_pipeline", lambda *a, **k: None)
    binding.run_bound_mathe_sync(object(), storage, root, upgraded, full=False)
    assert binding.read_mathe_catalog_sources(storage, root).location == MOMA_LOCATION


def test_sync_skips_when_the_binding_changes_after_it_was_accepted(catalog, monkeypatch, mathe_test_sources):
    storage, root, _ = catalog
    storage.ensure_collection(storage.COLLECTION_MATHE, vector_size=3)
    prepared = binding.prepare_mathe_sync(storage, root, mathe_test_sources, "test-token")
    storage.publish_mathe_source_binding(prepared.to_stored())

    def fail(*args, **kwargs):
        raise AssertionError("must not run against a binding that changed")

    monkeypatch.setattr(binding, "run_full_mathe_pipeline", fail)
    binding.run_bound_mathe_sync(object(), storage, root, prepared, full=True)


@pytest.mark.parametrize(
    "content_url",
    [
        None,
        "mysql://mirror.test:3306/test_mirror",
        "postgresql://user:secret@mirror.test:30432/test_mirror",
        "postgresql://mirror.test:30432/",
        "postgresql://mirror.test:30432/test_mirror/extra",
        "postgresql://mirror.test:notaport/test_mirror",
        "postgresql://mirror.test:30432/other_db",
    ],
)
def test_registration_rejects_an_unusable_database_connection(catalog, mathe_test_sources, content_url):
    storage, root, graphs = catalog
    _connection_node(graphs, mathe_test_sources)["properties"]["contentUrl"] = content_url
    with pytest.raises(ServiceError) as mismatch:
        binding.prepare_mathe_sync(storage, root, mathe_test_sources, "test-token")
    assert mismatch.value.status_code == 422


def test_location_parsing_matches_the_moma_mathe_graph():
    nodes = [
        {
            "labels": ["RelationalDatabase", "Data", "dg:DatabaseConnection"],
            "properties": {"contentUrl": "postgresql://172.16.59.5:30432/ds_mathe"},
        },
        *(
            {"labels": ["Table", "Data", "cr:FileObject"], "properties": {"contentUrl": f"ds_mathe.public.{table}"}}
            for table in ("platform_materials", "platform__sna__questions", "hobbies")
        ),
    ]
    assert binding.database_location_from_graph(nodes) == MirrorLocation(
        host="172.16.59.5", port="30432", dbname="ds_mathe", schema="public"
    )
    # Two connection nodes that disagree are ambiguous.
    nodes.append({"labels": ["dg:DatabaseConnection"], "properties": {"contentUrl": "postgresql://other:1/ds_mathe"}})
    assert binding.database_location_from_graph(nodes) is None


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
    assert mathe._get_syncer().db_path == root / "syncer.db"


def test_existing_binding_adds_archive_and_refuses_a_document_move(catalog, monkeypatch, mathe_test_sources):
    storage, root, graphs = catalog
    root.mkdir(parents=True)
    storage.ensure_collection(storage.COLLECTION_MATHE, vector_size=3)
    original = binding.prepare_mathe_sync(storage, root, mathe_test_sources, "test-token")
    storage.publish_mathe_source_binding(original.to_stored())

    monkeypatch.setenv("MATHE_STORAGE_MOUNT", str(root.parent.parent))
    assert binding.read_mathe_catalog_sources(storage, root) == original
    with pytest.raises(ServiceError) as missing_legacy:
        binding.prepare_mathe_sync(storage, None, None, "test-token")
    assert missing_legacy.value.status_code == 503
    upgraded = binding.prepare_mathe_sync(storage, root, None, "test-token")
    assert upgraded.source_key == original.source_key
    monkeypatch.setattr(binding, "run_incremental_mathe_pipeline", lambda *a, **k: None)
    binding.run_bound_mathe_sync(object(), storage, root, upgraded, full=False)
    assert binding.read_mathe_catalog_sources(storage, None) == upgraded

    (root.parent / "other").mkdir()
    graphs[str(mathe_test_sources.document_dataset_id)][0]["properties"]["archivedAt"] = "s3://mount/other"
    with pytest.raises(ServiceError) as conflict:
        binding.prepare_mathe_sync(storage, None, None, "test-token")
    assert conflict.value.status_code == 409
    assert storage.get_mathe_source_binding() == upgraded.to_stored()
