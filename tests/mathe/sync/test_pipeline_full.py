"""Full MathE rebuild: index publication, cleanup and run guards."""

import sqlite3

import numpy as np
import pytest

from dataset_recsys.mathe_recommenders.constants import MatheApplication
from dataset_recsys.workflows import mathe_sync_pipeline
from tests.mathe.sync.pipeline_helpers import (
    MATHE,
    PIPELINES,
    SHARED_VIDEO_ROWS,
    SHARED_VIDEO_VECTORS,
    FakeSyncer,
    MissingDirectoriesSyncer,
    encode_from,
    store_materials,
    syncer_with_materials,
    write_catalog,
)


def test_full_pipeline_builds_separate_document_and_video_indexes(
    tmp_path,
    monkeypatch,
    qdrant,
):
    # 1. Establish path for SQLite database instead of JSON
    db_path = tmp_path / "syncer.db"

    # 2. Build the database schema and populate it with mock rows
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE sync_entries (
            id TEXT PRIMARY KEY,
            type TEXT NOT NULL,
            source_value TEXT,
            internal_pdf_path TEXT,
            claude_ocr_text TEXT,
            status TEXT NOT NULL,
            platform_material_id TEXT,
            content_subtype TEXT
        )
    """)

    mock_rows = [
        (
            "./6.pdf",
            "document",
            None,
            "./6.pdf",
            "linear algebra matrices",
            "completed",
            "6",
            "pdf",
        ),
        (
            "./7.docx",
            "document",
            None,
            "/tmp/7_docx.pdf",
            "calculus derivatives",
            "completed",
            "7",
            "docx",
        ),
        (
            "abcdefghijk",
            "video",
            "https://www.youtube.com/watch?v=abcdefghijk",
            None,
            "lesson transcript",
            "completed",
            "901",
            "video_lesson",
        ),
        (
            "zyxwvutsrqp",
            "video",
            "https://www.youtube.com/watch?v=zyxwvutsrqp",
            None,
            "review transcript",
            "completed",
            "902",
            "video_review",
        ),
        (
            "./8.pdf",
            "document",
            None,
            "./8.pdf",
            "",
            "completed",
            "8",
            "pdf",
        ),
        (
            "./10.pdf",
            "document",
            None,
            "./10.pdf",
            "not ready",
            "pending",
            "10",
            "pdf",
        ),
    ]

    conn.executemany(
        "INSERT INTO sync_entries VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        mock_rows
    )
    conn.commit()
    conn.close()

    # Initialize our SQLite-based FakeSyncer
    fake_syncer = FakeSyncer(db_path)

    encoded_with = {}

    def fake_encode_texts(texts, model_name):
        encoded_with["texts"] = texts
        encoded_with["model_name"] = model_name
        return np.array(
            [[1.0, 0.0], [0.0, 1.0], [0.8, 0.6], [0.6, 0.8]],
            dtype=float,
        )

    monkeypatch.setattr(mathe_sync_pipeline, "encode_texts", fake_encode_texts)

    summary = mathe_sync_pipeline.run_full_mathe_pipeline(fake_syncer)

    assert fake_syncer.reconcile_called is True
    assert fake_syncer.process_called is True
    assert fake_syncer.is_running is False
    assert summary == {
        "status": "completed",
        "processed_materials": 4,
        "embeddings_created": 4,
        "qdrant_records_updated": 4,
        "collections": {
            "mathe_documents": {
                "processed_materials": 2,
                "embeddings_stored": 2,
                "qdrant_records_updated": 2,
            },
            "mathe_videos": {
                "processed_materials": 2,
                "embeddings_stored": 2,
                "qdrant_records_updated": 2,
            },
        },
    }
    assert fake_syncer.status["sync_status"] == "completed"
    assert fake_syncer.status["embeddings_created"] == 4
    assert encoded_with["model_name"] == "BAAI/bge-m3"
    assert encoded_with["texts"] == [
        "linear algebra matrices",
        "calculus derivatives",
        "lesson transcript",
        "review transcript",
    ]

    # Each namespace holds only the platform material IDs of its content kind.
    assert qdrant.list_entities("mathe_documents", MATHE) == ["6", "7"]
    assert qdrant.list_entities("mathe_videos", MATHE) == ["901", "902"]

    # Neighbours never cross the document/video boundary.
    assert qdrant.get_recommendations("mathe_documents", "6", collection_name=MATHE) == ["7"]
    assert qdrant.get_recommendations("mathe_documents", "7", collection_name=MATHE) == ["6"]
    assert qdrant.get_recommendations("mathe_videos", "901", collection_name=MATHE) == ["902"]
    assert qdrant.get_recommendations("mathe_videos", "902", collection_name=MATHE) == ["901"]
    # The retired mixed namespace is not published.
    assert qdrant.list_entities("mathe", MATHE) == []


def test_split_indexes_skip_unresolved_platform_ids_and_clear_empty_collection(qdrant):
    materials = [
        {
            "sync_entry_id": "6.pdf",
            "platform_material_id": "6",
            "type": "document",
            "text": "document text",
        },
        {
            "sync_entry_id": "abcdefghijk",
            "platform_material_id": None,
            "type": "video",
            "text": "legacy transcript",
        },
    ]
    indices = mathe_sync_pipeline._build_collection_indices(materials)

    assert set(indices) == {
        MatheApplication.DOCUMENTS,
        MatheApplication.VIDEOS,
    }
    assert set(indices[MatheApplication.DOCUMENTS]) == {"6"}
    assert indices[MatheApplication.VIDEOS] == {}

    # A video published by an earlier run must not stay once the namespace is empty.
    store_materials(qdrant, MatheApplication.VIDEOS, {"901": [1.0, 0.0]})
    store_materials(qdrant, MatheApplication.DOCUMENTS, {"6": [0.0, 1.0]})

    result = mathe_sync_pipeline._replace_embedding_and_recommendation_collection(
        application=MatheApplication.VIDEOS,
        entity_indices={},
        materials=materials,
        embeddings=np.array([[1.0, 0.0], [0.0, 1.0]]),
        qdrant_client=qdrant,
        run_id="stage-2-test",
    )

    assert result == {
        "processed_materials": 0,
        "embeddings_stored": 0,
        "qdrant_records_updated": 0,
    }
    assert qdrant.list_entities(MatheApplication.VIDEOS, MATHE) == []
    assert qdrant.list_entities(MatheApplication.DOCUMENTS, MATHE) == ["6"]


# A broken local catalog must fail safely instead of clearing published indexes.
@PIPELINES
def test_pipeline_handles_missing_sync_database(pipeline_name, tmp_path):
    fake_syncer = FakeSyncer(tmp_path / "missing.db")

    with pytest.raises(sqlite3.OperationalError):
        getattr(mathe_sync_pipeline, pipeline_name)(fake_syncer)

    assert fake_syncer.reconcile_called is True
    assert fake_syncer.process_called is True
    assert fake_syncer.is_running is False
    assert fake_syncer.status["sync_status"] == "failed"
    assert fake_syncer.status["embeddings_created"] == 0


@PIPELINES
def test_pipeline_does_not_start_a_duplicate_run(pipeline_name, tmp_path):
    fake_syncer = FakeSyncer(tmp_path / "unused.db")
    fake_syncer.is_running = True

    summary = getattr(mathe_sync_pipeline, pipeline_name)(fake_syncer)

    assert summary == {
        "status": "already_running",
        "processed_materials": 0,
        "embeddings_created": 0,
        "qdrant_records_updated": 0,
        "reason": "A MathE refresh pipeline is already running.",
    }
    assert fake_syncer.reconcile_called is False
    assert fake_syncer.process_called is False
    assert fake_syncer.status == {}
    assert fake_syncer.is_running is True


def test_full_pipeline_clears_collections_for_empty_catalog(tmp_path, qdrant):
    db_path = tmp_path / "syncer.db"
    write_catalog(db_path, [])
    store_materials(qdrant, MatheApplication.DOCUMENTS, {"6": [1.0, 0.0]})
    store_materials(qdrant, MatheApplication.VIDEOS, {"901": [0.0, 1.0]})

    summary = mathe_sync_pipeline.run_full_mathe_pipeline(FakeSyncer(db_path))

    assert summary["status"] == "completed"
    assert summary["processed_materials"] == 0
    assert summary["embeddings_created"] == 0
    # A successful empty catalog is authoritative: nothing stays recommendable.
    for application in ("mathe_documents", "mathe_videos"):
        assert qdrant.list_entities(application, MATHE) == []


# An index built by an earlier version still holds the retired mixed "mathe"
# namespace. A full rebuild removes it and leaves the split namespaces intact.
def test_full_pipeline_deletes_the_retired_legacy_namespace(
    tmp_path, monkeypatch, qdrant
):
    db_path = tmp_path / "syncer.db"
    write_catalog(db_path, [("./6.pdf", "document", "matrices", "completed", "6")])
    monkeypatch.setattr(
        mathe_sync_pipeline, "encode_texts", encode_from({"matrices": [1.0, 0.0]}, [])
    )
    store_materials(qdrant, "mathe", {"6.pdf": [1.0, 0.0], "abcdefghijk.txt": [0.0, 1.0]})

    mathe_sync_pipeline.run_full_mathe_pipeline(FakeSyncer(db_path))

    assert qdrant.list_entities("mathe", MATHE) == []
    assert qdrant.list_entities("mathe_documents", MATHE) == ["6"]


@pytest.mark.parametrize(
    "pipeline_name",
    ["run_full_mathe_pipeline", "run_incremental_mathe_pipeline"],
)
def test_pipeline_fails_before_reconciliation_when_directories_are_missing(
    pipeline_name, tmp_path
):
    fake_syncer = MissingDirectoriesSyncer(tmp_path / "unused.db")
    run_pipeline = getattr(mathe_sync_pipeline, pipeline_name)

    with pytest.raises(FileNotFoundError):
        run_pipeline(fake_syncer)

    assert fake_syncer.reconcile_called is False
    assert fake_syncer.process_called is False
    assert fake_syncer.is_running is False
    assert fake_syncer.status["sync_status"] == "failed"


# A full MathE rebuild is authoritative: a material removed from the catalog
# must disappear from its collection, while the other content kind is untouched.
def test_full_rebuild_removes_materials_that_left_the_catalog():
    from qdrant_client import QdrantClient

    from dataset_recsys.mathe_recommenders.constants import MatheApplication
    from dataset_recsys.storage.qdrant_client import QdrantStorageClient

    qdrant = QdrantStorageClient(client=QdrantClient(":memory:"))
    mathe = qdrant.COLLECTION_MATHE

    def publish(application, material_ids, embeddings):
        materials = [
            {"sync_entry_id": material_id, "text": f"text {material_id}"}
            for material_id in material_ids
        ]
        return mathe_sync_pipeline._replace_embedding_and_recommendation_collection(
            application=application,
            entity_indices={mid: index for index, mid in enumerate(material_ids)},
            materials=materials,
            embeddings=np.array(embeddings, dtype=float),
            qdrant_client=qdrant,
            run_id="run",
        )

    publish(MatheApplication.VIDEOS, ["900", "901"], [[1.0, 0.0], [0.0, 1.0]])
    publish(
        MatheApplication.DOCUMENTS,
        ["221", "222", "223"],
        [[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]],
    )
    assert qdrant.list_entities(MatheApplication.DOCUMENTS, mathe) == ["221", "222", "223"]

    summary = publish(MatheApplication.DOCUMENTS, ["221", "222"], [[1.0, 0.0], [0.6, 0.8]])

    assert summary["processed_materials"] == 2
    assert qdrant.list_entities(MatheApplication.DOCUMENTS, mathe) == ["221", "222"]
    assert qdrant.get_recommendations(
        MatheApplication.DOCUMENTS, "221", collection_name=mathe
    ) == ["222"]
    assert qdrant.list_entities(MatheApplication.VIDEOS, mathe) == ["900", "901"]


def test_full_pipeline_indexes_every_material_of_a_shared_video_once(
    tmp_path, monkeypatch, qdrant
):
    encoded_texts = []
    monkeypatch.setattr(
        mathe_sync_pipeline,
        "encode_texts",
        encode_from(SHARED_VIDEO_VECTORS, encoded_texts),
    )

    summary = mathe_sync_pipeline.run_full_mathe_pipeline(
        syncer_with_materials(tmp_path / "syncer.db", SHARED_VIDEO_ROWS)
    )

    # The shared transcript is encoded once and stored under both IDs.
    assert encoded_texts == ["shared lesson", "other lesson"]
    assert summary["embeddings_created"] == 2
    assert summary["collections"]["mathe_videos"]["embeddings_stored"] == 3
    assert qdrant.list_entities("mathe_videos", MATHE) == ["598", "657", "700"]
    # Materials of the same video are not each other's neighbours.
    assert qdrant.get_recommendations("mathe_videos", "598", collection_name=MATHE) == ["700"]
    assert qdrant.get_recommendations("mathe_videos", "657", collection_name=MATHE) == ["700"]
    assert sorted(
        qdrant.get_recommendations("mathe_videos", "700", collection_name=MATHE)
    ) == ["598", "657"]
