"""Incremental MathE sync: only new, changed or removed materials are touched."""

import sqlite3

import pytest
from qdrant_client import QdrantClient

from dataset_recsys.storage.qdrant_client import QdrantStorageClient
from dataset_recsys.workflows import mathe_sync_pipeline
from tests.mathe.sync.pipeline_helpers import (
    MATHE,
    SHARED_VIDEO_ROWS,
    SHARED_VIDEO_VECTORS,
    FakeSyncer,
    encode_from,
    stored_rankings,
    syncer_with_materials,
    write_catalog,
)


def test_incremental_pipeline_indexes_new_materials_per_content_kind(
    tmp_path, monkeypatch, qdrant
):
    db_path = tmp_path / "syncer.db"
    write_catalog(
        db_path,
        [
            ("./6.pdf", "document", "matrices", "completed", "6"),
            ("./7.docx", "document", "derivatives", "completed", "7"),
            ("abcdefghijk", "video", "lesson", "completed", "901"),
            ("./8.pdf", "document", "pending text", "pending", "8"),
            ("zyxwvutsrqp", "video", "no platform id", "completed", None),
        ],
    )
    encoded_texts = []
    monkeypatch.setattr(
        mathe_sync_pipeline,
        "encode_texts",
        encode_from(
            {"matrices": [1.0, 0.0], "derivatives": [0.6, 0.8], "lesson": [0.0, 1.0]},
            encoded_texts,
        ),
    )
    fake_syncer = FakeSyncer(db_path)

    summary = mathe_sync_pipeline.run_incremental_mathe_pipeline(fake_syncer)

    assert summary == {
        "status": "completed",
        "mode": "incremental",
        "processed_new_materials": 3,
        "removed_materials": 0,
        "embeddings_created": 3,
    }
    assert fake_syncer.reconcile_called is True
    assert fake_syncer.process_called is True
    assert fake_syncer.is_running is False
    assert fake_syncer.status["sync_status"] == "completed"
    assert fake_syncer.status["embeddings_created"] == 3
    # Pending entries and entries without a platform ID are not embedded.
    assert sorted(encoded_texts) == ["derivatives", "lesson", "matrices"]

    assert qdrant.list_entities("mathe_documents", MATHE) == ["6", "7"]
    assert qdrant.list_entities("mathe_videos", MATHE) == ["901"]
    assert qdrant.get_recommendations("mathe_documents", "6", collection_name=MATHE) == ["7"]
    assert qdrant.get_recommendations("mathe_documents", "7", collection_name=MATHE) == ["6"]
    # The only video has no other video to be recommended with.
    assert qdrant.get_recommendations("mathe_videos", "901", collection_name=MATHE) == []


def test_incremental_pipeline_embeds_only_materials_not_yet_indexed(
    tmp_path, monkeypatch, qdrant
):
    db_path = tmp_path / "syncer.db"
    write_catalog(
        db_path,
        [
            ("./6.pdf", "document", "matrices", "completed", "6"),
            ("./7.docx", "document", "derivatives", "completed", "7"),
        ],
    )
    vectors = {
        "matrices": [1.0, 0.0],
        "derivatives": [0.0, 1.0],
        "matrix inverses": [0.8, 0.6],
    }
    encoded_texts = []
    monkeypatch.setattr(
        mathe_sync_pipeline, "encode_texts", encode_from(vectors, encoded_texts)
    )
    mathe_sync_pipeline.run_incremental_mathe_pipeline(FakeSyncer(db_path))
    encoded_texts.clear()

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO sync_entries VALUES (?, ?, ?, ?, ?)",
            ("./9.pdf", "document", "matrix inverses", "completed", "9"),
        )
    summary = mathe_sync_pipeline.run_incremental_mathe_pipeline(FakeSyncer(db_path))

    assert summary["processed_new_materials"] == 1
    assert summary["embeddings_created"] == 1
    assert encoded_texts == ["matrix inverses"]
    assert qdrant.list_entities("mathe_documents", MATHE) == ["6", "7", "9"]
    # The new material gets its neighbours, best first ...
    assert qdrant.get_recommendations_with_scores(
        "mathe_documents", "9", collection_name=MATHE
    ) == [("6", pytest.approx(0.8)), ("7", pytest.approx(0.6))]
    # ... and is inserted into each neighbour's list at the right rank.
    assert qdrant.get_recommendations("mathe_documents", "6", collection_name=MATHE) == ["9", "7"]
    assert qdrant.get_recommendations("mathe_documents", "7", collection_name=MATHE) == ["9", "6"]


def test_incremental_pipeline_with_nothing_new_changes_nothing(
    tmp_path, monkeypatch, qdrant
):
    db_path = tmp_path / "syncer.db"
    write_catalog(db_path, [("./6.pdf", "document", "matrices", "completed", "6")])
    encoded_texts = []
    monkeypatch.setattr(
        mathe_sync_pipeline,
        "encode_texts",
        encode_from({"matrices": [1.0, 0.0]}, encoded_texts),
    )
    mathe_sync_pipeline.run_incremental_mathe_pipeline(FakeSyncer(db_path))
    encoded_texts.clear()

    summary = mathe_sync_pipeline.run_incremental_mathe_pipeline(FakeSyncer(db_path))

    assert summary["processed_new_materials"] == 0
    assert summary["removed_materials"] == 0
    assert summary["embeddings_created"] == 0
    assert encoded_texts == []
    assert qdrant.list_entities("mathe_documents", MATHE) == ["6"]


def test_incremental_syncs_store_the_same_rankings_as_a_full_rebuild(
    tmp_path, monkeypatch
):
    import math

    # Unevenly spaced directions, so no two neighbours are exactly equally
    # similar to a material and the expected order is unambiguous.
    document_ids = [str(100 + step) for step in range(14)]
    angles = [5 * step + 1.7 * math.sqrt(step) for step in range(14)]
    vectors = {
        f"text {material_id}": [
            math.cos(math.radians(angle)),
            math.sin(math.radians(angle)),
        ]
        for material_id, angle in zip(document_ids, angles)
    }
    monkeypatch.setattr(mathe_sync_pipeline, "encode_texts", encode_from(vectors, []))

    def run(pipeline, db_path, storage):
        monkeypatch.setattr(mathe_sync_pipeline, "_build_qdrant_client", lambda: storage)
        pipeline(FakeSyncer(db_path))

    incremental = QdrantStorageClient(client=QdrantClient(":memory:"))
    incremental_db = tmp_path / "incremental.db"
    write_catalog(incremental_db, [])
    for material_id in document_ids:
        with sqlite3.connect(incremental_db) as conn:
            conn.execute(
                "INSERT INTO sync_entries VALUES (?, ?, ?, ?, ?)",
                (f"./{material_id}.pdf", "document", f"text {material_id}", "completed", material_id),
            )
        run(mathe_sync_pipeline.run_incremental_mathe_pipeline, incremental_db, incremental)

    full = QdrantStorageClient(client=QdrantClient(":memory:"))
    run(mathe_sync_pipeline.run_full_mathe_pipeline, incremental_db, full)

    incremental_rankings = stored_rankings(incremental, "mathe_documents")
    full_rankings = stored_rankings(full, "mathe_documents")
    assert set(incremental_rankings) == set(document_ids)
    for material_id in document_ids:
        # Thirteen neighbours each: more than the old cap of ten.
        assert len(full_rankings[material_id]) == 13
        assert [n for n, _ in incremental_rankings[material_id]] == [
            n for n, _ in full_rankings[material_id]
        ]
        assert [score for _, score in incremental_rankings[material_id]] == pytest.approx(
            [score for _, score in full_rankings[material_id]]
        )


# A material that left the catalog must stop being recommendable without
# waiting for a full rebuild, and no other material may keep pointing at it.
def test_incremental_pipeline_removes_materials_that_left_the_catalog(
    tmp_path, monkeypatch, qdrant
):
    db_path = tmp_path / "syncer.db"
    write_catalog(
        db_path,
        [
            ("./6.pdf", "document", "matrices", "completed", "6"),
            ("./7.docx", "document", "derivatives", "completed", "7"),
            ("abcdefghijk", "video", "lesson", "completed", "901"),
        ],
    )
    encoded_texts = []
    monkeypatch.setattr(
        mathe_sync_pipeline,
        "encode_texts",
        encode_from(
            {"matrices": [1.0, 0.0], "derivatives": [0.6, 0.8], "lesson": [0.0, 1.0]},
            encoded_texts,
        ),
    )
    mathe_sync_pipeline.run_incremental_mathe_pipeline(FakeSyncer(db_path))
    assert qdrant.get_recommendations("mathe_documents", "6", collection_name=MATHE) == ["7"]
    encoded_texts.clear()

    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM sync_entries WHERE id = './7.docx'")
    summary = mathe_sync_pipeline.run_incremental_mathe_pipeline(FakeSyncer(db_path))

    assert summary["removed_materials"] == 1
    assert summary["processed_new_materials"] == 0
    assert summary["embeddings_created"] == 0
    assert encoded_texts == []
    assert qdrant.list_entities("mathe_documents", MATHE) == ["6"]
    assert qdrant.get_recommendations("mathe_documents", "6", collection_name=MATHE) == []
    # The other content kind is untouched.
    assert qdrant.list_entities("mathe_videos", MATHE) == ["901"]


# A material that is no longer completed (for example a requeued transcript)
# is not in the completed catalog, so it leaves the index like a removed one.
def test_incremental_pipeline_removes_materials_that_are_no_longer_completed(
    tmp_path, monkeypatch, qdrant
):
    db_path = tmp_path / "syncer.db"
    write_catalog(db_path, [("abcdefghijk", "video", "lesson", "completed", "901")])
    monkeypatch.setattr(
        mathe_sync_pipeline, "encode_texts", encode_from({"lesson": [0.0, 1.0]}, [])
    )
    mathe_sync_pipeline.run_incremental_mathe_pipeline(FakeSyncer(db_path))

    with sqlite3.connect(db_path) as conn:
        conn.execute("UPDATE sync_entries SET status = 'pending', claude_ocr_text = NULL")
    summary = mathe_sync_pipeline.run_incremental_mathe_pipeline(FakeSyncer(db_path))

    assert summary["removed_materials"] == 1
    assert qdrant.list_entities("mathe_videos", MATHE) == []


# A stored material is not embedded again when its text changes; only a full
# rebuild does that.
def test_incremental_pipeline_does_not_reembed_a_stored_material(
    tmp_path, monkeypatch, qdrant
):
    db_path = tmp_path / "syncer.db"
    write_catalog(db_path, [("./6.pdf", "document", "matrices", "completed", "6")])
    encoded_texts = []
    monkeypatch.setattr(
        mathe_sync_pipeline,
        "encode_texts",
        encode_from({"matrices": [1.0, 0.0], "chain rule": [0.0, 1.0]}, encoded_texts),
    )
    mathe_sync_pipeline.run_incremental_mathe_pipeline(FakeSyncer(db_path))
    encoded_texts.clear()

    with sqlite3.connect(db_path) as conn:
        conn.execute("UPDATE sync_entries SET claude_ocr_text = 'chain rule'")
    summary = mathe_sync_pipeline.run_incremental_mathe_pipeline(FakeSyncer(db_path))

    assert summary["processed_new_materials"] == 0
    assert summary["removed_materials"] == 0
    assert encoded_texts == []

    mathe_sync_pipeline.run_full_mathe_pipeline(FakeSyncer(db_path))

    assert encoded_texts == ["chain rule"]


# These tests check that the MathE sync API endpoints are wired correctly:
# /sync schedules the incremental pipeline and /sync/rebuild the full one,
# each as a background task.


def test_incremental_pipeline_matches_full_rebuild_for_a_shared_video(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        mathe_sync_pipeline,
        "encode_texts",
        encode_from(SHARED_VIDEO_VECTORS, []),
    )

    def run(pipeline, rows, storage):
        monkeypatch.setattr(mathe_sync_pipeline, "_build_qdrant_client", lambda: storage)
        return pipeline(syncer_with_materials(tmp_path / "syncer.db", rows))

    # The deployed index holds the first material of the video only; the
    # fix then adds the second one incrementally.
    incremental = QdrantStorageClient(client=QdrantClient(":memory:"))
    run(
        mathe_sync_pipeline.run_incremental_mathe_pipeline,
        [SHARED_VIDEO_ROWS[0], SHARED_VIDEO_ROWS[2]],
        incremental,
    )
    summary = run(
        mathe_sync_pipeline.run_incremental_mathe_pipeline,
        SHARED_VIDEO_ROWS,
        incremental,
    )
    assert summary["processed_new_materials"] == 1

    full = QdrantStorageClient(client=QdrantClient(":memory:"))
    run(mathe_sync_pipeline.run_full_mathe_pipeline, SHARED_VIDEO_ROWS, full)

    incremental_rankings = stored_rankings(incremental, "mathe_videos")
    full_rankings = stored_rankings(full, "mathe_videos")
    assert set(incremental_rankings) == {"598", "657", "700"}
    for material_id, ranking in full_rankings.items():
        assert sorted(n for n, _ in incremental_rankings[material_id]) == sorted(
            n for n, _ in ranking
        )
    assert [n for n, _ in incremental_rankings["657"]] == ["700"]


def test_incremental_pipeline_encodes_a_new_shared_video_once(
    tmp_path, monkeypatch, qdrant
):
    encoded_texts = []
    monkeypatch.setattr(
        mathe_sync_pipeline,
        "encode_texts",
        encode_from(SHARED_VIDEO_VECTORS, encoded_texts),
    )

    summary = mathe_sync_pipeline.run_incremental_mathe_pipeline(
        syncer_with_materials(tmp_path / "syncer.db", SHARED_VIDEO_ROWS)
    )

    assert sorted(encoded_texts) == ["other lesson", "shared lesson"]
    assert summary["processed_new_materials"] == 3
    assert summary["embeddings_created"] == 2
    assert qdrant.get_recommendations("mathe_videos", "598", collection_name=MATHE) == ["700"]
    assert qdrant.get_recommendations("mathe_videos", "657", collection_name=MATHE) == ["700"]
