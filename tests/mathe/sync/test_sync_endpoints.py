"""MathE sync, status and recommendation endpoints, called directly."""

import sys
import types
import asyncio

import pandas as pd
import pytest
from fastapi import BackgroundTasks

from dataset_recsys.workflows import mathe_sync_pipeline
from dataset_recsys.api.routes import mathe
from tests.helpers.claims import ADMIN as ADMIN_CLAIMS
from tests.mathe.sync.pipeline_helpers import FakeSyncer

# Admin callers skip the MathE browse-grant lookup, so these tests need no gateway.


@pytest.mark.parametrize(
    ("endpoint_name", "full"),
    [
        ("sync_data", False),
        ("rebuild_catalog", True),
    ],
)
def test_sync_endpoints_schedule_their_mathe_pipeline(
    endpoint_name, full, monkeypatch, mathe_test_sources
):

    fake_logger = types.SimpleNamespace(
        bind=lambda **kwargs: fake_logger,
        info=lambda *args, **kwargs: None,
        warning=lambda *args, **kwargs: None,
        error=lambda *args, **kwargs: None,
    )
    monkeypatch.setitem(
        sys.modules,
        "structlog",
        types.SimpleNamespace(get_logger=lambda *args, **kwargs: fake_logger),
    )

    qdrant = object()
    monkeypatch.setattr(mathe, "get_qdrant_client", lambda: qdrant)
    monkeypatch.setattr(mathe, "prepare_mathe_sync", lambda *_: mathe_test_sources)
    background_tasks = BackgroundTasks()
    kwargs = {"sources": None} if full else {}
    response = asyncio.run(getattr(mathe, endpoint_name)(background_tasks, **kwargs))

    assert response["status"] == "Accepted"
    assert len(background_tasks.tasks) == 1
    assert background_tasks.tasks[0].func is mathe.run_bound_mathe_sync
    assert background_tasks.tasks[0].args == (mathe.syncer, qdrant, mathe.MATHE_PATH, mathe_test_sources)
    assert background_tasks.tasks[0].kwargs == {"full": full}


def test_sync_routes_are_registered():
    routes_by_path = {route.path: route for route in mathe.router.routes}

    assert routes_by_path["/dataset-recsys/mathe/sync"].endpoint is mathe.sync_data
    assert (
        routes_by_path["/dataset-recsys/mathe/sync/rebuild"].endpoint
        is mathe.rebuild_catalog
    )


def test_document_recommend_endpoint_uses_curricular_pool_ranker(monkeypatch, mathe_test_sources):
    calls = {}
    fake_mathe_client = object()
    fake_qdrant_client = object()

    async def fake_authorized_entity_ids(claims, token):
        calls["token"] = token
        return {ds_id: "dg_ds-browse" for ds_id in mathe_test_sources.browse_ids(videos_only=False)}

    def fake_recommend_from_curricular_pool(**kwargs):
        calls["recommender"] = kwargs
        return ["818", "900"]

    monkeypatch.setattr(
        mathe.security,
        "get_authorized_entity_ids",
        fake_authorized_entity_ids,
    )
    monkeypatch.setattr(mathe, "get_mathe_client", lambda: fake_mathe_client)
    monkeypatch.setattr(mathe, "get_qdrant_client", lambda: fake_qdrant_client)
    monkeypatch.setattr(
        mathe,
        "recommend_from_curricular_pool",
        fake_recommend_from_curricular_pool,
    )

    response = asyncio.run(
        mathe.get_document_recommendations(
            request=mathe.MatheRecsRequest(
                question_id="272",
                question="Differentiate $y = (2x^3 - 5x)^5$.",
                n=2,
            ),
            claims={"sub": "user-1"},
            token="token-1",
        )
    )

    assert calls["token"] == "token-1"
    assert calls["recommender"] == {
        "question_id": 272,
        "question": "Differentiate $y = (2x^3 - 5x)^5$.",
        "k": 2,
        "mathe_mirror_client": fake_mathe_client,
        "qdrant_client": fake_qdrant_client,
    }
    assert response.question_id == "272"
    assert [rec.material_id for rec in response.recommendations] == ["818", "900"]


# This test verifies that the /status endpoint of the MathE API correctly returns the synchronization metadata,
# including the status of the sync, timestamps, and counts of materials in different OCR states.
def test_status_endpoint_returns_sync_metadata_and_failed_material_ids(monkeypatch):
    fake_syncer = types.SimpleNamespace(
        is_running=False,
        get_sync_status=lambda: {
            "sync_status": "completed",
            "last_sync_started_at": "2026-05-13T10:24:18Z",
            "last_sync_completed_at": "2026-05-13T10:31:42Z",
            "embeddings_created": 461,
            "ranking_refresh": {"status": "completed", "question_count": 12},
        },
        get=lambda: pd.DataFrame(
            [
                {"status": "completed", "material_id": "6.pdf"},
                {"status": "completed", "material_id": "7.pdf"},
                {"status": "pending", "material_id": "8.pdf"},
                {"status": "failed", "material_id": "70.pdf"},
            ]
        ),
    )
    monkeypatch.setattr(mathe, "syncer", fake_syncer)

    response = asyncio.run(mathe.get_status(claims=ADMIN_CLAIMS, token="test-token"))

    assert response["sync_status"] == "completed"
    assert response["total_materials"] == 4
    assert response["ocr_completed_materials"] == 2
    assert response["ocr_pending_materials"] == 1
    assert response["ocr_failed_material_ids"] == ["70.pdf"]
    assert response["embeddings_created"] == 461
    assert response["ranking_refresh"] == {"status": "completed", "question_count": 12}
    # A syncer without the registry checks reports no gaps.
    assert response["document_registry_gaps"] == []
    assert response["video_registry_gaps"] == []


def test_status_endpoint_lists_video_registry_gaps(monkeypatch):
    fake_syncer = types.SimpleNamespace(
        is_running=False,
        get_sync_status=lambda: {"sync_status": "completed"},
        get=lambda: pd.DataFrame([{"status": "completed", "material_id": "6.pdf"}]),
        get_video_registry_gaps=lambda: [
            {"platform_material_id": "487", "video_id": None, "link": "https://vimeo.com/1", "reason": "unrecognised_link"},
            {"platform_material_id": "515", "video_id": "removedVid1", "link": "removedVid1", "reason": "video_unavailable"},
        ],
    )
    monkeypatch.setattr(mathe, "syncer", fake_syncer)

    response = asyncio.run(mathe.get_status(claims=ADMIN_CLAIMS, token="test-token"))

    assert response["video_registry_gaps"] == [
        {"material_id": "487", "video_id": None, "link": "https://vimeo.com/1", "reason": "unrecognised_link"},
        {"material_id": "515", "video_id": "removedVid1", "link": "removedVid1", "reason": "video_unavailable"},
    ]
    assert response["document_registry_gaps"] == []


def test_status_endpoint_lists_document_registry_gaps(monkeypatch):
    fake_syncer = types.SimpleNamespace(
        is_running=False,
        get_sync_status=lambda: {"sync_status": "completed"},
        get=lambda: pd.DataFrame([{"status": "completed", "material_id": "6.pdf"}]),
        get_document_registry_gaps=lambda: [
            {"platform_material_id": "222", "file_ext": "pdf", "reason": "missing_source_file"},
            {"platform_material_id": "224", "file_ext": "doc", "reason": "unsupported_extension"},
            {"platform_material_id": "271", "file_ext": "pdf", "reason": "not_in_registry"},
        ],
    )
    monkeypatch.setattr(mathe, "syncer", fake_syncer)

    response = asyncio.run(mathe.get_status(claims=ADMIN_CLAIMS, token="test-token"))

    assert response["document_registry_gaps"] == [
        {"material_id": "222", "file_ext": "pdf", "reason": "missing_source_file"},
        {"material_id": "224", "file_ext": "doc", "reason": "unsupported_extension"},
        {"material_id": "271", "file_ext": "pdf", "reason": "not_in_registry"},
    ]


@pytest.mark.parametrize("should_fail", [False, True])
def test_ranking_refresh_reports_outcome_without_failing_sync(tmp_path, monkeypatch, should_fail):
    fake_syncer = FakeSyncer(tmp_path / "unused.db")
    fake_syncer.status = {"sync_status": "running", "last_sync_started_at": "generation"}
    mirror = types.SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(mathe_sync_pipeline, "precomputed_rankings_enabled", lambda: True)
    monkeypatch.setattr(mathe_sync_pipeline, "MatheMirrorClient", lambda: mirror)

    def refresh(*args, **kwargs):
        if should_fail:
            raise RuntimeError("refresh failed")
        return 12

    monkeypatch.setattr(mathe_sync_pipeline, "refresh_question_rankings", refresh)
    mathe_sync_pipeline._refresh_precomputed_rankings(fake_syncer, object(), "generation")

    result = fake_syncer.status["ranking_refresh"]
    assert result["status"] == ("failed" if should_fail else "completed")
    assert result["started_at"] and result["completed_at"]
    if not should_fail:
        assert result["question_count"] == 12

# It simulates a scenario where the last sync was marked as "running" but the heartbeat timestamp is old,
# indicating that the sync process may have stalled.
def test_status_endpoint_marks_old_running_sync_as_stale(monkeypatch):
    fake_syncer = types.SimpleNamespace(
        is_running=False,
        get_sync_status=lambda: {
            "sync_status": "running",
            "last_sync_started_at": "2000-01-01T10:24:18Z",
            "last_sync_heartbeat_at": "2000-01-01T10:25:18Z",
            "last_sync_completed_at": None,
            "embeddings_created": 12,
        },
        get=lambda: pd.DataFrame(
            [{"status": "pending", "material_id": "8.pdf"}]
        ),
    )
    monkeypatch.setattr(mathe, "syncer", fake_syncer)

    response = asyncio.run(mathe.get_status(claims=ADMIN_CLAIMS, token="test-token"))

    assert response["sync_status"] == "stale"
    assert response["last_sync_heartbeat_at"] == "2000-01-01T10:25:18Z"
    assert response["ocr_pending_materials"] == 1
    assert response["embeddings_created"] == 12

# Completed and failed entries are terminal states for the current batch processor.
