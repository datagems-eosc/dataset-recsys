"""The dataset management and MathE endpoints write one request-log row per request."""

import asyncio

import numpy as np
import pytest
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.testclient import TestClient

from dataset_recsys.api.error_handlers import register_error_handlers
from dataset_recsys.api.routes import datagems_admin, mathe
from tests.helpers.request_log import request_log_rows

HEADERS = {"Authorization": "Bearer test-token"}
APP = datagems_admin.DEFAULT_APPLICATION


@pytest.fixture
def admin_client(monkeypatch, fake_auth, qdrant):
    app = fake_auth.install(FastAPI())
    app.include_router(datagems_admin.router)
    register_error_handlers(app)
    fake_auth.as_caller("admin")

    qdrant.store_embeddings(
        application=APP,
        dataset_ids=["a", "b"],
        embeddings=np.array([[1.0, 0.0], [0.9, 0.1]]),
        embedding_inputs=["a", "b"],
        embedding_model="test-model",
    )
    qdrant.store_recommendations(APP, {"a": {"b": 0.9}, "b": {"a": 0.9}})
    monkeypatch.setattr(datagems_admin, "qdrant_client", qdrant)
    datagems_admin._JOBS.clear()
    return TestClient(app, raise_server_exceptions=False)


def _only_row(request_log_db):
    rows = request_log_rows(request_log_db)
    assert len(rows) == 1, rows
    return rows[0]


@pytest.mark.parametrize(
    ("entity_id", "status"),
    [("a", 200), ("missing", 404), ("   ", 422)],
)
def test_remove_records_the_outcome(admin_client, request_log_db, entity_id, status):
    response = admin_client.post("/dataset-recsys/dataset/remove", params={"entity_id": entity_id}, headers=HEADERS)
    assert response.status_code == status

    row = _only_row(request_log_db)
    assert row["action"] == "remove_dataset"
    assert row["user_id"] == "admin"
    assert row["entity_id"] == entity_id.strip()
    assert row["status_code"] == status
    assert row["requested_n"] is None


def test_status_check_is_recorded(admin_client, request_log_db):
    admin_client.post("/dataset-recsys/dataset/status", params={"entity_id": "a"}, headers=HEADERS)

    row = _only_row(request_log_db)
    assert (row["action"], row["entity_id"], row["status_code"]) == ("dataset_status", "a", 200)


def test_existence_check_records_how_many_ids_were_asked_for(admin_client, request_log_db):
    response = admin_client.post("/dataset-recsys/dataset/exist", json=["a", "b", "missing"], headers=HEADERS)
    assert response.status_code == 200

    row = _only_row(request_log_db)
    assert row["action"] == "check_existence"
    assert row["entity_id"] is None
    assert row["requested_n"] == 3
    assert row["status_code"] == 200


def test_unexpected_failure_is_recorded_as_500(admin_client, request_log_db, monkeypatch, qdrant):
    def broken(*args, **kwargs):
        raise RuntimeError("storage down")

    monkeypatch.setattr(qdrant, "find_entities_recommending", broken)

    response = admin_client.post("/dataset-recsys/dataset/remove", params={"entity_id": "a"}, headers=HEADERS)
    assert response.status_code == 500

    assert _only_row(request_log_db)["status_code"] == 500


def _mathe_request():
    return mathe.MatheRecsRequest(question_id=" 272 ", question="Explain the chain rule.", n=2)


@pytest.mark.parametrize(
    ("endpoint", "action"),
    [
        (mathe.get_document_recommendations, "get_mathe_document_recommendations"),
        (mathe.get_video_recommendations, "get_mathe_video_recommendations"),
    ],
)
def test_mathe_recommendations_are_recorded(monkeypatch, mathe_test_sources, request_log_db, endpoint, action):
    async def browse_everything(claims, token):
        return {ds_id: "dg_ds-browse" for ds_id in mathe_test_sources.browse_ids(videos_only=False)}

    monkeypatch.setattr(mathe.security, "get_authorized_entity_ids", browse_everything)
    monkeypatch.setattr(mathe, "get_mathe_client", lambda: object())
    monkeypatch.setattr(mathe, "get_qdrant_client", lambda: object())
    monkeypatch.setattr(mathe, "recommend_from_curricular_pool", lambda **kwargs: ["818"])
    monkeypatch.setattr(mathe, "recommend_videos_for_question", lambda **kwargs: ["901"])

    asyncio.run(endpoint(request=_mathe_request(), claims={"sub": "user-1"}, token="t"))

    row = _only_row(request_log_db)
    assert row["action"] == action
    assert row["user_id"] == "user-1"
    assert row["entity_id"] == "272"
    assert row["requested_n"] == 2
    assert row["status_code"] == 200


def test_mathe_request_without_a_grant_is_recorded_as_403(monkeypatch, mathe_test_sources, request_log_db):
    async def no_grants(claims, token):
        return {}

    monkeypatch.setattr(mathe.security, "get_authorized_entity_ids", no_grants)

    with pytest.raises(HTTPException):
        asyncio.run(
            mathe.get_document_recommendations(request=_mathe_request(), claims={"sub": "user-1"}, token="t")
        )

    assert _only_row(request_log_db)["status_code"] == 403


def test_mathe_sync_is_recorded(monkeypatch, mathe_test_sources, request_log_db):
    monkeypatch.setattr(mathe, "get_qdrant_client", lambda: object())
    monkeypatch.setattr(mathe, "prepare_mathe_sync", lambda *_: mathe_test_sources)

    asyncio.run(mathe.sync_data(BackgroundTasks(), claims={"sub": "admin"}, token="t"))

    row = _only_row(request_log_db)
    assert (row["action"], row["user_id"], row["status_code"]) == ("mathe_sync_data", "admin", 200)
