"""POST /dataset/remove takes a dataset out of the index and out of its neighbours' lists."""

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from dataset_recsys.api.error_handlers import register_error_handlers
from dataset_recsys.api.routes import datagems_admin
from tests.helpers.api import assert_error

URL = "/dataset-recsys/dataset/remove"
HEADERS = {"Authorization": "Bearer test-token"}
APP = datagems_admin.DEFAULT_APPLICATION


@pytest.fixture
def client(monkeypatch, fake_auth, qdrant):
    app = fake_auth.install(FastAPI())
    app.include_router(datagems_admin.router)
    register_error_handlers(app)
    fake_auth.as_caller("admin")

    qdrant.store_embeddings(
        application=APP,
        dataset_ids=["a", "b", "c"],
        embeddings=np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]]),
        embedding_inputs=["a", "b", "c"],
        embedding_model="test-model",
    )
    qdrant.store_recommendations(APP, {"a": {"b": 0.9, "c": 0.1}, "b": {"a": 0.9, "c": 0.2}, "c": {"a": 0.1}})
    monkeypatch.setattr(datagems_admin, "qdrant_client", qdrant)
    return TestClient(app, raise_server_exceptions=False)


def remove(client, entity_id):
    return client.post(URL, params={"entity_id": entity_id}, headers=HEADERS)


def test_removed_dataset_leaves_the_index_and_every_neighbour_list(client, qdrant):
    response = remove(client, "a")

    assert response.status_code == 200
    assert response.json()["status"] == "success"
    assert not qdrant.exists("a")
    assert qdrant.get_recommendations(APP, "b") == ["c"]
    assert qdrant.get_recommendations(APP, "c") == []
    assert qdrant.find_entities_recommending(APP, "a") == []


def test_unknown_dataset_is_404(client):
    assert_error(remove(client, "missing"), 404)


def test_blank_dataset_id_is_422(client):
    assert_error(remove(client, "   "), 422)


def test_storage_failure_is_500_without_internal_details(client, monkeypatch, qdrant):
    def broken(*args, **kwargs):
        raise RuntimeError("qdrant at 10.0.0.5 is down")

    monkeypatch.setattr(qdrant, "find_entities_recommending", broken)

    response = remove(client, "a")

    assert_error(response, 500)
    assert "10.0.0.5" not in response.text
