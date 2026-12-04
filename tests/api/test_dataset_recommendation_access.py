"""Dataset authorization at both recommendation API entry points."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from dataset_recsys.api.error_handlers import register_error_handlers
from dataset_recsys.api.routes import datagems
from tests.helpers.api import assert_error
from tests.helpers.claims import claims


@pytest.fixture
def api(monkeypatch, fake_auth):
    app = fake_auth.install(FastAPI())
    app.include_router(datagems.router)
    register_error_handlers(app)

    class Storage:
        def get_entity_status(self, application, entity_id):
            return "AVAILABLE"

        def get_recommendations(self, application, entity_id, limit):
            return ["restricted", "allowed", "wrong-role", "also-allowed"]

    monkeypatch.setattr(datagems, "qdrant_client", Storage())
    monkeypatch.setattr(datagems, "write_request_log_to_sqlite", lambda **kwargs: None)
    return TestClient(app), fake_auth

def request(client, endpoint, authenticated=True):
    headers = {"Authorization": "Bearer test-token"} if authenticated else {}
    if endpoint == "direct":
        return client.post("/dataset-recsys/recommend", params={"entity_id": "source", "n": 2}, headers=headers)
    return client.post(
        "/dataset-recsys/recommend/ap",
        headers=headers,
        json={
            "nodes": [
                {"id": "op", "labels": ["DatasetRecommender_Operator"], "properties": {"n": 2}},
                {"id": "source", "labels": ["sc:Dataset"], "properties": {}},
            ],
            "edges": [{"from": "source", "to": "op", "labels": ["input"]}],
        },
    )


def recommendation_ids(response, endpoint):
    body = response.json()
    if endpoint == "direct":
        return [item["entity_id"] for item in body["recommendations"]]
    return [edge["to"] for edge in body["edges"] if "output" in edge["labels"]]


@pytest.mark.parametrize("endpoint", ["direct", "ap"])
@pytest.mark.parametrize("role", ["dg_admin", "dg_system"])
def test_privileged_roles_keep_global_access(api, endpoint, role):
    client, auth = api
    auth.claims = claims(role)
    response = request(client, endpoint)
    assert response.status_code == 200
    assert recommendation_ids(response, endpoint) == ["restricted", "allowed"]


@pytest.mark.parametrize("endpoint", ["direct", "ap"])
def test_browse_grants_allow_source_and_filter_results_before_limit(api, endpoint):
    client, auth = api
    auth.grants = {
        "source": "dg_ds-browse", "allowed": "dg_ds-browse",
        "wrong-role": "other-role", "also-allowed": "dg_ds-browse",
    }
    response = request(client, endpoint)
    assert response.status_code == 200
    assert recommendation_ids(response, endpoint) == ["allowed", "also-allowed"]


@pytest.mark.parametrize("endpoint", ["direct", "ap"])
def test_missing_source_grant_is_forbidden(api, endpoint):
    client, auth = api
    auth.grants = {"allowed": "dg_ds-browse"}
    assert_error(request(client, endpoint), 403)


@pytest.mark.parametrize("endpoint", ["direct", "ap"])
def test_user_without_platform_role_is_forbidden_even_with_browse_grant(api, endpoint):
    client, auth = api
    auth.claims = claims()
    auth.grants = {"source": "dg_ds-browse", "allowed": "dg_ds-browse"}
    assert_error(request(client, endpoint), 403)


@pytest.mark.parametrize("endpoint", ["direct", "ap"])
def test_authentication_is_required(api, endpoint):
    client, _ = api
    assert_error(request(client, endpoint, authenticated=False), 401)


@pytest.mark.parametrize("endpoint", ["direct", "ap"])
def test_curator_reads_are_filtered_by_browse_grants(api, endpoint):
    client, auth = api
    auth.claims = claims("dg_dataset-curator")
    auth.grants = {"source": "dg_ds-browse", "allowed": "dg_ds-browse"}
    response = request(client, endpoint)
    assert response.status_code == 200
    assert recommendation_ids(response, endpoint) == ["allowed"]


@pytest.mark.parametrize("endpoint", ["direct", "ap"])
def test_curator_without_source_grant_is_forbidden(api, endpoint):
    client, auth = api
    auth.claims = claims("dg_dataset-curator")
    auth.grants = {"allowed": "dg_ds-browse"}
    assert_error(request(client, endpoint), 403)


def test_unknown_dataset_without_grant_returns_403_not_404(api, monkeypatch):
    client, auth = api

    class EmptyStorage:
        def get_entity_status(self, application, entity_id):
            return "NOT_FOUND"

    monkeypatch.setattr(datagems, "qdrant_client", EmptyStorage())
    assert_error(request(client, "direct"), 403)


def test_unknown_dataset_with_grant_returns_404(api, monkeypatch):
    client, auth = api
    auth.grants = {"source": "dg_ds-browse"}

    class EmptyStorage:
        def get_entity_status(self, application, entity_id):
            return "NOT_FOUND"

    monkeypatch.setattr(datagems, "qdrant_client", EmptyStorage())
    assert_error(request(client, "direct"), 404)
