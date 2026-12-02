"""Access rules for the dataset existence check (POST /dataset-recsys/dataset/exist)."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from dataset_recsys.api.routes import datagems_admin
from dataset_recsys.api.security import security

ENDPOINT = "/dataset-recsys/dataset/exist"
REGISTERED = {"ds_public", "ds_private", "ds_other_role"}


@pytest.fixture
def api(monkeypatch):
    app = FastAPI()
    app.include_router(datagems_admin.router)
    state = {
        "claims": {"sub": "test-user", "realm_access": {"roles": ["dg_user"]}},
        "grants": {},
        "grant_calls": [],
        "storage_calls": [],
    }
    app.dependency_overrides[security.get_current_user_claims] = lambda: state["claims"]

    class Storage:
        def check_existence_batch(self, application, entity_ids):
            state["storage_calls"].append((application, list(entity_ids)))
            return {e: e in REGISTERED for e in entity_ids}

    async def grants(claims, token):
        state["grant_calls"].append(token)
        return None if security.has_privileged_read_role(claims) else state["grants"]

    monkeypatch.setattr(datagems_admin, "qdrant_client", Storage())
    monkeypatch.setattr(security, "get_authorized_entity_ids", grants)
    return TestClient(app), state


def check(client, entity_ids, authenticated=True):
    headers = {"Authorization": "Bearer test-token"} if authenticated else {}
    return client.post(ENDPOINT, json=entity_ids, headers=headers)


def test_regular_user_sees_only_datasets_they_can_browse(api):
    client, state = api
    state["grants"] = {
        "ds_public": "dg_ds-browse",
        "ds_missing": "dg_ds-browse",
        "ds_other_role": "dg_ds-edit",
    }

    response = check(client, ["ds_public", "ds_private", "ds_other_role", "ds_missing"])

    assert response.status_code == 200
    assert response.json() == {
        "ds_public": True,       # granted and registered
        "ds_private": False,     # registered, but no grant: must not leak
        "ds_other_role": False,  # registered, but the grant is not dg_ds-browse
        "ds_missing": False,     # granted, but not registered
    }
    assert state["grant_calls"] == ["test-token"]


def test_ungranted_ids_are_never_sent_to_storage(api):
    client, state = api
    state["grants"] = {"ds_public": "dg_ds-browse"}

    check(client, ["ds_public", "ds_private"])

    assert state["storage_calls"] == [(datagems_admin.DEFAULT_APPLICATION, ["ds_public"])]


def test_user_with_no_grants_gets_all_false_without_storage_lookup(api):
    client, state = api

    response = check(client, ["ds_public", "ds_private"])

    assert response.status_code == 200
    assert response.json() == {"ds_public": False, "ds_private": False}
    assert state["storage_calls"] == []


@pytest.mark.parametrize("role", ["dg_admin", "dg_system"])
def test_privileged_roles_see_every_dataset(api, role):
    client, state = api
    state["claims"]["realm_access"]["roles"] = [role]

    response = check(client, ["ds_public", "ds_private", "ds_missing"])

    assert response.status_code == 200
    assert response.json() == {"ds_public": True, "ds_private": True, "ds_missing": False}


def test_user_without_platform_role_is_forbidden(api):
    client, state = api
    state["claims"]["realm_access"]["roles"] = []
    state["grants"] = {"ds_public": "dg_ds-browse"}

    assert check(client, ["ds_public"]).status_code == 403


def test_authentication_is_required(api):
    client, _ = api
    assert check(client, ["ds_public"], authenticated=False).status_code == 401


def test_empty_list_is_rejected(api):
    client, state = api

    response = check(client, [])

    assert response.status_code == 422
    assert state["grant_calls"] == []


def test_storage_failure_returns_500(api, monkeypatch):
    client, state = api
    state["grants"] = {"ds_public": "dg_ds-browse"}

    class BrokenStorage:
        def check_existence_batch(self, application, entity_ids):
            raise RuntimeError("qdrant down")

    monkeypatch.setattr(datagems_admin, "qdrant_client", BrokenStorage())

    response = check(client, ["ds_public"])

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal Server Error"}


def test_curator_sees_only_datasets_they_can_browse(api):
    client, state = api
    state["claims"]["realm_access"]["roles"] = ["dg_dataset-curator"]
    state["grants"] = {"ds_public": "dg_ds-browse"}

    response = check(client, ["ds_public", "ds_private"])

    assert response.status_code == 200
    assert response.json() == {"ds_public": True, "ds_private": False}
