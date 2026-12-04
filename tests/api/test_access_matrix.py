"""Who may call the dataset management endpoints (DataGEMS authorization rules).

Every endpoint is called by each caller in ``CALLERS`` and without a token.
Refusals must use the common DataGEMS error format.

These are processing operations: admin, system and curator may run them on any
dataset, and a plain ``dg_user`` may not, whatever grants it holds.
"""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from dataset_recsys.api.error_handlers import register_error_handlers
from dataset_recsys.api.routes import datagems_admin
from dataset_recsys.workflows import dataset_removal
from tests.helpers.api import assert_error

DATASET = "ds_1"
HEADERS = {"Authorization": "Bearer test-token"}

ENDPOINTS = [
    "/dataset-recsys/dataset/status",
    "/dataset-recsys/dataset/add",
    "/dataset-recsys/dataset/update_metadata",
    "/dataset-recsys/dataset/remove",
]

EXPECTED = [
    ("admin", 200),
    ("system", 200),
    ("curator", 200),
    ("user_with_grant", 403),
    ("user_without_grant", 403),
]


class FakeMoma:
    def __init__(self, user_token=None):
        pass

    def get_from_external(self, entity_id):
        pass

    def to_dataset_profile(self):
        return {"id": DATASET}


class FakeStorage:
    """Answers as if the dataset were not indexed, except where an update or removal needs it."""

    def exists(self, entity_id):
        return False

    def check_existence_batch(self, application, entity_ids):
        return {entity_id: True for entity_id in entity_ids}


@pytest.fixture
def client(monkeypatch, fake_auth):
    app = fake_auth.install(FastAPI())
    app.include_router(datagems_admin.router)
    register_error_handlers(app)

    async def removed(**kwargs):
        return True

    monkeypatch.setattr(datagems_admin, "qdrant_client", FakeStorage())
    monkeypatch.setattr(datagems_admin, "MomaDataset", FakeMoma)
    monkeypatch.setattr(datagems_admin, "process_incremental_update", lambda profile, **kwargs: True)
    monkeypatch.setattr(dataset_removal, "dataset_removal", removed)
    datagems_admin._JOBS.clear()
    yield TestClient(app, raise_server_exceptions=False)
    datagems_admin._JOBS.clear()


@pytest.mark.parametrize("endpoint", ENDPOINTS)
@pytest.mark.parametrize("caller, expected", EXPECTED)
def test_management_endpoints_by_caller(client, fake_auth, endpoint, caller, expected):
    fake_auth.as_caller(caller, dataset_ids=[DATASET])

    response = client.post(endpoint, params={"entity_id": DATASET}, headers=HEADERS)

    if expected == 200:
        assert response.status_code == 200, response.text
    else:
        assert_error(response, expected)


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_management_endpoints_require_a_token(client, endpoint):
    assert_error(client.post(endpoint, params={"entity_id": DATASET}), 401)
