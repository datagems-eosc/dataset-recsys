"""/dataset/update_metadata must actually re-add the dataset after removing it."""

import pytest
from fastapi.testclient import TestClient

from dataset_recsys.api import main
from dataset_recsys.api.routes import datagems_admin
from dataset_recsys.api.security import security
from dataset_recsys.workflows import dataset_removal
from tests.helpers.claims import ADMIN

URL = "/dataset-recsys/dataset/update_metadata"


class FakeMoma:
    def __init__(self, user_token=None):
        pass

    def get_from_external(self, entity_id):
        pass

    def to_dataset_profile(self):
        return {"id": "ds_1"}


@pytest.fixture
def setup(monkeypatch):
    calls = []

    async def fake_removal(**kwargs):
        return True

    def fake_add(profile, **kwargs):
        calls.append(profile)
        return state["added"]

    state = {"added": True}
    monkeypatch.setattr(datagems_admin.qdrant_client, "check_existence_batch", lambda app, ids: {i: True for i in ids})
    monkeypatch.setattr(datagems_admin.qdrant_client, "exists", lambda entity_id: True)
    datagems_admin._JOBS.clear()
    monkeypatch.setattr(datagems_admin, "MomaDataset", FakeMoma)
    monkeypatch.setattr(dataset_removal, "dataset_removal", fake_removal)
    monkeypatch.setattr(datagems_admin, "process_incremental_update", fake_add)
    main.app.dependency_overrides[security.get_current_user_claims] = lambda: ADMIN
    yield TestClient(main.app, raise_server_exceptions=False), calls, state
    main.app.dependency_overrides.clear()


def status(client):
    return client.post("/dataset-recsys/dataset/status", params={"entity_id": "ds_1"}, headers={"Authorization": "Bearer t"}).json()


def test_update_metadata_re_adds_dataset(setup):
    client, calls, _ = setup
    r = client.post(URL, params={"entity_id": "ds_1"}, headers={"Authorization": "Bearer t"})
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "accepted"
    assert calls == [{"id": "ds_1"}]
    assert status(client)["state"] == "succeeded"


def test_update_metadata_reports_failed_re_add(setup):
    client, calls, state = setup
    state["added"] = False
    r = client.post(URL, params={"entity_id": "ds_1"}, headers={"Authorization": "Bearer t"})
    assert r.json()["status"] == "accepted"
    assert len(calls) == 1
    assert status(client)["state"] == "failed"


def test_update_is_refused_while_an_add_is_running(setup):
    client, calls, _ = setup
    assert datagems_admin._claim_job("ds_1")
    r = client.post(URL, params={"entity_id": "ds_1"}, headers={"Authorization": "Bearer t"})
    assert r.json()["status"] == "in_progress"
    assert calls == []


def test_second_add_is_refused_while_the_first_is_running(setup):
    client, calls, _ = setup
    assert datagems_admin._claim_job("ds_1")
    r = client.post("/dataset-recsys/dataset/add", params={"entity_id": "ds_1"}, headers={"Authorization": "Bearer t"})
    assert r.status_code == 200
    assert r.json()["status"] == "in_progress"
    assert calls == []
