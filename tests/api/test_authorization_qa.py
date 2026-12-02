"""Authorization rules from the DataGEMS authorization QA (issue #21).

Each endpoint is exercised with an admin, a system client, a curator, a user
with a browse grant on the MathE dataset and a user without one.
"""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from dataset_recsys.api.routes import health, mathe
from dataset_recsys.api.security import security

CALLERS = {
    "admin": (["dg_admin"], {}),
    "system": (["dg_system"], {}),
    "curator": (["dg_dataset-curator"], {}),
    "user_with_grant": (["dg_user"], {mathe.MATHE_DATASET_ID: "dg_ds-browse"}),
    "user_without_grant": (["dg_user"], {}),
    "legacy_user_role": (["user"], {mathe.MATHE_DATASET_ID: "dg_ds-browse"}),
}


@pytest.fixture
def api(monkeypatch):
    app = FastAPI()
    app.include_router(health.router)
    app.include_router(mathe.router)
    state = {"claims": None, "grants": {}, "background": []}
    app.dependency_overrides[security.get_current_user_claims] = lambda: state["claims"]

    async def grants(claims, token):
        return None if security.has_privileged_read_role(claims) else state["grants"]

    class Storage:
        def get_schema_overview(self):
            return {"collections": []}

    class Syncer:
        def get(self):
            import pandas as pd
            return pd.DataFrame(columns=["status", "material_id"])

        def get_sync_status(self):
            return {"status": "completed"}

        def get_video_registry_gaps(self):
            return []

        def get_document_registry_gaps(self):
            return []

    monkeypatch.setattr(security, "get_authorized_entity_ids", grants)
    monkeypatch.setattr(health, "get_qdrant_client", lambda: Storage())
    monkeypatch.setattr(mathe, "syncer", Syncer())
    monkeypatch.setattr(mathe, "run_incremental_mathe_pipeline", lambda s: state["background"].append("sync"))
    monkeypatch.setattr(mathe, "run_full_mathe_pipeline", lambda s: state["background"].append("rebuild"))

    def as_caller(name):
        roles, caller_grants = CALLERS[name]
        state["claims"] = {"sub": name, "realm_access": {"roles": roles}}
        state["grants"] = caller_grants

    return TestClient(app, raise_server_exceptions=False), state, as_caller


HEADERS = {"Authorization": "Bearer test-token"}


def status_of(client, method, path, authenticated=True):
    headers = HEADERS if authenticated else {}
    return client.request(method, path, headers=headers).status_code


# --- /debug/schema: admin and system only -----------------------------------

@pytest.mark.parametrize(
    "caller, expected",
    [("admin", 200), ("system", 200), ("curator", 403), ("user_with_grant", 403), ("user_without_grant", 403)],
)
def test_debug_schema_is_restricted_to_admin_and_system(api, caller, expected):
    client, _, as_caller = api
    as_caller(caller)
    assert status_of(client, "GET", "/dataset-recsys/debug/schema") == expected


def test_debug_schema_requires_a_token(api):
    client, _, as_caller = api
    as_caller("admin")
    assert status_of(client, "GET", "/dataset-recsys/debug/schema", authenticated=False) == 401


def test_health_endpoints_stay_public(api, monkeypatch):
    client, _, _ = api

    class Healthy:
        def check_connection(self):
            return True

    monkeypatch.setattr(health, "get_qdrant_client", lambda: Healthy())
    assert client.get("/dataset-recsys/").status_code == 200


# --- MathE sync and rebuild: processing roles only ---------------------------

@pytest.mark.parametrize("path, job", [("/dataset-recsys/mathe/sync", "sync"), ("/dataset-recsys/mathe/sync/rebuild", "rebuild")])
@pytest.mark.parametrize(
    "caller, expected",
    [
        ("admin", 200),
        ("system", 200),
        ("curator", 200),
        ("user_with_grant", 403),
        ("user_without_grant", 403),
        ("legacy_user_role", 403),
    ],
)
def test_mathe_processing_needs_admin_system_or_curator(api, path, job, caller, expected):
    client, state, as_caller = api
    as_caller(caller)
    assert status_of(client, "POST", path) == expected
    assert state["background"] == ([job] if expected == 200 else [])


# --- MathE status: dg_user plus a browse grant -------------------------------

@pytest.mark.parametrize(
    "caller, expected",
    [
        ("admin", 200),
        ("system", 200),
        ("user_with_grant", 200),
        ("user_without_grant", 403),
        ("curator", 403),
        ("legacy_user_role", 403),
    ],
)
def test_mathe_status_requires_browse_grant(api, caller, expected):
    client, _, as_caller = api
    as_caller(caller)
    assert status_of(client, "GET", "/dataset-recsys/mathe/status") == expected


# --- MathE recommendations: the non-standard "user" role is not accepted ------

@pytest.mark.parametrize("content", ["documents", "videos"])
@pytest.mark.parametrize(
    "caller, expected",
    [("user_without_grant", 403), ("curator", 403), ("legacy_user_role", 403)],
)
def test_mathe_recommendations_reject_callers_without_access(api, content, caller, expected):
    client, _, as_caller = api
    as_caller(caller)
    response = client.post(
        f"/dataset-recsys/mathe/recommend/{content}",
        headers=HEADERS,
        json={"question_id": "1", "question": "What is a derivative?", "n": 1},
    )
    assert response.status_code == expected
