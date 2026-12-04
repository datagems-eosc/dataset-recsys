"""Authorization rules from the DataGEMS authorization QA (issue #21).

Each endpoint is exercised with an admin, a system client, a curator, a user
with and without grants on the MathE source datasets.
"""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from dataset_recsys.api.error_handlers import register_error_handlers
from dataset_recsys.api.routes import health, mathe
from tests.helpers.api import assert_error
from tests.helpers.claims import claims

CALLERS = {
    "admin": (["dg_admin"], None),
    "system": (["dg_system"], None),
    "curator": (["dg_dataset-curator"], None),
    "user_with_grant": (["dg_user"], "both"),
    "user_with_relational_grant": (["dg_user"], "relational"),
    "user_with_document_grant": (["dg_user"], "document"),
    "user_without_grant": (["dg_user"], None),
    "legacy_user_role": (["user"], "both"),
}


@pytest.fixture
def api(monkeypatch, fake_auth, mathe_test_sources):
    app = fake_auth.install(FastAPI())
    app.include_router(health.router)
    app.include_router(mathe.router)
    register_error_handlers(app)
    state = {"background": []}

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

    monkeypatch.setattr(health, "get_qdrant_client", lambda: Storage())
    monkeypatch.setattr(mathe, "syncer", Syncer())
    monkeypatch.setattr(mathe, "get_qdrant_client", lambda: Storage())
    monkeypatch.setattr(mathe, "prepare_mathe_sync", lambda *_: mathe_test_sources)
    monkeypatch.setattr(
        mathe, "run_bound_mathe_sync",
        lambda *args, full: state["background"].append("rebuild" if full else "sync"),
    )
    monkeypatch.setattr(mathe, "get_mathe_client", lambda: object())
    monkeypatch.setattr(mathe, "recommend_videos_for_question", lambda **kwargs: ["1"])
    monkeypatch.setattr(mathe, "recommend_from_curricular_pool", lambda **kwargs: ["2"])
    monkeypatch.setenv("MATHE_PRECOMPUTED_RANKINGS", "false")

    def as_caller(name):
        roles, caller_grants = CALLERS[name]
        fake_auth.claims = claims(*roles, sub=name)
        fake_auth.grants = {
            str(dataset_id): "dg_ds-browse"
            for kind, dataset_id in (
                ("document", mathe_test_sources.document_dataset_id),
                ("relational", mathe_test_sources.relational_dataset_id),
            )
            if caller_grants in {"both", kind}
        }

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


@pytest.mark.parametrize("path", ["/dataset-recsys/", "/dataset-recsys/health"])
def test_health_endpoints_stay_public(api, monkeypatch, path):
    client, _, _ = api

    class Healthy:
        def check_connection(self):
            return True

    monkeypatch.setattr(health, "get_qdrant_client", lambda: Healthy())
    assert client.get(path).status_code == 200


@pytest.mark.parametrize(
    "method, path",
    [
        ("POST", "/dataset-recsys/mathe/sync"),
        ("POST", "/dataset-recsys/mathe/sync/rebuild"),
        ("GET", "/dataset-recsys/mathe/status"),
        ("POST", "/dataset-recsys/mathe/recommend/documents"),
        ("POST", "/dataset-recsys/mathe/recommend/videos"),
    ],
)
def test_mathe_endpoints_require_a_token(api, method, path):
    client, _, _ = api
    assert_error(client.request(method, path), 401)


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
        ("user_with_relational_grant", 403),
        ("user_with_document_grant", 403),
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

@pytest.mark.parametrize(
    "caller, document_status, video_status",
    [
        ("admin", 200, 200),
        ("system", 200, 200),
        ("user_with_grant", 200, 200),
        ("user_with_relational_grant", 403, 200),
        ("user_with_document_grant", 403, 403),
        ("user_without_grant", 403, 403),
        ("curator", 403, 403),
        ("legacy_user_role", 403, 403),
        (None, 401, 401),
    ],
)
def test_mathe_recommendations_require_grants_for_their_sources(api, caller, document_status, video_status):
    client, _, as_caller = api
    if caller:
        as_caller(caller)
    for content, expected in (("documents", document_status), ("videos", video_status)):
        response = client.post(
            f"/dataset-recsys/mathe/recommend/{content}",
            headers=HEADERS if caller else {},
            json={"question_id": "1", "question": "What is a derivative?", "n": 1},
        )
        assert response.status_code == expected


def test_curator_cannot_choose_catalog_sources(api, mathe_test_sources):
    client, state, as_caller = api
    as_caller("curator")
    response = client.post(
        "/dataset-recsys/mathe/sync/rebuild", headers=HEADERS,
        json=mathe_test_sources.model_dump(mode="json"),
    )
    assert response.status_code == 403
    assert state["background"] == []


@pytest.mark.parametrize(
    "caller, expected",
    [("user_with_grant", 503), ("user_without_grant", 403), ("admin", 200), ("system", 200)],
)
def test_unbound_catalog_respects_role_and_grants(api, monkeypatch, caller, expected):
    client, _, as_caller = api
    as_caller(caller)
    monkeypatch.setattr(mathe, "read_mathe_catalog_sources", lambda *_: None)
    response = client.post(
        "/dataset-recsys/mathe/recommend/videos", headers=HEADERS,
        json={"question_id": "1", "question": "What is a derivative?"},
    )
    assert response.status_code == expected
