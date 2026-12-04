"""Every 4XX/5XX uses the common DataGEMS error format (issue #22)."""

import pytest
import requests
from fastapi.testclient import TestClient

from dataset_recsys.api import main
from dataset_recsys.api.routes import datagems, datagems_admin
from dataset_recsys.api.security import security
from dataset_recsys.errors import UpstreamServiceError, causes_from_upstream
from dataset_recsys.ingestion import moma_dataset
from dataset_recsys.utils import scayle

ADMIN = {"sub": "admin", "realm_access": {"roles": ["dg_admin"]}}
USER = {"sub": "user", "realm_access": {"roles": ["dg_user"]}}
HEADERS = {"Authorization": "Bearer test-token", "x-tracking-correlation": "corr-123"}
ERROR_KEYS = {"source", "code", "visibility", "message", "correlationId"}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("DMM_BASE_URL", "https://dmm.test")
    # /dataset/add checks the index before calling MoMa; keep Qdrant out of these tests.
    monkeypatch.setattr(datagems_admin.qdrant_client, "exists", lambda entity_id: False)
    state = {"claims": ADMIN}
    main.app.dependency_overrides[security.get_current_user_claims] = lambda: state["claims"]
    yield TestClient(main.app, raise_server_exceptions=False), state
    main.app.dependency_overrides.clear()


def assert_error(response, status, code, visibility):
    assert response.status_code == status
    body = response.json()
    assert ERROR_KEYS <= body.keys()
    assert body["source"] == "dataset-recsys"
    assert body["code"] == code
    assert body["visibility"] == visibility
    assert body["correlationId"] == "corr-123"
    assert response.headers["x-tracking-correlation"] == "corr-123"
    return body


# --- Framework errors --------------------------------------------------------

def test_unknown_route(client):
    c, _ = client
    assert_error(c.get("/dataset-recsys/no-such-endpoint", headers=HEADERS), 404, "ROUTE_NOT_FOUND", "system")


def test_method_not_allowed(client):
    c, _ = client
    assert_error(c.get("/dataset-recsys/recommend", headers=HEADERS), 405, "METHOD_NOT_ALLOWED", "system")


def test_request_validation_lists_fields_without_echoing_values(client):
    c, _ = client
    response = c.post("/dataset-recsys/recommend", params={"entity_id": "ds", "n": "secret-value"}, headers=HEADERS)
    body = assert_error(response, 422, "VALIDATION_ERROR", "user")
    assert body["context"]["errors"][0]["field"] == "query.n"
    assert "secret-value" not in response.text


def test_missing_token(client):
    c, _ = client
    main.app.dependency_overrides.clear()
    response = c.post("/dataset-recsys/recommend", params={"entity_id": "ds"}, headers={"x-tracking-correlation": "corr-123"})
    assert_error(response, 401, "AUTHENTICATION_REQUIRED", "user")


def test_forbidden_keeps_the_endpoint_message(client):
    c, state = client
    state["claims"] = {"sub": "nobody", "realm_access": {"roles": []}}
    body = assert_error(
        c.post("/dataset-recsys/recommend", params={"entity_id": "ds"}, headers=HEADERS), 403, "FORBIDDEN", "user"
    )
    assert "required roles" in body["message"]


def test_correlation_id_is_generated_when_missing(client):
    c, _ = client
    response = c.get("/dataset-recsys/no-such-endpoint")
    assert response.json()["correlationId"] == response.headers["x-tracking-correlation"]
    assert response.json()["correlationId"]


# --- Endpoint errors ---------------------------------------------------------

def test_unknown_dataset(client, monkeypatch):
    c, _ = client

    class Storage:
        def get_entity_status(self, application, entity_id):
            return "NOT_FOUND"

    monkeypatch.setattr(datagems, "qdrant_client", Storage())
    monkeypatch.setattr(datagems, "write_request_log_to_sqlite", lambda **kwargs: None)
    body = assert_error(
        c.post("/dataset-recsys/recommend", params={"entity_id": "ds_missing"}, headers=HEADERS),
        404,
        "DATASET_NOT_FOUND",
        "user",
    )
    assert body["context"] == {"datasetId": "ds_missing"}


def test_unexpected_error_hides_internal_details(client, monkeypatch):
    c, _ = client

    class Storage:
        def get_entity_status(self, application, entity_id):
            raise RuntimeError("connection to qdrant.internal:6333 refused")

    monkeypatch.setattr(datagems, "qdrant_client", Storage())
    response = c.post("/dataset-recsys/recommend", params={"entity_id": "ds"}, headers=HEADERS)
    assert_error(response, 500, "INTERNAL_ERROR", "system")
    assert "qdrant.internal" not in response.text


def test_unhandled_exception_outside_endpoint_handlers(client, monkeypatch):
    c, _ = client

    async def boom(claims, token):
        raise ValueError("/srv/secret/path exploded")

    monkeypatch.setattr(security, "get_authorized_entity_ids", boom)
    monkeypatch.setattr(security, "has_privileged_read_role", lambda claims: False)
    response = c.post("/dataset-recsys/recommend", params={"entity_id": "ds"}, headers=HEADERS)
    assert_error(response, 500, "INTERNAL_ERROR", "system")
    assert "/srv/secret" not in response.text


# --- Errors of called services -----------------------------------------------

class FakeResponse:
    def __init__(self, status_code, body):
        self.status_code = status_code
        self._body = body
        self.text = str(body)

    def json(self):
        if isinstance(self._body, (dict, list)):
            return self._body
        raise ValueError("not json")


MOMA_ERROR = {
    "source": "moma",
    "code": "STORE_DOWN",
    "visibility": "system",
    "message": "Graph store unavailable.",
    "causes": [{"source": "neo4j", "code": "N1", "visibility": "system", "message": "down", "statusCode": 503}],
}


def add_dataset(c):
    return c.post("/dataset-recsys/dataset/add", params={"entity_id": "ds_1"}, headers=HEADERS)


def test_moma_error_object_is_forwarded_in_causes(client, monkeypatch):
    c, _ = client
    monkeypatch.setattr(moma_dataset.requests, "get", lambda *a, **k: FakeResponse(500, MOMA_ERROR))
    body = assert_error(add_dataset(c), 424, "MOMA_ERROR", "system")
    assert body["context"] == {"service": "MoMa", "statusCode": 500}
    own = {k: v for k, v in MOMA_ERROR.items() if k != "causes"}
    assert body["causes"] == [{**own, "statusCode": 500}] + MOMA_ERROR["causes"]


def test_moma_body_that_is_not_an_error_object_is_not_copied(client, monkeypatch):
    c, _ = client
    monkeypatch.setattr(moma_dataset.requests, "get", lambda *a, **k: FakeResponse(502, "<html>bad gateway at 10.0.0.5</html>"))
    response = add_dataset(c)
    body = assert_error(response, 424, "MOMA_ERROR", "system")
    assert "causes" not in body
    assert "10.0.0.5" not in response.text


def test_moma_unreachable(client, monkeypatch):
    c, _ = client

    def refuse(*a, **k):
        raise requests.ConnectionError("dmm.internal refused")

    monkeypatch.setattr(moma_dataset.requests, "get", refuse)
    response = add_dataset(c)
    assert_error(response, 503, "MOMA_UNAVAILABLE", "system")
    assert "dmm.internal" not in response.text


def test_dataset_unknown_to_moma(client, monkeypatch):
    c, _ = client
    monkeypatch.setattr(moma_dataset.requests, "get", lambda *a, **k: FakeResponse(200, {"datasets": []}))
    assert_error(add_dataset(c), 404, "DATASET_NOT_FOUND", "user")


def test_scayle_login_failure_marks_add_job_failed_and_keeps_scayle_reason_in_logs(client, monkeypatch, caplog):
    c, _ = client

    class Profile:
        id = "ds_1"

    class FakeMoma:
        def __init__(self, user_token):
            pass

        def get_from_external(self, entity_id):
            pass

        def to_dataset_profile(self):
            return Profile()

    def add(profile, **kwargs):
        return scayle.get_token(force_refresh=True)

    monkeypatch.setattr(datagems_admin, "MomaDataset", FakeMoma)
    monkeypatch.setattr(datagems_admin, "process_incremental_update", add)
    monkeypatch.setattr(scayle, "SCAYLE_BASE_URL", "https://scayle.internal/api")
    monkeypatch.setattr(scayle, "SCAYLE_USERNAME", "svc")
    monkeypatch.setattr(scayle, "SCAYLE_PASSWORD", "pw")
    monkeypatch.setattr(
        scayle.requests, "post", lambda *a, **k: FakeResponse(400, {"detail": "LDAP authentication failed."})
    )

    # The add runs in the background (202-style "accepted"); a SCAYLE failure
    # shows up in /dataset/status as a failed job, not in the add response.
    response = add_dataset(c)
    assert response.status_code == 200 and response.json()["status"] == "accepted"
    status = c.post("/dataset-recsys/dataset/status", params={"entity_id": "ds_1"}, headers=HEADERS).json()
    assert status["state"] == "failed" and status["error"] == "UpstreamServiceError"
    # SCAYLE's own reason is logged under the request's correlation ID.
    login_logs = [r.getMessage() for r in caplog.records if "SCAYLE login failed" in r.getMessage()]
    assert login_logs and "LDAP authentication failed." in login_logs[0] and "corr-123" in login_logs[0]


# --- Helpers -----------------------------------------------------------------

def test_causes_put_the_initial_cause_last():
    nested = {"source": "c", "code": "C", "visibility": "system", "message": "root", "statusCode": 500}
    upstream = {"source": "b", "code": "B", "visibility": "system", "message": "mid", "causes": [nested]}
    causes = causes_from_upstream(424, upstream)
    assert [cause["source"] for cause in causes] == ["b", "c"]
    assert causes[0]["statusCode"] == 424


def test_unreachable_timeout_is_504():
    assert UpstreamServiceError.unreachable("MoMa", "MOMA_UNAVAILABLE", timeout=True).status_code == 504


def test_gateway_failure_reaches_the_caller_as_424(client, monkeypatch):
    c, state = client
    state["claims"] = USER

    async def gateway_down(claims, token):
        raise UpstreamServiceError.from_response(
            "Gateway", "GATEWAY_ERROR", 500,
            {"source": "gateway", "code": 7, "visibility": "system", "message": "Grant store down."},
        )

    monkeypatch.setattr(security, "get_authorized_entity_ids", gateway_down)
    body = assert_error(
        c.post("/dataset-recsys/recommend", params={"entity_id": "ds"}, headers=HEADERS), 424, "GATEWAY_ERROR", "system"
    )
    assert body["causes"][0]["source"] == "gateway"


def test_swagger_error_examples_use_the_common_format():
    import json
    from pathlib import Path

    for name in ("error_examples.json", "ap_error_examples.json"):
        examples = json.loads(Path("dataset_recsys/api/api_docs", name).read_text())
        for example in examples.values():
            assert ERROR_KEYS <= example["value"].keys(), (name, example["summary"])
