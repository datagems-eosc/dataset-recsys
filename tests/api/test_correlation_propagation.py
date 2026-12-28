"""Calls to the Gateway and to DMM carry the request's correlation ID.

The requests go through the real correlation middleware, and the outbound
calls run as the routes run them: the Gateway lookup awaited on the event
loop, the DMM calls in the threadpool.
"""

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from dataset_recsys.api.logging.logging_config import (
    CORRELATION_HEADER,
    correlation_headers,
    correlation_id_middleware,
)
from dataset_recsys.api.security import security
from dataset_recsys.ingestion import fetch_gems_datasets, moma_dataset
from dataset_recsys.ingestion.moma_dataset import MomaDataset
from tests.helpers.claims import USER
from tests.helpers.fakes import FakeResponse


@pytest.fixture
def sent(monkeypatch):
    """Record the headers of every outbound call, keyed by service."""
    sent_headers = {}
    real_client = httpx.AsyncClient

    def gateway(request):
        sent_headers["gateway"] = request.headers
        return httpx.Response(200, json=[])

    monkeypatch.setattr(
        security.httpx,
        "AsyncClient",
        lambda *a, **kw: real_client(*a, transport=httpx.MockTransport(gateway), **kw),
    )

    # Both modules use the same requests module, so one fake serves both;
    # MomaDataset asks for names only, fetch_search pages through offsets.
    def dmm(url, params=None, headers=None, **kwargs):
        name = "search" if "offset" in dict(params or []) else "moma"
        sent_headers[name] = headers or {}
        return FakeResponse({"datasets": []})

    monkeypatch.setattr(moma_dataset.requests, "get", dmm)
    monkeypatch.setenv("DMM_BASE_URL", "https://dmm.test/dmm")
    return sent_headers


@pytest.fixture
def client():
    app = FastAPI()
    app.middleware("http")(correlation_id_middleware)

    @app.get("/gateway")
    async def call_gateway():
        await security.get_authorized_entity_ids(USER, "token")

    @app.get("/dmm")
    def call_dmm():
        MomaDataset(user_token="token").get_all_external_ids()
        fetch_gems_datasets.fetch_search("token")

    return TestClient(app)


def test_incoming_id_is_passed_on(client, sent):
    for path in ("/gateway", "/dmm"):
        client.get(path, headers={CORRELATION_HEADER: "trace-123"})

    assert sent["gateway"][CORRELATION_HEADER] == "trace-123"
    assert sent["moma"][CORRELATION_HEADER] == "trace-123"
    assert sent["search"][CORRELATION_HEADER] == "trace-123"


def test_created_id_is_passed_on(client, sent):
    gateway_response = client.get("/gateway")
    dmm_response = client.get("/dmm")

    gateway_id = gateway_response.headers[CORRELATION_HEADER]
    dmm_id = dmm_response.headers[CORRELATION_HEADER]
    assert gateway_id != dmm_id
    assert sent["gateway"][CORRELATION_HEADER] == gateway_id
    assert sent["moma"][CORRELATION_HEADER] == dmm_id
    assert sent["search"][CORRELATION_HEADER] == dmm_id


def test_no_header_outside_a_request():
    assert correlation_headers() == {}
