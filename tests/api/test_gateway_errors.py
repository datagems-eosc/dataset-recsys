"""Failures of the Gateway grant lookup are forwarded, not hidden (issue #22)."""

import asyncio

import httpx
import pytest

from dataset_recsys.api.security import security
from dataset_recsys.errors import UpstreamServiceError

USER = {"sub": "user", "realm_access": {"roles": ["dg_user"]}}


def use_transport(monkeypatch, handler):
    real_client = httpx.AsyncClient

    def client(*args, **kwargs):
        return real_client(*args, transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(security.httpx, "AsyncClient", client)


def lookup():
    return asyncio.run(security.get_authorized_entity_ids(USER, "token"))


def test_grants_are_returned(monkeypatch):
    use_transport(
        monkeypatch,
        lambda request: httpx.Response(200, json=[{"targetType": 0, "targetId": "ds_1", "role": "dg_ds-browse"}]),
    )
    assert lookup() == {"ds_1": "dg_ds-browse"}


def test_gateway_error_object_is_forwarded(monkeypatch):
    gateway_error = {"source": "gateway", "code": 7, "visibility": "system", "message": "Grant store down."}
    use_transport(monkeypatch, lambda request: httpx.Response(500, json=gateway_error))

    with pytest.raises(UpstreamServiceError) as raised:
        lookup()

    assert raised.value.status_code == 424
    assert raised.value.code == "GATEWAY_ERROR"
    assert raised.value.causes == [{**gateway_error, "statusCode": 500}]


def test_gateway_unreachable(monkeypatch):
    def refuse(request):
        raise httpx.ConnectError("refused")

    use_transport(monkeypatch, refuse)
    with pytest.raises(UpstreamServiceError) as raised:
        lookup()
    assert (raised.value.status_code, raised.value.code) == (503, "GATEWAY_UNAVAILABLE")


def test_gateway_timeout(monkeypatch):
    def slow(request):
        raise httpx.ReadTimeout("slow")

    use_transport(monkeypatch, slow)
    with pytest.raises(UpstreamServiceError) as raised:
        lookup()
    assert raised.value.status_code == 504


def test_unreadable_gateway_response(monkeypatch):
    use_transport(monkeypatch, lambda request: httpx.Response(200, text="<html>"))
    with pytest.raises(UpstreamServiceError) as raised:
        lookup()
    assert (raised.value.status_code, raised.value.code) == (502, "GATEWAY_INVALID_RESPONSE")


def test_admin_skips_the_gateway(monkeypatch):
    def fail(request):
        raise AssertionError("admin must not call the Gateway")

    use_transport(monkeypatch, fail)
    admin = {"sub": "admin", "realm_access": {"roles": ["dg_admin"]}}
    assert asyncio.run(security.get_authorized_entity_ids(admin, "token")) is None
