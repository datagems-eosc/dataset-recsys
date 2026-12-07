"""API test helpers: a fake caller identity and the common error format check."""

from fastapi import Depends

from dataset_recsys.api.security import security
from tests.helpers.claims import CALLERS, USER

ERROR_KEYS = {"source", "code", "visibility", "message", "correlationId"}


class FakeAuth:
    """Replaces token validation and the Gateway grant lookup.

    ``claims`` are the decoded token of the caller and ``grants`` maps dataset
    IDs to the caller's per-dataset roles. Admin and system callers get
    ``None`` from the lookup, as the real lookup returns for them.
    A request without a bearer token still gets 401 from the OAuth2 scheme.
    """

    def __init__(self):
        self.claims = USER
        self.grants = {}
        self.grant_calls = []

    def install(self, app):
        def current_claims(token: str = Depends(security.oauth2_scheme)):
            return self.claims

        app.dependency_overrides[security.get_current_user_claims] = current_claims
        return app

    def as_caller(self, name, dataset_ids=()):
        """Act as one of ``CALLERS``; granted callers can browse ``dataset_ids``."""
        roles, granted = CALLERS[name]
        self.claims = {"sub": name, "realm_access": {"roles": roles}}
        self.grants = {str(i): "dg_ds-browse" for i in dataset_ids} if granted else {}

    async def lookup(self, claims, token):
        self.grant_calls.append(token)
        return None if security.has_privileged_read_role(claims) else self.grants


def assert_error(response, status, code=None, visibility=None, correlation_id=None):
    """Check a 4XX/5XX response against the common DataGEMS error format."""
    assert response.status_code == status, response.text
    body = response.json()
    assert ERROR_KEYS <= body.keys(), body
    assert body["source"] == "dataset-recsys"
    if code is not None:
        assert body["code"] == code
    if visibility is not None:
        assert body["visibility"] == visibility
    if correlation_id is not None:
        assert body["correlationId"] == correlation_id
        assert response.headers["x-tracking-correlation"] == correlation_id
    return body
