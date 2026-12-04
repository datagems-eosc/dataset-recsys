"""Fixtures for API tests."""

import pytest

from dataset_recsys.api.security import security
from tests.helpers.api import FakeAuth


@pytest.fixture
def fake_auth(monkeypatch):
    auth = FakeAuth()
    monkeypatch.setattr(security, "get_authorized_entity_ids", auth.lookup)
    return auth
