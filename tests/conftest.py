import sys

import pytest

from webagent import server


@pytest.fixture(autouse=True)
def fresh_provider_cooldown():
    """Provider pauses are process-wide. Keep each test independent."""
    server._cooldown.clear()
    yield
    server._cooldown.clear()


@pytest.fixture(autouse=True)
def no_live_ddgs(monkeypatch):
    """Providers start in parallel. Keep the real ddgs package off the network."""
    monkeypatch.setitem(sys.modules, "ddgs", None)
