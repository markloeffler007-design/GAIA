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


@pytest.fixture(autouse=True)
def no_source_history(monkeypatch):
    """The source reliability history is a local file; tests use their own or none."""
    monkeypatch.setenv("GAIA_SOURCE_HISTORY", "off")


@pytest.fixture(autouse=True)
def fresh_domain_stats():
    """Failed URLs and restricted hosts are remembered per process; tests start clean."""
    from gaia_agent import fetching
    fetching.STATS.reset()
    yield
    fetching.STATS.reset()
