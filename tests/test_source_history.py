"""Local source reliability history: controlled clock, isolated database, no content stored."""

import sqlite3

import pytest

from gaia_agent import core, reliability, tools
from gaia_agent.errors import DuplicateActionError, ToolError
from gaia_agent.reliability import SourceHistory, classify
from tests.test_work_orders import approving, decision, web


class Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self):
        return self.now


@pytest.fixture
def hist(tmp_path):
    clock = Clock()
    return SourceHistory(tmp_path / "history.sqlite", clock), clock


def test_404_pauses_only_the_path(hist):
    h, clock = hist
    assert h.failure("https://stats.example.org/a/b?token=secret#x", ToolError("HTTP 404")) == "not_found"
    assert h.blocked("https://stats.example.org/a/b")["level"] == "path"
    assert h.blocked("https://stats.example.org/a/other") is None
    clock.now += 8 * 86400
    assert h.blocked("https://stats.example.org/a/b") is None  # never permanent


def test_temporary_failures_pause_the_host_for_a_growing_bounded_time(hist):
    h, clock = hist
    h.failure("https://slow.example.org/x", ToolError("HTTP 502"))
    first = h.blocked("https://slow.example.org/y")
    assert first["level"] == "host" and first["kind"] == "server" and first["seconds"] == 300
    clock.now += 301
    assert h.blocked("https://slow.example.org/y") is None
    h.failure("https://slow.example.org/x", TimeoutError("timed out"))
    assert h.blocked("https://slow.example.org/x")["failures"] == 2
    for _ in range(10):
        h.failure("https://slow.example.org/x", TimeoutError("timed out"))
    assert h.blocked("https://slow.example.org/x")["seconds"] <= reliability.MAX_PAUSE
    h.success("https://slow.example.org/z", 120)
    assert h.blocked("https://slow.example.org/x") is None
    assert h.host("slow.example.org")["last_duration_ms"] == 120


@pytest.mark.parametrize("exc", [DuplicateActionError("BLOCKED open_source already attempted"),
                                 ToolError("No usable evidence"), ToolError("Invalid source"),
                                 ValueError("something unrelated")])
def test_internal_blocks_and_empty_finds_are_no_server_failures(hist, exc):
    h, _ = hist
    assert h.failure("https://example.org/p", exc) is None
    assert h.blocked("https://example.org/p") is None


def test_no_query_strings_are_stored(hist, tmp_path):
    h, _ = hist
    h.failure("https://search.example.org/find?q=private+words&key=abc", ToolError("HTTP 503"))
    h.success("https://search.example.org/find?q=more+private", 5)
    dump = "\n".join(sqlite3.connect(tmp_path / "history.sqlite").iterdump())
    assert "private" not in dump and "key=abc" not in dump


def test_classify_kinds():
    assert classify(ToolError("Error calling tool 'open_source': HTTP 202, MIME text/html"))[0] == "rate_limited"
    assert classify(ToolError("Timeout reading example.org"))[0] == "timeout"
    assert classify(ToolError("ConnectError reading x"))[0] == "connection"
    assert classify(ToolError("HTTP 403"))[0] == "forbidden"


def test_switch_off(monkeypatch, tmp_path):
    monkeypatch.setenv("GAIA_SOURCE_HISTORY", "off")
    assert reliability.history() is None
    monkeypatch.setenv("GAIA_SOURCE_HISTORY", str(tmp_path / "h.sqlite"))
    assert reliability.history() is not None


@pytest.mark.asyncio
async def test_graph_skips_a_paused_host_without_a_request(monkeypatch, tmp_path):
    path = tmp_path / "h.sqlite"
    monkeypatch.setenv("GAIA_SOURCE_HISTORY", str(path))
    SourceHistory(path).failure("https://down.example.org/page", ToolError("HTTP 503"))
    good = "https://ok.example.org/river"
    opened = web(monkeypatch, {"https://down.example.org/page": "never read", good: "The Lorn river is 40 km long."})

    def plan(data):
        if not data["facts"] and not data.get("feedback"):
            return decision("open_source", url="https://down.example.org/page")
        if not data["facts"]:
            return decision("open_source", url=good)
        return decision(answer="40", citations=[1])

    model, _ = approving(plan)
    trace = []
    assert await core.solve("How long is the Lorn river in km?", trace, llm=model) == "40"
    assert opened == [good]
    paused = [e for e in trace if e.get("source_paused")]
    assert paused and paused[0]["error_kind"] == "source_paused"
    assert SourceHistory(path).host("ok.example.org")["successes"] == 1
