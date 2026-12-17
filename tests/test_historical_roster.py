"""Synthetic historical evidence through the real MCP graph."""
import json

import httpx
import pytest

from gaia_agent import core, pages, tools

URL = "https://en.wikipedia.org/wiki/Example_club"


def decision(tool="", answer="", citations=None, **args):
    return core.Decision(plan=[], missing=[], tool=tool, arguments_json=json.dumps(args),
                         answer=answer, citations=citations or [])


@pytest.fixture
def revisions(monkeypatch):
    calls = []

    def reply(request):
        params = request.url.params
        calls.append(params)
        if params["action"] == "query":
            assert params["rvslots"] == "main" and params["rvdir"] == "older"
            assert params["rvstart"] == "2023-07-31T23:59:59Z"
            return httpx.Response(200, json={"query": {"pages": [{"revisions": [
                {"timestamp": "2023-12-05T00:00:00Z", "revid": 99},
                {"timestamp": "2023-06-03T00:00:00Z", "revid": 72},
            ]}]}})
        number = "64" if params.get("oldid") == "72" else "96"
        return httpx.Response(200, json={"parse": {"text": f"<table><tr><th>No.</th></tr><tr><td>{number}</td></tr></table>"}})

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(reply), **kw))
    return calls


def test_cutoffs():
    assert pages.cutoff("Stand März 2024") == "2024-03-31"
    assert pages.cutoff("zum 2024-02-29") == "2024-02-29"
    assert pages.cutoff("at the end of 2022") == pages.end_date("2022") == "2022-12-31"
    for value in ("2024-02-31", "Someday 2024", "20"):
        with pytest.raises(ValueError):
            pages.end_date(value)


@pytest.mark.asyncio
async def test_revision(revisions):
    result = await tools.wiki_revision("Example club", "July 2023")
    assert result["revision_id"] == 72 and "| 64 |" in result["text"]
    assert revisions[-1]["oldid"] == "72" and revisions[-1]["prop"] == "text"


@pytest.mark.asyncio
async def test_current_rejected(monkeypatch):
    async def read(url, entry):
        return "Orchid"

    async def model(model, prompt, data, schema):
        assert schema is core.Decision
        if data["facts"]:
            return decision(answer="Orchid", citations=[1])
        assert "wiki_revision" in data["tools"]
        return decision("open_source", url=URL)

    monkeypatch.setattr(tools, "read_text", read)
    trace = []
    assert await core.solve("Which flower in 2023?", trace, llm=model) == ""
    assert any(e.get("error_message") == "Stand der Quelle nicht belegt" for e in trace)


@pytest.mark.asyncio
async def test_archive_when_revision_missing(monkeypatch):
    capture = "https://web.archive.org/web/20230603120000/" + URL

    def reply(request):
        if request.url.host == "archive.org":
            return httpx.Response(200, json={"archived_snapshots": {"closest": {"url": capture, "available": True}}})
        return httpx.Response(200, json={"query": {"pages": []}})

    async def fetch(url, entry):
        assert url == capture
        return "Archived club"

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(reply), **kw))
    monkeypatch.setattr(pages, "fetch_text", fetch)
    result = await tools.wiki_revision("Example club", "July 2023")
    assert result["source_kind"] == "archive" and result["snapshot_date"] == "2023-06-03"
