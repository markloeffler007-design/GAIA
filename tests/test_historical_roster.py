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
    pages.read_text.cache_clear()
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
        html = f"""<table><tr><th>No.</th><th>Name</th><th>Position</th></tr>
          <tr><td>61</td><td>Ian Pine</td><td>Catcher</td></tr>
          <tr><td>63</td><td>Ena Moss</td><td>Pitcher</td></tr>
          <tr><td>{number}</td><td>Mirō Azure</td><td>Pitcher</td></tr>
          <tr><td>69</td><td>Ina Dawn</td><td>Pitcher</td></tr>
          <tr><td>65</td><td>Aro Slate</td><td>Pitcher</td></tr></table>"""
        return httpx.Response(200, json={"parse": {"text": html}})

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
    pages.read_text.cache_clear()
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


@pytest.mark.asyncio
async def test_exact_neighbors(revisions):
    rows = await tools.table_find(URL, "Miro", date="July 2023")
    assert [r["No."] for r in rows] == ["63", "64", "65"]
    assert [r["Name"] for r in await tools.table_find(URL, "pine", "No.")] == ["Ian Pine"]


@pytest.mark.asyncio
@pytest.mark.parametrize("heuristics", ["0", "1"])
async def test_historical_roster(monkeypatch, revisions, heuristics):
    from webagent import server

    async def hits(*args):
        return [dict(url=URL + str(i), title="Club", excerpt="Records") for i in range(3)]

    async def enrich(*args):
        pass

    monkeypatch.setattr(server, "_cache", {})
    monkeypatch.setattr(server, "duck_search", hits)
    monkeypatch.setattr(server, "enrich", enrich)
    monkeypatch.setenv("GAIA_HEURISTICS", heuristics)
    q = "Who has the number before and after Miro Azure's number as of July 2023? Last names only."
    sequence = iter([
        decision("web_search", query="Example club list"),
        decision("wiki_revision", title="Example club", date="July 2023"),
        decision("table_find", source=URL, needle="Miro Azure"),
        decision(answer="Moss, Slate", citations=[2, 3]),
    ])

    async def model(model, prompt, data, schema):
        if schema is core.Verdict:
            assert all("2023-06-03" in f["text"] for f in data["evidence"])
            return schema(supported=True, complete=True, feedback="")
        assert {"wiki_revision", "table_find"} <= data["tools"].keys()
        return next(sequence)

    trace = []
    assert await core.solve(q, trace, llm=model) == "Moss, Slate"
    events = [e for e in trace if e["action"] == "tool"]
    assert [e["tool"] for e in events] == ["web_search", "wiki_revision", "table_find"]
    assert all(e["evidence"]["revision_id"] == 72 for e in events[1:])
    assert trace[-1]["action"] == "verify" and trace[-1]["supported"]
    if heuristics == "1":
        with pytest.raises(ValueError):
            core.roster_check(q, "Slate, Moss", [events[-1]["evidence"]])


@pytest.mark.asyncio
async def test_current_roster_is_not_historical(monkeypatch):
    async def current(url, entry):
        return ("| No. | Name | Position |\n| 63 | Ena Moss | Pitcher |\n"
                "| 64 | Mirō Azure | Pitcher |\n| 65 | Aro Slate | Pitcher |")

    async def model(model, prompt, data, schema):
        assert schema is core.Decision
        if data["facts"]:
            return decision(answer="Moss, Slate", citations=[1])
        return decision("open_source", url=URL)

    monkeypatch.setattr(tools, "read_text", current)
    trace = []
    q = "Who has the number before and after Miro Azure's number as of July 2023? Last names only."
    assert await core.solve(q, trace, llm=model) == ""
    assert any(e.get("error_message") == "Stand der Quelle nicht belegt" for e in trace)
    assert not any(e["action"] == "verify" for e in trace)


@pytest.mark.asyncio
async def test_archived_external_table(monkeypatch):
    from webagent import server

    url = "https://example.org/members"
    capture = "https://web.archive.org/web/20230508120000/" + url

    async def lookup(source, year, month):
        assert (source, year, month) == (url, "2023", 7)
        return capture

    async def page(source, detailed):
        assert source == capture
        return "<table><tr><th>Label</th></tr><tr><td>Aqua</td></tr></table>"

    monkeypatch.setattr(pages, "lookup_snapshot", lookup)
    monkeypatch.setattr(server, "fetch_page", page)
    assert await tools.table_find(url, "aqua", date="July 2023") == [{"Label": "Aqua"}]
