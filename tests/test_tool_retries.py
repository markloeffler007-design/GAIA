from types import SimpleNamespace

import httpx
import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from gaia_agent import core
from gaia_agent.errors import transient_error
from tests.test_historical_roster import URL, decision


@pytest.mark.asyncio
@pytest.mark.parametrize("failure,expected", [
    (httpx.ReadTimeout("slow"), 2),
    (ToolError("No usable evidence"), 1),
    (ToolError("Provider HTTP 429"), 3),
])
async def test_bounded_retries(monkeypatch, failure, expected):
    calls = []

    async def execute(self, name, args):
        calls.append(name)
        if len(calls) == 1 or expected != 2:
            raise failure
        return SimpleNamespace(data={"text": "Clover"})

    async def model(model, prompt, data, schema):
        if schema is core.Verdict:
            return schema(supported=True, complete=True, feedback="")
        if data["facts"]:
            return decision(answer="Clover", citations=[1])
        return decision("open_source", url=URL)

    monkeypatch.setattr(Client, "call_tool", execute)
    trace = []
    result = await core.solve("Which plant?", trace, llm=model)
    assert result == ("Clover" if expected == 2 else "")
    assert calls.count('open_source') == expected
    retries = [e["retry"] for e in trace if e.get("transient") and e["tool"] == "open_source"]
    assert retries == (list(range(expected)) if expected > 1 else [])


def test_transient_http():
    for code in (202, 408, 425, 429, 500, 503, 599, 400, 404):
        error = httpx.HTTPStatusError("status", request=httpx.Request("GET", URL),
                                      response=httpx.Response(code))
        assert transient_error(error) == (code not in {400, 404})


@pytest.mark.asyncio
async def test_mcp_rate_limit(monkeypatch):
    from gaia_agent import tools

    calls = []

    async def read(url, entry):
        calls.append(url)
        if len(calls) == 1:
            httpx.Response(429, request=httpx.Request("GET", url)).raise_for_status()
        return "Lark"

    async def model(model, prompt, data, schema):
        if schema is core.Verdict:
            return schema(supported=True, complete=True, feedback="")
        if data["facts"]:
            return decision(answer="Lark", citations=[1])
        return decision("open_source", url=URL)

    monkeypatch.setattr(tools, "read_text", read)
    trace = []
    assert await core.solve("Which bird?", trace, llm=model) == "Lark"
    assert calls == [URL, URL]
    # The rate limit is retried once inside open_source (fetching.read_with_policy); the
    # graph does not retry the same call a second time.
    assert [event["retry"] for event in trace if event.get("transient")] == []
    opened = next(e for e in trace if e.get("action") == "tool" and e.get("success"))
    assert opened["evidence"]["attempts"] == 2
