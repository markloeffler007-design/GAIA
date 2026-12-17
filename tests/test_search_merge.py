from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from gaia_agent import tools
from webagent import gaia, server


@pytest.mark.asyncio
async def test_merge_english(monkeypatch):
    monkeypatch.delenv("GAIA_SEARCH_REGION", raising=False)
    monkeypatch.setattr(server, "_cache", {})
    enrich = AsyncMock()
    monkeypatch.setattr(server, "enrich", enrich)
    monkeypatch.setattr(server, "wait_for_duck", AsyncMock())

    def reply(request):
        assert request.headers["accept-language"] == "en"
        assert b"kl=wt-wt" in request.content
        if str(request.url) == server.DUCK:
            return httpx.Response(200, text='<div class="result"><a class="result__a" href="https://example.org/a">A</a><p class="result__snippet">One</p></div>')
        return httpx.Response(200, text="".join(
            f'<a class="result-link" href="https://example.org/{x}">Name</a><td class="result-snippet">Item</td>'
            for x in ("a/?utm_source=test", "b", "c", "d")))

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(reply), **kw))
    result = await server.web_search("Which club membership list?")
    assert result["provider"] == ["DuckDuckGo", "Lite"]
    assert [r["url"][-1] for r in result["hits"]] == list("abcd")
    assert enrich.await_count == 3


@pytest.mark.asyncio
async def test_cached_offsets(monkeypatch):
    url = "https://example.org/cache"
    fetch = AsyncMock(return_value="<p>" + "x" * 8000 + "</p>")
    monkeypatch.setattr(gaia, "fetch_page", fetch)
    clock = SimpleNamespace(monotonic=lambda: 10)
    monkeypatch.setattr(gaia, "time", clock)
    first = await tools.open_source(url)
    await tools.open_source(url, offset=first["next_offset"])
    assert fetch.await_count == 1
    await gaia.read_text(url, {"revision_id": 45})
    assert fetch.await_count == 2
    clock.monotonic = lambda: 611
    await tools.open_source(url)
    assert fetch.await_count == 3
