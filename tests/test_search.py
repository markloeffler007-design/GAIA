import asyncio
import sys
from contextlib import AsyncExitStack
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastmcp.exceptions import ToolError

from webagent import server
from webagent.agent import LocalSearch
from webagent.server import DUCK, WIKI, duck_hits, web_search


def test_results():
    doc = """
    <div class="result result--ad"><a class="result__a" href="https://ads.example/">Ad</a>
    <p class="result__snippet">Werbung</p></div>
    <div class="result"><a class="result__a" href="javascript:invalid">Bad</a>
    <p class="result__snippet">unzulässig</p></div>
    <div class="result"><a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fa">Titel</a>
    <p class="result__snippet">Ein <b>Treffer</b> [10][11]</p></div>
    """
    assert duck_hits(doc) == [
        {"title": "Titel", "url": "https://example.org/a", "excerpt": "Ein Treffer"}
    ]


@pytest.mark.asyncio
async def test_in_process(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    async with AsyncExitStack() as stack:
        tool = LocalSearch(stack)
        with pytest.raises(ToolError):
            await tool("  ")
        assert {item.name for item in await tool.client.list_tools()} == {"web_search", "calculate"}
    assert not tool.client.is_connected()


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setenv("GAIA_SEARCH_REGION", "de-de")
    server._cache.clear()
    monkeypatch.setitem(sys.modules, "ddgs", None)
    monkeypatch.delenv("SEARXNG_URL", raising=False)
    monkeypatch.setattr(server, "wait_for_duck", AsyncMock())
    original = httpx.AsyncClient
    resolver = AsyncMock(return_value=[(2, 1, 6, "", ("8.8.8.8", 443))])
    monkeypatch.setattr(asyncio.BaseEventLoop, "getaddrinfo", resolver)

    def install(handler):
        transport = httpx.MockTransport(handler)
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(transport=transport, **kw))
        return resolver

    yield install
    server._cache.clear()


LITE_DOC = """<a class="result-link" href="https://example.org/a">Wien</a>
<td class="result-snippet">Stadt Wien</td>"""
WIKI_DOC = {"query": {"pages": {"3": {"title": "Test Seite", "extract": "Wien 414,9 km²"}}}}


@pytest.mark.asyncio
async def test_fallback(offline):
    def respond(request):
        if request.method == "POST":
            assert request.content == b"q=Test&kl=de-de"
            assert request.headers["accept-language"] == "de-DE,de;q=0.9,en;q=0.5"
            if str(request.url) == DUCK:
                return httpx.Response(200, text="<form>Captcha</form>")
            assert str(request.url) == server.LITE
            return httpx.Response(202)
        if str(request.url).startswith(WIKI):
            params = request.url.params
            assert params["gsrsearch"] == "Test" and params["generator"] == "search"
            assert params["prop"] == "extracts" and params["exchars"] == "480"
            return httpx.Response(200, json=WIKI_DOC)
        return httpx.Response(404)

    offline(respond)
    result = await web_search("Test")
    assert result["tried"] == ["DuckDuckGo", "Lite", "Wikipedia (de)", "Wikipedia (en)"]
    assert result["errors"] == {"DuckDuckGo": "keine Treffer", "Lite": "HTTP 202", "Wikipedia (en)": "HTTP 404"}
    assert result["hits"][0]["url"] == "https://de.wikipedia.org/wiki/Test_Seite"
    assert result["hits"][0]["excerpt"] == "Wien 414,9 km²"


@pytest.mark.asyncio
async def test_failure_reasons(offline):
    def respond(request):
        if request.method == "POST":
            return httpx.Response(202 if str(request.url) == DUCK else 200)
        raise httpx.ReadTimeout("timeout")

    offline(respond)
    with pytest.raises(
        ToolError,
        match=r"DuckDuckGo: HTTP 202; Lite: keine Treffer; Wikipedia \(de\): Timeout; Wikipedia \(en\): Timeout",
    ):
        await web_search("Test")


@pytest.mark.asyncio
async def test_lite_cache_and_page(offline, monkeypatch):
    calls = []

    def respond(request):
        calls.append(request)
        if request.method == "POST":
            return httpx.Response(200, text=LITE_DOC if str(request.url) == server.LITE else "")
        if request.url.host == "de.wikipedia.org":
            return httpx.Response(404)
        assert request.url.host == "8.8.8.8" and request.headers["host"] == "example.org"
        assert request.extensions["sni_hostname"] == "example.org"
        return httpx.Response(
            200,
            html="""<html lang="de"><nav>Wien Werbung</nav>
        <script>Wien ignorieren</script><main>Wien hat 414,9 km². In Wien leben Menschen.
        Über Wien. Belanglos.</main><footer>Wien Werbung</footer></html>""",
        )

    offline(respond)
    result = await web_search("Wien")
    assert result["provider"] == ["Lite"]
    assert result["hits"][0]["excerpt"] == "Wien hat 414,9 km². In Wien leben Menschen. Über Wien."
    result["hits"].clear()
    first = len(calls)
    # Providers start together, so lower-priority requests may already be sent.
    assert first >= 3
    assert (await web_search(" Wien "))["hits"] and len(calls) == first
    monkeypatch.setattr(server, "time", SimpleNamespace(monotonic=lambda: float("inf")))
    await web_search("Wien")
    assert len(calls) >= first + 3


@pytest.mark.asyncio
async def test_wiki_en_and_official_failure(offline):
    def respond(request):
        if request.url.host == "en.wikipedia.org":
            return httpx.Response(200, json=WIKI_DOC)
        if request.url.host == "de.wikipedia.org":
            return httpx.Response(200, json={})
        return httpx.Response(403)

    offline(respond)
    result = await web_search("OpenAI latest GPT model release notes")
    assert result["errors"]["OpenAI-Dokumentation"] == "HTTP 403"
    assert result["provider"] == ["Wikipedia (en)"]
    assert result["hits"][0]["language"] == "en"


@pytest.mark.asyncio
async def test_optional_providers(offline, monkeypatch):
    def respond(request):
        if request.url.host == "search.example":
            assert request.url.path == "/search" and request.url.params["format"] == "json"
            return httpx.Response(
                200, json={"results": [{"url": "https://example.org/city", "content": "Wien"}]}
            )
        return httpx.Response(403)

    offline(respond)

    class DDGS:
        def text(self, query, region, max_results):
            assert region == "de-de" and max_results == 4
            if query == "ddgs":
                return [{"href": "https://example.org", "body": "Treffer"}]
            raise TimeoutError

    monkeypatch.setitem(sys.modules, "ddgs", SimpleNamespace(DDGS=DDGS))
    monkeypatch.setenv("SEARXNG_URL", "https://search.example/")
    assert (await web_search("ddgs"))["provider"] == ["DDGS", "SearXNG"]
    result = await web_search("Wien")
    assert result["errors"]["DDGS"] == "Timeout" and result["provider"] == ["SearXNG"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ip", ["127.0.0.1", "169.254.169.254", "10.0.0.1", "::1", "fc00::1", "240.0.0.1", "224.0.0.1"]
)
async def test_unsafe_redirect(offline, ip):
    calls = []

    def respond(request):
        calls.append(request.url)
        return httpx.Response(302, headers={"Location": "http://internal.test/path"})

    resolver = offline(respond)
    resolver.side_effect = [
        resolver.return_value,
        [*resolver.return_value, (2, 1, 6, "", (ip, 80))],
    ]
    with pytest.raises(ValueError):
        await server.fetch_page("https://example.org")
    assert len(calls) == 1 and resolver.await_count == 2


@pytest.mark.asyncio
async def test_download_limits(offline):
    def respond(request):
        if request.url.path == "/loop":
            return httpx.Response(301, headers={"Location": "/loop"})
        if request.url.path == "/json":
            return httpx.Response(200, json={"text": "Test"})
        return httpx.Response(200, html="Wien " * 210000)

    resolver = offline(respond)
    with pytest.raises(ValueError):
        await server.fetch_page("https://example.org/loop")
    assert resolver.await_count == 4
    with pytest.raises(ValueError):
        await server.fetch_page("file:///etc/hosts")
    for path in ("/json", "/huge"):
        assert await server.fetch_page("https://example.org" + path) is None


@pytest.mark.asyncio
async def test_duck_delay(monkeypatch):
    ticks = iter([10, 10.1, 11.1])
    monkeypatch.setattr(server, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    monkeypatch.setattr(server, "_last_duck", 0)
    pause = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", pause)
    await server.wait_for_duck()
    await server.wait_for_duck()
    assert pause.await_args.args[0] == pytest.approx(0.9)


@pytest.mark.asyncio
async def test_validation_and_diagnostics(capsys):
    data = {
        "provider": "Wikipedia (de)",
        "tried": ["DuckDuckGo", "Lite", "Wikipedia (de)"],
        "errors": {"DuckDuckGo": "HTTP 202", "Lite": "keine Treffer"},
        "hits": [
            {},
            {"url": "x"},
            {},
            {},
            {"title": "Test", "url": "https://example.org/a", "excerpt": "Test"},
        ],
    }
    async with AsyncExitStack() as stack:
        tool = LocalSearch(stack, verbose=True)
        tool.client = AsyncMock()
        tool.client.call_tool.return_value = SimpleNamespace(structured_content=data)
        assert await tool("Test") == [data["hits"][-1]]
        err = capsys.readouterr().err
        assert "DuckDuckGo: HTTP 202" in err and "Lite: keine Treffer" in err
        assert "Wikipedia (de) · 1 Treffer" in err
        data["hits"] = [{}]
        with pytest.raises(ToolError, match="gültiger"):
            await tool("Test")


def test_most_relevant_sentence_survives_cutoff():
    html = "<main>" + "Langer Vorspann " * 50 + ". Wien Fläche 415 km². Wien wächst.</main>"
    text, _ = server.page_excerpt(html, "die Fläche von Wien")
    assert text.startswith("Wien Fläche 415 km². Wien wächst.") and len(text) <= 480


@pytest.mark.asyncio
async def test_blocked_provider_pauses(offline, monkeypatch):
    calls = []

    def respond(request):
        if request.method == "POST":
            calls.append(str(request.url))
            return httpx.Response(202 if str(request.url) == DUCK else 200)
        return httpx.Response(200, json=WIKI_DOC)

    offline(respond)
    await web_search("Test")
    assert calls == [DUCK, server.LITE]
    calls.clear()
    # The bot block from the first search is not retried on the next query.
    result = await web_search("Wien")
    assert calls == [server.LITE]
    assert "DuckDuckGo" not in result["tried"]
    assert result["errors"]["DuckDuckGo"].startswith("pausiert")
    monkeypatch.setenv("GAIA_PROVIDER_COOLDOWN", "0")
    server._cooldown.clear()
    server._cache.clear()
    calls.clear()
    await web_search("Graz")
    assert calls == [DUCK, server.LITE]


@pytest.mark.asyncio
async def test_slow_providers_do_not_add_up(offline, monkeypatch):
    async def hang(http, query, url, parser):
        await asyncio.sleep(5)

    def respond(request):
        return httpx.Response(200, json=WIKI_DOC)

    offline(respond)
    monkeypatch.setattr(server, "duck_search", hang)
    monkeypatch.setattr(server, "PROVIDER_SECONDS", 0.2)
    # Sequential timeouts (0.2 + 0.2) would exceed this deadline before Wikipedia.
    monkeypatch.setattr(server, "SEARCH_SECONDS", 0.35)
    result = await web_search("Test")
    assert result["provider"][0] == "Wikipedia (de)"
    assert result["errors"]["DuckDuckGo"] == "Timeout"
