import json
from io import BytesIO

import httpx
import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from webagent import gaia, research
from webagent.processing import format_answer


def test_rank():
    hits = [
        {"title": "History of football", "url": "https://irrelevant.test/home"},
        {"title": "North football 1991", "url": "https://wordplays.com/s"},
        {"title": "North football 1991", "url": "https://uni.edu/page?utm_campaign=x"},
        {"title": "North football 1991", "url": "https://uni.edu/page#section"},
        {
            "title": "North football 1991",
            "url": "https://example.com/",
            "excerpt": "Annotator Metadata",
        },
        {"title": "North football 1991", "url": "https://example.org/other"},
        {
            "title": "North football 1991",
            "url": "https://yandex.com/search?text=football",
        },
    ]
    urls = [
        h["url"]
        for h in research.ranked(hits, "North football 1991", "North team records")
    ]
    assert urls[:2] == [hits[2]["url"], hits[5]["url"]]
    assert len(urls) == 3


def test_long_text():
    page = (
        "Popular topic. " * 1500
        + "Rare marine fossil stratigraphy 1853."
        + "Popular topic. " * 2100
        + "Funding contributors named under research award X1234."
    )
    result = research.passage(page, "research award", "marine fossil stratigraphy")
    assert len(result) < 3500 and "X1234" in result and "1853" in result


def test_table_and_paper():
    html = """<nav>unrelated</nav><main><table><tr><th>Month</th><th>Total</th></tr>
    <tr><td>June</td><td>73</td></tr></table><a href="/abc.pdf">Original publication</a>
    <a href="javascript:bad">source</a><a href="/gaia-benchmark/solutions">research</a></main>"""
    entry = {}
    text = research.html_text(html, "https://journal.org/latest", entry)
    assert "unrelated" not in text and "June | 73" in text
    assert [row["url"] for row in entry["links"]] == ["https://journal.org/abc.pdf"]
    with pytest.raises(ValueError):
        research.html_text("Checking your browser", "https://example.org", {})


@pytest.mark.asyncio
async def test_pdf(monkeypatch):
    writer = PdfWriter()
    page = writer.add_blank_page(220, 300)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
    )
    content = DecodedStreamObject()
    content.set_data(b"BT /F1 14 Tf 50 50 Td (Example award Z-301) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(content)
    buf = BytesIO()
    writer.write(buf)

    async def get(url, detailed):
        assert detailed
        return buf.getvalue()

    monkeypatch.setattr(gaia, "fetch_page", get)
    assert "Example award Z-301" in await gaia.read_text(
        "https://example.org/a.pdf", {}
    )


@pytest.mark.asyncio
async def test_provider_failure(monkeypatch):
    monkeypatch.delenv("SEARXNG_URL", raising=False)

    async def bad(*args):
        raise TimeoutError

    async def good(*args):
        return [{"url": "https://example.org/"}]

    monkeypatch.setattr(research, "web", bad)
    monkeypatch.setattr(research.server, "wiki_hits", good)
    monkeypatch.setattr(research, "papers", good)
    engine = research.WebSearch()
    hits = await engine("test paper")
    assert {h["provider"] for h in hits} == {"Wikipedia", "Crossref"}
    assert engine.status["DuckDuckGo"] == "Timeout"


@pytest.mark.asyncio
async def test_replan_reads_second_source_and_requires_quote(monkeypatch):
    class Search(research.WebSearch):
        async def __call__(self, query):
            return [
                {
                    "url": "https://example.org/"
                    + ("actor" if query == "play cast" else "role")
                }
            ]

    async def read(url, entry):
        return (
            "Cast list: A. Brown"
            if url.endswith("actor")
            else "A. Brown portrayed Captain Green."
        )

    async def model(model, prompt, data, schema, **kwargs):
        if schema is gaia.FollowUp:
            assert "A. Brown" in data["history"]
            return schema(missing="second role", query="Brown second play")
        if schema is gaia.Review:
            return schema(
                supported=True, quote="Brown portrayed Captain Green", next_query=""
            )
        if "portrayed" in data["history"]:
            return schema(action="final", value="Green")
        return schema(action="search", value="play cast")

    monkeypatch.setattr(gaia, "read_text", read)
    monkeypatch.setattr(gaia, "generate", model)
    trace = []
    assert await gaia.solve("Who?", "", None, Search(), trace, "local", 7) == "Green"
    assert trace[2]["missing"] == "second role"
    assert trace[-1]["review"]["source"] == "https://example.org/role"
    assert gaia.supporting_url(trace, "completely invented") is None


@pytest.mark.asyncio
async def test_invented_quote_rejected(monkeypatch):
    async def read(url, entry):
        return "There are no reports."

    async def model(model, prompt, data, schema, **kwargs):
        if schema is gaia.Review:
            return schema(supported=True, quote="A forged source", next_query="")
        if data["history"] == "[]":
            return schema(action="read", value="https://example.org/report")
        return schema(action="final", value="A")

    monkeypatch.setattr(gaia, "read_text", read)
    monkeypatch.setattr(gaia, "generate", model)
    with pytest.raises(ValueError, match="Beleg"):
        await gaia.solve(
            "Read https://example.org/report",
            "",
            None,
            research.WebSearch(),
            [],
            "local",
            2,
        )


def test_format():
    assert (
        format_answer("comma-delimited list in ascending order", "24,8,7") == "7, 8, 24"
    )
    assert (
        format_answer("alphabetize the comma separated list", "red apples,broccoli")
        == "broccoli, red apples"
    )
    assert (
        format_answer("city name without abbreviations", "St. Louis") == "Saint Louis"
    )
    assert format_answer("What was the price?", "2,000") == "2,000"


def test_history():
    t = [
        {"action": "read", "result": "key fact", "value": "https://example.org/page"},
        {"action": "search", "result": [{"url": "https://example.org/" + ("x" * 500)}]},
    ]
    assert json.loads(gaia.compact(t, 140)) == [t[0]]


def test_table_totals():
    source = "<table><tr><th>Team</th><th>Total</th></tr><tr><td>West</td><td>12</td></tr><tr><td>East</td><td>3</td></tr></table>"
    text = research.html_text(source, "https://school.org/table", {})
    assert "East = 3, West = 12" in text


def test_other_videos():
    q = "Watch https://www.youtube.com/watch?v=abc"
    wrong = {"url": "https://www.youtube.com/watch?v=def", "title": "bird count"}
    right = {"url": "https://www.youtube.com/watch?v=abc", "title": "bird count"}
    assert research.ranked([wrong, right], "bird count", q) == [right]


@pytest.mark.asyncio
async def test_empty_wiki_extract_uses_parsed_page(monkeypatch):
    async def fail(url, **kwargs):
        raise ValueError("403")

    async def api(self, url, **kw):
        assert url == "https://pl.wikipedia.org/w/api.php"
        body = (
            {"parse": {"text": "<article>verified source</article>"}}
            if kw["params"]["action"] == "parse"
            else {"query": {"pages": [{}]}}
        )
        return httpx.Response(200, request=httpx.Request("GET", url), json=body)

    monkeypatch.setattr(gaia, "fetch_page", fail)
    monkeypatch.setattr(httpx.AsyncClient, "get", api)
    assert (
        await gaia.read_text("https://pl.wikipedia.org/wiki/Test", {})
        == "verified source"
    )


@pytest.mark.asyncio
async def test_guess_triggers_research(monkeypatch):
    class Search(research.WebSearch):
        async def __call__(self, query):
            assert "festival" in query
            return [{"url": "https://news.org/festival"}]

    async def read(url, entry):
        return "The festival winner was Rose."

    async def model(model, prompt, data, schema, **kwargs):
        if schema is gaia.Review:
            return schema(supported=True, quote="winner was Rose", next_query="")
        return schema(
            action="final",
            value="Rose" if "winner was Rose" in data["history"] else "Maya",
        )

    monkeypatch.setattr(gaia, "read_text", read)
    monkeypatch.setattr(gaia, "generate", model)
    trace = []
    assert (
        await gaia.solve("Who won the festival?", "", None, Search(), trace, "local", 5)
        == "Rose"
    )
    assert trace[0]["error"]
