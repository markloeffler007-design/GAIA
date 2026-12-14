"""Synthetic regressions for retrieval, provenance, retries and constraint checks."""

import httpx
import pytest

from webagent import gaia
from webagent.evidence import Ledger, bounds, contains, metric_rows
from webagent.research import WebSearch, ranked

URL = "https://archive.example.org/catalog"


@pytest.mark.parametrize(
    "value,text,expected",
    [
        ("8", "There are 80 items", False),
        ("3", "3.5 degrees", False),
        ("2", "Rate 1.2", False),
        ("1350", "Collected 1,350 items.", True),
        ("Al", "Alice", False),
        ("Saint James", "St. James", True),
        ("Z-19", "Grant Z-199", False),
    ],
)
def test_exact_values(value, text, expected):
    assert contains(text, value) == expected


def test_window_and_wrong_event():
    ledger = Ledger("Name a winner in the 19th century after 1880.")
    assert ledger.period == (1881, 1900)
    assert bounds("before 1920 and after 1915") == (1916, 1919)
    assert ledger.audit("Pat", "2020 | Pat", URL)
    assert ledger.audit("Pat", "1889 | Jo\n2020 | Pat", URL)
    assert not ledger.audit("Jo", "1889 | Jo | born in 1842", URL)
    assert not ledger.audit("Ada", "1900 | Ada", URL)


def test_count_dated_rows():
    ledger = Ledger(
        "How many short stories were published by Jane Doe between 1950 and 1954?"
    )
    text = "Jane Doe\nShort stories [ edit ]\nYear | Title\n1949 | Old\n1950 | A\n1954 | B\n1954 | C\n1955 | Late\nNovels\nYear | Title\n1951 | Novel"
    ledger.add(URL, text)
    assert ledger.counts[URL]["total"] == 3
    assert not ledger.audit("3", "1950 | A", URL)
    assert ledger.audit("2", "1950 | A", URL)
    other = Ledger(ledger.question.replace("Jane", "John"))
    other.add(URL, text)
    assert not other.counts


def test_record_outside_window_and_duplicate():
    ledger = Ledger("Who nominated the article on architecture?")
    text = (
        "Introduction\n" * 1600
        + "Nominator(s): Author73\nHistory of architecture\n"
        + "Overview\n" * 500
    )
    assert ledger.add(URL, text)
    assert not ledger.add(URL, text)
    for i in range(6):
        ledger.add(URL + str(i), "Unrelated architecture text. " * 250)
    assert "Author73" in ledger.summary()["records"][0]["text"]
    assert ledger.audit("Editor", "Promoted by Editor, Nominator(s): Author73", URL)
    assert not ledger.audit("Author73", "Nominator(s): Author73", URL)
    assert ledger.audit("Author73", "Who nominated the article on architecture?", URL)


def test_two_roles():
    ledger = Ledger("Who did the actor who played Miles in A play in Second Show?")
    assert "Chris Park" in ledger.role_search("Chris Park as Miles")
    assert ledger.audit("Chris", "Second Show: Chris Park as Andy", URL)
    assert ledger.audit("Miles", "Chris Park as Miles", URL)
    assert not ledger.audit("Andy", "Second Show: Chris Park as Andy", URL)


def test_extreme_and_column_binding():
    lines = [
        "Player | BB | AB",
        "Ana | 11 | 88",
        "Leo | 17 | 77",
        "Jo | 17 | 42",
        "Totals | 45 | 207",
    ]
    ledger = Ledger("How many at bats did the player with the most walks have?")
    assert [row for _, row in metric_rows(lines, ledger.q)] == lines[2:4]
    ledger.add(URL, "\n".join(lines))
    assert not ledger.audit("77", lines[2], URL)
    assert ledger.audit("17", lines[2], URL)
    assert ledger.audit("88", lines[1], URL)


def test_benchmark_and_jobs_removed():
    hits = [
        {"url": "https://github.com/x/y/data/magentic_dataset/a.json"},
        {"url": "https://www.example.org/jobs/view/test"},
        {"url": URL, "title": "Election count"},
    ]
    assert ranked(hits, "election count", "least number of votes") == [hits[-1]]


@pytest.mark.asyncio
async def test_empty_section_fallback(monkeypatch):
    async def fail(url, **kwargs):
        raise ValueError("403")

    async def api(self, url, **kw):
        if kw["params"]["action"] == "query":
            body = {
                "query": {
                    "pages": [{"extract": "Bio\n== Books ==\n\n== References =="}]
                }
            }
        else:
            body = {
                "parse": {
                    "text": "<table><tr><td>1945</td><td>New Day</td></tr></table>"
                }
            }
        return httpx.Response(200, request=httpx.Request("GET", url), json=body)

    monkeypatch.setattr(gaia, "fetch_page", fail)
    monkeypatch.setattr(httpx.AsyncClient, "get", api)
    assert "1945 | New Day" in await gaia.read_text(
        "https://en.wikipedia.org/wiki/Test", {}
    )


@pytest.mark.asyncio
async def test_retry_after_false_acceptance(monkeypatch):
    queries = []

    class Search(WebSearch):
        async def __call__(self, query):
            queries.append(query)
            return [{"url": URL + str(len(queries))}]

    async def read(url, entry):
        return (
            "Survey counted 40 bridges"
            if url.endswith("1")
            else "Survey counted 14 bridges in town"
        )

    async def model(model, prompt, data, schema, **kw):
        if schema is gaia.Review:
            return schema(
                supported=True,
                quote=await read(URL + str(len(queries)), {}),
                next_query="",
            )
        if not queries:
            return schema(action="search", value="town bridges survey")
        return schema(action="final", value="4" if len(queries) == 1 else "14")

    monkeypatch.setattr(gaia, "read_text", read)
    monkeypatch.setattr(gaia, "generate", model)
    trace = []
    assert (
        await gaia.solve(
            "How many bridges in town?", "", None, Search(), trace, "local", 6
        )
        == "14"
    )
    assert not trace[2]["review"]["supported"]
    assert '"4"' in queries[1]
    assert trace[5]["review"]["source"] == URL + "2"


@pytest.mark.asyncio
async def test_budget_and_cached_evidence(monkeypatch):
    class Search(WebSearch):
        async def __call__(self, query):
            return [{"url": URL}]

    reads = []

    async def read(url, entry):
        reads.append(url)
        return (
            ("Survey\n" * 2500)
            + "Town survey counted 31 bridges.\n"
            + ("Survey\n" * 2500)
        )

    async def model(model, prompt, data, schema, **kw):
        if schema is gaia.Review:
            assert "31 bridges" in str(data["evidence"])
            return schema(
                supported=True, quote="Town survey counted 31 bridges.", next_query=""
            )
        if not reads:
            return schema(action="search", value="survey")
        return schema(action="final", value="31")

    monkeypatch.setattr(gaia, "read_text", read)
    monkeypatch.setattr(gaia, "generate", model)
    trace = []
    assert (
        await gaia.solve(
            "How many bridges in town?", "", None, Search(), trace, "local", 4
        )
        == "31"
    )
    assert len(reads) == 1 and len(trace) <= 4


@pytest.mark.asyncio
async def test_two_hop_query_and_early_fact_survives(monkeypatch):
    queries = []

    class Search(WebSearch):
        async def __call__(self, query):
            queries.append(query)
            return [{"url": URL + str(len(queries))}]

    async def read(url, entry):
        return (
            "Chris Park as Miles"
            if url.endswith("1")
            else "Second Show: Chris Park as Andy"
        )

    async def model(model, prompt, data, schema, **kw):
        if not queries:
            return schema(action="search", value="First Show cast")
        assert "Chris Park as Miles" in str(data["evidence"])
        if schema is gaia.Review:
            return schema(
                supported=True,
                checks=[True, True],
                quote="Second Show: Chris Park as Andy",
                next_query="",
            )
        return schema(action="final", value="Andy")

    monkeypatch.setattr(gaia, "read_text", read)
    monkeypatch.setattr(gaia, "generate", model)
    trace = []
    question = "Who did the actor who played Miles in First Show play in Second Show?"
    assert await gaia.solve(question, "", None, Search(), trace, "local", 5) == "Andy"
    assert (
        len(queries) == 2 and "Chris Park" in queries[1] and "Second Show" in queries[1]
    )
    assert len(trace) == 5 and trace[-1]["review"]["supported"]


@pytest.mark.asyncio
async def test_reserve_last_steps_for_recovery(monkeypatch):
    queries = []

    class Search(WebSearch):
        async def __call__(self, query):
            queries.append(query)
            return [
                {"url": URL + str(i)} for i in ([1, 2, 3] if len(queries) == 1 else [4])
            ]

    async def read(url, entry):
        return (
            "Awarded 2005 | Tia"
            if url.endswith("4")
            else "Awarded 1993 | Jo " + url[-1]
        )

    async def model(model, prompt, data, schema, **kw):
        if not queries:
            return schema(action="search", value="archive awards")
        if schema is gaia.Review:
            return schema(
                supported=True,
                quote="Awarded 1993 | Jo"
                if len(queries) == 1
                else "Awarded 2005 | Tia",
                next_query="award winners after 2000",
            )
        if schema is gaia.Finish:
            return schema(action="final", value="Jo" if len(queries) == 1 else "Tia")
        return schema(action="read", value=URL + str(8 - data["remaining"]))

    monkeypatch.setattr(gaia, "read_text", read)
    monkeypatch.setattr(gaia, "generate", model)
    trace = []
    assert (
        await gaia.solve("Who won after 2000?", "", None, Search(), trace, "local", 8)
        == "Tia"
    )
    assert len(trace) == 8 and not trace[4]["review"]["supported"]
