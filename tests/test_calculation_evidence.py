"""Calculator drafts with search citations must reach the verifier exactly once."""

import json
from types import SimpleNamespace

import pytest
from fastmcp import Client

from gaia_agent import tools
from gaia_agent.core import Decision, Verdict, ShortAnswer, graph


class SearchFixture:
    """Supply synthetic search results, but run actual MCP page and calculator tools."""

    def __init__(self, client):
        self.client = client
        self.list_tools = client.list_tools
        self.calls = []

    async def call_tool(self, name, args):
        self.calls.append(name)
        if name != "web_search":
            return await self.client.call_tool(name, args)
        key = args["query"]
        return SimpleNamespace(
            data={
                "hits": [
                    {
                        "url": "https://example.org/other",
                        "excerpt": "Unrelated area of 100 or 12,800.",
                    },
                    {
                        "url": f"https://example.org/{key}",
                        "excerpt": "12,800 residents"
                        if key == "part"
                        else "64,000 residents",
                    },
                ]
            }
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["accepted", "rejected", "missing", "budget"])
async def test_ground_calculated_answer(monkeypatch, outcome):
    pages = []

    async def read(url, entry):
        pages.append(url)
        content = {
            "part": "12,800 residents",
            "total": "64,000 residents",
            "other": "Unrelated",
        }
        if outcome == "missing":
            content["total"] = "64,001 residents"
        return "Header\n" * 1200 + content[url.rsplit("/", 1)[1]] + "\nFooter" * 1000

    monkeypatch.setattr(tools, "read_text", read)
    decisions = iter(
        [
            ("web_search", {"query": "total"}),
            ("web_search", {"query": "part"}),
            ("calculate", {"expression": "(12800 / 64000) * 100"}),
        ]
    )

    async def model(model, prompt, data, schema):
        if schema is ShortAnswer:
            return schema(answer="")
        if schema is Verdict:
            assert outcome in ("accepted", "rejected")
            calc, part, total = data["evidence"]
            assert (
                calc["source"] == "calculate"
                and json.loads(calc["text"])["result"] == "20"
            )
            assert "12,800" in part["text"] and "64,000" in total["text"]
            return Verdict(
                supported=outcome == "accepted", complete=True, feedback="check"
            )
        name, args = next(decisions)
        return Decision(
            plan=[],
            missing=[],
            tool=name,
            arguments_json=json.dumps(args),
            answer="",
            citations=[2, 1] if name == "calculate" else [],
        )

    trace = []
    async with Client(tools.app) as mcp:
        client = SearchFixture(mcp)
        run = graph(
            client,
            "What percentage of residents?",
            "",
            4 if outcome == "budget" else 5,
            trace,
            model,
        )
        if outcome == "accepted":
            assert await run == "20%"
        else:
            assert await run == ""
            assert trace[-1]["action"] == "partial"
    assert client.calls.count("calculate") == 1
    assert pages == ["https://example.org/part"] + (
        [] if outcome == "budget" else ["https://example.org/total"]
    )
    assert not any(e.get("duplicate") for e in trace)


@pytest.mark.asyncio
async def test_answer_on_repeated_calculation_reuses_result():
    calls = 0

    async def model(model, prompt, data, schema):
        nonlocal calls
        if schema is Verdict:
            assert [f["id"] for f in data["evidence"]] == [1]
            return Verdict(supported=True, complete=True, feedback="")
        calls += 1
        if calls == 3:
            assert "answer must be empty" in data["correction"]
            return Decision(
                plan=[],
                missing=[],
                tool="",
                arguments_json="",
                answer="42",
                citations=[1],
            )
        return Decision(
            plan=[],
            missing=[],
            tool="calculate",
            arguments_json='{"expression":"84 / 2"}',
            answer="42" if calls == 2 else "",
            citations=[],
        )

    trace = []
    async with Client(tools.app) as mcp:
        client = SearchFixture(mcp)
        assert await graph(client, "Half of 84?", "", 2, trace, model) == "42"
        assert client.calls == ["calculate"]


def test_single_search_requires_both_input_pages():
    from gaia_agent.calculation import source_for_calculation

    hits = {"a": "1,234 visitors", "b": "3,456 visitors"}
    pages = [
        {
            "id": 2,
            "source": "open_source",
            "arguments": {"url": "a"},
            "text": "1,234 visitors",
        }
    ]
    expression = "1234/3456*100"
    ids, urls = source_for_calculation(hits, pages, expression, set())
    assert not ids and urls[0] == "b"
    pages.append(
        {
            "id": 3,
            "source": "open_source",
            "arguments": {"url": "b"},
            "text": "3,456 visitors",
        }
    )
    ids, urls = source_for_calculation(hits, pages, expression, set())
    assert set(ids) == {2, 3} and not urls
