import pytest

from gaia_agent import core, tools
from tests.test_historical_roster import URL, decision
from webagent.research import passage


@pytest.mark.asyncio
async def test_three_windows(monkeypatch):
    page = list(" " * 9200)
    for pos, term in [(440, "amber jade azure"), (3890, "amber jade"), (7430, "amber orchid")]:
        page[pos:pos + len(term)] = term
    page = "".join(page)
    q = "amber jade azure"
    assert passage(page, "", q).strip().startswith(q)
    assert len(passage(page, "", q, 900)) <= 900

    async def read(url, entry):
        return page

    async def model(model, prompt, data, schema):
        if schema is core.Verdict:
            return schema(supported=True, complete=True, feedback="")
        if data["facts"]:
            text = data["facts"][0]["text"]
            assert 2400 < text.index("orchid") < len(text) <= 3600
            return decision(answer="orchid", citations=[1])
        return decision("open_source", url=URL)

    monkeypatch.setattr(tools, "read_text", read)
    assert await core.solve(q, [], llm=model) == "orchid"
    assert len((await tools.open_source(URL, max_chars=500))["text"]) == 500


@pytest.mark.asyncio
async def test_complete_table_budget(monkeypatch):
    async def read(url, entry):
        return "| # | Name |\n| --- | --- |\n" + "\n".join(
            f"| {i} | Example {i} |" for i in range(8))

    monkeypatch.setenv("GAIA_FACT_CHARS", "55")
    monkeypatch.setattr(tools, "read_text", read)
    rows, meta = await tools.table_result(URL, "Example", "", "", 0)
    assert meta["next_offset"] == len(rows) == 2
    assert tools.table_text(rows).endswith("Example 1 |")
