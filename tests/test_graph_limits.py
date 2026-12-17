import pytest

from gaia_agent import core, tools
from tests.test_historical_roster import URL, decision


@pytest.mark.asyncio
@pytest.mark.parametrize("edges", [[[1, 2], [2, 1]], [[0, 5]], [[1]]])
async def test_bad_dependencies_still_act(monkeypatch, edges):
    monkeypatch.setenv("GAIA_DIRECT_STEPS", "2")

    async def model(model, prompt, data, schema):
        if schema is core.Verdict:
            return schema(supported=True, complete=True, feedback="")
        if data["facts"]:
            assert data["execution_order"] == [1, 2]
            assert data["previous"]["dependencies"] == []
            return decision(answer="6", citations=[1])
        return decision("calculate", expression="2*3").model_copy(
            update={"plan": ["first part", "second part"], "dependencies": edges})

    trace = []
    assert await core.solve("What is the product?", trace, llm=model) == "6"
    assert any(e["action"] == "dependencies_dropped" for e in trace)
    assert not any(e["action"] == "replan" for e in trace)


@pytest.mark.asyncio
@pytest.mark.parametrize("limit,reason", [(2, "step_limit"), (8, "no_progress"), (12, "verify_rejections")])
async def test_stop(monkeypatch, limit, reason):
    monkeypatch.setenv("GAIA_DIRECT_STEPS", str(limit))

    async def read(url, entry):
        return "Orchid"

    async def model(model, prompt, data, schema):
        if reason != "verify_rejections":
            return decision("unknown")
        if schema is core.Verdict:
            return schema(supported=False, complete=False, feedback="Need another source")
        if schema is core.ShortAnswer:
            return schema(answer="")
        assert schema is core.Decision
        if data["facts"] and not data["feedback"]:
            return decision(answer="Orchid", citations=[len(data["facts"])])
        return decision("open_source", url=URL + str(len(data["facts"])))

    monkeypatch.setattr(tools, "read_text", read)
    trace = []
    assert await core.solve("Which flower?", trace, llm=model) == ""
    stop, = [e for e in trace if e["action"] == "stop"]
    assert stop["reason"] == reason
    if reason == "verify_rejections":
        assert stop["rejections"] == 3 and stop["stalls"] == 1
