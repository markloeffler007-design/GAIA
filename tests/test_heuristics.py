import pytest

from webagent import gaia, heuristics, processing, rowcheck, sources, specialists


@pytest.mark.asyncio
async def test_switch_and_trace(monkeypatch):
    @heuristics.traced
    async def exercise(trace):
        for _ in range(2):
            subject = rowcheck.adjacent_subject("number before and after Mira Lake's number")
        video = specialists.simultaneous_species("species at once")
        official = sources.model_question("latest GPT version")
        return subject, video, official

    trace = []
    assert await exercise(trace) == ("Mira Lake", True, True)
    assert [event["name"] for event in trace] == [
        "adjacent_subject", "simultaneous_species", "model_question"]
    monkeypatch.setenv("GAIA_HEURISTICS", "0")
    trace = []
    assert await exercise(trace) == ("", False, False)
    assert not trace


@pytest.mark.asyncio
async def test_table_trace(monkeypatch):
    question = """Find elements not commutative counter subset alphabetical
| |a|b|
|-|-|-|
|a|a|a|
|b|b|b|"""
    trace = []
    assert await gaia.solve(question, "", [], None, trace, "local", 1) == "a, b"
    assert {"action": "heuristic", "name": "table_counterexamples"} in trace
    monkeypatch.setenv("GAIA_HEURISTICS", "0")
    assert processing.table_counterexamples(question) is None
