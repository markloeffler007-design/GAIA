from unittest.mock import AsyncMock

import pytest

from webagent.agent import (
    MAX_REVIEWS,
    MAX_SEARCHES,
    REFUSAL,
    Decision,
    Verdict,
    build_graph,
)

pytestmark = pytest.mark.asyncio
OK = Verdict(
    reference="4", correct=True, complete=True, supported=True, confidence="high", feedback=""
)
HIT = {"url": "https://example.org/a", "title": "Zahlen", "excerpt": "Ergebnis 4"}


def answer(text):
    return Decision(action="answer", query="", answer=text)


async def test_back_to_author(monkeypatch):
    monkeypatch.setenv("MODEL", "autor")
    monkeypatch.setenv("REVIEW_MODEL", "kritiker")
    no = OK.model_copy(update={"correct": False, "feedback": "Rechne erneut."})
    generate = AsyncMock(side_effect=[answer("5"), no, answer("4"), OK])
    search = AsyncMock()
    out = await build_graph(search, generate).ainvoke(
        {"question": "Nenne die Zahl vier als Ziffer."}
    )
    assert out == {"result": "4"}
    calls = [call.args for call in generate.await_args_list]
    assert [c[0] for c in calls] == ["autor", "kritiker"] * 2
    assert calls[2][2]["kritik"] == no.feedback
    assert calls[2][2]["entwurf"] == "5"
    assert "kritik" not in calls[3][2]
    search.assert_not_awaited()


@pytest.mark.parametrize(
    "change",
    [
        {"confidence": "medium"},
        {"complete": False},
        {"supported": False},
        {"correct": False},
        {"feedback": "Unsicher"},
        None,
    ],
)
async def test_no_draft_leaks(change):
    verdict = OK.model_copy(update=change) if change else ValueError("kein JSON")
    generate = AsyncMock(side_effect=[answer("Geheimer Entwurf"), verdict] * MAX_REVIEWS)
    out = await build_graph(AsyncMock(), generate).ainvoke({"question": "Frage"})
    assert out["result"].startswith(REFUSAL + " Grund: ")
    assert "Geheimer Entwurf" not in out["result"]
    assert generate.await_count == 2 * MAX_REVIEWS


async def test_references():
    generate = AsyncMock(
        side_effect=[
            Decision(action="search", query="zahlen", answer=""),
            answer("4 [7]"),
            answer("4 [2]"),
            OK,
        ]
    )
    other = dict(HIT, url="https://example.org/b", excerpt="Anderes Thema")
    search = AsyncMock(return_value=[other, other, HIT])
    out = await build_graph(search, generate).ainvoke({"question": "Zahlen?"})
    assert out == {"result": "4 [2]\n\n[2] https://example.org/a"}
    search.assert_awaited_once_with("zahlen")
    assert generate.await_args_list[-1].args[2]["treffer"] == [dict(HIT, quelle="[2]")]


async def test_empty_search_and_fabricated_sources():
    generate = AsyncMock(
        side_effect=[
            Decision(action="search", query="zahlen", answer=""),
            answer("4 [1]"),
            answer("4"),
            answer("4 https://example.net"),
        ]
    )
    out = await build_graph(AsyncMock(return_value=[]), generate).ainvoke({"question": "Zahlen?"})
    assert out["result"].startswith(REFUSAL + " Grund: ")
    assert "Geheimer Entwurf" not in out["result"]


async def test_bounded_search():
    generate = AsyncMock(
        side_effect=[
            Decision(action="search", query=f"Suche {i}", answer="")
            for i in range(MAX_SEARCHES + MAX_REVIEWS)
        ]
    )
    search = AsyncMock(return_value=[])
    out = await build_graph(search, generate).ainvoke({"question": "Frage"})
    assert out["result"].startswith(REFUSAL + " Grund: ")
    assert "Geheimer Entwurf" not in out["result"]
    assert search.await_count == MAX_SEARCHES


async def test_context_limit(monkeypatch):
    import json

    import httpx

    from webagent import agent

    captured = []

    async def post(self, url, **kwargs):
        captured.append(kwargs["json"]["messages"][1]["content"])
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={"message": {"content": OK.model_dump_json()}},
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    monkeypatch.setenv("GAIA_NUM_CTX", "500")
    numbers = {f"v{i}": {"value": "1" * 30} for i in range(40)}
    hits = [dict(HIT, excerpt="a" * 480)]
    data = {"zahlen": numbers, "treffer": hits}
    await agent.generate("local", "Test", data, Verdict)
    first = json.loads(captured[0])
    assert len(captured[0]) + 4 <= 500 * 0.8 * 3.5
    assert 2 < len(first["zahlen"]) < 40 and first["treffer"] == hits
    assert list(first["zahlen"]) == list(numbers)[: len(first["zahlen"])]
    hits.extend([dict(HIT, excerpt="b" * 480) for _ in range(3)])
    await agent.generate("local", "Test", data, Verdict)
    second = json.loads(captured[1])
    assert len(second["zahlen"]) == 2 and len(second["treffer"][0]["excerpt"]) < 480
    assert len(captured[1]) + 4 <= 500 * 0.8 * 3.5
    assert len(numbers) == 40 and len(hits[0]["excerpt"]) == 480
    with pytest.raises(ValueError, match="Kontextbudget"):
        await agent.generate("local", "Test", {"frage": "x" * 2000}, Verdict)
    assert len(captured) == 2


@pytest.mark.parametrize("code", [200, 500, 408])
async def test_vision_probe_is_independent(code):
    import httpx
    from gaia_agent.__main__ import check_ollama

    def reply(request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "local"}]})
        assert request.url.path == "/api/show"
        if code == 408:
            raise httpx.ReadTimeout("slow")
        return httpx.Response(code, json={"capabilities": ["vision"]})

    status = {"roles": {"vision": "local"}}
    async with httpx.AsyncClient(base_url="http://localhost", transport=httpx.MockTransport(reply)) as client:
        await check_ollama(client, status)
    assert status["ollama"] == "available"
    assert status["vision"] is (True if code == 200 else None)
    assert ("vision_error" in status) == (code != 200)
