from unittest.mock import AsyncMock

import httpx
import pytest

from webagent.agent import REFUSAL, SourcedDecision, Verdict, build_graph
from webagent.server import web_search
from webagent.sources import CHANGELOG, MODELS, NOTES

pytestmark = pytest.mark.asyncio
QUESTION = "Was ist das aktuellste OpenAI Modell?"
HIT = {"url": NOTES, "title": "Modellhinweise", "excerpt": "May 1, 2025 – GPT-42 in the API."}
GOOD = Verdict(
    reference="GPT-42", correct=True, complete=True, supported=True, confidence="high", feedback=""
)


def draft(*sources):
    return SourcedDecision(action="answer", query="", answer="GPT-42", sources=list(sources))


async def test_structured_sources_reach_reviewer():
    search = AsyncMock(return_value=[HIT])
    llm = AsyncMock(side_effect=[draft(1), GOOD])
    result = await build_graph(search, llm).ainvoke({"question": QUESTION})
    assert result["result"] == "GPT-42 [1]\n\n[1] " + NOTES
    assert llm.await_args_list[1].args[2]["entwurf"] == "GPT-42 [1]"
    assert llm.await_args_list[1].args[3] is Verdict


async def test_missing_citation_is_explained_and_draft_hidden():
    llm = AsyncMock(return_value=draft())
    result = await build_graph(AsyncMock(return_value=[HIT]), llm).ainvoke({"question": QUESTION})
    assert "Quellenverweis" in result["result"] and "GPT-42" not in result["result"]


async def test_new_search_on_weak_evidence():
    weak = GOOD.model_copy(update={"supported": False, "feedback": "Prüfe das Änderungsprotokoll."})
    llm = AsyncMock(side_effect=[draft(1), weak, draft(2), GOOD])
    search = AsyncMock(side_effect=[[HIT], [dict(HIT, url=CHANGELOG)]])
    result = await build_graph(search, llm).ainvoke({"question": QUESTION})
    assert search.await_count == 2 and "changelog" in search.await_args.args[0]
    assert CHANGELOG in result["result"]
    assert llm.await_args_list[2].args[2]["kritik"] == weak.feedback


@pytest.mark.parametrize(
    "url",
    [
        MODELS,
        "https://openai.com/index/release",
        "https://platform.openai.com/docs/models",
        "https://help.openai.com/en/articles/123",
        "https://developers.openai.com/api/docs/updates",
    ],
)
async def test_official_hosts(url):
    llm = AsyncMock(side_effect=[draft(1), GOOD])
    result = await build_graph(AsyncMock(return_value=[dict(HIT, url=url)]), llm).ainvoke(
        {"question": QUESTION}
    )
    assert "GPT-42" in result["result"] and url in result["result"]


async def test_similar_host_rejected():
    llm = AsyncMock(return_value=draft(1))
    hit = dict(HIT, url="https://openai.com.example.org/")
    result = await build_graph(AsyncMock(return_value=[hit]), llm).ainvoke({"question": QUESTION})
    assert result["result"].startswith(REFUSAL)


async def test_live_format_without_static_model_name(monkeypatch):
    async def get(self, url, **kwargs):
        assert url in {NOTES, MODELS}
        content = (
            "<h1>May 1, 2025</h1><h2>GPT-42</h2><p>Released for API</p>"
            if url == NOTES
            else "<main>GPT-42</main>"
        )
        return httpx.Response(200, text=content, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    monkeypatch.setattr("webagent.server.duck_search", AsyncMock(return_value=[]))
    result = await web_search(QUESTION)
    assert [h["url"] for h in result["hits"]] == [NOTES, MODELS]
    assert "May 1, 2025 GPT-42" in result["hits"][0]["excerpt"]


async def test_reviewer_cannot_invent_a_correction():
    imagined = GOOD.model_copy(update={"reference": "GPT-420"})
    llm = AsyncMock(side_effect=[draft(1), imagined] * 3)
    result = await build_graph(AsyncMock(return_value=[HIT]), llm).ainvoke({"question": QUESTION})
    assert result["result"].startswith(REFUSAL)
    assert "GPT-420" not in str(llm.await_args_list[2].args[2])


async def test_quoted_version_is_not_a_substring():
    from webagent.agent import verified_name

    assert not verified_name("GPT-4", "GPT-4.1", ["GPT-4"])
    assert not verified_name("GPT-42", "GPT-42", ["GPT-420"])
    assert verified_name("GPT-42", "GPT-42.", ["Neu: GPT‑42!"])
