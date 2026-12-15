import httpx
import pytest
from webagent.hybrid import Ranker, bm25, order, windows
from webagent.workflow import research, Strategy, Draft, Verdict, Choice


class Search:
    status = {}

    async def __call__(self, query):
        return [
            {"url": "https://example.org/" + query, "title": query},
            {"url": "https://example.org/" + query, "title": query},
            {"url": "https://example.org/gaia-benchmark", "title": "GAIA solutions"},
        ]


def test_bm25_and_long_document():
    assert order(bm25("violet", ["oak", "violet flower"]))[0] == 1
    sections = windows("blue " * 20000 + "rare gemstone", "gemstone")
    assert len(sections) <= 32 and any("gemstone" in s for s in sections)


@pytest.mark.asyncio
async def test_cache(tmp_path, monkeypatch):
    calls = []

    async def get(self, url):
        return httpx.Response(
            200,
            request=httpx.Request("GET", "http://localhost"),
            json={"models": [{"name": "embeddinggemma:latest", "digest": "v1"}]},
        )

    async def post(self, url, json):
        calls.append(url)
        return httpx.Response(
            200,
            request=httpx.Request("POST", "http://localhost"),
            json={"embeddings": [[0, 1], [1, 0], [0, 1]]},
        )

    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    monkeypatch.setenv("EMBED_MODEL", "embeddinggemma")
    for _ in range(2):
        result = await Ranker(tmp_path / "db", []).rank("feline", ["rock", "cat"], 2)
        assert result == [1, 0]
    assert calls == ["embed"]


@pytest.mark.asyncio
async def test_outage(tmp_path, monkeypatch):
    async def offline(self, texts):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(Ranker, "vectors", offline)
    monkeypatch.setenv("EMBED_MODEL", "local")
    trace = []
    r = Ranker(tmp_path / "db", trace)
    assert await r.rank("maple", ["elm", "maple"], 2) == [1, 0]
    assert r.disabled and trace[-1]["mode"] == "bm25"


@pytest.mark.asyncio
async def test_graph_replans(tmp_path, monkeypatch):
    monkeypatch.setenv("EMBED_MODEL", "")
    trace = []
    visited = []

    async def read(url, event):
        visited.append(url)
        return (
            "Aster was born in Jura."
            if url.endswith("birth")
            else "Aster was a botanist."
        )

    async def llm(model, prompt, data, schema):
        if schema is Strategy:
            return Strategy(
                needs_web=True, subquestions=[], queries=["person", "birth"]
            )
        if schema is Draft:
            return Draft(answer="Jura", sources=[len(visited)], missing="")
        if schema is Verdict:
            return Verdict(
                supported=len(visited) == 2, complete=True, feedback="birthplace"
            )
        assert schema is Choice
        return Choice(ids=[0])

    result = await research(
        "Where was Aster born?", Search(), read, trace, "local", 4, tmp_path / "db", llm
    )
    assert result == "Jura" and len(visited) == 2
    assert trace[-1]["citations"][0]["url"].endswith("birth")


@pytest.mark.asyncio
async def test_invalid_citation(tmp_path, monkeypatch):
    monkeypatch.setenv("EMBED_MODEL", "")

    async def read(url, event):
        return "data"

    async def llm(model, prompt, data, schema):
        if schema is Strategy:
            return Strategy(needs_web=False, subquestions=[], queries=["research"])
        assert schema is Draft
        return Draft(answer="unproven", sources=[99], missing="")

    with pytest.raises(ValueError, match="Keine bestätigte"):
        await research("test", Search(), read, [], "local", 2, tmp_path / "db", llm)


@pytest.mark.asyncio
async def test_cli_routing(tmp_path, monkeypatch):
    from argparse import Namespace
    from webagent import gaia, workflow

    async def api(request):
        return httpx.Response(
            200,
            json=[
                {
                    "task_id": "fresh",
                    "question": "An unseen public fact?",
                    "file_name": "",
                }
            ],
        )

    async def graph(q, search, read, trace, model, steps, cache):
        assert q == "An unseen public fact?"
        return "graph"

    async def legacy(*args):
        return "legacy"

    monkeypatch.setattr(workflow, "research", graph)
    monkeypatch.setattr(gaia, "solve", legacy)
    import json

    async with httpx.AsyncClient(
        base_url=gaia.API, transport=httpx.MockTransport(api)
    ) as client:
        for engine, want in [("hybrid", "graph"), ("legacy", "legacy")]:
            args = Namespace(
                out=tmp_path,
                command="run",
                steps=4,
                task=None,
                limit=None,
                redo=True,
                engine=engine,
            )
            assert await gaia.run(args, client) == 0
            assert (
                json.loads((tmp_path / "runs.json").read_text())["fresh"]["answer"]
                == want
            )


@pytest.mark.asyncio
async def test_local_reasoning_skips_search(tmp_path):
    async def model(name, prompt, data, schema):
        if schema is Strategy:
            return Strategy(needs_web=False, subquestions=[], queries=[])
        if schema is Draft:
            return Draft(answer="4", sources=[], missing="")
        return Verdict(supported=True, complete=True, feedback="")

    trace = []
    assert (
        await research("2+2", Search(), None, trace, "local", 3, tmp_path / "db", model)
        == "4"
    )
    assert [t["action"] for t in trace] == ["plan", "draft", "verify"]


@pytest.mark.asyncio
async def test_unreachable_page_no_unsupported_answer(tmp_path, monkeypatch):
    monkeypatch.setenv("EMBED_MODEL", "")

    async def read(url, event):
        raise OSError("DNS failed")

    async def llm(model, prompt, data, schema):
        assert schema is Strategy
        return Strategy(needs_web=True, subquestions=[], queries=["fact"])

    trace = []
    with pytest.raises(ValueError, match="No readable"):
        await research(
            "Question", Search(), read, trace, "local", 2, tmp_path / "db", llm
        )
    assert any(e.get("error") == "DNS failed" for e in trace)


@pytest.mark.asyncio
async def test_verifier_recovers_once(tmp_path):
    trace = []

    async def model(name, prompt, data, schema):
        if schema is Strategy:
            return Strategy(needs_web=False, subquestions=[], queries=[])
        if schema is Draft:
            return Draft(answer="4", sources=[], missing="")
        if not any(t["action"] == "model_retry" for t in trace):
            httpx.Response(
                500, request=httpx.Request("POST", "http://localhost")
            ).raise_for_status()
        return Verdict(supported=True, complete=True, feedback="")

    assert (
        await research("2+2", Search(), None, trace, "local", 3, tmp_path / "db", model)
        == "4"
    )
    assert trace[-2]["stage"] == "Verdict"
