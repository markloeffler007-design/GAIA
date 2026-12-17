import json
from argparse import Namespace

import httpx
import pytest

from gaia_agent import benchmark as b
from gaia_agent import tools
from gaia_agent.core import Decision, Verdict, ShortAnswer, solve


@pytest.mark.asyncio
async def test_recovery():
    call = Decision(
        plan=["multiply"],
        missing=["product"],
        tool="calculate",
        arguments_json='{"expression":"17*23"}',
        answer="",
        citations=[],
    )
    replies = iter(
        [
            httpx.ReadTimeout("timeout"),
            call,
            call,
            ShortAnswer(answer="391"),
            Verdict(supported=True, complete=True, feedback=""),
        ]
    )

    async def fake(model, prompt, data, schema):
        response = next(replies)
        if isinstance(response, Exception):
            raise response
        if schema is Verdict:
            assert "391" in data["evidence"][0]["text"]
        return response

    trace = []
    assert await solve("Multiply 17 by 23", trace, llm=fake) == "391"
    # The repeated call reuses its stored result instead of being blocked.
    assert any(e["action"] == "reuse_evidence" for e in trace)
    assert not any(e.get("duplicate") for e in trace)
    assert json.loads(json.dumps(trace)) == trace


@pytest.mark.asyncio
async def test_resume(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    b.save(
        tmp_path / "data.json",
        [
            {"task_id": str(i), "Level": 1, "Question": q, "Final answer": "hidden"}
            for i, q in enumerate(["1+2", "3/0"])
        ],
    )
    args = Namespace(
        dataset="data.json",
        task_id=None,
        level="1",
        start=0,
        end=None,
        limit=None,
        run_id="trial",
        mode="auto",
        jobs=1,
        split="synthetic",
    )
    assert (await b.prepare(args))["termination"] == {"ok": 1, "error": 1}
    root = b.folder("trial")
    assert "hidden" not in (root / "config.json").read_text()
    assert (await b.execute(root))["attempts"] == 3
    b.save(tmp_path / "refs.json", {"0": "3", "1": "no"})
    assert b.evaluate(root, "refs.json")["accuracy"] == 0.5


def test_local(tmp_path, monkeypatch):
    monkeypatch.setenv("GAIA_DATA", str(tmp_path))
    with pytest.raises(ValueError):
        tools.local(str(__file__))
    assert tools.age_at_date("2000-02-29", "2023-02-28") == {"years": 22}
    assert tools.video_id("https://youtu.be/0123456789a?t=5") == "0123456789a"
    assert tools.select([{"text": "ABC"}], "a", 0, 1)["total"] == 1
    assert tools.unit_convert(1, "km", "m")["value"] == "1000"
    assert tools.geo_distance(0, 0, 0, 0)["km"] == 0


def test_board():
    rows = ["rnbqkbnr", "pppppppp"] + ["........"] * 4 + ["PPPPPPPP", "RNBQKBNR"]
    assert tools.board_fen(rows, "w", "white", "KQkq", "-")["valid"]
    assert tools.board_fen([r[::-1] for r in rows[::-1]], "w", "black", "KQkq", "-")[
        "valid"
    ]


def test_schedule_recall():
    from gaia_agent.memory import schedule, recall

    assert schedule(["end", "start"], [[2, 1]]) == [2, 1]
    with pytest.raises(ValueError):
        schedule(["a", "b"], [[1, 2], [2, 1]])
    facts = [dict(id=i, text="Venus" if i == 1 else "Mars") for i in range(10)]
    assert [f["id"] for f in recall(facts, "Venus", 2)] == [1, 9]


@pytest.mark.asyncio
async def test_file_guard(tmp_path, monkeypatch):
    monkeypatch.setenv("GAIA_DATA", str(tmp_path))
    monkeypatch.delenv("GAIA_FILE_WEB", raising=False)
    (tmp_path / "a.txt").write_text("private")

    async def fake(model, prompt, data, schema):
        if schema is ShortAnswer:
            return schema(answer="")
        assert "web_search" not in data["tools"]
        return Decision(
            plan=[],
            missing=[],
            tool="web_search",
            arguments_json="{}",
            answer="",
            citations=[],
        )

    trace = []
    assert await solve("read", trace, "a.txt", llm=fake) == ""
    assert trace[-1]["action"] == "partial"
    assert not any(e["action"] == "tool" for e in trace)
    assert len([e for e in trace if e["action"] == "plan"]) == 4


def test_sheet(tmp_path, monkeypatch):
    x = pytest.importorskip("openpyxl")
    monkeypatch.setenv("GAIA_DATA", str(tmp_path))
    book = x.Workbook()
    book.active["A1"] = 42
    book.save(tmp_path / "data.xlsx")
    assert tools.sheet_read("data.xlsx", "Sheet", "A1")["cells"] == {"A1": "42"}


def test_audio_decode():
    import io, wave

    pytest.importorskip("imageio_ffmpeg")
    data = io.BytesIO()
    with wave.open(data, "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", ""))
        stream.writeframes(bytes(32000))
    assert len(tools.decode_audio(data.getvalue())) == 16000


def test_table_query(tmp_path, monkeypatch):
    monkeypatch.setenv("GAIA_DATA", str(tmp_path))
    (tmp_path / "a.csv").write_text("k,v\na,1\nb,2\n")
    assert tools.table_query("a.csv", "k", "b")["hits"][0]["row"] == 3
    assert tools.symbolic_math(3, 1, 2)["x"] == "1/3"


@pytest.mark.asyncio
@pytest.mark.parametrize("supported", [True, False])
async def test_search_citation_requires_open_page(supported):
    from types import SimpleNamespace
    from gaia_agent.core import graph

    class FakeClient:
        async def list_tools(self):
            return [
                SimpleNamespace(name=k, inputSchema={})
                for k in ("web_search", "open_source", "calculate")
            ]

        async def call_tool(self, name, args):
            if name == "web_search":
                return SimpleNamespace(
                    data={"hits": [{"url": "https://example.org/capital"}]}
                )
            assert name == "open_source"
            return SimpleNamespace(data={"text": "Paris is the capital of France."})

    async def model(model, prompt, data, schema):
        if schema is ShortAnswer:
            return schema(answer="Paris")
        if schema is Verdict:
            assert [f["source"] for f in data["evidence"]] == ["open_source"]
            return Verdict(supported=supported, complete=True, feedback="check")
        return Decision(
            plan=[],
            missing=[],
            tool=["web_search", "open_source", ""][len(data["facts"])],
            arguments_json='{"url":"https://example.org/capital"}'
            if data["facts"]
            else '{"query":"capital"}',
            answer="Paris" if len(data["facts"]) == 2 else "",
            citations=[2] if len(data["facts"]) == 2 else [],
        )

    trace = []
    run = graph(FakeClient(), "Capital of France?", "", 5, trace, model)
    if supported:
        assert await run == "Paris"
    else:
        assert await run == ""
        assert trace[-1]["action"] == "partial"
        assert any(e["action"] == "draft" and e["answer"] == "Paris" for e in trace)
    assert [e["tool"] for e in trace if e["action"] == "tool"] == [
        "web_search",
        "open_source",
    ]
    assert any(e["action"] == "verify" and e["citations"] == [2] for e in trace)


@pytest.mark.asyncio
async def test_long_page_measurement(monkeypatch):
    from webagent.research import html_text

    url = "https://en.wikipedia.org/wiki/Example"
    html = '<main>313 languages<div id="mw-content-text">Article</div></main>'
    assert "languages" not in html_text(html, url, {})

    async def read(url, entry):
        return "Language\n" * 900 + "Area\nTotal\n42,123 km²\n" + "Other\n" * 900

    monkeypatch.setattr(tools, "read_text", read)
    page = await tools.open_source(url, focus="What percentage of the total area?")
    assert "42,123" in page["text"][:2400]


@pytest.mark.asyncio
async def test_repeat_advances_offset(monkeypatch):
    async def read(url, entry):
        return "Some text " * 240 + "Example " * 600

    monkeypatch.setattr(tools, "read_text", read)

    async def model(model, prompt, data, schema):
        if schema is Verdict:
            return Verdict(supported=True, complete=True, feedback="")
        return Decision(
            plan=[],
            missing=[],
            tool="open_source" if len(data["facts"]) < 2 else "",
            arguments_json='{"url":"https://en.wikipedia.org/wiki/Example","offset":0}',
            answer="Example" if len(data["facts"]) >= 2 else "",
            citations=[2],
        )

    trace = []
    assert await solve("Read example", trace, llm=model) == "Example"
    assert [e["offset"] for e in trace if e["action"] == "continue_read"] == [
        next(e["evidence"]["next_offset"] for e in trace if e.get("evidence"))
    ]


@pytest.mark.asyncio
async def test_repeated_search_opens_distinct_results_before_verification():
    from types import SimpleNamespace
    from gaia_agent.core import graph

    urls = ["https://example.org/region", "https://example.org/country"]
    calls = []

    class Client:
        async def list_tools(self):
            return [
                SimpleNamespace(name=k, inputSchema={})
                for k in ("web_search", "open_source", "calculate")
            ]

        async def call_tool(self, name, args):
            calls.append(name)
            if name == "web_search":
                return SimpleNamespace(data={"hits": [{"url": u} for u in urls]})
            return SimpleNamespace(
                data={
                    "text": ["Region area 20", "Country area 100"][
                        urls.index(args["url"])
                    ]
                }
            )

    async def model(model, prompt, data, schema):
        if schema is ShortAnswer:
            return schema(answer="")
        if schema is Verdict:
            assert [e["id"] for e in data["evidence"]] == [2, 3]
            return Verdict(supported=False, complete=False, feedback="Wrong percentage")
        return Decision(
            plan=[],
            missing=[],
            tool="web_search" if len(data["facts"]) < 3 else "",
            arguments_json='{"query":"region and country area"}',
            answer="20%" if len(data["facts"]) >= 3 else "",
            citations=[2, 3],
        )

    trace = []
    assert await graph(Client(), "Region percentage?", "", 5, trace, model) == ""
    assert trace[-1]["action"] == "partial"
    assert calls == ["web_search", "open_source", "open_source"]
    assert any(e["action"] == "verify" for e in trace)


def test_caption_search_spans_segments_and_keeps_reply():
    rows = [
        dict(start=i, end=i + 1, text=t)
        for i, t in enumerate(["It is warm.", "Isn't that", "hot?", "Extremely.", "Next"])
    ]
    found = tools.select(rows, "Isn't that hot?", 0, 25)
    assert found["total"] == 1
    assert found["hits"][0]["text"] == "Isn't that"
    assert found["hits"][0]["following"].startswith("hot? Extremely.")
