import json

import httpx
import pytest
from fastmcp import Client

from gaia_agent import benchmark as b
from gaia_agent import tools
from gaia_agent.core import Decision, Verdict, mirrored_sentence, solve


def call(tool, **params):
    return Decision(
        plan=[],
        missing=[],
        tool=tool,
        arguments_json=json.dumps(params),
        answer="",
        citations=[],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool,params,q",
    [
        (
            "/tool/youtube_transcript",
            {"video": "abcdefghijk"},
            "Describe https://youtu.be/abcdefghijk",
        ),
        ("/web_search", {"query": "fruit"}, "Find a fruit"),
    ],
)
async def test_named_tool_prefix(monkeypatch, tool, params, q):
    calls = []

    async def record(self, name, args):
        calls.append((name, args))
        raise RuntimeError("no external connections")

    monkeypatch.setattr(Client, "call_tool", record)

    async def model(*args):
        return call(tool, **params)

    trace = []
    assert await solve(q, trace, llm=model) == ""
    assert trace[-1]["action"] == "partial"
    assert calls == [(tool.split("/")[-1], params)]


@pytest.mark.asyncio
async def test_reverse_and_empty_expression():
    q = "What is the first letter of the alphabet?"[::-1]
    assert mirrored_sentence(q) and not mirrored_sentence(q[::-1])

    async def model(model, prompt, data, schema):
        if schema is Verdict:
            return Verdict(supported=True, complete=True, feedback="")
        assert data["facts"][0]["text"] == q[::-1]
        if not data["feedback"]:
            return call("calculate", expression="")
        assert "Empty expression" in data["feedback"]
        return call("").model_copy(update={"answer": "A", "citations": [1]})

    trace = []
    assert await solve(q, trace, llm=model) == "A"
    assert any(e.get("detail") and e["tool"] == "calculate" for e in trace)


@pytest.mark.asyncio
async def test_heading_and_read_limit(monkeypatch):
    async def read(url, entry):
        return (
            "irrelevant\n" * 1500
            + "Records\nYear | Entry\n2000 | Example\n"
            + "other\n" * 5000
        )

    monkeypatch.setattr(tools, "read_text", read)

    async def model(model, prompt, data, schema):
        if schema is not Decision:
            return schema(answer="")
        return call("open_source", url="https://example.org/items", focus="Records")

    trace = []
    assert await solve("List available records", trace, mode="planned", llm=model) == ""
    assert trace[-1]["reason"] == "no_progress"
    assert sum(e["action"] == "continue_read" for e in trace) == 1
    assert next(e["evidence"]["text"] for e in trace if e.get("evidence")).startswith(
        "Records\nYear"
    )
    assert next(e["steps"] for e in trace if e["action"] == "stop") < 20


@pytest.mark.asyncio
async def test_public_attachment(tmp_path, monkeypatch):
    monkeypatch.setenv("GAIA_DATA", str(tmp_path))
    task = {"file_name": "sample.txt", "task_id": "test"}

    def download(request):
        assert str(request.url) == b.API + "/files/test"
        return httpx.Response(200, content=b"original")

    async with httpx.AsyncClient(transport=httpx.MockTransport(download)) as client:
        for bad in ["../sample.txt", "a.exe"]:
            with pytest.raises(ValueError):
                await b.ensure_course_file(client, {**task, "file_name": bad})
        assert await b.ensure_course_file(client, task) == "course"
        assert tools.local("sample.txt").read_bytes() == b"original"
        (tmp_path / "sample.txt").write_bytes(b"edited")
        assert await b.ensure_course_file(client, task) == "local"
        assert tools.local("sample.txt").read_bytes() == b"edited"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, content=b""),
        httpx.Response(200, headers={"content-type": "text/html"}, text="Login"),
        httpx.Response(302, headers={"location": "https://example.com/redirect"}),
    ],
)
async def test_bad_course_file(response, tmp_path, monkeypatch):
    monkeypatch.setenv("GAIA_DATA", str(tmp_path))
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: response)
    ) as http:
        with pytest.raises((ValueError, httpx.HTTPStatusError)):
            await b.ensure_course_file(
                http, {"task_id": "one", "file_name": "sample.png"}
            )
    assert not list(tmp_path.iterdir())


def test_diagnose_previous_runs(tmp_path):
    b.append(
        tmp_path / "results.jsonl",
        {"task_id": "x", "status": "error", "error": "ValueError"},
    )
    for e in [
        {"action": "analyze", "budget": 5},
        {
            "action": "plan",
            "tool": "calculate",
            "arguments_json": json.dumps({"expression": ""}),
        },
        {"action": "tool", "success": False, "tool": "calculate", "error": "ToolError"},
    ]:
        b.append(tmp_path / "events.jsonl", {"task_id": "x", "event": e})
    report = b.diagnose(tmp_path)
    assert "Empty expression" in report[0]["failures"][0]["validation"]
