"""Reproduce tool failures without network access, benchmark answers or Ollama."""

import asyncio
import json
import sys
from unittest.mock import AsyncMock

import httpx
import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from gaia_agent import __main__ as cli
from gaia_agent import benchmark, core, tools
from gaia_agent.errors import transient_error
from tests.test_historical_roster import decision
from webagent import server


def test_provider_names_do_not_trigger_retries():
    assert not transient_error(ToolError("DuckDuckGo: HTTP 403; Lite: HTTP 403"))
    assert not transient_error(ToolError("Provider DDGS: no results"))
    assert transient_error(ToolError("SearXNG: HTTP 503"))
    assert transient_error(ToolError("DuckDuckGo: Timeout"))


@pytest.mark.asyncio
async def test_failed_search_has_one_provider_round_and_no_outer_retry(monkeypatch):
    calls = []

    async def fail():
        calls.append(True)
        raise httpx.ReadTimeout("slow")

    def providers(http, q):
        yield "DuckDuckGo", fail()
        yield "Lite", fail()

    monkeypatch.setattr(server, "providers", providers)
    monkeypatch.setattr(server, "_cache", {})
    monkeypatch.setattr(core, "RETRY_PAUSE", 0)
    planner = AsyncMock(return_value=decision("web_search", query="Example"))
    trace = []
    assert await core.solve("Which example?", trace, llm=planner) == ""
    assert len(calls) == 2
    # One provider round per call; the repeated search runs at most once more, after a pause.
    assert len([e for e in trace if e.get("transient")]) == 2
    retries = [e for e in trace if e["action"] == "retry_search"]
    assert len(retries) == 1 and retries[0]["paused"]


@pytest.mark.asyncio
async def test_shared_deadline_preserves_hits(monkeypatch):
    async def hits():
        return [{"url": "https://example.org", "excerpt": "Example"}]

    async def slow(*args):
        await asyncio.sleep(30)

    def providers(http, q):
        yield "first", hits()

    monkeypatch.setattr(server, "_cache", {})
    # The deadline also covers creating the HTTP client (TLS setup), which can take
    # several hundred milliseconds on Windows; only the enrichment may run into it.
    monkeypatch.setattr(server, "SEARCH_SECONDS", 2.0)
    monkeypatch.setattr(server, "providers", providers)
    monkeypatch.setattr(server, "enrich", slow)
    result = await asyncio.wait_for(server.web_search("Example"), 10)
    assert result["errors"]["Search"] == "Timeout"
    assert result["hits"] == await hits()


@pytest.mark.asyncio
async def test_unavailable_course_file_skips_model_and_continues(tmp_path, monkeypatch):
    tasks = [
        {"task_id": "audio", "question": "Private question", "file_name": "clip.mp3"},
        {"task_id": "next", "question": "1+2", "file_name": ""},
    ]
    benchmark.save(
        tmp_path / "config.json",
        {
            "models": core.models(),
            "tasks": tasks,
            "mode": "auto",
            "jobs": 1,
            "split": "test",
            "course_files": True,
        },
    )
    monkeypatch.setattr(
        benchmark, "ensure_course_file", AsyncMock(side_effect=ValueError("redirect"))
    )
    solve = AsyncMock(return_value="3")
    monkeypatch.setattr(benchmark, "solve", solve)
    await benchmark.execute(tmp_path)
    assert solve.await_count == 1 and solve.await_args.args[0] == "1+2"
    first, following = benchmark.records(tmp_path)
    assert first["status"] == "partial" and first["error_message"] == "redirect"
    assert following["status"] == "ok"


@pytest.mark.asyncio
async def test_wrong_attachment_name_is_bound_before_mcp(tmp_path, monkeypatch):
    monkeypatch.setenv("GAIA_DATA", str(tmp_path))
    (tmp_path / "input.xlsx").write_bytes(b"fixture")
    calls = []

    async def execute(self, name, args):
        calls.append((name, args))
        raise ValueError("stop")

    monkeypatch.setattr(Client, "call_tool", execute)
    planner = AsyncMock(
        return_value=decision("sheet_read", name="../other.xlsx", sheet="Guess")
    )
    await core.solve("Read this workbook", [], name="input.xlsx", llm=planner)
    assert calls == [("sheet_read", {"name": "input.xlsx"})]


@pytest.mark.asyncio
async def test_decoded_word_goes_to_verifier():
    question = 'If you understand this sentence, write the opposite of the word "north" as the answer.'

    async def model(model, prompt, data, schema):
        if schema is core.Decision:
            return decision("calculate", expression="south")
        assert schema is core.Verdict and data["answer"] == "south"
        return schema(supported=True, complete=True, feedback="")

    trace = []
    assert await core.solve(question[::-1], trace, llm=model) == "south"
    assert trace[-1]["action"] == "verify"
    assert not any(e["action"] == "tool" for e in trace)


@pytest.mark.asyncio
async def test_duplicate_revision_advances_to_next_page(monkeypatch):
    async def read(url, entry):
        entry["revision_timestamp"] = "2021-08-03T00:00:00Z"
        return "Chapter " * 1200

    monkeypatch.setattr(tools, "read_text", read)
    planner = AsyncMock(
        return_value=decision("wiki_revision", title="Example", date="2022-12-31")
    )
    trace = []
    await core.solve("Which entry as of December 2022?", trace, llm=planner)
    pages = [
        e["evidence"]
        for e in trace
        if e.get("success") and e.get("tool") == "wiki_revision"
    ]
    # A repeated request keeps advancing through the page instead of re-reading it.
    assert len(pages) >= 2
    for before, after in zip(pages, pages[1:]):
        assert after["arguments"]["offset"] == before["next_offset"] > 0


@pytest.mark.asyncio
async def test_web_probe_via_real_mcp(monkeypatch, capsys):
    async def hits():
        return [{"url": "https://example.org", "excerpt": "City"}]

    monkeypatch.setattr(server, "_cache", {})
    monkeypatch.setattr(server, "providers", lambda *_: iter([("fake", hits())]))
    monkeypatch.setattr(server, "enrich", AsyncMock())
    monkeypatch.setattr(sys, "argv", ["gaia_agent", "test-tools", "--web"])
    await cli.main()
    line = capsys.readouterr().out.split("web_search OK ")[1]
    assert json.loads(line)["provider"] == ["fake"]


def test_revision_month_is_not_a_count():
    stamp = "2021-08-03T00:00:00Z"
    fact = {
        "id": 1,
        "source": "wiki_revision",
        "revision_timestamp": stamp,
        "text": f"Albums released: 14\nSource date: {stamp}",
    }
    with pytest.raises(core.PlannerFormatError):
        core.validate_answer("How many albums?", "08", [1], [fact])
    assert core.validate_answer("How many albums?", "14", [1], [fact]) == "14"


@pytest.mark.asyncio
async def test_real_workbook_uses_only_sheet_and_scoped_name(monkeypatch, tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    monkeypatch.setenv("GAIA_DATA", str(tmp_path))
    book = openpyxl.Workbook()
    book.active.title = "Orders"
    book.active["A1"] = 731
    book.save(tmp_path / "input.xlsx")
    book.close()

    async def model(model, prompt, data, schema):
        if schema is core.Verdict:
            return schema(supported=True, complete=True, feedback="")
        if len(data["facts"]) == 2:
            assert "731" in data["facts"][-1]["text"]
            return decision(answer="731", citations=[2])
        return decision("sheet_read", name="Sales", sheet="Guess", cells="A1:A1")

    trace = []
    assert (
        await core.solve("What is in A1?", trace, name="input.xlsx", llm=model) == "731"
    )
    args = [e["evidence"]["arguments"] for e in trace if e.get("success")]
    assert args == [
        {"name": "input.xlsx"},
        {"name": "input.xlsx", "sheet": "Orders", "cells": "A1:A1"},
    ]
