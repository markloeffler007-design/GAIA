"""Tool tape: the same tool data for two code versions (record, strict replay, replay with recording)."""

import importlib.util
from pathlib import Path

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from gaia_agent import tools

spec = importlib.util.spec_from_file_location("tool_tape", Path(__file__).parents[1] / "scripts" / "tool_tape.py")
tool_tape = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool_tape)


@pytest.mark.asyncio
async def test_record_then_replay_without_live_calls(monkeypatch, tmp_path):
    path = tmp_path / "tape.jsonl"
    original = Client.call_tool
    pages = {"https://example.org/a": "Alpha page.", "https://example.org/dead": None}

    async def read(url, entry):
        if pages[url] is None:
            raise ToolError("HTTP 404")
        return pages[url]

    monkeypatch.setattr(tools, "read_text", read)
    try:
        tool_tape.Tape(path, "record").install()
        async with Client(tools.app) as c:
            first = (await c.call_tool("open_source", {"url": "https://example.org/a"})).data
            with pytest.raises(ToolError):
                await c.call_tool("open_source", {"url": "https://example.org/dead"})
        Client.call_tool = original

        pages["https://example.org/a"] = "Changed live page."  # replay must not see this
        tape = tool_tape.Tape(path, "replay")
        tape.install()
        async with Client(tools.app) as c:
            again = (await c.call_tool("open_source", {"url": "https://example.org/a"})).data
            with pytest.raises(ToolError, match="404"):
                await c.call_tool("open_source", {"url": "https://example.org/dead"})
            with pytest.raises(ToolError, match="not recorded"):
                await c.call_tool("open_source", {"url": "https://example.org/new"})
        assert again["text"] == first["text"] == "Alpha page."
        assert tape.stats == dict(hits=2, misses=1, recorded=0, live=0)
    finally:
        Client.call_tool = original
