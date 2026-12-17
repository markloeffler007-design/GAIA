import json

import httpx
import pytest

from gaia_agent.core import ShortAnswer
from webagent import agent


def test_compact_context(monkeypatch):
    monkeypatch.setenv("GAIA_NUM_CTX", "1000")
    facts = [dict(id=i, source="paper", arguments={}, text="資料" * 1500) for i in range(5)]
    facts.append(dict(id=5, source="memo", text="recent" * 60))
    data = dict(question="Which record?", facts=facts,
                tools={"paper": {"description": "extract", "required": ["url"], "properties": "x"*6000}},
                previous="x"*8000, feedback="x"*4000)
    trace = []
    token = agent.usage_log.set(trace)
    try:
        text = agent.prompt_content("system", data)
    finally:
        agent.usage_log.reset(token)
    result = json.loads(text)
    assert agent.tokens("system" + text) <= 800
    assert result["facts"][-1] == facts[-1] and result["question"] == data["question"]
    assert result["tools"]["paper"] == {"description": "extract", "required": ["url"]}
    assert len(facts[0]["text"]) == 3000 and trace[-1]["action"] == "context_trim"
    assert agent.tokens("文" * 3) == agent.tokens("a" * 7) == 2


@pytest.mark.asyncio
async def test_overflow_reduces_next_budget(monkeypatch):
    monkeypatch.setenv("GAIA_NUM_CTX", "1000")
    calls = []

    async def post(self, url, json):
        assert json["options"]["num_ctx"] == 1000
        calls.append(json["messages"][1]["content"])
        return httpx.Response(200, request=httpx.Request("POST", url),
                              json={"message": {"content": '{"answer":"ok"}'},
                                    "prompt_eval_count": 950 if len(calls) == 1 else None})

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    trace = []
    token = agent.usage_log.set(trace)
    try:
        for _ in range(3):
            await agent.generate("local", "system", {"feedback": "x"*2500}, ShortAnswer)
    finally:
        agent.usage_log.reset(token)
    assert len(calls[1]) < len(calls[0]) == len(calls[2])
    assert [e["action"] for e in trace].count("context_overflow") == 1
