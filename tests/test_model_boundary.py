"""Model boundary: typed tool calls after broken JSON, strict argument checks, output error logs."""

import json

import httpx
import pytest

from gaia_agent import core, tools
from webagent import agent


@pytest.mark.asyncio
async def test_broken_arguments_json_is_retried_as_typed_call(monkeypatch):
    async def read(url, entry):
        return "The Lorn river is 41 km long."

    monkeypatch.setattr(tools, "read_text", read)
    schemas = []

    async def model(model, prompt, data, schema, **kw):
        schemas.append(schema.__name__)
        if schema is core.Verdict:
            return schema(supported=True, complete=True, feedback="")
        if schema is core.Decision and not data["facts"]:
            # Unescaped quote inside the nested JSON string.
            return core.Decision(plan=["read the page"], missing=[], tool="open_source",
                                 arguments_json='{"url": "https://example.org/lorn" "find": "km"}',
                                 answer="", citations=[])
        if schema.__name__ == "TypedDecision":
            assert schema.model_json_schema()["properties"]["tool"]["enum"][-1] == ""
            return schema(plan=["read the page"], missing=[], tool="open_source",
                          arguments={"url": "https://example.org/lorn"}, answer="", citations=[])
        return core.Decision(plan=["answer"], missing=[], tool="", arguments_json="", answer="41", citations=[1])

    trace = []
    assert await core.solve("How long is the Lorn river in km?", trace, llm=model) == "41"
    assert schemas[:2] == ["Decision", "TypedDecision"]
    assert any(e["action"] == "typed_call" for e in trace)


def test_typed_call_types_and_names_are_checked():
    catalog = {"open_source": {"properties": {"url": {"type": "string"}, "offset": {"type": "integer"}},
                               "required": ["url"]}}
    typed = core.typed_schema(catalog)
    ok = typed(plan=["p"], missing=[], tool="open_source", arguments={"url": "https://x.org", "offset": 3},
               answer="", citations=[])
    assert json.loads(core.typed_decision(ok, catalog).arguments_json) == {"url": "https://x.org", "offset": 3}
    for bad in ({"url": "https://x.org", "offset": "3"}, {"url": "https://x.org", "offset": True},
                {"offset": 3}, {"url": "https://x.org", "eval": "1"}):
        with pytest.raises(ValueError):
            core.typed_decision(typed(plan=["p"], missing=[], tool="open_source", arguments=bad,
                                      answer="", citations=[]), catalog)
    with pytest.raises(ValueError):
        core.typed_decision(typed(plan=["p"], missing=[], tool="shell", arguments={}, answer="", citations=[]),
                            catalog)


@pytest.mark.asyncio
@pytest.mark.parametrize("body,reason", [
    ({"done_reason": "length", "message": {"content": '{"answer": "secret par'}}, "length"),
    ({"done_reason": "stop", "message": {"content": '{"answer": 5}'}}, "schema"),
    ({"done_reason": "stop", "message": {"content": '{"answer": "x"'}}, "json"),
])
async def test_output_errors_are_logged_without_content(monkeypatch, body, reason):
    async def post(self, url, json=None, **kw):
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    trace = []
    token = agent.usage_log.set(trace)
    try:
        with pytest.raises(ValueError):
            await agent.generate("qwen3:8b", "p", {"q": 1}, core.ShortAnswer)
    finally:
        agent.usage_log.reset(token)
    event = next(e for e in trace if e["action"] == "model_output_error")
    assert event["reason"] == reason and event["schema"] == "ShortAnswer" and event["chars"] > 0
    assert "secret" not in json.dumps(event) and "content" not in event


def test_run_metadata_names_commit_models_and_limits(monkeypatch):
    from gaia_agent import benchmark

    def offline(self, url, **kw):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(httpx.Client, "get", offline)
    monkeypatch.setenv("GAIA_VIDEO_VOTES", "3")
    meta = benchmark.run_metadata()
    assert len(meta["commit"]) in (0, 40)
    assert meta["model_digests"] == {"error": "ollama unavailable"}
    assert meta["num_predict"] == agent.NUM_PREDICT and meta["num_ctx"] > 0
    assert meta["settings"]["GAIA_VIDEO_VOTES"] == "3"
