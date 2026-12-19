"""Run 10, shared control: compact action schema, video coverage, budget reserve, partial facts.

Synthetic data only; model fakes stand in for Ollama.
"""

import base64
import json

import httpx
import pytest

from gaia_agent import core
from webagent import specialists
from tests.test_work_orders import approving, decision, web


def test_first_planner_schema_is_compact_and_switchable(monkeypatch):
    schema = core.Decision.model_json_schema()
    assert schema["properties"]["plan"]["maxItems"] == 3
    assert schema["properties"]["plan"]["items"]["maxLength"] == 160
    assert schema["properties"]["arguments_json"]["maxLength"] == 700
    monkeypatch.setenv("GAIA_PLANNER_SCHEMA", "full")
    assert "maxLength" not in core.Decision.model_json_schema()["properties"]["arguments_json"]
    # Parsing stays lenient: internal decisions with longer texts are still valid.
    core.Decision(plan=["x" * 400], missing=[], tool="", arguments_json="", answer="", citations=[])


def frames(tmp_path, n):
    out = []
    for i in range(n):
        p = tmp_path / str(i)
        p.write_bytes(bytes([i]))
        out.append(p)
    return out


@pytest.mark.asyncio
async def test_failed_video_samples_are_logged_and_coverage_marked(monkeypatch, tmp_path):
    data = frames(tmp_path, 12)
    monkeypatch.setattr(specialists, "video_file", lambda *a: data[0])
    monkeypatch.setattr(specialists, "extract_video", lambda *a: data)
    monkeypatch.setenv("GAIA_VIDEO_FRAMES", "4")
    monkeypatch.setenv("GAIA_VIDEO_VOTES", "3")

    async def vision(model, prompt, payload, schema, images):
        frame = base64.b64decode(images[0])[0]
        if frame == 0:
            raise httpx.HTTPStatusError("Server error 500", request=httpx.Request("POST", "http://127.0.0.1:11434"),
                                        response=httpx.Response(500))
        return schema(species=["gentoo penguin", "skua"] if frame > 5 else ["gentoo penguin"])

    trace = []
    sample = await specialists.sample_species("bird species", "id", "vision", trace, vision, False)
    cov = sample["coverage"]
    assert cov["failed_passes"] == 3 and 0 in cov["uninspected"]
    assert cov["inspected"] == 3 and cov["requested"] == 4 and cov["sufficient"]
    failed = [e for e in trace if e["action"] == "frame_error"]
    assert [e["attempt"] for e in failed] == [1, 2, 3]
    assert any(e["action"] == "video_coverage" for e in trace)
    # Messages are kept as reported; no hardware cause is added.
    assert all("GPU" not in e["message"] and "memory" not in e["message"] for e in sample["failed_samples"])


@pytest.mark.asyncio
async def test_insufficient_video_coverage_gives_no_answer():
    sample = {"observations": [{"id": "t5", "second": 5, "species": ["a", "b"], "count": 2, "confirmed": True,
                                "neighbors_checked": 2}],
              "coverage": {"requested": 8, "inspected": 2, "ratio": 0.25, "failed_passes": 18,
                           "uninspected": [0, 1, 2, 3, 4, 6], "sufficient": False}}

    async def infer(role, prompt, data, schema):
        assert data["coverage"]["inspected"] == 2
        return schema(supported=True, observation_ids=["t5"], feedback="")

    trace = []
    assert await core.video_answer("How many bird species are on camera at once?", "vid", sample, infer, trace) == ""
    assert any("insufficient coverage" in p for e in trace if e["action"] == "verify" for p in e["problems"])
    sample["coverage"]["sufficient"] = True
    assert await core.video_answer("How many bird species are on camera at once?", "vid", sample, infer, []) == "2"


@pytest.mark.asyncio
async def test_last_step_is_reserved_for_a_correction(monkeypatch):
    url = "https://example.org/lorn"
    web(monkeypatch, {url: "The Lorn river is 40 km long. Its source lies in the hills.",
                      **{f"https://example.org/x{i}": f"Unrelated page {i}." for i in range(10)}})
    monkeypatch.setenv("GAIA_PLANNED_STEPS", "5")
    state = {"n": 0}

    def plan(data):
        state["n"] += 1
        if not data["facts"]:
            return decision("open_source", url=url)
        if state["n"] == 2:
            return decision(answer="hills", citations=[1])  # rejected by the verifier below
        return decision("open_source", url=f"https://example.org/x{state['n']}")

    async def model(model_name, prompt, data, schema, **kw):
        if schema is core.Verdict:
            ok = data["answer"] == "40"
            return schema(supported=ok, complete=ok, feedback="" if ok else "not a length")
        if schema is core.ShortAnswer:
            return schema(answer="40")
        return plan(data)

    trace = []
    q = "What is the length in km of the river Lorn, as given in the encyclopedia entry about the river?"
    assert await core.solve(q, trace, llm=model) == "40"
    assert any(e["action"] == "reserved_correction" for e in trace)
    assert not any(e["action"] == "late_accept" for e in trace)


def test_partial_facts_need_a_supported_code_check():
    from gaia_agent.checks import Check

    facts = [{"id": 1, "source": "open_source", "text": "x"}, {"id": 2, "source": "web_search", "text": "y"}]
    checks = [Check("c", "supported", 1, 0, "q", value="Ann", value_type="person"),
              Check("c", "supported", 2, 0, "q", value="Bo", value_type="person"),
              Check("c", "supported", 1, 0, "q", value="Cy", source="model")]
    out = {x["value"]: x["status"] for x in core.partial_facts(checks, facts)}
    assert out == {"Ann": "confirmed", "Bo": "candidate", "Cy": "candidate"}
