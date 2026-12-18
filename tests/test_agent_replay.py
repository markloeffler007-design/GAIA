import json

import httpx
import pytest

from gaia_agent import benchmark, core, tools
from gaia_agent.core import Decision, ShortAnswer, Verdict, repair_arguments, solve
from webagent import specialists


def draft(tool, arguments, answer="", citations=None):
    return Decision(
        plan=[],
        dependencies=[],
        missing=[],
        tool=tool,
        arguments_json=json.dumps(arguments),
        answer=answer,
        citations=citations or [],
    )


def test_repair_only_stray_closing_delimiters():
    raw = json.dumps({"query": "What's {a}?"})
    assert repair_arguments(raw + "'}") == raw
    for other in (
        raw,
        raw + " {}",
        raw + " use this",
        raw[:-1],
        "[]}",
        raw + "x" * 17000,
    ):
        assert repair_arguments(other) == other


@pytest.mark.asyncio
@pytest.mark.parametrize("accept", [True, False])
async def test_repeated_source_with_missing_fields(monkeypatch, accept):
    monkeypatch.setenv("GAIA_DIRECT_STEPS", "2")
    reads = []

    async def read(url, entry):
        reads.append(url)
        entry["snapshot_date"] = "2012-12-01"
        return "Index 2010 " * 300 + "\nEditors\n2012 | Jules\n" + "more " * 1000

    monkeypatch.setattr(tools, "read_text", read)
    url = "https://example.org/staff"

    async def model(model, prompt, data, schema):
        if schema is Decision:
            if data["facts"]:
                return draft("", {}, "Jules", [1])
            d = draft(
                "open_source",
                {"url": url, "focus": "Editors", "expression": "2010-2012"},
            )
            d.arguments_json += "'}"
            return d
        assert data["evidence"][0]["text"].startswith("Editors\n2012 | Jules")
        if schema is ShortAnswer:
            return schema(answer="Jules")
        assert schema is Verdict and data["answer"] == "Jules"
        return schema(supported=accept, complete=True, feedback="")

    trace = []
    attempt = solve("Who was the editor in 2012?", trace, llm=model)
    if accept:
        assert await attempt == "Jules"
    else:
        # A rejected draft is kept in the trace but never returned as the solution.
        assert await attempt == ""
        assert trace[-1]["action"] == "partial"
        assert any(e["action"] == "draft" and e["answer"] == "Jules" for e in trace)
    assert reads == [url]
    assert [e["action"] for e in trace].count("repair_arguments") == 1
    assert any(e["action"] == "verify" for e in trace)


@pytest.mark.asyncio
async def test_decoded_prompt_never_reversed_twice():
    question = "What is the first letter of the alphabet?"

    async def model(model, prompt, data, schema):
        assert data["question"] == question
        if schema is Decision:
            assert "reverse_text" not in data["tools"]
            return draft("reverse_text", {"text": question})
        assert data["evidence"][0]["text"] == question
        if schema is ShortAnswer:
            return schema(answer="A")
        return Verdict(supported=True, complete=True, feedback="")

    trace = []
    assert await solve(question[::-1], trace, llm=model) == "A"
    assert [e["action"] for e in trace] == [
        "analyze",
        "reverse_text",
        "plan",
        "compose",
        "verify",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("cited,feedback,expected", [
    (["t3"], "Peak at t3 with neighbours", "2"),
    (["t99"], "Peak confirmed", ""),  # invented observation id
    ([], "A sample maximum is a lower bound, not proof of an exact total.", ""),  # prompt text as evidence
    (["t0"], "One species", ""),  # the cited observation does not show the maximum
])
async def test_species_uses_local_frames_and_observation_ids(monkeypatch, tmp_path, cited, feedback, expected):
    monkeypatch.setenv("GAIA_DATA", str(tmp_path))
    monkeypatch.delenv("GAIA_VIDEO_DOWNLOAD", raising=False)
    monkeypatch.setenv("GAIA_VIDEO_FRAMES", "2")
    video = tmp_path / "abcdefghijk.mp4"
    video.write_bytes(b"sample")

    def extract(path, folder, visual):
        assert visual and path == video
        return [video] * 4

    monkeypatch.setattr(specialists, "extract_video", extract)
    observations = iter(
        [["duck"]] * 3 + [["Duck", "duck", "Gull"]] * 3 + [["duck"]] * 6
    )

    async def model(model, prompt, data, schema, **kwargs):
        if schema is specialists.Observation:
            assert kwargs["images"]
            return schema(species=next(observations))
        assert schema is core.VideoVerdict
        peak = next(r for r in data["observations"] if r["id"] == "t3")
        assert peak["species"] == ["duck", "gull"] and peak["confirmed"] and peak["neighbors_checked"] == 2
        assert data["coverage"]["available_seconds"] == 4
        return schema(supported=True, observation_ids=cited, feedback=feedback)

    trace = []
    assert await solve("How many species appear at once in https://youtu.be/abcdefghijk?",
                       trace, llm=model) == expected
    sample = next(e for e in trace if e["action"] == "sample_video")
    assert sample["counts"] == [1, 1, 1, 2] and sample["prepare_ms"] >= 0 and sample["model_ms"] >= 0
    verdict = next(e for e in trace if e["action"] == "verify")
    assert verdict["supported"] is bool(expected)
    if not expected:
        # The sampled maximum is a lower bound: kept as a draft, not released.
        assert trace[-2]["action"] == "draft" and trace[-2]["answer"] == "2"
        assert trace[-1]["action"] == "partial"


@pytest.mark.asyncio
async def test_video_download_requires_opt_in(monkeypatch, tmp_path):
    monkeypatch.setenv("GAIA_DATA", str(tmp_path))
    monkeypatch.delenv("GAIA_VIDEO_DOWNLOAD", raising=False)
    calls = []

    async def offline(*args, **kwargs):
        calls.append(args)
        raise RuntimeError("offline")

    trace = []
    # Without frames, an on-camera count ends empty with the reason and a hint; no text research.
    assert await solve(
        "Maximum number of species simultaneously in https://www.youtube.com/watch?v=abcdefghijk",
        trace,
        llm=offline,
    ) == ""
    actions = [e["action"] for e in trace]
    error = actions.index("video_error")
    assert trace[error]["traceback"]
    assert actions[error + 1] == "video_unavailable"
    assert "GAIA_VIDEO_DOWNLOAD=1" in trace[error + 1]["hint"]
    assert trace[-1]["action"] == "partial" and trace[-1]["reason"] == "video_unavailable"
    assert not calls  # no planner or verifier call could approve a text number


@pytest.mark.asyncio
async def test_unavailable_transcript_removed(monkeypatch):
    monkeypatch.setattr(tools, "captions", lambda *args: None)

    async def model(model, prompt, data, schema):
        if schema is Verdict:
            return schema(supported=False, complete=False, feedback="")
        if data["previous"]:
            assert "youtube_transcript" not in data["tools"]
        return draft("youtube_transcript", {"video": "abcdefghijk"})

    trace = []
    assert await solve("Describe https://youtu.be/abcdefghijk", trace, llm=model) == ""
    assert trace[-1]["action"] == "partial"
    assert sum(e["action"] == "tool" for e in trace) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "target", [None, "https://example.org/file", "https://cdn-lfs.hf.co/file", "https://us.aws.cdn.hf.co/file"]
)
async def test_dataset_fallback_credentials(monkeypatch, tmp_path, target):
    monkeypatch.setenv("GAIA_DATA", str(tmp_path))
    monkeypatch.setattr(
        benchmark, "dataset_token", lambda: "read-token" if target else None
    )
    task = {"task_id": "item", "file_name": "sample.txt"}
    seen = []

    def handler(request):
        seen.append(request.url.host)
        if request.url.host == "huggingface.co":
            assert request.headers["authorization"] == "Bearer read-token"
            assert request.url.path.endswith("/2023/validation/sample.txt")
            return httpx.Response(302, headers={"location": target})
        assert "authorization" not in request.headers
        if str(request.url) == benchmark.API + "/files/item":
            return httpx.Response(404)
        assert request.url.host == httpx.URL(target).host
        return httpx.Response(200, content=b"document")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        attempt = benchmark.ensure_course_file(client, task)
        if target is None:
            with pytest.raises(httpx.HTTPStatusError):
                await attempt
            assert len(seen) == 1
        elif "example.org" in target:
            with pytest.raises(ValueError, match="redirect"):
                await attempt
            assert len(seen) == 2
        else:
            assert await attempt == "huggingface"
            assert (tmp_path / "sample.txt").read_bytes() == b"document"
            assert len(seen) == 3


def test_diagnostics_when_attachment_failed_before_planning(tmp_path):
    benchmark.append(
        tmp_path / "results.jsonl",
        {
            "task_id": "item",
            "status": "error",
            "http_status": 404,
            "http_host": "example.org",
        },
    )
    report = benchmark.diagnose(tmp_path)[0]
    assert report["http_host"] == "example.org"
    assert report["http_status"] == 404


@pytest.mark.asyncio
async def test_chess_image_uses_board_specialist(monkeypatch, tmp_path):
    monkeypatch.setenv("GAIA_DATA", str(tmp_path))
    (tmp_path / "board.png").write_bytes(b"\x89PNG fake image")
    seen = {}

    async def move(q, images, model, trace):
        seen.update(images=images, model=model)
        return "Rd5"

    monkeypatch.setattr(specialists, "chess_move", move)

    async def no_model(*args, **kwargs):
        raise AssertionError("the planner must not guess the board")

    trace = []
    q = "Review the chess position in the image. It is black's turn. Give the winning move."
    assert await solve(q, trace, "board.png", llm=no_model) == "Rd5"
    assert seen["images"] and trace[-1]["method"] == "chess_engine"


@pytest.mark.asyncio
async def test_unreadable_chess_image_falls_back_to_planner(monkeypatch, tmp_path):
    monkeypatch.setenv("GAIA_DATA", str(tmp_path))
    (tmp_path / "board.png").write_bytes(b"\x89PNG fake image")

    async def move(q, images, model, trace):
        raise ValueError("Schachbrett nicht übereinstimmend erkannt")

    monkeypatch.setattr(specialists, "chess_move", move)

    async def offline(*args, **kwargs):
        raise RuntimeError("offline")

    trace = []
    with pytest.raises(RuntimeError, match="offline"):
        await solve("Chess image, black's turn. Best move?", trace, "board.png", llm=offline)
    assert any(e["action"] == "chess_error" for e in trace)
