import asyncio
import subprocess
from types import SimpleNamespace

import imageio_ffmpeg
import pytest

from webagent import gaia
from webagent import specialists as sp
from webagent.evidence import Ledger
from webagent.research import WebSearch

URL = "https://example.org/source"


def test_conditions():
    assert Ledger("Which country no longer exists?").audit(
        "Jo", "1988 | Jo | France", URL
    )
    assert Ledger('What did he say in response to "Cold?"').audit(
        "Yes", "His usual line is Yes.", URL
    )
    assert Ledger("Surname of veterinarian from exercise").audit(
        "White", "Author White", URL
    )
    assert Ledger("Before and after, last names only").audit(
        "2 Lee, 4 Kay", "2 Lee, 4 Kay", URL
    )


@pytest.mark.asyncio
async def test_id_review(monkeypatch):
    async def read(url, entry):
        return "The city is St. George."

    async def model(model, prompt, data, schema, **kw):
        if schema is gaia.Review:
            return schema(
                supported=True,
                evidence_id=data["evidence"]["records"][0]["evidence_id"],
                next_query="",
            )
        return schema(action="final", value="Saint George")

    monkeypatch.setattr(gaia, "read_text", read)
    monkeypatch.setattr(gaia, "generate", model)
    trace = []
    assert (
        await gaia.solve("Read " + URL, "", None, WebSearch(), trace, "local", 4)
        == "Saint George"
    )
    assert trace[-1]["review"]["source"] == URL


@pytest.mark.asyncio
async def test_lists(monkeypatch):
    async def model(model, prompt, data, schema, **kw):
        if schema is sp.Selection:
            return schema(ids=[2, 2, 1])
        if schema is sp.Eligibility:
            return schema(include=False)
        return schema(items=["beans", "salt"])

    monkeypatch.setattr(sp, "generate", model)
    q = "Choose from my list, comma separated list, alphabetize\npear, apple, kiwi, orange, lemon"
    assert await sp.select(q, sp.options(q), "local", []) == "apple, pear"
    assert (
        await sp.ingredients(q, "two cups of ripe beans, salt", "local", [])
        == "ripe beans, salt"
    )
    with pytest.raises(ValueError):
        await sp.select(q, ["apple"], "local", [])


@pytest.mark.asyncio
async def test_board(monkeypatch):
    async def model(*args, **kw):
        return sp.Position(placement="7k/8/5KQ1/8/8/8/8/8")

    monkeypatch.setattr(sp, "generate", model)
    trace = []
    assert (
        await sp.chess_move("Chess, white to move", ["image"], "local", trace) == "Qg7#"
    )
    assert trace[0]["reads"] == 2
    with pytest.raises(ValueError):
        sp.best_move("8/8/8/8/8/8/8/8", "w")


@pytest.mark.asyncio
async def test_local_video(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "gaia-files").mkdir()
    await asyncio.to_thread(
        subprocess.run,
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=red:size=160x90:duration=2",
            "-f",
            "lavfi",
            "-i",
            "sine=duration=2",
            "-shortest",
            "gaia-files/abcdefghijk.mp4",
        ],
        check=True,
    )

    async def model(model, prompt, data, schema, **kw):
        if schema is sp.Phrases:
            return schema(items=["Yes"])
        assert kw["images"][0]
        return schema(species=["gull", "Gull", "duck"])

    monkeypatch.setattr(sp, "generate", model)

    def transcribe(data, **kw):
        assert len(data) > 30000
        return [SimpleNamespace(text="Ready? Yes.")], None

    whisper = lambda: SimpleNamespace(transcribe=transcribe)
    assert await sp.video("species at once", "abcdefghijk", "local", [], whisper) == "2"
    assert (
        await sp.video('in response to "Ready?"', "abcdefghijk", "local", [], whisper)
        == "Yes"
    )


@pytest.mark.asyncio
async def test_image_error_details(monkeypatch):
    monkeypatch.delenv("GAIA_VISION_CPU", raising=False)
    import httpx
    from webagent import agent

    calls = []

    async def post(self, url, json):
        calls.append(json["options"]["num_ctx"])
        return httpx.Response(500, json={"error": "test diagnostic"})

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    with pytest.raises(ValueError, match="test diagnostic"):
        await agent.generate("vision", "test", {}, sp.Position, images=["test"])
    assert calls == [8192, 4096]


@pytest.mark.asyncio
async def test_verified_count(monkeypatch):
    async def read(url, entry):
        return "Jane Doe\nBooks\nYear | Title\n1985 | A\n1986 | B\n1995 | C"

    monkeypatch.setattr(gaia, "read_text", read)
    trace = []
    question = "How many books were published by Jane Doe between 1980 and 1990? https://en.wikipedia.org/wiki/Jane_Doe"
    assert await gaia.solve(question, "", None, WebSearch(), trace, "local", 5) == "2"
    assert trace[0]["calculation"]["rows"] == ["1985 | A", "1986 | B"]


@pytest.mark.asyncio
async def test_cpu_vision_routes_only_images(monkeypatch):
    import httpx
    from webagent import agent

    monkeypatch.setenv("GAIA_VISION_CPU", "1")
    calls = []

    async def post(self, url, json):
        calls.append((url, json["options"].get("num_gpu")))
        return httpx.Response(500, request=httpx.Request("POST", url), json={"error": "test"})

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    with pytest.raises(ValueError, match="HTTP 500"):
        await agent.generate("vision", "test", {}, sp.Position, images=["test"])
    with pytest.raises(httpx.HTTPStatusError):
        await agent.generate("text", "test", {}, sp.Position)
    assert calls == [("http://127.0.0.1:11435/api/chat", 0),
                     ("http://127.0.0.1:11434/api/chat", None)]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["length", "repeat"])
async def test_image_retry(monkeypatch, failure):
    import httpx
    from webagent import agent

    monkeypatch.setenv("GAIA_VISION_CPU", "1")
    calls = []

    async def post(self, url, json):
        calls.append((url, json["options"]["temperature"]))
        req = httpx.Request("POST", url)
        if len(calls) == 1:
            if failure == "repeat":
                return httpx.Response(500, request=req, json={"error": "token repeat limit reached"})
            return httpx.Response(200, request=req, json={"done_reason": "length"})
        return httpx.Response(200, request=req, json={"message": {"content": '{"species":["duck"]}'}})

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    result = await agent.generate("vision", "test", {}, sp.Observation, images=["test"])
    assert result.species == ["duck"]
    assert calls == [("http://127.0.0.1:11435/api/chat", t) for t in (0, 0.25)]


@pytest.mark.asyncio
async def test_partial_frames(monkeypatch, tmp_path):
    frame = tmp_path / "frame"
    frame.write_bytes(b"test")
    monkeypatch.setenv("GAIA_VIDEO_FRAMES", "24")
    monkeypatch.setattr(sp, "video_file", lambda *args: frame)
    monkeypatch.setattr(sp, "extract_video", lambda *args: [frame] * 3)
    results = iter([None]*3 + [["duck"]]*3 + [["duck", "gull"]]*3)

    async def observe(*args, **kwargs):
        value = next(results)
        if value is None:
            raise ValueError("length")
        return sp.Observation(species=value)

    monkeypatch.setattr(sp, "generate", observe)
    trace = []
    assert await sp.video("species at once", "id", "local", trace, None) == "2"
    assert trace[0]["action"] == "frame_error"
    assert trace[-1]["frames"] == [1, 2]
    assert trace[-1]["species"] == [["duck"], ["duck", "gull"]]


@pytest.mark.asyncio
async def test_bad_fen_switches_to_pieces(monkeypatch):
    async def model(model, prompt, data, schema, **kwargs):
        if schema is sp.Position:
            return schema(placement="/".join(["8"] * 36))
        return schema(pieces=["kh8", "Kf6", "Qg6"])

    monkeypatch.setattr(sp, "generate", model)
    trace = []
    assert await sp.chess_move("white to move", ["image"], "local", trace) == "Qg7#"
    assert trace[0]["action"] == "board_error"
    assert trace[-1]["reads"] == 3


def test_reject_duplicate_square():
    with pytest.raises(ValueError, match="mehrfach"):
        sp.piece_placement(["Ka1", "ka1"])


@pytest.mark.asyncio
async def test_repeated_empty_board_cannot_win(monkeypatch):
    async def model(*args, **kwargs):
        return sp.Position(placement="8/8/8/8/8/8/8/8") if args[3] is sp.Position else sp.PieceList(pieces=["Ka1", "kh8"])

    monkeypatch.setattr(sp, "generate", model)
    trace = []
    with pytest.raises(ValueError, match="Schachbrett"):
        await sp.chess_move("white to move", ["image"], "local", trace)
    assert len(trace) == 4 and all(t["action"] == "board_error" for t in trace)
