import json
from argparse import Namespace
import httpx
import pytest
from webagent import gaia


@pytest.mark.asyncio
async def test_cycle(tmp_path, monkeypatch):
    calls = []

    def api(req):
        calls.append(req.url.path)
        if req.url.path == "/questions":
            return httpx.Response(
                200, json=[{"task_id": "a", "question": "output?", "file_name": "a.py"}]
            )
        if req.url.path == "/files/a":
            return httpx.Response(200, content=b"print(6*7)")
        assert req.url.path == "/submit"
        assert json.loads(req.content) == {
            "username": "me",
            "agent_code": "https://huggingface.co/spaces/me/test/tree/main",
            "answers": [{"task_id": "a", "submitted_answer": "42"}],
        }
        return httpx.Response(200, json={"score": 100})

    async def model(name, prompt, data, *args, **kwargs):
        assert data["attachment"] == "print(6*7)"
        if data["history"] == "[]":
            return gaia.Step(action="calculate", value="6*7")
        assert "42" in data["history"]
        return gaia.Step(action="final", value="FINAL ANSWER: 42")

    monkeypatch.setattr(gaia, "generate", model)
    args = Namespace(
        out=tmp_path,
        command="run",
        steps=3,
        task=None,
        limit=None,
        redo=False,
        user="me",
        space="me/test",
    )
    async with httpx.AsyncClient(
        base_url=gaia.API, transport=httpx.MockTransport(api)
    ) as client:
        for command in ["run", "run", "export", "submit"]:
            args.command = command
            assert await gaia.run(args, client) == 0
    assert calls == [
        "/questions",
        "/files/a",
        "/questions",
        "/questions",
        "/questions",
        "/submit",
    ]


def test_stale():
    with pytest.raises(ValueError):
        gaia.payload(
            [{"task_id": "a"}], {"a": {"task": {}, "answer": "9"}}, "me", "me/test"
        )


@pytest.mark.parametrize("s", ["", "FINAL ANSWER: ", "a\nb"])
def test_invalid(s):
    with pytest.raises(ValueError):
        gaia.clean(s)


def test_precision():
    assert gaia.clean(" 12.00 ") == "12.00"
    assert gaia.attachment("file.png", b"abc") == ("", ["YWJj"])


@pytest.mark.asyncio
async def test_loop(monkeypatch):
    steps = iter(["search", "read", "read", "search", "final"])

    async def model(name, prompt, data, schema, **kwargs):
        a = next(steps)
        if a == "final":
            assert schema is gaia.Finish
            return schema(action=a, value="3")
        return schema(
            action=a,
            value="https://example.org/a"
            if a == "read"
            else "artist studio albums 2000-2009",
        )

    async def search(q):
        return [{"url": "https://example.org/" + x} for x in "ab"]

    async def fetch(url, **kwargs):
        if url.endswith("a"):
            raise ValueError("HTTP 403")
        return "artist " * 1000 + "Studio albums 3"

    monkeypatch.setattr(gaia, "generate", model)
    monkeypatch.setattr(gaia, "fetch_page", fetch)
    trace = []
    assert await gaia.solve("count", "", None, search, trace, "local", 10) == "3"
    assert trace[1]["error"] == "HTTP 403"
    assert trace[2]["value"].endswith("/b")
    assert "Studio albums" in trace[2]["result"]


@pytest.mark.asyncio
async def test_wiki(monkeypatch):
    async def fetch(url, **kwargs):
        raise ValueError("HTTP 403")

    async def get(self, url, **kwargs):
        assert kwargs["params"]["titles"] == "Artist"
        return httpx.Response(
            200,
            request=httpx.Request("GET", url),
            json={"query": {"pages": [{"extract": "Discography"}]}},
        )

    monkeypatch.setattr(gaia, "fetch_page", fetch)
    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    entry = {}
    assert (
        await gaia.read_text("https://en.wikipedia.org/wiki/Artist", entry)
        == "Discography"
    )
    assert entry["html_error"] == "HTTP 403"


@pytest.mark.asyncio
async def test_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HF_TOKEN", "test")

    def api(req):
        if req.url.host == "huggingface.co":
            assert req.headers["authorization"] == "Bearer test"
            assert req.url.path.endswith("/2023/validation/a.py")
            return httpx.Response(
                302, headers={"Location": "https://cdn.example.org/a"}
            )
        assert "authorization" not in req.headers
        if req.url.host == "cdn.example.org":
            return httpx.Response(200, content=b"print(0)")
        return httpx.Response(404)

    async with httpx.AsyncClient(
        base_url=gaia.API, transport=httpx.MockTransport(api)
    ) as client:
        assert await gaia.download(client, "a", "a.py", {}) == b"print(0)"
        (tmp_path / "gaia-files").mkdir()
        (tmp_path / "gaia-files/a.py").write_bytes(b"local")
        assert await gaia.download(client, "a", "a.py", {}) == b"local"
        with pytest.raises(ValueError):
            await gaia.download(client, "a", "../a.py", {})


def test_skip():
    with pytest.raises(ValueError):
        gaia.clean("skip")


def test_table():
    q = "Find subset of elements in counterexamples for not commutative, alphabetical order\n|*|x|y|z|\n|---|---|---|---|\n|x|x|y|x|\n|y|y|y|z|\n|z|y|z|z|"
    assert gaia.table_counterexamples(q) == "x, z"
    assert gaia.table_counterexamples(q.replace("|z|y|z|z|", "|z|x|z|z|")) is None


def test_output():
    assert gaia.format_answer("Numeric output?", "The output is -12.50.") == "-12.50"
    with pytest.raises(ValueError):
        gaia.format_answer("Numeric output?", "1 or 2")
    with pytest.raises(ValueError):
        gaia.format_answer("without abbreviations", "Mt. Example")


@pytest.mark.asyncio
async def test_image_retry(monkeypatch):
    async def model(name, prompt, data, schema, images):
        assert images == ["im"]
        if schema is gaia.Step:
            raise ValueError("Unvollständige Modellantwort")
        return schema(action="final", value="test")

    monkeypatch.setattr(gaia, "generate", model)
    assert await gaia.solve("question", "", ["im"], None, [], "local", 3) == "test"


def test_mp3(monkeypatch):
    from unittest.mock import Mock

    model = Mock()
    model.transcribe.return_value = ([Mock(text="hello")], None)
    samples = object()
    monkeypatch.setattr(gaia, "decode_mp3", lambda raw: samples)
    monkeypatch.setattr(gaia, "whisper", lambda: model)
    assert gaia.attachment("clip.mp3", b"data") == ("hello", None)
    model.transcribe.assert_called_once_with(samples, beam_size=5)


def test_sales():
    q = "Total sales from food (not including drinks), two decimal places"
    data = "Sales\nLocation\tSoda\tSalads\tIce Cream\nA\t999\t1.01\t2\nB\t8\t3\t4.10"
    trace = []
    assert gaia.sales_total(q, data, trace) == "10.11"
    assert trace[0]["excluded"] == ["Soda"]
    assert gaia.sales_total(q, data.replace("Salads", "Other"), []) is None
    assert (
        gaia.sales_total(
            q, data.replace("B\\t", "Total\\t").replace("B\t", "Total\t"), []
        )
        is None
    )


@pytest.mark.asyncio
async def test_exclude_reference(monkeypatch):
    async def search(q):
        return [
            {"url": "https://example.org/gaia-benchmark/GAIA/discussions/1"},
            {
                "url": "https://example.org/other",
                "excerpt": '{"Final answer": "secret"}',
            },
            {"url": "https://example.org/primary"},
        ]

    async def model(name, prompt, data, schema, images):
        if data["history"] == "[]":
            return schema(action="search", value="topic")
        assert "secret" not in data["history"] and "discussions" not in data["history"]
        assert "primary" in data["history"]
        return schema(action="final", value="ok")

    monkeypatch.setattr(gaia, "generate", model)
    assert await gaia.solve("topic", "", None, search, [], "local", 2) == "ok"
