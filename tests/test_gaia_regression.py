"""Offline regression cases from the five-task run and a dated NPB registration."""

import json
from pathlib import Path

import httpx
import pytest

from gaia_agent import benchmark, core, pages, roster, tools
from gaia_agent.errors import PlannerFormatError
from gaia_agent.validation import action_key, validate_answer, validate_plan
from webagent import server, specialists

FIX = Path(__file__).parent / "fixtures"
QUESTION = (
    "Who are the pitchers with the number before and after Taishō Tamai's number as of "
    "July 2023? Give them to me in the form Pitcher Before, Pitcher After, use their last "
    "names only, in Roman characters."
)


@pytest.mark.asyncio
async def test_tamai_mcp(monkeypatch):
    profiles = {
        "13115138": "Yoshida,Kosei",
        "91295134": "Tamai,Taisho",
        "41345132": "Uehara,Kenta",
    }
    url = "https://npb.jp/bis/eng/players/91295134.html"

    async def search(*args):
        return [dict(url=url, excerpt="Pitcher", title=profiles["91295134"])]

    async def no_enrich(*args):
        return None

    async def page(link, detailed):
        if link == "https://npb.jp/announcement/2023/registered_f.html":
            return (FIX / "npb.html").read_text(encoding="utf8")
        name = profiles[Path(link).stem]
        return f'<title>{name}（NPB）</title><a href="/bis/eng/players/active/rst_f.html">Roster</a>'

    monkeypatch.setattr(server, "_cache", {})
    monkeypatch.setattr(server, "duck_search", search)
    monkeypatch.setattr(server, "enrich", no_enrich)
    monkeypatch.setattr(roster, "fetch_page", page)

    async def unexpected(*args):
        pytest.fail("No Ollama calls for a fully established registration")

    trace = []
    assert await core.solve(QUESTION, trace, llm=unexpected) == "Yoshida, Uehara"
    fact = trace[-2]["evidence"]
    assert fact["as_of_verified"] == "2023-07-31"
    assert [r["number"] for r in fact["profiles"]] == [18, 19, 20]
    assert all(r["role"] == "投手" for r in fact["profiles"])
    for wrong in ("Uehara, Yoshida", "Kosei, Kenta"):
        with pytest.raises(PlannerFormatError):
            core.roster_check(QUESTION, wrong, [fact])
    for changed in (
        dict(as_of_verified="2024-07-31"),
        dict(text=fact["text"].replace("20 Pitcher", "20 Catcher")),
    ):
        with pytest.raises(PlannerFormatError):
            core.roster_check(QUESTION, "Yoshida, Uehara", [{**fact, **changed}])


@pytest.mark.asyncio
async def test_mercedes(monkeypatch):
    url = "https://en.wikipedia.org/wiki/Mercedes_Sosa"
    html = (
        "<p>"
        + "Biografía " * 3900
        + "</p>"
        + (FIX / "mercedes.html").read_text(encoding="utf8")
    )

    def reply(request):
        params = request.url.params
        if params["action"] == "query":
            assert params["rvstart"] == "2022-12-31T23:59:59Z"
            return httpx.Response(
                200,
                json={
                    "query": {
                        "pages": [
                            {
                                "revisions": [
                                    {"revid": 42, "timestamp": "2022-11-01T00:00:00Z"}
                                ]
                            }
                        ]
                    }
                },
            )
        assert params["oldid"] == "42" and params["prop"] == "text|sections"
        return httpx.Response(200, json={"parse": {"text": html, "sections": []}})

    cls = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: cls(transport=httpx.MockTransport(reply), **kw),
    )
    q = "How many studio albums between 2000 and 2009? Use the latest 2022 version."
    result = await tools.open_source(url, section="Studio albums", focus=q)
    assert result["calculation"]["count"] == 3
    assert "Acústico" not in result["text"] and "| Year |" in result["text"]
    assert result["offset"] > 38000 and result["next_offset"] is None
    assert result["permalink"].endswith("oldid=42")
    match = await tools.open_source(url, find=r"re:Can[t]ora", as_of="2022-12-31")
    assert len(match["hits"]) == 2 and match["hits"][0]["offset"] == pages.render(
        html
    ).index("Cantora")
    tables = await tools.open_source(url, tables_only=True, as_of="2022-12-31")
    assert "Biografía" not in tables["text"] and "Album details" in tables["text"]
    first = await tools.open_source(url, as_of="2022-12-31")
    second = await tools.open_source(
        url, as_of="2022-12-31", offset=first["next_offset"]
    )
    assert first["text"] + second["text"] == pages.render(html)[: second["next_offset"]]


@pytest.mark.asyncio
async def test_repeat(monkeypatch):
    before, again = benchmark.load(FIX / "repeat.json")
    assert action_key(
        "open_source", dict(url="https://EXAMPLE.org/x/?b=2&a=1#test")
    ) == action_key("open_source", dict(url="https://example.org/x?a=1&b=2", offset=0))

    async def read(url, entry):
        return "Category only"

    monkeypatch.setattr(tools, "read_text", read)

    async def fake(model, prompt, data, schema):
        if schema is core.ShortAnswer:
            return schema(answer="Category")
        if schema is core.Verdict:
            return schema(supported=True, complete=True, feedback="")
        if data["facts"]:
            assert data["blocked_actions"][0]["fact_id"] == 1
        return schema.model_validate(again if data["facts"] else before)

    monkeypatch.setenv("GAIA_DIRECT_STEPS", "4")
    trace = []
    assert await core.solve("Category?", trace, llm=fake) == "Category"
    assert any(e["action"] == "strategy_change" for e in trace)
    # A repeated read is answered from the stored fact instead of looping to no_progress.
    assert any(e["action"] == "reuse_evidence" for e in trace)
    assert trace[-1]["action"] == "verify"


def test_planner_answer_beside_new_tool_is_dropped():
    invalid = core.Decision.model_validate(benchmark.load(FIX / "planner.json")[0])
    trace = []
    settled = core.settle_decision(invalid, {}, [], trace)
    assert settled.tool == "open_source" and settled.answer == ""
    assert trace[-1] == {"action": "settle_decision", "kept": "tool"}


def test_planner_answer_beside_repeated_tool_is_kept():
    invalid = core.Decision.model_validate(benchmark.load(FIX / "planner.json")[0])
    key = core.state_key("open_source", json.loads(invalid.arguments_json))
    facts = [dict(id=3, source="open_source", text="Studio albums: 1")]
    settled = core.settle_decision(
        invalid.model_copy(update={"citations": []}), {key: 3}, facts, [], "How many?"
    )
    assert settled.tool == "" and settled.answer == "1" and settled.citations == [3]
    # An answer the evidence does not contain is dropped and the read continues.
    wrong = invalid.model_copy(update={"answer": "20", "citations": []})
    kept = core.settle_decision(wrong, {key: 3}, facts, [], "How many?")
    assert kept.tool == "open_source" and kept.answer == ""


def test_planner_tool_names_in_plan_are_dropped():
    invalid = core.Decision.model_validate(benchmark.load(FIX / "planner.json")[1])
    tools = {"web_search": None, "open_source": None}
    clean = core.sanitize_plan(invalid, tools, "Who nominated it?")
    assert clean.plan == ["Who nominated it?"] and clean.missing == []
    validate_plan(clean, tools, "Who nominated it?", [])


@pytest.mark.asyncio
async def test_missing_and_next_task(tmp_path, monkeypatch):
    monkeypatch.setenv("GAIA_DATA", str(tmp_path))
    tasks = [
        benchmark.load(FIX / "missing.json"),
        dict(task_id="next", level="1", question="1+2", file_name=""),
    ]
    benchmark.save(
        tmp_path / "config.json",
        dict(models=core.models(), tasks=tasks, mode="auto", jobs=1, split="fixture"),
    )

    async def offline(*args, **kwargs):
        raise RuntimeError("offline")

    original = benchmark.solve

    async def run(*args):
        assert (tmp_path / "events.jsonl").exists()
        return await original(*args, llm=offline)

    monkeypatch.setattr(benchmark, "solve", run)
    await benchmark.execute(tmp_path)
    rows = benchmark.records(tmp_path)
    events = [
        json.loads(l)["event"]
        for l in (tmp_path / "events.jsonl").read_text().splitlines()
    ]
    assert events[0]["action"] == "start" and events[0]["file_type"] == ".png"
    assert any(
        e["error_type"] == "FileNotFoundError" and e["traceback"] for e in events
    )
    assert rows[0]["error_type"] == "FileNotFoundError" and rows[0]["traceback"]
    assert rows[1]["answer"] == "3"


def test_names_and_numbers():
    facts = [dict(id=1, source="open_source", text="There were 21 runs with Smith")]
    for value in ("1", "Jones"):
        with pytest.raises(PlannerFormatError):
            validate_answer("Value?", value, [1], facts)
    assert specialists.species_names(
        [
            "Penguin",
            "Emperor penguin",
            "Adelie penguin",
            "Albatross",
            "black-footed albatross",
            "Canada goose",
            "Great auk",
        ],
        "Antarctica",
    ) == {"emperor penguin", "adelie penguin", "black footed albatross"}


@pytest.mark.asyncio
async def test_majority_and_peak(monkeypatch, tmp_path):
    frames = []
    for i in range(13):
        path = tmp_path / str(i)
        path.write_bytes(bytes([i]))
        frames.append(path)
    monkeypatch.setattr(specialists, "video_file", lambda *a: frames[0])
    monkeypatch.setattr(specialists, "extract_video", lambda *a: frames)
    monkeypatch.setenv("GAIA_VIDEO_FRAMES", "3")
    monkeypatch.setenv("GAIA_VIDEO_VOTES", "3")
    calls = {}

    async def vision(model, prompt, data, schema, images):
        import base64

        frame = base64.b64decode(images[0])[0]
        calls[frame] = calls.get(frame, 0) + 1
        names = ["penguin", "emperor penguin"]
        if frame in (6, 7):
            names += ["black-footed albatross", "albatross"]
        if frame == 7:
            names.append("adelie penguin")
        if calls[frame] == 1:
            names.append("duck")
        return schema(species=names)

    result = await specialists.sample_species(
        "bird species", "id", "vision", [], vision, False
    )
    assert result["fine"] == [3, 4, 5, 7, 8, 9]
    assert set(calls.values()) == {3}
    assert max(result["counts"]) == 3
    assert result["frames"][result["counts"].index(3)] == 7


@pytest.mark.asyncio
async def test_empty_provider_retry(monkeypatch):
    calls = []

    async def response():
        calls.append(True)
        return (
            []
            if len(calls) == 1
            else [{"url": "https://example.org", "excerpt": "Test"}]
        )

    async def no_enrich(*args):
        pass

    monkeypatch.setattr(server, "_cache", {})
    monkeypatch.setattr(server, "enrich", no_enrich)
    monkeypatch.setattr(server, "providers", lambda *_: iter([("fake", response())]))
    assert (await server.web_search("empty then success"))["hits"]
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_compose_all_facts_and_partial_status(tmp_path, monkeypatch):
    async def read(url, entry):
        return "Evidence for " + url.rsplit("/", 1)[1]

    async def llm(model, prompt, data, schema):
        if schema is core.ShortAnswer:
            assert [f["id"] for f in data["evidence"]] == list(range(1, 8))
            return schema(answer="Evidence")
        return schema(
            plan=[],
            missing=[],
            tool="open_source",
            answer="",
            citations=[],
            arguments_json=json.dumps(
                {"url": "https://example.org/" + str(7 - data["remaining"])}
            ),
        )

    original = benchmark.solve

    async def run(*args):
        return await original(*args, llm=llm)

    monkeypatch.setattr(benchmark, "solve", run)
    monkeypatch.setattr(tools, "read_text", read)
    monkeypatch.setenv("GAIA_DIRECT_STEPS", "7")
    task = dict(task_id="budget", level="1", file_name="", question="Value?")
    benchmark.save(
        tmp_path / "config.json",
        dict(
            models=core.models(), tasks=[task], mode="direct", jobs=1, split="fixture"
        ),
    )
    await benchmark.execute(tmp_path)
    row = benchmark.records(tmp_path)[0]
    assert (row["status"], row["answer"], row["counts"]["compose"]) == (
        "partial",
        "",
        1,
    )
    assert row["draft"] == "Evidence"


def test_opposite_pair_requires_unambiguous_request():
    assert core.opposite_pair('Give the opposite of the word "north".') == (
        "north south",
        "south",
    )
    for q in (
        'Do not write the opposite of the word "north".',
        'Return the opposite of the word "north" in French.',
        'Give the opposite of the word "open".',
    ):
        assert not core.opposite_pair(q)[1]


@pytest.mark.asyncio
async def test_npb_lookup_restricts_links_and_redirects(monkeypatch):
    import socket

    profile = "https://npb.jp/bis/eng/players/123.html"
    other = "https://npb.jp.example.org/bis/eng/players/123.html"
    calls = []

    async def no_dns(*args, **kwargs):
        raise socket.gaierror("No DNS")

    def reply(request):
        calls.append(request.url.host)
        if request.url.host == "en.wikipedia.org":
            assert request.url.params["page"] == "Example Player"
            return httpx.Response(
                200,
                json={
                    "parse": {
                        "externallinks": [
                            profile.replace("https:", "http:"),
                            other,
                            profile,
                            profile + "?next=foo",
                        ]
                    }
                },
            )
        assert str(request.url) == profile
        return httpx.Response(302, headers={"location": other})

    cls = httpx.AsyncClient
    monkeypatch.setattr(roster, "fetch_page", no_dns)
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: cls(transport=httpx.MockTransport(reply), **kw),
    )
    assert await roster.linked_profiles("Example Player") == [profile]
    with pytest.raises(roster.ToolError, match="Invalid NPB URL"):
        await roster.npb_page(other)
    with pytest.raises(httpx.HTTPStatusError):
        await roster.npb_page(profile)
    assert calls == ["en.wikipedia.org", "npb.jp"]


@pytest.mark.asyncio
async def test_featured_log_without_intro_is_a_lead():
    def reply(request):
        params = request.url.params
        if "titles" in params:
            title = params["titles"]
            assert (
                title == "Wikipedia:Featured article candidates/Featured log/March 2019"
            )
            entry = {"pageid": 8, "title": title, "extract": ""}
        else:
            assert params["generator"] == "search"
            entry = {"pageid": 9, "title": "Article", "extract": "Text"}
        return httpx.Response(200, json={"query": {"pages": {"1": entry}}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
        hits = await server.wiki_hits(
            client, "Featured articles promoted in March 2019", "en"
        )
        assert hits[0]["url"].endswith("/Featured_log/March_2019")
        assert hits[0]["excerpt"] == hits[0]["title"]
        regular = await server.wiki_hits(client, "March 2019", "en")
        assert regular[0]["excerpt"] == "Text"


@pytest.mark.asyncio
async def test_table_in_question_is_citable_evidence():
    q = (
        "Given this table defining * on S = {a, b}\n\n|*|a|b|\n|---|---|---|\n"
        "|a|a|b|\n|b|a|b|\n\nprovide the subset of S involved in counter-examples."
    )

    async def model(model, prompt, data, schema):
        if schema is core.Verdict:
            assert data["evidence"][0]["source"] == "question"
            return schema(supported=True, complete=True, feedback="")
        assert data["facts"][0]["source"] == "question"
        return core.Decision(
            plan=["Compare a*b with b*a"], missing=[], tool="",
            arguments_json="", answer="a, b", citations=[1],
        )

    trace = []
    assert await core.solve(q, trace, llm=model) == "a, b"
    assert any(e["action"] == "question_evidence" for e in trace)


MERCEDES_PAGE = (
    "Intro text about the singer.\n" * 120
    + "## Discography\nShe recorded forty albums.\n### Studio albums\n"
    "| Year | Album details |\n| --- | --- |\n"
    "| 1999 | Misa Criolla Label: Mercury |\n| 2005 | Corazón Libre Label: Edge |\n"
    "| 2009 | Cantora 1 (w/various artists) Label: RCA |\n"
    "| 2009 | Cantora 2 (w/various artists) Label: RCA |\n"
    "| 2011 | Censurada Label: Philips |\n### Live albums\n"
    "| Year | Album details |\n| --- | --- |\n| 2002 | Acústico En Vivo Label: Sony |\n"
    + "## References\n" + "Reference line.\n" * 200
)


def test_count_rows_uses_only_matching_section():
    q = "How many studio albums were published between 2000 and 2009 (included)?"
    result = core.count_rows(q, MERCEDES_PAGE, True)
    assert result["count"] == 3 and result["heading"] == "Studio albums"
    assert [y for y, _ in result["rows"]] == ["2005", "2009", "2009"]
    assert core.count_rows("Which studio albums?", MERCEDES_PAGE, True) is None
    cut = MERCEDES_PAGE[: MERCEDES_PAGE.index("| 2011")]
    # The section may continue beyond an unread offset. Do not count it.
    assert core.count_rows(q, cut, False) is None


@pytest.mark.asyncio
async def test_album_count_is_deterministic_over_paged_reads(monkeypatch):
    monkeypatch.setenv("GAIA_FACT_CHARS", "1500")

    async def read(url, entry):
        entry.update(revision_timestamp="2022-12-09T22:29:41Z", permalink=url)
        return MERCEDES_PAGE

    monkeypatch.setattr(tools, "read_text", read)
    q = (
        "How many studio albums were published by Mercedes Sosa between 2000 and "
        "2009 (included)? You can use the latest 2022 version of english wikipedia."
    )

    async def model(model, prompt, data, schema):
        if schema is core.Verdict:
            assert data["answer"] == "3"
            return schema(supported=True, complete=True, feedback="")
        assert schema is core.Decision, "the count must not be guessed by the model"
        # Keep requesting the same page. Offsets are continued automatically.
        return core.Decision(
            plan=["Read the studio album table"], missing=["Studio albums"],
            tool="wiki_revision",
            arguments_json=json.dumps(
                {"title": "Mercedes Sosa", "date": "2022-12-31", "language": "en"}
            ),
            answer="20", citations=[],
        )

    trace = []
    assert await core.solve(q, trace, llm=model) == "3"
    assert any(e.get("method") == "row_count" for e in trace)


def test_approving_verdict_with_mismatch_is_rejected():
    doubt = core.Verdict(
        supported=True, complete=True,
        feedback="Supported: 'Ike Altgens' was nominated by ATS. However, "
        "'Ike Altgens' is not about a dinosaur.",
    )
    assert not core.accepted(doubt)
    assert core.accepted(core.Verdict(
        supported=True, complete=True,
        feedback="The answer is correct. The opposite of left is right.",
    ))


def test_recited_species_lists_and_spikes_are_ignored():
    # Frames and labels from a real run where the vision model listed whole families.
    observed = {
        89: ["emperor penguin"],
        94: ["adelie penguin", "albatross", "emperor penguin"],
        96: ["albatross", "emperor penguin"],
        99: ["adelie penguin", "chinstrap penguin", "emperor penguin", "gentoo penguin",
             "kerguelen penguin", "macaroni penguin", "rockhopper penguin"],
        101: ["adelie penguin", "emperor penguin"],
        110: ["emperor penguin"],
        120: ["american crow", "american robin", "eastern bluebird", "eastern towhee"],
    }
    stable = specialists.stable_species(observed, 10)
    assert 99 not in stable and 120 not in stable
    assert max(len(names) for names in stable.values()) == 3
    assert specialists.species_names(["Adélie penguin", "adelie penguins"], "") == {
        "adelie penguin"
    }
