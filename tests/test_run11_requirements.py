"""Run 11 (qwen3:4b + qwen2.5vl:3b, 17 of 20 released): regression tests per failure pattern.

Invented names, numbers, pages and wordings. No benchmark IDs, questions or known answers.
The model fakes approve everything unless a test says otherwise, so results depend on code.
"""

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastmcp import Client

from gaia_agent import core, fetching, resources, tools
from gaia_agent.benchmark import backfill, evaluate, task_diagnostics
from gaia_agent.checks import (ConditionCheck, adjudicate, check_excluded_role, check_leader, code_checks, derive,
                               validate_quotes)
from gaia_agent.failures import CLASSES, classify_event, final_cause, fingerprint, seen_content, strategy
from gaia_agent.frame import frame_question, role_constraints
from gaia_agent.headers import aliases, clean_header, column
from gaia_agent.pages import render
from gaia_agent.quotes import relocate
from gaia_agent.spans import tables
from gaia_agent.tables import leader
from gaia_agent.toolcheck import check_arguments, llm_cases, offline, summary
from gaia_agent.validation import action_key
from tests.test_work_orders import approving, decision, web


def fact(i, text, url="https://example.org/page", **extra):
    return {"id": i, "source": "open_source", "arguments": {"url": url, **extra.pop("args", {})}, "url": url,
            "text": text, **extra}


def actions(trace, name):
    return [e for e in trace if e.get("action") == name]


# 1. Table headers: markup residue must not hide a column ----------------------------------

@pytest.mark.parametrize("raw,clean", [
    ("PLAYER PLAYER", "PLAYER"),
    ("BB BB", "BB"),
    ("caret-up caret-down AB caret-up caret-down AB", "AB"),
    ("Home Runs Home Runs", "Home Runs"),
    ("▲▼ SO", "SO"),
    ("G\u200b G", "G"),
    ("Runs Batted In", "Runs Batted In"),  # a repeated word inside a label stays
    ("Pts[1]", "Pts"),
    ("sort-asc Team", "Team"),
    ("&amp;Notes", "&Notes"),
])
def test_header_cleanup(raw, clean):
    assert clean_header(raw) == clean


def test_similar_columns_stay_apart():
    header = ["Name", "IBB", "BB", "AB", "RBI", "R"]
    assert column(header, "walks") == 2
    assert column(header, "intentional walks") == 1
    assert column(header, "runs") == 5
    assert column(header, "runs batted in") == 4
    # Only an intentional-walks column: the plain walk count is not there.
    assert column(["Name", "IBB", "AB"], "walks") is None
    assert column(["Name", "Intentional Walks", "AB"], "walks") is None
    assert column(["Name", "Total Walks", "AB"], "walks") == 1
    assert "ibb" in aliases("intentional walks") and "bb" not in aliases("intentional walks")


STATS_PAGE = """# Batting
| PLAYER PLAYER | TEAM TEAM | G G | caret-up caret-down AB caret-up caret-down AB | IBB IBB | BB BB | HR HR |
| --- | --- | --- | --- | --- | --- | --- |
| 1 Ada A Quill Quill CF 1 \u200c | OWL | 150 | 610 | 12 | 41 | 20 |
| 2 Ben B Marsh Marsh 1B 2 \u200c | OWL | 148 | 577 | 2 | 88 | 31 |
| 3 Cy C Dorn Dorn C 3 \u200c | OWL | 120 | 402 | 14 | 63 | 9 |
| 4 Dee D Pike Pike P 4 \u200c | OWL | 30 | 0 | 0 | 0 | 0 |
"""
LEAD_Q = "How many at bats did the Owl with the most walks in the 1988 regular season have that same season?"


@pytest.mark.asyncio
async def test_focused_table_reads_keep_rows_across_offsets(monkeypatch):
    """Run 16: a focused tables_only read skipped the middle of the table, so the leader stayed open."""
    url = "https://example.org/owls/stats/1988"
    web(monkeypatch, {url: STATS_PAGE})
    budget = STATS_PAGE.index("577") + 1  # the leading row is split inside the requested value
    args = dict(tables_only=True, focus=LEAD_Q, max_chars=budget)
    first = await tools.open_source(url, **args)
    second = await tools.open_source(url, offset=first["next_offset"], **args)
    assert first["text"] + second["text"] == STATS_PAGE
    facts = [dict(page, id=i, source="open_source", arguments={"url": url, "tables_only": True})
             for i, page in enumerate((first, second), 1)]
    _, p = frame_question(LEAD_Q)
    assert check_leader(p["leader"], "577", facts[:1], facts[:1]).status == "open"
    assert check_leader(p["leader"], "577", facts, facts).status == "supported"


def test_doubled_headers_are_parsed_once_and_rows_stay_original():
    t = tables(STATS_PAGE)[0]
    assert t["header"] == ["PLAYER", "TEAM", "G", "AB", "IBB", "BB", "HR"]
    assert t["raw_header"][3].startswith("caret-up")
    # Data cells are untouched (positions and quotes stay valid).
    assert t["rows"][1][0] == "2 Ben B Marsh Marsh 1B 2 \u200c"
    assert STATS_PAGE[t["positions"][1]:].startswith("| 2 Ben B Marsh")


def test_leader_uses_the_same_parser_for_derivation_and_check():
    _, p = frame_question(LEAD_Q)
    page = fact(3, STATS_PAGE, "https://example.org/owls/stats/1988")
    derived = derive(LEAD_Q, p, [page])
    assert derived["answer"] == "577" and derived["method"] == "table_leader"
    check = check_leader(p["leader"], "577", [page], [page])
    assert check.status == "supported" and check.value == "577" and "BB" in check.relation
    # The intentional-walks leader (Cy Dorn, 402) is never chosen for walks.
    assert check_leader(p["leader"], "402", [page], [page]).status == "contradicted"


def test_team_totals_and_ties_are_not_a_player_answer():
    _, p = frame_question(LEAD_Q)
    team = fact(2, "| TEAM TEAM | AB AB | BB BB |\n| --- | --- | --- |\n| Owls | 5400 | 512 |\n| Hawks | 5300 | 498 |",
                "https://example.org/teams/1988")
    assert leader([team], "walks", "at bats", "max", ["1988"], unit="individual")["code"] == "WRONG_ENTITY_TYPE"
    tie = fact(3, STATS_PAGE.replace("| 63 |", "| 88 |"), "https://example.org/owls/stats/1988")
    check = check_leader(p["leader"], "577", [tie], [tie])
    assert check.status == "open" and "tie" in check.reason


def test_unmatched_headers_are_a_parser_problem():
    found = leader([fact(1, "| Name | Saves |\n| --- | --- |\n| Al Fern | 3 |\n| Bo Gray | 4 |",
                         "https://example.org/1988")], "walks", "at bats", "max", ["1988"])
    assert found["code"] == "COLUMNS_NOT_FOUND"


def test_open_task_does_not_order_a_table_read_that_exists():
    _, p = frame_question(LEAD_Q)
    url = "https://example.org/owls/stats/1988"
    prose = fact(3, "Owls 1988 statistics page. Use the filters.", url)
    table_read = fact(4, "| Name | Saves |\n| --- | --- |\n| Al Fern | 3 |", url, args={"tables_only": True})
    check = check_leader(p["leader"], "577", [table_read], [prose, table_read])
    assert check.status == "open"
    assert not (check.action or {}).get("arguments", {}).get("tables_only")


def test_render_drops_sort_icons_and_table_find_cleans_headers():
    html = ("<table><tr><th>Player<span>Player</span></th><th><svg><title>caret-up</title></svg>AB</th></tr>"
            "<tr><td>Ann Rook</td><td>421</td></tr></table>")
    text = render(html, True)
    assert "caret" not in text
    rows = list(tools.matching_rows("| PLAYER PLAYER | AB AB |\n| --- | --- |\n| Ann Rook | 421 |", "Ann", ""))
    assert rows == [{"PLAYER": "Ann Rook", "AB": "421"}]


# 2. Misattributed quotes: correct text, wrong evidence ID ------------------------------

NOM_Q = "Who nominated the only Good Topic on Examplepedia about a glacier that was promoted in May 2021?"
LOG = """Good topic log May 2021
## Harbor Lights
Nominator(s): Quill (talk) 09:00, 1 May 2021 (UTC)
A painting of a harbor at dusk.
The topic was promoted by Rhea Holt via Bot 15:00, 30 May 2021.
## Vatna Ice
Nominator(s): Lumen (talk) 10:02, 2 April 2021 (UTC)
This topic is about a large glacier in the north and its outlet tongues.
The topic was promoted by Rhea Holt via Bot 14:00, 29 May 2021."""
ARCHIVE = """Good topic candidates/Vatna Ice/archive1
The topic was promoted by Rhea Holt via Bot 14:00, 29 May 2021.
## Vatna Ice
Nominator(s): Lumen (talk) 10:02, 2 April 2021 (UTC)
This topic is about a large glacier in the north and its outlet tongues."""
QUOTE = "Nominator(s): Lumen (talk) 10:02, 2 April 2021 (UTC)"


def claim(fid, quote=QUOTE, condition="the answer is the agent of 'nominat' in the same entry"):
    return ConditionCheck(condition=condition, status="supported", fact_id=fid, quote=quote)


def test_quote_under_wrong_cited_id_is_moved_and_logged():
    log, archive, other = fact(2, LOG), fact(6, ARCHIVE, "https://example.org/archive"), fact(4, "Unrelated text.")
    repairs = []
    out = validate_quotes([claim(4)], [log, other, archive], [log, other, archive], "Lumen", {2}, repairs)
    assert out[0].status == "supported" and out[0].fact_id == 2
    assert repairs[0]["code"] == "MISATTRIBUTED_QUOTE" and repairs[0]["from_id"] == 4 and repairs[0]["to_id"] == 2
    # Without an anchor, the first cited place is used; both say the same.
    assert relocate(QUOTE, 4, [other, archive, log])["status"] == "moved"


def test_quote_in_uncited_opened_fact_requires_citation():
    log, other = fact(2, LOG), fact(4, "Unrelated text.")
    out = validate_quotes([claim(4)], [other], [log, other], "Lumen")
    assert out[0].status == "open" and out[0].code == "MISATTRIBUTED_QUOTE" and out[0].required == [2]
    added = core.citation_repair(out, [log, other], [4])
    assert added == [2]


def test_no_relocation_without_the_text_or_with_changed_meaning():
    log, other = fact(2, LOG), fact(4, "Unrelated text.")
    # Invented quote: nowhere in the evidence.
    assert validate_quotes([claim(4, "Nominator(s): Lumen and Quill together")], [log, other], [log, other],
                           "Lumen")[0].status == "open"
    # Too short to be located safely.
    assert relocate("Lumen", 4, [log, other]) is None
    # Negated in the new place: never a proof.
    negated = fact(5, "Rhea Holt was not the one who wrote Nominator(s): Lumen (talk) 10:02, 2 April 2021 (UTC) "
                      "and that line was forged.")
    assert relocate(QUOTE, 4, [negated]) is None
    # Two places that say different things: ambiguous, stays open.
    a = fact(7, "Nominator(s): Lumen (talk) 10:02, 2 April 2021 (UTC) for Vatna Ice")
    b = fact(8, "Nominator(s): Lumen (talk) 10:02, 2 April 2021 (UTC) for Harbor Lights")
    assert relocate(QUOTE, 4, [a, b])["status"] == "ambiguous"


def test_adjudicate_never_overrides_contradiction_after_relocation():
    log, other = fact(2, LOG), fact(4, "Unrelated text.")
    _, p = frame_question(NOM_Q)
    checks = code_checks(NOM_Q, p, "Rhea Holt", [log, other], [log, other])
    verdict = SimpleNamespace(supported=True, complete=True, feedback="",
                              conditions=[claim(4, "The topic was promoted by Rhea Holt via Bot 14:00, 29 May 2021.")])
    ok, problems, _ = adjudicate(verdict, checks, [], [log, other], None, "Rhea Holt", opened=[log, other], repairs=[])
    assert not ok and any(c.status == "contradicted" for c in problems)


@pytest.mark.asyncio
async def test_graph_repairs_misattributed_quote_and_verifies_again(monkeypatch):
    web(monkeypatch, {"https://example.org/log": LOG, "https://example.org/archive": ARCHIVE})
    monkeypatch.setattr(core, "derive", lambda *a, **k: None)  # the model answers itself here
    verdicts = []

    async def model(model, prompt, data, schema, **kw):
        if schema is core.Verdict:
            verdicts.append(data["answer"])
            ids = [f["id"] for f in data["evidence"]]
            wrong = max(ids) + 7 if len(ids) == 1 else ids[-1]  # a wrong or uncited ID
            return schema(supported=True, complete=True, feedback="",
                          conditions=[claim(wrong), claim(wrong, "This topic is about a large glacier in the north "
                                                                 "and its outlet tongues.", "that entry concerns glacier")])
        if schema is core.ShortAnswer:
            return schema(answer="")
        opened = [f for f in data["facts"] if f["source"] == "open_source"]
        if len(opened) < 2:
            return decision("open_source", url=["https://example.org/log", "https://example.org/archive"][len(opened)])
        return decision(answer="Lumen", citations=[opened[1]["id"]])

    trace = []
    assert await core.solve(NOM_Q, trace, llm=model) == "Lumen"
    assert actions(trace, "repair_quote")
    assert all(r["code"] == "MISATTRIBUTED_QUOTE" for r in actions(trace, "repair_quote"))


def test_agent_is_derived_from_the_topic_entry_only():
    _, p = frame_question(NOM_Q)
    found = derive(NOM_Q, p, [fact(2, LOG)])
    assert found["answer"] == "Lumen" and found["method"] == "agent_entry"
    # Two different nominators for the topic: no derivation.
    clash = LOG + "\n## Vatna Ice tongues\nNominator(s): Quill (talk)\nAnother glacier topic."
    assert derive(NOM_Q, p, [fact(2, clash)]) is None
    # The promoter of the right entry is contradicted, and the hint names the nominator.
    check = code_checks(NOM_Q, p, "Rhea Holt", [fact(3, ARCHIVE.split("## ")[0])], [fact(2, LOG)])[0]
    assert check.status == "contradicted" and "Lumen" in check.next_step


# 3. Resources: videos, files, models -------------------------------------------------------

def make_video(path, seconds=2):
    ffmpeg = resources.ffmpeg_path()
    if not ffmpeg:
        pytest.skip("ffmpeg not available")
    subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", f"testsrc=duration={seconds}:size=64x48:rate=5",
                    "-pix_fmt", "yuv420p", str(path)], check=True, timeout=60)
    return path


def test_video_integrity(tmp_path):
    good = make_video(tmp_path / "ok.mp4")
    state = resources.check_video(good)
    assert state["ok"] and state["duration"] > 1 and "video" in state["streams"]
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(good.read_bytes()[:2000])
    assert not resources.check_video(broken)["ok"]
    assert resources.check_video(tmp_path / "missing.mp4")["error"] == "missing"


def test_video_download_needs_explicit_permission(tmp_path, monkeypatch):
    monkeypatch.setenv("GAIA_DATA", str(tmp_path))
    monkeypatch.delenv("GAIA_VIDEO_DOWNLOAD", raising=False)
    with pytest.raises(resources.MissingResource) as missing:
        resources.ensure_video("abcdefghijk")
    assert "GAIA_VIDEO_DOWNLOAD=1" in missing.value.fix
    source = make_video(tmp_path / "source.mp4")
    calls = []

    def fake(url, folder):
        calls.append(url)
        target = Path(folder) / "clip.mp4"
        shutil.copy(source, target)
        return target

    monkeypatch.setenv("GAIA_VIDEO_DOWNLOAD", "1")
    stored = resources.ensure_video("abcdefghijk", downloader=fake)
    assert stored == tmp_path / "abcdefghijk.mp4" and resources.check_video(stored)["ok"]
    assert resources.ensure_video("abcdefghijk", downloader=fake) == stored and len(calls) == 1  # reused

    def broken(url, folder):
        target = Path(folder) / "clip.mp4"
        target.write_bytes(b"\x00" * 4096)
        return target

    with pytest.raises(resources.MissingResource, match="invalid"):
        resources.ensure_video("zyxwvutsrqp", downloader=broken)
    assert not (tmp_path / "zyxwvutsrqp.mp4").exists()


def test_requirements_and_dataset_problems(tmp_path, monkeypatch):
    monkeypatch.setenv("GAIA_DATA", str(tmp_path))
    monkeypatch.delenv("GAIA_VIDEO_DOWNLOAD", raising=False)
    (tmp_path / "notes.txt").write_text("x")
    tasks = [dict(task_id="a", question="In https://youtu.be/abcdefghijk how many owl species are on camera "
                                        "simultaneously?", file_name=""),
             dict(task_id="b", question="What does the guide say in https://youtu.be/bcdefghijkl?", file_name=""),
             dict(task_id="c", question="Sum the sheet.", file_name="sheet.xlsx"),
             dict(task_id="d", question="Read the notes.", file_name="notes.txt")]
    kinds = {(n["kind"], n["task"]) for n in resources.requirements(tasks)}
    assert ("video", "a") in kinds and ("vision", "a") in kinds and ("transcript", "b") in kinds
    found = resources.check_dataset(tasks)
    by = {p["resource"]: p for p in found["problems"]}
    assert by["video abcdefghijk"]["kind"] == "MISSING_RESOURCE" and by["video abcdefghijk"]["tasks"] == ["a"]
    assert by["file sheet.xlsx"]["kind"] == "MISSING_RESOURCE"
    assert "file notes.txt" not in by


def fake_ollama(installed, capabilities=("completion", "vision"), answer="Red."):
    def handler(request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": m} for m in installed]})
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"capabilities": list(capabilities)})
        if request.url.path == "/api/generate":
            assert json.loads(request.content)["images"]
            return httpx.Response(200, json={"response": answer})
        return httpx.Response(404)
    return httpx.Client(transport=httpx.MockTransport(handler), base_url="http://ollama")


def test_ollama_status_separates_missing_models_from_model_errors():
    roles = {"planner": "qwen3:4b", "vision": "qwen2.5vl:3b", "embedding": "embeddinggemma"}
    ok = resources.ollama_status(roles, client=fake_ollama(["qwen3:4b", "qwen2.5vl:3b", "embeddinggemma:latest"]))
    assert ok["ollama"] == "available" and ok["vision"] and ok["vision_probe"]["ok"] and not ok["problems"]
    missing = resources.ollama_status(roles, client=fake_ollama(["qwen3:4b"]))
    assert {p["kind"] for p in missing["problems"]} == {"MISSING_RESOURCE"}
    wrong = resources.ollama_status(roles, client=fake_ollama(["qwen3:4b", "qwen2.5vl:3b", "embeddinggemma"],
                                                              answer="blue"))
    assert [p["kind"] for p in wrong["problems"]] == ["MODEL_REASONING_ERROR"]
    down = httpx.Client(transport=httpx.MockTransport(lambda r: (_ for _ in ()).throw(httpx.ConnectError("x"))),
                        base_url="http://ollama")
    assert resources.ollama_status(roles, client=down)["problems"][0]["kind"] == "INFRASTRUCTURE_ERROR"


@pytest.mark.asyncio
async def test_missing_video_is_a_resource_failure_not_a_model_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("GAIA_DATA", str(tmp_path))
    monkeypatch.delenv("GAIA_VIDEO_DOWNLOAD", raising=False)
    model, calls = approving(lambda data: decision("web_search", query="x"))
    trace = []
    q = "In https://youtu.be/abcdefghijk, what is the highest number of heron species on camera simultaneously?"
    assert await core.solve(q, trace, llm=model) == ""
    assert not calls  # no model call for a missing file
    assert actions(trace, "partial")[0]["error_class"] == "MISSING_RESOURCE"
    assert final_cause({"status": "partial", "answer": ""}, trace) == "MISSING_RESOURCE"


# 4. Failure memory and strategies ----------------------------------------------------------

def test_fingerprint_and_strategy():
    a, b = fact(1, "Text  one"), fact(9, "Text one")
    assert fingerprint([a]) == fingerprint([b])  # same page text under another ID is not new
    assert fingerprint([a]) != fingerprint([fact(1, "Text one", "https://example.org/other")])
    rejected = core.remember_rejection({}, "Ann", 2, [1], "no", "CONTRADICTION", fingerprint([a]))
    assert seen_content(rejected, "ann", fingerprint([b]))
    assert strategy(rejected, "Ann", "CONTRADICTION")[0] == "logic"
    rejected = core.remember_rejection(rejected, "Ann", 3, [1, 2], "no", "CONTRADICTION", "other")
    assert strategy(rejected, "Ann", "CONTRADICTION")[0] == "repeated"
    assert strategy({}, "x", "MISATTRIBUTED_QUOTE")[0] == "source"
    assert strategy({}, "x", "COLUMNS_NOT_FOUND")[0] == "parser"
    assert strategy({}, "x", "MISSING_INFORMATION")[0] == "missing"


@pytest.mark.asyncio
async def test_identical_resubmission_costs_a_stall_not_a_rejection(monkeypatch):
    monkeypatch.setattr(core, "derive", lambda *a, **k: None)
    web(monkeypatch, {"https://example.org/log": LOG})

    def plan(data):
        if not data["facts"]:
            return decision("open_source", url="https://example.org/log")
        return decision(answer="Rhea Holt", citations=[1])

    model, _ = approving(plan)
    trace = []
    assert await core.solve(NOM_Q, trace, llm=model) == ""
    stop = actions(trace, "stop")[0]
    # The budget ends by stalls (or steps), never by three "rejections" of one repeated value.
    assert stop["reason"] in ("no_progress", "step_limit") and stop["rejections"] == 1 and stop["stalls"] >= 2
    assert len(actions(trace, "repeat_rejection")) >= 2
    assert any(e["category"] == "repeated" for e in actions(trace, "strategy"))
    assert actions(trace, "draft")[-1]["answer"] == "Rhea Holt"


# 5. Task conditions: roles that are easily confused ----------------------------------------

@pytest.mark.parametrize("q,relation,excluded,kind", [
    ("Who is the author of the novel The Salt Lantern?", "author", "editor", "person"),
    ("Who founded the bakery chain Crumbwell?", "found", "chief executive (CEO)", "person"),
    ("Who was the CEO of Crumbwell in 2010?", "ceo", "founder", "person"),
    ("Which actor played the lighthouse keeper in Grey Tide?", "play", "voice actor (dubbing)", "person"),
    ("Who edited the anthology Northern Lights?", "edit", "author", "person"),
])
def test_role_conditions(q, relation, excluded, kind):
    frame, _ = frame_question(q)
    assert frame.answer_type == kind and excluded in frame.excluded_roles
    assert relation in role_constraints(q)[0]
    assert frame.required_evidence


def test_voice_question_does_not_exclude_voice_roles():
    assert role_constraints("Which voice actor voiced the fox in Red Hollow?")[1] == {}


def test_player_question_excludes_team_rows():
    frame, _ = frame_question(LEAD_Q)
    assert frame.answer_type == "number" and "team totals or league rows" in frame.excluded_roles
    assert "walks" in frame.relation


def test_excluded_role_is_a_contradiction():
    q = "Who is the author of the novel The Salt Lantern?"
    page = [fact(1, "The Salt Lantern (2004) is a novel written by Mara Ilves. It was edited by Peter Long.")]
    assert check_excluded_role(q, "Peter Long", page).code == "WRONG_ROLE"
    assert check_excluded_role(q, "Mara Ilves", page) is None
    # No role named for the answer: nothing to contradict (other checks decide).
    assert check_excluded_role(q, "Peter Long", [fact(1, "Peter Long lives in Oslo.")]) is None


# 6. open_source: status-specific policy ----------------------------------------------------

def test_url_normalization():
    n = fetching.normalize_url
    assert n("HTTPS://En.M.Wikipedia.org:443/wiki/Owl?utm_source=x&b=2&a=1#History") == \
        "https://en.wikipedia.org/wiki/Owl?a=1&b=2"
    assert action_key("open_source", {"url": "https://example.org/a?utm_medium=y"}) == \
        action_key("open_source", {"url": "https://EXAMPLE.org/a#top"})
    assert action_key("web_search", {"query": "Owls 1988 walk leader's at-bats?"}) == \
        action_key("web_search", {"query": "owls 1988 walk leader s at-bats"})


def failing(*statuses, retry_after=None, text="Page text"):
    calls = []

    async def read(url, entry):
        calls.append((url, dict(entry)))
        if len(calls) <= len(statuses):
            status = statuses[len(calls) - 1]
            if status == "timeout":
                raise TimeoutError()
            if status == "empty":
                return "" if not entry.get("tables_only") else "| A | B |\n| --- | --- |\n| 1 | 2 |"
            from webagent.server import HTTPFailure
            raise HTTPFailure(f"HTTP {status}, MIME text/html", status, retry_after)
        return text
    return read, calls


@pytest.mark.asyncio
@pytest.mark.parametrize("statuses,expected_calls,ok,advice", [
    ((403,), 1, False, "restricted"),
    ((422,), 1, False, "malformed"),
    ((404,), 1, False, "current URL"),
    ((500, 503), 3, True, None),
    ((500, 502, 503), 3, False, "server failed"),
    (("timeout",), 2, True, None),
    (("timeout", "timeout"), 2, False, "did not answer"),
    ((429,), 2, True, None),
])
async def test_status_policy(statuses, expected_calls, ok, advice):
    read, calls = failing(*statuses, retry_after=0.01)
    stats = fetching.DomainStats()
    waits = []

    async def sleep(s):
        waits.append(s)

    if ok:
        text, entry = await fetching.read_with_policy(read, "https://example.org/a", {"tables_only": False},
                                                      sleep=sleep, stats=stats)
        assert text == "Page text" and entry.get("attempts") == expected_calls
    else:
        with pytest.raises(Exception) as caught:
            await fetching.read_with_policy(read, "https://example.org/a", {"tables_only": False}, sleep=sleep,
                                            stats=stats)
        assert advice in str(caught.value)
    assert len(calls) == expected_calls
    if statuses[:2] == (500, 503):
        assert waits == [0.5, 1.0]  # exponential backoff


@pytest.mark.asyncio
async def test_rate_limit_waits_only_for_short_retry_after():
    read, calls = failing(429, retry_after=120)
    with pytest.raises(Exception, match="slow down"):
        await fetching.read_with_policy(read, "https://example.org/a", {}, stats=fetching.DomainStats())
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_failed_urls_and_restricted_hosts_are_not_requested_again():
    stats = fetching.DomainStats()
    read, calls = failing(403, 403, 403)
    for path in ("/a", "/b"):
        with pytest.raises(Exception):
            await fetching.read_with_policy(read, "https://stats.example.org" + path, {}, stats=stats)
    with pytest.raises(Exception, match="BLOCKED earlier failure"):
        await fetching.read_with_policy(read, "https://stats.example.org/a#x", {}, stats=stats)
    with pytest.raises(Exception, match="source paused"):
        await fetching.read_with_policy(read, "https://stats.example.org/c", {}, stats=stats)
    assert len(calls) == 2
    assert stats.summary()["stats.example.org"]["forbidden"] == 2


@pytest.mark.asyncio
async def test_empty_page_is_read_in_the_other_mode():
    calls = []

    async def read(url, entry):
        calls.append((url, dict(entry)))
        return "| A | B |\n| --- | --- |\n| 1 | 2 |" if entry.get("tables_only") else "  "

    text, entry = await fetching.read_with_policy(read, "https://example.org/a", {"tables_only": False, "as_of": ""},
                                                  stats=fetching.DomainStats())
    assert text.startswith("| A |") and entry["extraction"] == "alternative" and calls[1][1]["tables_only"]


@pytest.mark.asyncio
async def test_open_source_reports_status_and_advice(monkeypatch):
    read, calls = failing(403)
    monkeypatch.setattr(tools, "read_text", read)
    with pytest.raises(Exception, match="HTTP 403 from example.org"):
        await tools.open_source("https://example.org/stats?utm_source=feed")
    assert calls[0][0] == "https://example.org/stats"


# 7. Tool calling -----------------------------------------------------------------------------

SCHEMA = {"properties": {"url": {"type": "string"}, "offset": {"type": "integer"},
                         "tables_only": {"type": "boolean"},
                         "max_chars": {"anyOf": [{"type": "integer"}, {"type": "null"}]}},
          "required": ["url"]}


def test_arguments_are_checked_against_the_schema():
    args, errors, repairs = check_arguments(SCHEMA, {"url": "https://x.org", "offset": "3600", "tables_only": "true"})
    assert args == {"url": "https://x.org", "offset": 3600, "tables_only": True} and not errors and len(repairs) == 2
    assert check_arguments(SCHEMA, {"offset": 1})[1] == ["missing required argument 'url'"]
    assert "unknown argument 'link'" in check_arguments(SCHEMA, {"url": "u", "link": "v"})[1][0]
    assert "must be integer" in check_arguments(SCHEMA, {"url": "u", "offset": "ten"})[1][0]
    assert check_arguments(SCHEMA, {"url": "u", "max_chars": None})[0]["max_chars"] is None


@pytest.mark.asyncio
async def test_invalid_arguments_are_refused_before_the_tool_runs(monkeypatch):
    read, calls = failing()
    monkeypatch.setattr(tools, "read_text", read)
    steps = iter([decision("open_source", link="https://example.org/a"), decision(answer="", citations=[])])

    def plan(data):
        return next(steps, decision("open_source", url="https://example.org/a"))

    model, _ = approving(plan)
    trace = []
    await core.solve("Which owl lives here?", trace, llm=model)
    refused = [e for e in actions(trace, "tool") if e.get("error_class") == "MODEL_ARGUMENT_ERROR"]
    assert refused and "unknown argument 'link'" in refused[0]["detail"]
    assert classify_event(refused[0]) == "MODEL_ARGUMENT_ERROR"


@pytest.mark.asyncio
async def test_offline_tool_tests_pass():
    async with Client(tools.app) as c:
        rows = await offline(c)
    assert all(r["ok"] for r in rows), rows


@pytest.mark.asyncio
async def test_llm_tool_cases_score_selection_arguments_and_results():
    """The model-backed harness with a scripted model: one correct case, one wrong tool,
    one wrong argument, one wrong reading of the result."""
    script = {
        "arithmetic": [decision("calculate", expression="37*52+18"), decision(answer="1942", citations=[1])],
        "date span": [decision("calculate", expression="45")],
        "reverse": [decision("reverse_text", text="something else")],
        "search choice": [decision("web_search", query="Riverton Owls head coach")],
    }

    async def generate(model, prompt, data, schema):
        name = next(c["name"] for c in cases if c["question"] == data["question"])
        steps = script[name]
        return steps.pop(0) if len(steps) > 1 else steps[0]

    from gaia_agent.toolcheck import LLM_CASES
    cases = [c for c in LLM_CASES if c["name"] in script]
    async with Client(tools.app) as c:
        rows = await llm_cases(c, "fake", generate=generate, cases=cases)
    by = {r["case"]: r for r in rows}
    assert by["arithmetic"]["ok"] and by["arithmetic"]["result_ok"]
    assert by["date span"]["error_class"] == "MODEL_TOOL_SELECTION_ERROR"
    assert by["reverse"]["error_class"] == "MODEL_ARGUMENT_ERROR"
    assert by["search choice"]["ok"] and not by["search choice"]["executed"]  # web only with --web
    assert summary(rows)["passed"] == 2


# 8. Classification and run statistics -------------------------------------------------------

def test_classes_cover_the_run_patterns():
    assert len(CLASSES) == 16
    assert classify_event({"action": "tool", "success": False, "detail": "HTTP 403 from x.org after 1 attempt(s)"}) \
        == "SOURCE_ACCESS_ERROR"
    assert classify_event({"action": "tool", "success": False, "detail": "No usable evidence"}) == \
        "SOURCE_EXTRACTION_ERROR"
    assert classify_event({"action": "context_overflow"}) == "CONTEXT_LIMIT"
    assert classify_event({"action": "model_error", "kind": "invalid_json"}) == "MODEL_OUTPUT_FORMAT_ERROR"
    quote = [{"action": "partial", "reason": "verify_rejections",
              "error_message": "x: open. quote not found in fact 4. Next: x"}]
    table = [{"action": "partial", "reason": "verify_rejections",
              "error_message": "row ...: open. no opened table has columns for walks and at bats."}]
    assert final_cause({"status": "partial", "answer": ""}, quote) == "CITATION_ERROR"
    assert final_cause({"status": "partial", "answer": ""}, table) == "TABLE_PARSER_ERROR"
    assert final_cause({"status": "ok", "answer": "3"}, quote) is None


def test_run_metrics_separate_answers_failures_and_infrastructure(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    (root / "config.json").write_text(json.dumps({"split": "local", "models": {"planner": "qwen3:4b"},
                                                  "metadata": {"commit": "abc", "num_ctx": 8192}}))
    traces = {
        "t1": [{"action": "usage", "phase": "Decision", "duration_ms": 900},
               {"action": "tool", "tool": "open_source", "success": True, "host": "a.org", "duration_ms": 50}],
        "t2": [{"action": "tool", "tool": "open_source", "success": False, "host": "b.org",
                "detail": "HTTP 403 from b.org after 1 attempt(s)"},
               {"action": "partial", "reason": "no_progress", "error_message": "no"}],
        "t3": [{"action": "video_unavailable"}, {"action": "partial", "reason": "video_unavailable"}],
    }
    rows = [dict(task_id="t1", status="ok", answer="Lumen"), dict(task_id="t2", status="partial", answer=""),
            dict(task_id="t3", status="partial", answer="")]
    with (root / "results.jsonl").open("w") as out:
        for r in rows:
            out.write(json.dumps(dict(r, level="1", seconds=1.0, counts={"tool": 1},
                                      diagnostics=task_diagnostics(r, traces[r["task_id"]]))) + "\n")
    gold = tmp_path / "gold.json"
    gold.write_text(json.dumps({"t1": "Lumen", "t2": "x", "t3": "y"}))
    m = evaluate(root, gold)
    assert (m["answered"], m["unanswered"], m["technical_failures"], m["correct"], m["wrong_answers"]) == (1, 2, 1, 1, 0)
    assert m["failure_classes"] == {"INSUFFICIENT_EVIDENCE": 1, "MISSING_RESOURCE": 1}
    assert m["tool_success"]["open_source"]["rate"] == 0.5 and m["domains"]["b.org"]["failed"] == 1
    assert m["phases_ms"]["model_ms:Decision"] == 900 and m["model_config"]["commit"] == "abc"


def test_backfill_rebuilds_diagnostics_from_events(tmp_path):
    (tmp_path / "events.jsonl").write_text("\n".join(json.dumps({"task_id": "t", "event": e}) for e in [
        {"action": "start"}, {"action": "video_unavailable"}, {"action": "partial", "reason": "video_unavailable"}]))
    latest = backfill(tmp_path, {"t": {"task_id": "t", "status": "partial", "answer": ""}})
    assert latest["t"]["diagnostics"]["failure_class"] == "MISSING_RESOURCE"


# 9. Context trimming keeps the evidence of the open task -------------------------------------

def test_context_trim_keeps_protected_evidence(monkeypatch):
    from webagent import agent

    monkeypatch.setenv("GAIA_NUM_CTX", "2048")
    facts = [{"id": i, "source": "open_source", "text": f"fact {i} " + "x" * 1500} for i in range(1, 6)]
    trace = []
    token = agent.usage_log.set(trace)
    try:
        content = agent.prompt_content("p", {"question": "q", "facts": facts,
                                             "open_task": {"evidence": [2]}})
    finally:
        agent.usage_log.reset(token)
    kept = {f["id"]: f for f in json.loads(content)["facts"]}
    assert 2 in kept and len(kept[2]["text"]) > 300
    assert actions(trace, "context_trim")[0]["protected"] == [2]


@pytest.mark.asyncio
async def test_cut_table_read_is_continued_before_other_hits(monkeypatch):
    """Full run on 047382a: after several reads of the stats page, a repeated tables_only read was
    replaced by another search hit instead of the table's next part, and the leader stayed open."""
    from tests.test_work_orders import approving, decision

    url = "https://example.org/owls/stats/1988"
    other = "https://example.org/owls/news"
    filler = "".join(f"| Bench Player{i} | OWL | 3 | 4 | 0 | 1 | 0 |\n" for i in range(120))
    page = ("# Owls 1988 batting\n| Player | Team | G | AB | IBB | BB | HR |\n| --- | --- | --- | --- | --- | --- | --- |\n"
            + filler + "| Ben Marsh | OWL | 148 | 577 | 2 | 88 | 31 |\n| Cy Dorn | OWL | 120 | 402 | 14 | 63 | 9 |\n")
    assert len(page) > 3600 and page.index("577") > 3600
    web(monkeypatch, {url: page, other: "Owls news without statistics."},
        {"Owls": [dict(url=other, title="Owls 1988 news", excerpt="Owls 1988")]})

    def plan(data):
        if not data["facts"]:
            return decision("web_search", query="Owls 1988 batting walks at bats")
        reads = [dict(find="Bench Player1 "), dict(find="Bench Player2 "), dict(find="Bench Player3 "), dict(find="Bench Player4 ")]
        n = len(data["facts"]) - 1
        if n < len(reads):
            return decision("open_source", url=url, **reads[n])
        return decision("open_source", url=url, tables_only=True)

    model, _ = approving(plan)
    trace = []
    await core.solve(LEAD_Q, trace, mode="planned", llm=model)
    changes = [e for e in trace if e["action"] == "strategy_change"
               and '"tables_only": true' in e.get("blocked", "")]
    assert changes and changes[0]["replacement"].get("offset") == 3600
