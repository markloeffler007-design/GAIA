"""Synthetic regression tests for the requirements after run 8.

No benchmark data: names, numbers, videos and lists are invented. Each pattern has a
positive case in every supported format and misleading counter cases.
"""

import json

from gaia_agent.checks import code_checks, derive
from gaia_agent.frame import frame_question
from gaia_agent.spans import tables

# Dialog in a transcript --------------------------------------------------------------

VID = "abcdefghijk"
DIALOG_Q = f'In the video https://www.youtube.com/watch?v={VID}, what does the pilot answer to "Is it ready?"'


def transcript(rows, video=VID, consecutive=True, needle=""):
    data = {"language": "en", "automatic": True, "total": len(rows), "video": video,
            "consecutive": consecutive, "hits": rows}
    return {"id": 1, "source": "youtube_transcript", "text": json.dumps(data),
            "arguments": {"video": video, **({"needle": needle} if needle else {})}}


FULL = [
    {"start": 10.0, "end": 12.0, "text": "check the engines"},
    {"start": 12.5, "end": 14.0, "text": "is it ready?"},
    {"start": 14.2, "end": 15.0, "text": "[Music]"},
    {"start": 14.8, "end": 16.0, "text": "almost"},  # automatic captions overlap
    {"start": 16.0, "end": 18.0, "text": "then let's go"},
]
HITS = [{"start": 12.5, "end": 14.0, "text": "is it ready?", "following": "almost then let's go"}]


def reply_statuses(answer, *facts):
    _, p = frame_question(DIALOG_Q)
    return [c.status for c in code_checks(DIALOG_Q, p, answer, list(facts), list(facts))]


def test_reply_in_full_transcript_and_in_search_hits():
    assert reply_statuses("Almost", transcript(FULL)) == ["supported"]
    assert reply_statuses("Almost", transcript(HITS, consecutive=False, needle="ready")) == ["supported"]
    _, p = frame_question(DIALOG_Q)
    check = code_checks(DIALOG_Q, p, "Almost", [transcript(FULL)], [])[0]
    # Evidence keeps the fact, the timestamps and the original words.
    assert check.fact_id == 1 and "almost" in check.quote and "14.8" in check.reason and "12.5" in check.reason


def test_reply_of_another_video_is_not_evidence():
    assert reply_statuses("Almost", transcript(FULL, video="zyxwvutsrqp")) == ["open"]


def test_later_foreign_answer_is_not_the_reply():
    assert reply_statuses("then let's go", transcript(FULL)) != ["supported"]
    assert reply_statuses("check the engines", transcript(FULL)) != ["supported"]


def test_long_pause_breaks_the_reply():
    rows = [dict(r) for r in FULL]
    rows[3] = {"start": 40.0, "end": 41.0, "text": "almost"}
    rows[4] = {"start": 41.0, "end": 42.0, "text": "then let's go"}
    assert reply_statuses("Almost", transcript(rows)) == ["open"]


def test_filtered_hits_are_not_neighbours():
    # A needle search returns matching segments only: the next hit is not the reply.
    rows = [{"start": 12.5, "end": 14.0, "text": "is it ready?"}, {"start": 90.0, "end": 91.0, "text": "almost"}]
    assert reply_statuses("Almost", transcript(rows, consecutive=False, needle="ready")) != ["supported"]


def test_same_line_twice_with_different_replies_stays_open():
    rows = FULL + [{"start": 60.0, "end": 61.0, "text": "is it ready?"}, {"start": 61.5, "end": 62.0, "text": "no"}]
    assert reply_statuses("Almost", transcript(rows)) == ["open"]


# Sports tables -----------------------------------------------------------------------

LEAD_Q = "How many at bats did the Comet with the most walks in the 1986 regular season have that same season?"
URL = "https://stats.example.org/1986-example-comets"
ROWS = [("Player A", "80", "421", "12"), ("Player B", "77", "530", "95"), ("Player C", "41", "300", "20")]


def page(text, i=1, offset=0, next_offset=None, url=URL):
    args = {"url": url, **({"offset": offset} if offset else {})}
    return {"id": i, "source": "open_source", "arguments": args, "url": url, "text": text,
            **({"next_offset": next_offset} if next_offset is not None else {})}


def markdown(rows=ROWS, header=("Player", "BB", "AB", "HR")):
    lines = ["1986 Example Comets season", "| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def answer(*facts):
    _, p = frame_question(LEAD_Q)
    return (derive(LEAD_Q, p, list(facts)) or {}).get("answer")


def leader_statuses(value, *facts):
    _, p = frame_question(LEAD_Q)
    return [c.status for c in code_checks(LEAD_Q, p, value, list(facts), list(facts))
            if c.condition.startswith("row with")]


def test_leader_in_plain_markdown():
    assert answer(page(markdown())) == "421"
    assert leader_statuses("421", page(markdown())) == ["supported"]
    # The larger number in another column (HR 95) or the larger AB do not lead.
    assert leader_statuses("530", page(markdown())) == ["contradicted"]


def test_leader_without_outer_bars_with_rank_and_empty_column():
    text = "1986 Example Comets season\nRk | Player | | BB | AB | HR\n--- | --- | --- | --- | --- | ---\n"
    text += "\n".join(f"{i} | {r[0]} | | {r[1]} | {r[2]} | {r[3]}" for i, r in enumerate(ROWS, 1))
    t = tables(text)[0]
    assert t["header"][-3:] == ["BB", "AB", "HR"] and t["rows"][0][1] == "Player A" and t["rows"][0][2] == ""
    assert answer(page(text)) == "421"


def test_leader_under_generic_header_title_and_repeated_header():
    head = "| Player | BB | AB | HR |"
    text = ("1986 Example Comets season\n| Column 1 | Column 2 | Column 3 | Column 4 |\n| --- | --- | --- | --- |\n"
            "| 1986 Comets batting |  |  |  |\n" + head + "\n"
            + "| " + " | ".join(ROWS[0]) + " |\n" + head + "\n"
            + "\n".join("| " + " | ".join(r) + " |" for r in ROWS[1:]))
    t = tables(text)[0]
    assert t["header"] == ["Player", "BB", "AB", "HR"] and len(t["rows"]) == 3
    assert answer(page(text)) == "421"


def test_leader_with_swapped_columns_and_row_order():
    swapped = [(r[0], r[2], r[3], r[1]) for r in reversed(ROWS)]
    assert answer(page(markdown(swapped, ("Player", "AB", "HR", "BB")))) == "421"


def test_leader_across_two_page_chunks():
    text = markdown()
    cut = text.index("| Player B")
    first = page(text[:cut], 1, 0, next_offset=cut)
    second = page(text[cut:], 2, cut)
    # Only the first chunk: the table may go on, so no maximum yet.
    assert leader_statuses("421", first) == ["open"]
    assert answer(first, second) == "421"
    assert leader_statuses("421", first, second) == ["supported"]


def test_cut_rows_and_wrong_season_do_not_decide():
    cut = markdown()[: markdown().index("| Player C")] + "| Player C | 99 |"
    assert leader_statuses("421", page(cut)) == ["open"]
    seasons = markdown([("1986", *ROWS[0]), ("1985", "Player D", "99", "610", "1"), ("1986", *ROWS[1])],
                       ("Season", "Player", "BB", "AB", "HR"))
    assert answer(page(seasons)) == "421"


def test_tie_on_the_maximum_stays_open():
    tied = [ROWS[0], ("Player B", "80", "530", "95")]
    assert leader_statuses("421", page(markdown(tied))) == ["open"]


# Visual counts in a video -------------------------------------------------------------

import pytest  # noqa: E402

from gaia_agent import core  # noqa: E402
from tests.test_work_orders import approving, decision, web  # noqa: E402
from webagent import specialists  # noqa: E402

COUNT_Q = f"In the video https://www.youtube.com/watch?v={VID}, what is the highest number of bird species on camera simultaneously?"


async def no_frames(*args, **kwargs):
    raise RuntimeError("no local file")


@pytest.mark.asyncio
async def test_missing_frames_with_download_enabled_end_empty(monkeypatch, tmp_path):
    monkeypatch.setenv("GAIA_DATA", str(tmp_path))
    monkeypatch.setenv("GAIA_VIDEO_DOWNLOAD", "1")
    monkeypatch.setattr(specialists, "sample_species", no_frames)
    model, calls = approving(lambda data: decision("web_search", query="birds video"))
    trace = []
    assert await core.solve(COUNT_Q, trace, llm=model) == ""
    unavailable = next(e for e in trace if e["action"] == "video_unavailable")
    assert unavailable["download"] and "GAIA_VIDEO_DOWNLOAD" not in unavailable["hint"]
    assert trace[-1]["action"] == "partial" and trace[-1]["reason"] == "video_unavailable"
    assert VID in trace[-1]["error_message"] and not calls


def observations(*rows):
    return {"observations": [dict(id=f"t{s}", second=s, species=sp, count=len(sp), confirmed=c, neighbors_checked=n)
                             for s, sp, c, n in rows], "frames": [], "species": []}


def local_video(monkeypatch):
    """The video file is present (resource check passes); frames come from the patched sampler."""
    from pathlib import Path
    monkeypatch.setattr(core, "ensure_video", lambda identifier, *a, **k: Path(identifier + ".mp4"))


def video_model(ids, supported=True):
    async def model(model, prompt, data, schema, **kw):
        assert schema is core.VideoVerdict
        return schema(supported=supported, observation_ids=ids, feedback="")
    return model


@pytest.mark.asyncio
async def test_count_needs_a_confirmed_observation_of_the_asked_video(monkeypatch):
    seen = []

    async def sample(q, identifier, *args):
        seen.append(identifier)
        return observations((4, ["skua", "petrel"], True, 2), (5, ["skua", "petrel", "adelie penguin"], True, 2),
                            (6, ["skua", "petrel", "adelie penguin"], True, 2))
    monkeypatch.setattr(specialists, "sample_species", sample)
    local_video(monkeypatch)
    assert await core.solve(COUNT_Q, [], llm=video_model(["t5"])) == "3"
    assert seen == [VID]
    # An invented id, or a cited frame that does not show the peak, leaves only a draft.
    trace = []
    assert await core.solve(COUNT_Q, trace, llm=video_model(["t99"])) == ""
    assert any(e["action"] == "draft" and e["answer"] == "3" for e in trace)
    assert await core.solve(COUNT_Q, [], llm=video_model(["t4"])) == ""


@pytest.mark.asyncio
async def test_unconfirmed_short_peak_is_a_lower_bound(monkeypatch):
    async def sample(*args):
        return observations((5, ["skua", "petrel", "adelie penguin"], False, 2), (6, ["skua"], True, 2))
    monkeypatch.setattr(specialists, "sample_species", sample)
    local_video(monkeypatch)
    trace = []
    assert await core.solve(COUNT_Q, trace, llm=video_model(["t5"])) == ""
    assert trace[-1]["reason"] == "video_coverage"


def test_animals_outside_the_asked_group_are_not_counted():
    names = specialists.species_names(["2 seals", "leopard seal", "emperor penguins", "giant petrel"], COUNT_Q)
    assert names == {"emperor penguin", "giant petrel"}


@pytest.mark.asyncio
async def test_text_number_cannot_prove_an_on_camera_count(monkeypatch):
    # No single video to sample (two links): research runs, a page states a matching number,
    # and an approving verifier still cannot release it, neither directly nor after the budget.
    q = COUNT_Q[:-1] + f" compared with https://youtu.be/{'z' * 11}?"
    page_url = "https://example.org/clip"
    web(monkeypatch, {page_url: f"Clip {VID}: three bird species are on camera at the same time (3 species)."})

    def plan(data):
        if not data.get("facts"):
            return decision("open_source", url=page_url)
        return decision(answer="3", citations=[data["facts"][0]["id"]])
    model, _ = approving(plan)
    trace = []
    assert await core.solve(q, trace, llm=model) == ""
    assert not any(e["action"] == "accept" for e in trace)
    assert trace[-1]["action"] == "partial" and "frame observations" in trace[-1]["error_message"]


# Lists with an exclusion rule ---------------------------------------------------------

from gaia_agent.checks import check_list  # noqa: E402
from gaia_agent.classify import ItemVote, ItemVotes, PartVote, PartVotes, PropertyVote, PropertyVotes  # noqa: E402

GREENS = ["zucchini", "lettuce", "sweet potatoes", "green beans", "celery", "broccoli", "basil", "peanuts"]
PART = {"zucchini": "fruit", "lettuce": "leaf", "sweet potatoes": "tuber", "green beans": "fruit",
        "celery": "stem", "broccoli": "flower", "basil": "leaf", "peanuts": "seed"}
BOTANICAL = "basil, broccoli, celery, lettuce, sweet potatoes"


def list_q(items, botanical=True):
    rule = "My cousin is a botanist and won't accept anything that is botanically a fruit. " if botanical else ""
    return (rule + "Here is my list: " + ", ".join(items)
            + "\n\nPlease give me only the vegetables, alphabetized, as a comma separated list.")


def list_model(parts=PART, culinary=None, props=None):
    calls = []

    async def model(model, prompt, data, schema, **kw):
        calls.append(schema.__name__)
        if schema is core.Verdict:
            return schema(supported=True, complete=True, feedback="")
        labels = {x["id"]: x["label"] for x in data["items"]}
        if schema is PartVotes:
            return schema(decisions=[PartVote(id=i, part=parts.get(x, "unknown"), reason="botany")
                                     for i, x in labels.items()])
        if schema is ItemVotes:
            return schema(decisions=[ItemVote(id=i, decision=culinary(x), reason="kitchen use")
                                     for i, x in labels.items()])
        if schema is PropertyVotes:
            return schema(decisions=[PropertyVote(id=i, property=props[x][0], decision=props[x][1], reason="")
                                     for i, x in labels.items()])
        raise AssertionError("no planner call for a list held by the question")
    return model, calls


@pytest.mark.asyncio
async def test_botanical_list_is_decided_by_the_eaten_part():
    model, calls = list_model()
    trace = []
    assert await core.solve(list_q(GREENS), trace, llm=model) == BOTANICAL
    decisions = next(e for e in trace if e["action"] == "list_decisions")
    assert decisions["method"] == "plant_part" and "ItemVotes" not in calls
    assert {d["item"]: d["property"] for d in decisions["items"]}["zucchini"] == "fruit"
    # Reordering the input does not change the answer.
    model, _ = list_model()
    assert await core.solve(list_q(list(reversed(GREENS))), [], llm=model) == BOTANICAL


@pytest.mark.asyncio
async def test_unknown_product_leaves_the_list_open():
    model, _ = list_model()
    trace = []
    assert await core.solve(list_q(GREENS + ["veggie crisps"]), trace, llm=model) == ""
    assert trace[-1]["action"] == "partial"


@pytest.mark.asyncio
async def test_same_list_without_botanical_rule_uses_the_kitchen_category():
    kitchen = {"zucchini", "lettuce", "sweet potatoes", "green beans", "celery", "broccoli"}
    model, calls = list_model(culinary=lambda x: "include" if x in kitchen else "exclude")
    assert await core.solve(list_q(GREENS, botanical=False), [], llm=model) == \
        "broccoli, celery, green beans, lettuce, sweet potatoes, zucchini"
    assert "PartVotes" not in calls


DRINKS_Q = ("Here is my shopping list: orange juice, red wine, sparkling water, lager, cola\n\n"
            "Please give me only the drinks, but no alcoholic drinks, alphabetized, as a comma separated list.")
PROPS = {"orange juice": ("pressed fruit, no alcohol", "include"), "red wine": ("fermented, contains alcohol", "exclude"),
         "sparkling water": ("carbonated water, no alcohol", "include"), "lager": ("beer with alcohol", "exclude"),
         "cola": ("soft drink without alcohol", "include")}


@pytest.mark.asyncio
async def test_other_exclusion_rule_needs_a_deciding_property():
    model, calls = list_model(props=PROPS)
    trace = []
    assert await core.solve(DRINKS_Q, trace, llm=model) == "cola, orange juice, sparkling water"
    assert next(e for e in trace if e["action"] == "list_decisions")["method"] == "property"
    # A property that only repeats the name or the category is asked again alone, then stays open.
    bare = dict(PROPS, cola=("drink", "include"))
    model, calls = list_model(props=bare)
    trace = []
    assert await core.solve(DRINKS_Q, trace, llm=model) == ""
    items = {d["item"]: d for d in next(e for e in trace if e["action"] == "list_decisions")["items"]}
    assert items["cola"]["decision"] == "open" and calls.count("PropertyVotes") >= 2


def test_wrong_assignment_fails_despite_sorting():
    _, p = frame_question(list_q(GREENS))
    lp = p["list"]
    lp["decisions"] = [dict(item=x, decision="include" if PART[x] in {"leaf", "stem", "flower", "tuber"} else "exclude",
                            property=PART[x]) for x in GREENS]
    assert check_list(lp, "", BOTANICAL).status == "supported"
    wrong = check_list(lp, "", "basil, broccoli, celery, lettuce, sweet potatoes, zucchini")
    assert wrong.status == "contradicted" and "zucchini (fruit)" in wrong.reason
    assert check_list(lp, "", "basil, broccoli, celery, lettuce").status == "contradicted"
    # Membership in the input list proves nothing about the category.
    assert check_list(dict(lp, decisions=[]), "", BOTANICAL).status == "open"


# Research by information gain ---------------------------------------------------------

from gaia_agent.errors import error_kind, failure  # noqa: E402

FILLER = "".join(f"Paragraph {i}: the weather was mild and the market sold grain and wool that season.\n"
                 for i in range(40))
HARBOR = "https://example.org/harbor-history"


def reader(answer_word, missing, first_offset=0):
    """Planner that reads a page part by part until a fact shows the answer word."""
    def plan(data):
        facts = data.get("facts") or []
        for f in facts:
            if answer_word in f.get("text", ""):
                return core.Decision(plan=["answer"], missing=[], tool="", arguments_json="",
                                     answer=answer_word, citations=[f["id"]])
        args = {"url": HARBOR}
        if facts:
            last = facts[-1]
            args["offset"] = last.get("next_offset") or (last.get("arguments") or {}).get("offset", 0) + 400
        elif first_offset:
            args["offset"] = first_offset
        return core.Decision(plan=["read on"], missing=missing, tool="open_source",
                             arguments_json=json.dumps(args), answer="", citations=[])
    return plan


@pytest.mark.asyncio
async def test_two_chunks_without_new_content_switch_to_a_search_in_the_page(monkeypatch):
    monkeypatch.setenv("GAIA_FACT_CHARS", "400")
    page = ("# Steamship Kestrel\nThe steamship Kestrel was built for the northern route. The steamship Kestrel "
            "carried mail; the Kestrel was the fastest steamship of the line.\n" + FILLER
            + "## Crew\nPilot: Arne Voss\n" + FILLER)
    web(monkeypatch, {HARBOR: page})
    model, _ = approving(reader("Voss", ["harbor pilot of the Kestrel"]))
    trace = []
    q = "What is the surname of the harbor pilot of the steamship Kestrel?"
    assert await core.solve(q, trace, llm=model) == "Voss"
    change = next(e for e in trace if e["action"] == "strategy")
    assert change["change"] == "find_in_page" and "no new content" in change["reason"]
    reads = [e for e in trace if e["action"] == "tool" and e["tool"] == "open_source"]
    assert len(reads) == 4  # first part, two empty continuations, then the search inside the page


@pytest.mark.asyncio
async def test_progressing_table_keeps_reading_to_a_later_part(monkeypatch):
    monkeypatch.setenv("GAIA_FACT_CHARS", "400")
    rows = "".join(f"| Ship {i} | Yard {i % 7} | {1880 + i} |\n" for i in range(60))
    page = "# Fleet list\n| Ship | Builder | Entered service |\n| --- | --- | --- |\n" + rows + "| Kestrel | Yard 3 | 1931 |\n"
    web(monkeypatch, {HARBOR: page})
    model, _ = approving(reader("1931", ["year the Kestrel entered service"], first_offset=1))
    trace = []
    assert await core.solve("In which year did the ship Kestrel enter service?", trace, llm=model) == "1931"
    assert not any(e["action"] == "strategy" for e in trace)
    gains = [e["gain"] for e in trace if e["action"] == "tool" and e.get("gain")]
    assert len(gains) >= 4 and all(g["progress"] for g in gains[1:])


def test_content_gain_and_dry_chunks():
    want = {"pilot", "kestrel"}
    first = {"source": "open_source", "arguments": {"url": HARBOR}, "text": "The Kestrel sailed."}
    assert core.content_gain("Pilot: Arne Voss", [first], want)["progress"]
    assert not core.content_gain("The Kestrel sailed again.", [first], want)["progress"]
    dry = dict(first, gain={"progress": False})
    assert core.dry_chunks([first, dry, dry], HARBOR) == 2
    assert core.dry_chunks([first, dry, dict(dry, gain={"progress": True}), dry], HARBOR) == 1


# Small models and external errors -----------------------------------------------------

def test_error_kinds_are_separate_and_empty_messages_name_the_source():
    import httpx
    local = httpx.Request("POST", "http://127.0.0.1:11434/api/chat")
    remote = httpx.Request("GET", "https://example.org/page")
    assert error_kind(ValueError("Unvollständige Modellantwort")) == "output_length"
    assert error_kind(ValueError("Kontextbudget trotz Kürzung überschritten.")) == "context_budget"
    assert error_kind(json.JSONDecodeError("Expecting value", "x", 0)) == "invalid_json"
    assert error_kind(httpx.HTTPStatusError("500", request=local, response=httpx.Response(500, request=local))) \
        == "model_http"
    assert error_kind(httpx.HTTPStatusError("403", request=remote, response=httpx.Response(403, request=remote))) \
        == "external_http"
    assert error_kind(httpx.ReadTimeout("slow", request=remote)) == "timeout"

    def empty():
        raise KeyError()
    try:
        empty()
    except KeyError as exc:
        info = failure(exc)
    assert info["error_message"].startswith("KeyError at test_run8_requirements.py:")


@pytest.mark.asyncio
async def test_cut_planner_output_gets_one_compact_retry(monkeypatch):
    page_url = "https://example.org/notes"
    web(monkeypatch, {page_url: "Notes: the harbor pilot was Arne Voss."})
    schemas = []

    async def model(model, prompt, data, schema, **kw):
        schemas.append(schema)
        if schema is core.Verdict:
            return schema(supported=True, complete=True, feedback="")
        if schema is core.Decision:
            raise ValueError("Unvollständige Modellantwort")  # cut at the output limit
        fields = schema.model_json_schema()["properties"]
        assert fields["plan"]["maxItems"] == 2 and "correction" in data and data["previous"] is None
        if not data.get("facts"):
            return schema(plan=["open the notes"], missing=["pilot"], tool="open_source",
                          arguments={"url": page_url}, answer="", citations=[])
        return schema(plan=["answer"], missing=[], tool="", arguments={}, answer="Voss", citations=[1])

    trace = []
    assert await core.solve("What is the surname of the harbor pilot in the notes at https://example.org/notes?",
                            trace, llm=model) == "Voss"
    errors = [e for e in trace if e["action"] == "model_error"]
    assert errors and all(e["kind"] == "output_length" and e["phase"] == "Decision" for e in errors)
    planner = [e for e in trace if e["action"] == "planner_error"]
    assert planner and all(e["same_cause"] == "output_length" for e in planner)
    assert any(e["action"] == "strategy" and e["change"] == "compact_next_action" for e in trace)


def test_findings_survive_context_trimming():
    from webagent.agent import prompt_content
    facts = [{"id": 1, "source": "open_source", "arguments": {"url": HARBOR},
              "text": FILLER + "The harbor pilot of the Kestrel was Arne Voss.\n" + FILLER}]
    found = core.findings(facts, "Who was the harbor pilot of the Kestrel?", ["harbor pilot"])
    assert found["confirmed"] == [{"fact": 1, "source": HARBOR,
                                   "passage": "The harbor pilot of the Kestrel was Arne Voss."}]
    payload = {"question": "q", "facts": facts * 3, "findings": found}
    content = json.loads(prompt_content("plan", payload, num_ctx=4096))
    assert content["findings"] == found and len(json.dumps(content["facts"])) < len(json.dumps(payload["facts"]))


def test_task_list_is_rebuilt_from_start_events(tmp_path):
    from gaia_agent.benchmark import tasks_from_run
    events = [{"task_id": "a", "event": {"action": "start", "question": "Q1?", "level": "1", "file_name": ""}},
              {"task_id": "a", "event": {"action": "plan", "answer": "x"}},
              {"task_id": "b", "event": {"action": "start", "question": "Q2?", "level": "1", "file_name": "f.xlsx"}},
              {"task_id": "a", "event": {"action": "start", "question": "Q1?", "level": "1", "file_name": ""}}]
    (tmp_path / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events), encoding="utf8")
    rows = tasks_from_run(tmp_path)
    assert [r["task_id"] for r in rows] == ["a", "b"] and rows[1]["file_name"] == "f.xlsx"
    assert all(set(r) == {"task_id", "question", "Level", "file_name"} for r in rows)  # no answers
