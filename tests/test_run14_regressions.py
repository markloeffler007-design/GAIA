"""Run 14 (qwen3:4b + qwen2.5vl:3b, 17 of 20 released): regression tests per failure pattern.

Invented names, numbers, pages and wordings. No benchmark IDs, questions or known answers.
"""

import sys
from types import ModuleType, SimpleNamespace

import pytest

from gaia_agent import core, resources
from gaia_agent.checks import Check, ConditionCheck, adjudicate, check_chain, derive
from gaia_agent.frame import frame_question
from gaia_agent.spans import locate
from tests.test_run10_requirements import CAST_PAGE, CAST_URL, CHAIN_Q, FILM_URL, fact
from tests.test_work_orders import approving, decision, web

VIDEO_Q = "How many bird species are on camera at once?"


def obs(second, count, confirmed, neighbours=2):
    return {"id": f"t{second}", "second": second, "species": [f"s{i}" for i in range(count)], "count": count,
            "confirmed": confirmed, "neighbors_checked": neighbours}


# 1. Video: the frames come from the 720p video stream, and any cited confirmed peak counts --------

def test_video_download_takes_the_video_stream_up_to_720p(tmp_path, monkeypatch):
    seen = {}

    class FakeYDL:
        def __init__(self, opts):
            seen.update(opts)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download):
            raise OSError("offline")

    monkeypatch.setitem(sys.modules, "yt_dlp", ModuleType("yt_dlp"))
    sys.modules["yt_dlp"].YoutubeDL = FakeYDL
    monkeypatch.setenv("GAIA_DATA", str(tmp_path))
    with pytest.raises(resources.MissingResource):
        resources.download_video("abcdefghijk", sleep=lambda s: None)
    # Same format choice as the frame path of the runs where the count worked.
    assert seen["format"] == "bestvideo[height<=720]/best[height<=720]/bestvideo/best"


@pytest.mark.asyncio
async def test_a_confirmed_peak_counts_when_an_unconfirmed_one_is_cited_first():
    sample = {"observations": [obs(47, 1, True), obs(49, 3, False), obs(50, 1, True), obs(52, 3, True),
                               obs(53, 2, True), obs(57, 3, True)],
              "coverage": {"requested": 24, "inspected": 24, "sufficient": True}}

    async def infer(role, prompt, data, schema):
        return schema(supported=True, observation_ids=["t49", "t52", "t57"], feedback="")

    trace = []
    assert await core.video_answer(VIDEO_Q, "vid", sample, infer, trace) == "3"
    assert [e for e in trace if e["action"] == "verify"][0]["problems"] == []


@pytest.mark.asyncio
async def test_only_unconfirmed_peaks_stay_a_draft():
    sample = {"observations": [obs(10, 1, True), obs(49, 3, False), obs(80, 3, False)]}

    async def infer(role, prompt, data, schema):
        return schema(supported=True, observation_ids=["t49", "t80"], feedback="")

    trace = []
    assert await core.video_answer(VIDEO_Q, "vid", sample, infer, trace) == ""
    assert any(e["action"] == "draft" and e["answer"] == "3" for e in trace)


# 2. Quotes: window markers are not source text; a proven condition is not undone by a bad repeat ----

TITLE = "A list of beetles collected by A. Smith in Peru and kept in the Natural Museum, Ft. Worth"
PAGE = TITLE + "\nItem preview\nShare\n"
COND = "the place stands in the sentence that says where it was kept"


def test_quote_with_a_window_marker_is_located():
    assert locate("[@0] " + TITLE, PAGE) == 0
    assert locate("[@0] A list of beetles [@120] Natural Museum", PAGE) == 0
    assert locate("[@0] A list of moths", PAGE) == -1


def verdict(*conditions):
    return SimpleNamespace(supported=True, complete=True, feedback="", conditions=list(conditions))


def test_unlocated_repeat_of_a_proven_condition_does_not_block():
    title, other = fact(2, PAGE), fact(8, "All beetles were sorted by A. Smith into the main collection.")
    checks = [Check(COND, "supported", 2, 0, TITLE)]
    v = verdict(ConditionCheck(condition=COND, status="supported", fact_id=2, quote="[@0] " + TITLE),
                ConditionCheck(condition=COND, status="supported", fact_id=8,
                               quote="All beetles collected by A . S m i t h were sorted into the main collection"))
    ok, problems, _ = adjudicate(v, checks, [], [title, other], None, "Fort Worth", opened=[title, other])
    assert ok and not problems
    # Without a located proof of the condition, the unlocated quote still blocks.
    alone = verdict(v.conditions[1])
    ok, problems, _ = adjudicate(alone, [], [], [title, other], None, "Fort Worth", opened=[title, other])
    assert not ok and any("quote not found in fact 8" in c.reason for c in problems)
    # An open or contradicted claim of the model is never dropped.
    doubt = verdict(ConditionCheck(condition=COND, status="contradicted", fact_id=8, quote="All beetles"))
    ok, problems, _ = adjudicate(doubt, checks, [], [title, other], None, "Fort Worth", opened=[title, other])
    assert not ok and problems


# 3. Two series: the actor's own short name is not the role -------------------------------------

def test_short_name_form_of_the_actor_is_not_the_role():
    _, p = frame_question(CHAIN_Q)
    cast = fact(2, CAST_PAGE, CAST_URL)
    news = fact(9, "Quiet River is back on air.\n"
                   "Karcsi Fenyvesi played the friend of the hero in Quiet River.\n"
                   "Károly Fenyvesi, whom everyone calls Karcsi Fenyvesi, posted an old photo.\n",
                "https://example.org/news")
    c = check_chain(p["chain"], "Karcsi", [cast, news], [cast, news])
    assert c.status == "contradicted" and "intermediate" in c.reason
    assert c.action and "Quiet River" in c.action["arguments"]["query"]


@pytest.mark.asyncio
@pytest.mark.parametrize("credit", ["2005 – 2007 : Quiet River − as Áron Nagy",
                                    "2005–2007: Quiet River – Áron Nagy, a doctor"])
async def test_filmography_supplies_verified_role_before_actor_is_repeated(monkeypatch, credit):
    film = "Hungarian actor\n## Filmography\n2004: Quiet River Returns – as Emil Kiss\n" + credit
    opened = web(monkeypatch, {CAST_URL: CAST_PAGE, FILM_URL: film})

    def plan(data):
        if not data["facts"]:
            return decision("open_source", url=CAST_URL)
        if len(data["facts"]) == 1:
            return decision("open_source", url=FILM_URL)
        return decision(answer="Károly Fenyvesi", citations=[2])

    model, calls = approving(plan)
    trace = []
    assert await core.solve(CHAIN_Q, trace, llm=model) == "Áron"
    assert opened == [CAST_URL, FILM_URL] and calls.count("Verdict") == 1
    assert any(e["action"] == "verify" and e["citations"] == [1, 2] for e in trace)
    assert any(e["action"] == "answer_format" and e["verified"] == "Áron Nagy" for e in trace)


def test_filmography_requires_unique_actor_and_role_in_opened_sources():
    _, p = frame_question(CHAIN_Q)
    cast = fact(1, CAST_PAGE, CAST_URL)
    credit = "2001: Quiet River – as Péter Nagy"
    film = fact(2, credit, FILM_URL)
    for facts in ([film], [cast, dict(film, source="web_search")],
                  [dict(cast, text="Károly Fenyvesi as Bobby"), film],
                  [cast, dict(film, text=credit.replace("Quiet River", "Quiet River Returns"))],
                  [cast, dict(film, text=credit + ", Imre Kiss")],
                  [cast, fact(2, credit, "https://example.org/Other_Fenyvesi")],
                  [cast, dict(film, text=credit + "\n2004: Quiet River – as Imre Kiss")],
                  [dict(cast, text=CAST_PAGE + "Erik Kiss as Bobby"), film],
                  [cast, dict(film, text="2001: Quiet River – as Károly Fenyvesi")]):
        assert not derive(CHAIN_Q, p, facts)


def test_ambiguous_repeat_of_a_proven_condition_does_not_block():
    title, again = fact(2, PAGE), fact(5, "Catalogue entry: " + TITLE + " (second copy)")
    other = fact(8, "All beetles were sorted by A. Smith into the main collection.")
    facts = [title, again, other]
    checks = [Check(COND, "supported", 2, 0, TITLE)]
    v = verdict(ConditionCheck(condition=COND, status="supported", fact_id=2, quote=TITLE),
                ConditionCheck(condition=COND, status="supported", fact_id=8, quote=TITLE))
    ok, problems, _ = adjudicate(v, checks, [], facts, None, "Fort Worth", opened=facts)
    assert ok and not problems
    # Without a located proof of the condition, the ambiguous quote still blocks.
    alone = verdict(v.conditions[1])
    ok, problems, _ = adjudicate(alone, [], [], facts, None, "Fort Worth", opened=facts)
    assert not ok and problems


def test_unlocated_parts_of_a_proven_compound_condition_do_not_block():
    title = fact(2, PAGE)
    both = COND + "; the museum from that sentence"
    checks = [Check(both, "supported", 2, 0, TITLE)]
    v = verdict(ConditionCheck(condition=COND, status="supported", fact_id=2, quote="BB BB | 73 | 4"),
                ConditionCheck(condition="the museum from that sentence", status="supported", fact_id=2,
                               quote="AB AB | 600 | 90"))
    ok, problems, _ = adjudicate(v, checks, [], [title], None, "Fort Worth", opened=[title])
    assert ok and not problems
    ok, problems, _ = adjudicate(v, [], [], [title], None, "Fort Worth", opened=[title])
    assert not ok and problems
