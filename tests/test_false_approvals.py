"""Regression tests for the false approvals of run 4, with new names, numbers and wording.

Each pattern has a positive control, an adversarial answer that occurs literally in
the source, and an end-to-end run through the graph with a verifier that approves
everything. Gold values never reach the agent; they are only compared afterwards.
"""

import json

import pytest

from gaia_agent import core, tools
from gaia_agent.checks import code_checks, derive
from gaia_agent.frame import frame_question
from gaia_agent.tables import defunct_state


def decision(tool="", answer="", citations=None, **args):
    return core.Decision(plan=[], missing=[], tool=tool, arguments_json=json.dumps(args),
                         answer=answer, citations=citations or [])


def fact(i, text, url="https://example.org/page"):
    return {"id": i, "source": "open_source", "arguments": {"url": url}, "url": url, "text": text}


def statuses(q, answer, facts, cited=None):
    _, p = frame_question(q)
    return [c.status for c in code_checks(q, p, answer, cited or facts, facts)]


# 1. Nomination: topic and nominator from the same entry ----------------------------

NOM_Q = "Who nominated the only Good Topic on Examplepedia about a volcano that was promoted in March 2019?"
NOM_LOG = """Featured log March 2019
## Kestrel Peak
Nominator(s): Lumen (talk) 10:02, 2 March 2019 (UTC)
Kestrel Peak is a dormant volcano in the northern range. Support from several reviewers.
The article was promoted by Odile Varga via Bot 14:00, 30 March 2019.
## Harbor Painting
Nominator(s): Quill (talk) 09:00, 1 March 2019 (UTC)
An oil painting of a harbor at dusk.
The article was promoted by Odile Varga via Bot 15:00, 30 March 2019."""


def test_nomination_positive_and_adversarial():
    facts = [fact(1, NOM_LOG)]
    assert set(statuses(NOM_Q, "Lumen", facts)) == {"supported"}
    # The promoter occurs in the entry, but with another role.
    assert "contradicted" in statuses(NOM_Q, "Odile Varga", facts)
    # A real nominator, but of an entry about another topic.
    assert "supported" not in statuses(NOM_Q, "Quill", facts)[:1]


# 2. Profession: a body sentence must link the person to the role -------------------

VET_Q = ("What is the surname of the equine veterinarian mentioned in 2.B Review from the biology "
         "notes licensed by Ada Byrne under the CC license as compiled 03/14/2022?")
VET_PAGE = ('{ "author": "Dana Whitfield" } Mon, 28 Jul 2025 20:56:38 GMT 2.B: Review 4411 4411 '
            'Dana Whitfield { } Anonymous Anonymous User 2 false false [ "article:topic" ]\n'
            + "Exercises about cells and tissues. " * 90
            + "\nIn 1881, a horse doctor in western Spain named Ortega claimed to cure the fever. "
            "Ortega was later shown to be wrong.\n" + "More exercises follow. " * 40)


def test_profession_requires_body_link():
    facts = [fact(1, VET_PAGE)]
    assert VET_PAGE.index("horse doctor") > 3000
    assert set(statuses(VET_Q, "Ortega", facts)) == {"supported"}
    assert "contradicted" in statuses(VET_Q, "Whitfield", facts)


def test_profession_other_role_word():
    q = "What is the last name of the harbor pilot mentioned in the 1907 port report?"
    page = fact(1, "Report of the port.\nThe harbor pilot, Ferris Quade, guided the ship. "
                   "The clerk Ines Moor signed the log.")
    assert set(statuses(q, "Quade", [page])) == {"supported"}
    assert "supported" not in statuses(q, "Moor", [page])[:1]


# 3. Two series: the actor is the intermediate, the role the result -----------------

CHAIN_Q = ("Which character did the actress who portrayed Molly in the Czech version of Busy Family "
           "play in Night Harbor? Give only the first name.")
CAST = fact(1, "Busy Family (Czech version)\n## Cast\nTereza Holá as Marta (Molly)\n"
               "Pavel Dvořák as Jan (Ray)", "https://example.org/busy_family_cz")
FILMOGRAPHY = fact(2, "Tereza Holá is a Czech actress.\n## Filmography\n| Year | Title | Role |\n"
                      "| --- | --- | --- |\n| 2004 | Night Harbor | Lenka Králová |\n"
                      "| 2009 | Summer Field | Eva |", "https://example.org/tereza_hola")


def test_chain_positive_and_adversarial():
    facts = [CAST, FILMOGRAPHY]
    assert set(statuses(CHAIN_Q, "Lenka", facts)) == {"supported"}
    assert "contradicted" in statuses(CHAIN_Q, "Tereza", facts)
    assert "supported" not in statuses(CHAIN_Q, "Eva", facts)[:1]


def test_chain_missing_second_evidence():
    # Without the cast page, the actress is not established: no approval.
    assert statuses(CHAIN_Q, "Lenka", [FILMOGRAPHY])[0] == "open"


# 4. Sport statistics: filter, select the leading row, read the same row ------------

LEAD_Q = ("How many hits did the Comet with the most stolen bases in the 1986 regular season "
          "have that same season?")
STATS = ("1986 Example Comets season\n## Batting\nBo Lane batted .310 in 128 at bats in June.\n"
         "| Player | G | AB | H | SB | BB |\n| --- | --- | --- | --- | --- | --- |\n"
         "| Ann Rook | 150 | 600 | 128 | 41 | 30 |\n| Bo Lane | 120 | 480 | 150 | 12 | 88 |\n"
         "| Cy Moss | 90 | 300 | 70 | 9 | 20 |\n| Team totals | 360 | 1380 | 348 | 62 | 138 |")
STATS_URL = "https://en.wikipedia.org/wiki/1986_Example_Comets_season"


def test_leader_selects_cells_in_one_row():
    facts = [fact(1, STATS, STATS_URL)]
    assert set(statuses(LEAD_Q, "128", facts)) == {"supported"}
    assert "contradicted" in statuses(LEAD_Q, "150", facts)  # leader by hits, not by steals
    assert "contradicted" in statuses(LEAD_Q, "600", facts)  # wrong column of the right row
    _, p = frame_question(LEAD_Q)
    assert derive(LEAD_Q, p, facts)["answer"] == "128"


def test_leader_with_swapped_columns_and_other_metric():
    swapped = STATS.replace("| Player | G | AB | H | SB | BB |", "| Player | SB | BB | G | H | AB |").replace(
        "| Ann Rook | 150 | 600 | 128 | 41 | 30 |", "| Ann Rook | 41 | 30 | 150 | 128 | 600 |").replace(
        "| Bo Lane | 120 | 480 | 150 | 12 | 88 |", "| Bo Lane | 12 | 88 | 120 | 150 | 480 |").replace(
        "| Cy Moss | 90 | 300 | 70 | 9 | 20 |", "| Cy Moss | 9 | 20 | 90 | 70 | 300 |").replace(
        "| Team totals | 360 | 1380 | 348 | 62 | 138 |", "")
    q = "How many at bats did the Comet with the most walks in the 1986 regular season have that same season?"
    facts = [fact(1, swapped, STATS_URL)]
    _, p = frame_question(q)
    assert derive(q, p, facts)["answer"] == "480"
    assert "contradicted" in statuses(q, "600", facts)


def test_leader_prose_only_stays_open():
    prose = fact(1, "Ann Rook led the 1986 Comets with 41 stolen bases. She also had 128 hits.", STATS_URL)
    assert statuses(LEAD_Q, "128", [prose])[0] == "open"


def test_leader_wrong_season_table_is_not_used():
    other = fact(1, STATS.replace("1986", "1985"), STATS_URL.replace("1986", "1985"))
    assert statuses(LEAD_Q, "128", [other])[0] == "open"


# 5. Historical country: period and the state's status at that time -----------------

DEF_Q = ("What is the first name of the only Halvorsen Prize recipient from the 20th Century "
         "(after 1979) whose nationality on record is a country that no longer exists?")
PRIZE = ("## Recipients\n| Year | Recipient | Nationality |\n| --- | --- | --- |\n"
         "| 1976 | Ivo Brandt | West Germany |\n| 1982 | Mara Lenz | Austria |\n"
         "| 1985 | Petr Novak | Czechoslovakia |\n| 1994 | Ana Kovac | Venezuela |\n"
         "| 2003 | Luka Petrov | Serbia and Montenegro |")


def test_defunct_country_positive_and_adversarial():
    facts = [fact(1, PRIZE)]
    assert set(statuses(DEF_Q, "Petr", facts)) == {"supported"}
    for wrong in ("Ivo", "Ana", "Luka"):  # out of period, existing state, 21st century
        assert "contradicted" in statuses(DEF_Q, wrong, facts), wrong
    _, p = frame_question(DEF_Q)
    assert derive(DEF_Q, p, facts)["answer"] == "Petr"


def test_state_must_exist_at_that_time():
    assert defunct_state("Czechoslovakia", 1985) and not defunct_state("Czechoslovakia", 1995)
    assert not defunct_state("Austria", 1985) and defunct_state("East Germany")


# End-to-end with a verifier that approves everything --------------------------------


async def run(monkeypatch, q, pages, answer, citations, calls=None):
    """Open each page, then answer. The verifier always approves."""

    async def read(url, entry):
        return pages[url]

    monkeypatch.setattr(tools, "read_text", read)

    def no_providers(http, query):
        # Searches ordered by code checks stay offline and find nothing.
        return iter(())

    from webagent import server
    monkeypatch.setattr(server, "providers", no_providers)
    monkeypatch.setattr(server, "_cache", {})
    urls = list(pages)

    async def model(model, prompt, data, schema):
        if schema is core.Verdict:
            if calls is not None:
                calls.append(data["answer"])
            return schema(supported=True, complete=True, feedback="All conditions are met.")
        if schema is core.ShortAnswer:
            return schema(answer=answer)
        opened = [f for f in data["facts"] if f["source"] == "open_source"]
        if len(opened) < len(urls):
            return decision("open_source", url=urls[len(opened)])
        return decision(answer=answer, citations=citations)

    trace = []
    result = await core.solve(q, trace, llm=model)
    return result, trace


CASES = [
    (NOM_Q, {"https://example.org/log": NOM_LOG}, "Odile Varga", "Lumen"),
    (VET_Q, {"https://example.org/review": VET_PAGE}, "Whitfield", "Ortega"),
    (CHAIN_Q, {CAST["url"]: CAST["text"], FILMOGRAPHY["url"]: FILMOGRAPHY["text"]}, "Tereza", "Lenka"),
    (LEAD_Q, {STATS_URL: STATS}, "150", "128"),
    (DEF_Q, {"https://example.org/prize": PRIZE}, "Ana", "Petr"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("q,pages,wrong,right", CASES)
async def test_approving_verifier_cannot_release_wrong_answer(monkeypatch, q, pages, wrong, right):
    citations = list(range(1, len(pages) + 1))
    result, trace = await run(monkeypatch, q, pages, wrong, citations)
    assert result != wrong
    # Table patterns are solved in code; the others end without an answer.
    assert result in ("", right)
    assert not any(e["action"] == "verify" and e.get("supported") and e.get("method") == "code"
                   for e in trace)


@pytest.mark.asyncio
@pytest.mark.parametrize("q,pages,wrong,right", CASES)
async def test_positive_control_is_released(monkeypatch, q, pages, wrong, right):
    citations = list(range(1, len(pages) + 1))
    result, trace = await run(monkeypatch, q, pages, right, citations)
    assert result == right
    assert not any(e["action"] == "partial" for e in trace)


@pytest.mark.asyncio
async def test_identical_rejection_is_not_checked_again(monkeypatch):
    # Code derivation of the agent (core.derive) would answer at once; switch it off here to
    # test the rejection store alone (the derivation has its own tests in test_run11_*).
    monkeypatch.setattr(core, "derive", lambda *a, **k: None)
    calls = []
    result, trace = await run(monkeypatch, NOM_Q, {"https://example.org/log": NOM_LOG},
                              "Odile Varga", [1], calls)
    assert result == ""
    # Code rejected the answer; the approving model was never asked about it.
    assert calls == []
    assert any(e["action"] == "repeat_rejection" for e in trace)
    assert sum(e["action"] == "verify" for e in trace) == 1
    draft = [e for e in trace if e["action"] == "draft"]
    assert draft and draft[-1]["answer"] == "Odile Varga"


@pytest.mark.asyncio
async def test_model_rejection_repeats_only_with_new_evidence(monkeypatch):
    pages = {"https://example.org/a": "The river Lorn flows north. It is long.",
             "https://example.org/b": "The river Lorn flows north into the bay."}

    async def read(url, entry):
        return pages[url]

    monkeypatch.setattr(tools, "read_text", read)
    calls = []
    answers = []

    async def model(model, prompt, data, schema):
        if schema is core.Verdict:
            calls.append(len(data["evidence"]))
            return schema(supported=False, complete=False, feedback="Direction not shown.")
        if schema is core.ShortAnswer:
            return schema(answer="north")
        opened = [f for f in data["facts"] if f["source"] == "open_source"]
        if not opened:
            return decision("open_source", url="https://example.org/a")
        answers.append(len(opened))
        if answers.count(1) > 2 and len(opened) == 1:
            return decision("open_source", url="https://example.org/b")
        return decision(answer="north", citations=[f["id"] for f in opened])

    trace = []
    assert await core.solve("Which direction does the Lorn flow?", trace, llm=model) == ""
    # First check, a repeat on the same evidence is skipped, new evidence allows one more.
    assert calls == [1, 2]
    assert any(e["action"] == "repeat_rejection" for e in trace)
