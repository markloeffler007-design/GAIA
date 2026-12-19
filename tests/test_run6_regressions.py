"""Regressions found after run 6. Synthetic data only: no benchmark texts, names or answers."""

import json
from types import SimpleNamespace

from gaia_agent import core
from gaia_agent.checks import (ConditionCheck, adjudicate, canonical, check_award, code_checks, derive,
                               descriptive, lookups)
from gaia_agent.frame import frame_question, patterns
from gaia_agent.spans import locate
from gaia_agent.tables import rank
from webagent.specialists import confirmed_peak


# Quotes from JSON tool output ------------------------------------------------------------

def test_quote_from_json_fact_is_located_without_its_punctuation():
    text = json.dumps({"operation": "*", "involved": ["b", "e"], "pairs": 3})
    assert locate('involved: ["b", "e"]', text) >= 0
    assert locate("involved b, e", text) >= 0
    assert locate("involved c", text) < 0


# Code-keyed totals ---------------------------------------------------------------------

RANK_Q = ("What country had the least number of athletes at the 1950 Northern Games? If there's a tie "
          "for a number of athletes, return the first in alphabetical order. Give the IOC country code as your answer.")
TOTALS = ("1950 Northern Games\nSports\nSkiing (6 events)\nSkating (3 events)\nCurling (1 events)\n"
          "Participating nations\nThe number of athletes each nation sent is listed below.\n"
          "Table totals (ascending): QRS = 1, ABX = 1, MNO = 4, DEF = 12")


def test_code_keyed_totals_rank_with_alphabetical_tie():
    _, p = frame_question(RANK_Q)
    facts = [dict(id=1, source="open_source", text=TOTALS)]
    found = rank(facts, p["rank"]["metric"], p["rank"]["extreme"], p["rank"]["tie"], p["rank"]["entity"])
    assert found["name"] == "ABX" and found.get("tie_basis") == "code"
    assert derive(RANK_Q, p, facts)["answer"] == "ABX"
    checks = code_checks(RANK_Q, p, "ABX", facts, facts)
    assert [c.status for c in checks] == ["supported"]  # the row is the evidence, no sentence link needed
    assert code_checks(RANK_Q, p, "QRS", facts, facts)[0].status == "contradicted"
    assert not lookups(RANK_Q, p, facts)  # a code needs no extra code lookup


def test_event_counts_per_sport_do_not_compete_with_nations():
    _, p = frame_question(RANK_Q)
    facts = [dict(id=1, source="open_source",
                  text="Sports\nThe number of events per discipline:\nSkiing (6)\nSkating (3)\nCurling (1)")]
    found = rank(facts, p["rank"]["metric"], p["rank"]["extreme"], p["rank"]["tie"], p["rank"]["entity"])
    assert "name" not in found


# Video peak confirmation ---------------------------------------------------------------

def test_peak_confirmed_by_close_frames_with_one_species_less():
    stable = {10: ["a"], 20: ["a", "b"], 21: ["a", "b"], 22: ["a", "b", "c"], 23: ["a", "c"], 40: ["a"]}
    assert confirmed_peak(22, stable, {}, 10)
    lone = {10: ["a"], 20: ["a"], 21: ["a"], 22: ["a", "b", "c"], 23: ["a"]}
    assert not confirmed_peak(22, lone, {}, 10)
    assert confirmed_peak(22, lone, {22: {"confirmed_by": [21, 23]}}, 10)


# Reply after a quoted line -------------------------------------------------------------

REPLY_Q = 'Examine the clip at https://youtu.be/abcdefghijk. What does the captain say in response to the question "Is it far?"'
CAPTIONS = json.dumps({"language": "en", "automatic": True, "total": 1, "hits": [
    {"start": 3.0, "end": 5.0, "text": "is it far", "following": "very"}]})


def test_reply_check_reads_the_words_after_the_quoted_line():
    assert patterns(REPLY_Q)["reply"] == {"line": "Is it far", "video": "abcdefghijk"}
    facts = [dict(id=1, source="youtube_transcript", text=CAPTIONS)]
    _, p = frame_question(REPLY_Q)
    assert [c.status for c in code_checks(REPLY_Q, p, "very", facts, facts)] == ["supported"]
    assert code_checks(REPLY_Q, p, "far", facts, facts)[0].status == "open"


def verdict(status, quote, supported=True):
    cond = ConditionCheck(condition="what the captain says", status=status, fact_id=1, quote=quote)
    return SimpleNamespace(supported=supported, complete=supported, conditions=[cond])


def test_model_hesitation_does_not_block_a_code_proven_reply():
    facts = [dict(id=1, source="youtube_transcript", text=CAPTIONS)]
    _, p = frame_question(REPLY_Q)
    checks = code_checks(REPLY_Q, p, "very", facts, facts)
    ok, problems, _ = adjudicate(verdict("open", '"very"'), checks, [], facts, None, "very")
    assert ok and not problems
    # A contradiction, a quote without the answer, or no code proof still block.
    assert not adjudicate(verdict("contradicted", '"very"'), checks, [], facts, None, "very")[0]
    assert not adjudicate(verdict("open", "is it far"), checks, [], facts, None, "very")[0]
    assert not adjudicate(verdict("open", '"very"'), [], [], facts, None, "very")[0]
    assert not adjudicate(verdict("open", '"very"', supported=False), checks, [], facts, None, "very")[0]


# Funding sentences with initials -------------------------------------------------------

AWARD_Q = ("A news article links to a paper at the bottom. Under what NASA award number was the work "
           "performed by K. L. Moreno supported by?")


def test_award_sentence_may_name_the_person_by_initials():
    _, p = frame_question(AWARD_Q)
    ack = ("Acknowledgments. Work by K.L.M. was supported by NASA under award number 80XYZ19M0007. "
           "Work by T.P. was supported by NSF grant AST-1111.")
    paper = [dict(id=1, source="open_source", text=ack)]
    assert check_award(p["award"], "80XYZ19M0007", paper).status == "supported"
    other = [dict(id=1, source="open_source", text="Work by Q.R.S. was supported by NASA under award number 80XYZ19M0007.")]
    assert check_award(p["award"], "80XYZ19M0007", other).status == "contradicted"


def test_format_links_are_not_searched_as_titles():
    assert not descriptive("Full text PDF") and not descriptive("ePub") and not descriptive("Download PDF")
    assert descriptive("Filaments near the center of a spiral galaxy")
    assert canonical("https://journal.example/article/10.1234/abc.5678/pdf") == canonical("https://doi.org/10.1234/abc.5678")


# Search fallbacks ----------------------------------------------------------------------

def test_compact_query_keeps_names_codes_and_labels():
    q = ("What is the surname of the farrier mentioned in 2.B Problems from the physics notes licensed by "
         "Ana Field-Stone under the XY-9 license in OpenBooks' Basic Physics as compiled 01/02/2023?")
    words = core.compact_query(q).split()
    for w in ["2.B", "Problems", "Ana", "Field-Stone", "XY-9", "Basic", "Physics", "farrier"]:
        assert w in words
    assert "01/02/2023" not in words and "the" not in words and len(words) <= 12


def test_unopened_hits_best_match_first_newest_search_on_ties():
    facts = [dict(id=1, source="web_search", text="x"), dict(id=2, source="open_source", text="y"),
             dict(id=3, source="web_search", text="z")]
    leads = {"1": {"https://a.example/1": "heron survey", "https://a.example/2": "heron survey",
                   "https://a.example/3": "heron survey 1988 specimens"},
             "3": {"https://b.example/1": "heron survey"}}
    seen = {core.state_key("open_source", {"url": "https://a.example/1"}): 2}
    hits = core.unopened_hits(facts, leads, seen, "Where are the specimens of the 1988 heron survey?")
    assert hits == [{"url": "https://a.example/3"}, {"url": "https://b.example/1"}, {"url": "https://a.example/2"}]


# Run 7: stuck repeats, irrelevant hits, header-less code lists --------------------------

import httpx  # noqa: E402
import pytest  # noqa: E402

from gaia_agent.tables import code_for  # noqa: E402
from tests.test_work_orders import approving, decision, web  # noqa: E402

JUNK = "https://encyclopedia.example/wiki/Unrelated_Topic"
DOWN = "https://stats.example/ask/blue-heron-survey-1988"
GOOD = "https://records.example/blue-heron-survey-1988"


@pytest.mark.asyncio
async def test_repeated_failed_search_opens_relevant_earlier_hits(monkeypatch):
    opened = web(monkeypatch, {DOWN: None, GOOD: "Blue heron survey 1988. The specimens were deposited in Lund."}, {
        "blue heron survey 1988 specimens": [
            dict(url=JUNK, title="Unrelated topic", excerpt="Something else entirely"),
            dict(url=DOWN, title="Blue heron survey 1988 specimens", excerpt="survey specimens 1988"),
            dict(url=GOOD, title="Blue heron survey 1988", excerpt="specimens of the survey"),
        ]})

    def plan(data):
        if not data["facts"]:
            return decision("web_search", query="blue heron survey 1988 specimens")
        if not any(f.get("source") == "open_source" for f in data["facts"]):
            # The planner insists on a search that never returns anything.
            return decision("web_search", query="heron paper title")
        return decision(answer="Lund", citations=[f["id"] for f in data["facts"] if f.get("source") == "open_source"])

    model, _ = approving(plan)
    trace = []
    await core.solve("Where were the specimens of the 1988 blue heron survey deposited?", trace, llm=model)
    assert GOOD in opened and JUNK not in opened


def test_hits_are_ranked_by_shared_terms_and_noise_is_dropped():
    q = "Who wrote the 2021 Sky Weekly article by Carla Moss?"
    search = dict(id=1, source="web_search", arguments={"query": "Carla Moss Sky Weekly 2021"})
    leads = {"1": {"https://a.example/Venus": "Venus planet",
                   "https://b.example/Polska_strona": "Strona (Moss)",
                   "https://c.example/articles/x": "Sky Weekly, by Carla Moss, 2021"}}
    assert core.relevant_leads(search, leads, q) == ["https://c.example/articles/x", "https://b.example/Polska_strona"]
    junk = {"1": {"https://a.example/Venus": "Venus planet", "https://b.example/Mars": "Mars planet"}}
    # Run 12: a hit that names nothing of the subject is never opened, not even the provider's top
    # hit; the agent searches again instead (see test_run12_regressions).
    assert core.relevant_leads(search, junk, q) == []


def test_failed_hosts_go_last():
    facts = [dict(id=1, source="web_search", text="x", arguments={"query": "heron survey"})]
    leads = {"1": {"https://a.example/heron-survey": "heron survey", "https://b.example/heron-survey": "heron survey"}}
    seen = {core.state_key("open_source", {"url": "https://a.example/other"}): None}
    assert core.unopened_hits(facts, leads, seen, "q")[0]["url"] == "https://b.example/heron-survey"


def test_code_from_a_window_of_a_code_list_page():
    window = "| [43] |\n| ABX | Alphaland | | [44] |\n| BCY | Betaland | BCZ (1964) | [45] |"
    fact = dict(id=3, source="open_source", text=window, url="https://wiki.example/List_of_IOC_country_codes")
    assert code_for([fact], "Betaland", "IOC")["code"] == "BCY"
    other = dict(fact, url="https://wiki.example/List_of_airport_codes")
    assert code_for([other], "Betaland", "IOC") is None
    assert code_for([dict(fact, url="https://wiki.example/Betaland")], "Betaland", "IOC") is None


# Run 8: noise-only searches, failing pages, repeats after automatic reads ---------------

NOISE = [dict(url="https://wiki.example/Planet", title="Planet", excerpt="A planet is a large body"),
         dict(url="https://wiki.example/Film_series", title="Film series", excerpt="A film series")]
ARTICLE = "https://news.example/2021/03/heron-survey-results"


@pytest.mark.asyncio
async def test_noise_only_search_runs_once_more_after_other_evidence(monkeypatch):
    rounds = []
    opened = web(monkeypatch, {"https://wiki.example/Planet": "A planet is a large body.",
                               "https://wiki.example/Film_series": "A film series.",
                               ARTICLE: "Heron survey results 2021. The specimens were deposited in Lund."})
    from webagent import server

    def providers(http, query):
        rounds.append(query)
        first = rounds.count(query) == 1

        async def paused():
            raise httpx.ReadTimeout("paused")

        async def found():
            if first:
                return NOISE  # the first round of every query only reaches a full-text index
            return [dict(url=ARTICLE, title="Heron survey results 2021", excerpt="heron survey specimens")]
        if first:
            yield "main", paused()
        yield "fulltext", found()

    monkeypatch.setattr(server, "providers", providers)

    def plan(data):
        opened_ids = [f["id"] for f in data["facts"] if f.get("source") == "open_source"]
        if any("Lund" in str(f) for f in data["facts"]):
            return decision(answer="Lund", citations=opened_ids)
        return decision("web_search", query="heron survey results 2021 specimens")

    model, _ = approving(plan)
    trace = []
    await core.solve("Where were the specimens of the 2021 heron survey deposited?", trace, mode="planned",
                     llm=model)
    assert ARTICLE in opened
    assert any(e["action"] == "retry_search" for e in trace)


@pytest.mark.asyncio
async def test_failing_new_pages_do_not_stop_while_found_pages_remain(monkeypatch):
    urls = [f"https://site{i}.example/heron-survey-specimens" for i in range(5)]
    pages = {u: None for u in urls[:4]}
    pages[urls[4]] = "Heron survey. The specimens were deposited in Lund."
    opened = web(monkeypatch, pages, {"heron survey specimens": [
        dict(url=u, title="Heron survey specimens", excerpt="heron survey specimens") for u in urls]})

    def plan(data):
        if any("Lund" in str(f) for f in data["facts"]):
            return decision(answer="Lund", citations=[f["id"] for f in data["facts"] if f.get("source") == "open_source"])
        if not data["facts"]:
            return decision("web_search", query="heron survey specimens")
        return decision("open_source", url=urls[0])  # the planner keeps naming the first, failing hit

    model, _ = approving(plan)
    trace = []
    await core.solve("Where were the heron survey specimens deposited?", trace, mode="planned", llm=model)
    assert urls[4] in opened
