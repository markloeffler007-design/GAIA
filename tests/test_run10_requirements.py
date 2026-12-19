"""Run 10 (qwen3:4b + qwen2.5vl:3b): four open tasks, one test group per failure pattern.

Invented names, numbers, pages and orderings. No benchmark IDs, question wording or known
answers. The model fakes approve everything, so each result depends on code checks and graph
control alone.
"""

import json

import pytest

from gaia_agent import core, tools
from gaia_agent.checks import check_chain, check_leader, check_role_noun, code_checks, derive, role_candidates
from gaia_agent.frame import frame_question
from gaia_agent.pages import outline, window
from gaia_agent.tables import leader, rank
from tests.test_work_orders import approving, decision, web


def fact(i, text, url="https://example.org/page", **extra):
    return {"id": i, "source": "open_source", "arguments": {"url": url}, "url": url, "text": text, **extra}


def actions(trace, name):
    return [e for e in trace if e.get("action") == name]


def opened_tools(trace):
    return [e for e in trace if e.get("action") == "tool" and e.get("success")]


# 1. Two series: a proven but uncited relation is a citation repair, not new research ------

CHAIN_Q = ("Who did the actor who played Bobby in the Hungarian-language version of Happy Neighbours "
           "play in Quiet River? Give only the first name.")
CAST_URL = "https://en.wikipedia.org/wiki/Boldog_Szomszedok"
FILM_URL = "https://en.wikipedia.org/wiki/Karoly_Fenyvesi"
CAST_PAGE = ("Boldog Szomszedok is a Hungarian sitcom, an adaptation of Happy Neighbours.\n"
             "## Cast and characters\nKároly Fenyvesi as Béla (Bobby)\nRita Lantos as Dóra (Dina)\n")
FILM_PAGE = ("Károly Fenyvesi (born 1974) is a Hungarian actor.\n## Filmography\n| Year | Title | Role |\n"
             "| --- | --- | --- |\n| 2003 | Quiet River | Miklós Varga |\n| 2010 | Boldog Szomszedok | Béla |\n")


def test_uncited_chain_step_is_a_structured_missing_citation():
    _, p = frame_question(CHAIN_Q)
    cast, film = fact(2, CAST_PAGE, CAST_URL), fact(6, FILM_PAGE, FILM_URL)
    facts = [{"id": 1, "source": "web_search", "text": "[]"}, cast, fact(3, "Unrelated."), fact(4, "x"),
             fact(5, "y"), film]
    only = check_chain(p["chain"], "Miklós", [film], facts)
    assert only.status == "open"
    assert only.code == "MISSING_CITATION"
    assert sorted(only.required) == [2, 6]
    assert "Bobby" in only.relation
    both = check_chain(p["chain"], "Miklós", [cast, film], facts)
    assert both.status == "supported"


def test_chain_stays_open_without_relation_same_name_or_target():
    _, p = frame_question(CHAIN_Q)
    cast, film = fact(2, CAST_PAGE, CAST_URL), fact(3, FILM_PAGE, FILM_URL)
    # Second relation missing: the cast page names no one for the role.
    bare = fact(2, "Boldog Szomszedok is a Hungarian sitcom.\n## Cast and characters\nRita Lantos as Dóra (Dina)\n",
                CAST_URL)
    assert check_chain(p["chain"], "Miklós", [bare, film], [bare, film]).status == "open"
    # Same surname, other person: a different first name on another filmography.
    other = fact(3, FILM_PAGE.replace("Károly Fenyvesi", "Anna Fenyvesi"), "https://example.org/anna_fenyvesi")
    assert check_chain(p["chain"], "Miklós", [cast, other], [cast, other]).status != "supported"
    # Wrong target series.
    lake = fact(3, FILM_PAGE.replace("Quiet River", "Quiet Lake"), FILM_URL)
    assert check_chain(p["chain"], "Miklós", [cast, lake], [cast, lake]).status != "supported"
    # The actor's own name never answers the role question.
    assert check_chain(p["chain"], "Károly", [cast, film], [cast, film]).status == "contradicted"


@pytest.mark.asyncio
async def test_missing_citation_is_repaired_without_new_research(monkeypatch):
    opened = web(monkeypatch, {CAST_URL: CAST_PAGE, FILM_URL: FILM_PAGE})

    def plan(data):
        ids = [f["id"] for f in data["facts"]]
        if not ids:
            return decision("open_source", url=CAST_URL)
        if len(ids) == 1:
            return decision("open_source", url=FILM_URL)
        if len(ids) == 2:
            return decision(answer="Miklós", citations=[2])  # cites the filmography only
        return decision("web_search", query="Quiet River cast")  # never needed

    model, calls = approving(plan)
    trace = []
    assert await core.solve(CHAIN_Q, trace, llm=model) == "Miklós"
    assert opened == [CAST_URL, FILM_URL]
    repair = actions(trace, "repair_citations")
    assert repair and repair[0]["added"] == [1] and repair[0]["code"] == "MISSING_CITATION"
    assert not any(e.get("tool") == "web_search" for e in opened_tools(trace))
    # The repaired answer went through the full check, including the model verifier.
    assert calls.count("Verdict") == 1


def test_repetition_lock_separates_answer_citations_and_evidence():
    rejected = {}
    core.remember_rejection(rejected, "Miklós", version=3, citations=[6], reason="cite 2", code="MISSING_CITATION")
    assert not core.fresh_answer(rejected, "Miklós", 3, [6])
    assert core.fresh_answer(rejected, "Miklós", 3, [2, 6])  # improved citations are checked again
    assert core.fresh_answer(rejected, "Miklós", 4, [6])  # new evidence
    core.remember_rejection(rejected, "Miklós", version=3, citations=[2, 6], reason="x", code="CONTRADICTION")
    assert not core.fresh_answer(rejected, "Miklós", 3, [2, 6])  # the same combination never loops
    # A pure citation problem never forbids the value in the final prompt.
    only_cite = {}
    core.remember_rejection(only_cite, "Miklós", version=3, citations=[6], reason="cite 2", code="MISSING_CITATION")
    assert core.forbidden_answers(only_cite) == []
    assert core.forbidden_answers(rejected) == ["Miklós"]


# 2. Role sentence: a profession phrase beside misleading author fields --------------------

VET_Q = ("What is the surname of the equine veterinarian mentioned in 3.C Problems from the physics notes "
         "licensed by Ilse Moran & Teo Brandt under the XY-7 license as compiled 05/02/2024?")
VET_URL = "https://notes.example.org/physics/3.C_Problems"
META = ('{ "author@Ilse Moran", "author@Teo Brandt" } imoran-tbrandt Licensed XY-7 3.C: Problems '
        "Authors: imoran-tbrandt\nNavigation: Home > Physics > 3 > 3.C\n")
BODY = ("Problem 4. In 1879, a horse doctor in northern Portugal named Calvão claimed to cure the "
        "sleeping sickness of cattle. Is this a hypothesis or a theory?\n")


def vet_page(body=BODY):
    return META + "Work through the problems below. " * 60 + "\n" + body + "Further problems follow. " * 20


def test_role_candidates_are_structured_and_skip_metadata():
    page = vet_page()
    found = role_candidates([fact(2, page, VET_URL)], "equine veterinarian")
    assert [c["name"] for c in found] == ["Calvão"]
    c = found[0]
    assert c["fact_id"] == 2 and page[c["name_start"]:c["name_end"]] == "Calvão"
    assert page[c["position"]:].startswith("In 1879") and c["role"] == "horse doctor"


def test_role_sentence_derives_the_person_beside_author_fields():
    _, p = frame_question(VET_Q)
    facts = [fact(2, vet_page(), VET_URL)]
    found = derive(VET_Q, p, facts)
    assert found and found["answer"] == "Calvão" and found["citations"] == [2]
    assert check_role_noun(p["role_noun"], "Calvão", facts).status == "supported"
    assert check_role_noun(p["role_noun"], "Brandt", facts).status == "contradicted"
    assert check_role_noun(p["role_noun"], "imoran-tbrandt", facts).status != "supported"


@pytest.mark.parametrize("body", [
    "Problem 4. Calvão was not a horse doctor but a baker who sold bread to farmers.\n",  # negated role
    "Problem 4. A horse doctor named Calvão and a horse doctor named Serrão argued about the cure.\n",  # two people
    "Problem 4. A horse doctor once claimed to cure the sleeping sickness of cattle.\n",  # no name
])
def test_negated_ambiguous_or_nameless_roles_are_not_released(body):
    _, p = frame_question(VET_Q)
    facts = [fact(2, vet_page(body), VET_URL)]
    assert derive(VET_Q, p, facts) is None
    assert check_role_noun(p["role_noun"], "Calvão", facts).status != "supported"


def test_metadata_name_alone_never_derives():
    _, p = frame_question(VET_Q)
    facts = [fact(2, META + "Only exercises about motion. " * 30, VET_URL)]
    assert derive(VET_Q, p, facts) is None


@pytest.mark.asyncio
async def test_role_sentence_ends_research_once_read(monkeypatch):
    other = "https://dictionary.example.org/veterinarian"
    opened = web(monkeypatch, {VET_URL: vet_page(), other: "veterinarian: a doctor for animals."})

    def plan(data):
        if not data["facts"]:
            return decision("open_source", url=VET_URL)
        # A small model picks the author id, then wanders off to dictionaries.
        if len(data["facts"]) == 1:
            return decision(answer="imoran-tbrandt", citations=[1])
        return decision("open_source", url=other)

    model, _ = approving(plan)
    trace = []
    assert await core.solve(VET_Q, trace, llm=model) == "Calvão"
    assert opened == [VET_URL]


def test_internal_check_text_is_never_a_web_query():
    checks = ["a body sentence links the answer to the role 'equine veterinarian'"]
    assert core.internal_query("body sentence links role veterinarian", VET_Q, checks)
    assert not core.internal_query("3.C Problems physics notes XY-7 license", VET_Q, checks)


# 3. Leader: a team total is not an individual leader --------------------------------------

LEAD_Q = "How many at bats did the Comet with the most walks in the 1986 regular season have that same season?"
TEAM_TABLE = "## Team batting\n| TEAM | BB | SEASON | AB |\n| --- | --- | --- | --- |\n| Comets | 612 | 1986 | 5,712 |\n"


def players(rows, header="| Player | Team | BB | AB |", extra=""):
    return "## Batting\n" + header + "\n" + "| --- " * (header.count("|") - 1) + "|\n" + "".join(rows) + extra


@pytest.mark.parametrize("answer", ["5712", "5,712"])
def test_team_row_fails_for_a_player_question(answer):
    _, p = frame_question(LEAD_Q)
    assert p["leader"]["unit"] == "individual"
    facts = [fact(1, TEAM_TABLE, "https://example.org/1986_comets")]
    found = leader(facts, "walks", "at bats", "max", ["1986"], unit="individual")
    assert found.get("code") == "WRONG_ENTITY_TYPE"
    check = check_leader(p["leader"], answer, facts, facts)
    assert check.status != "supported" and check.code == "WRONG_ENTITY_TYPE"
    assert check.action and "player" in json.dumps(check.action)
    assert derive(LEAD_Q, p, facts) is None


def test_totals_only_table_is_wrong_aggregation():
    table = "## Batting\n| Player | BB | AB |\n| --- | --- | --- |\n| Team totals | 612 | 5712 |\n"
    found = leader([fact(1, table, "https://example.org/1986_comets")], "walks", "at bats", "max", ["1986"],
                   unit="individual")
    assert found.get("code") == "WRONG_AGGREGATION"


@pytest.mark.parametrize("rows,header", [
    (["| Ann Rook | COM | 81 | 430 |\n", "| Bo Lane | COM | 74 | 540 |\n"], "| Player | Team | BB | AB |"),
    (["| Bo Lane | COM | 74 | 540 |\n", "| Ann Rook | COM | 81 | 430 |\n"], "| Player | Team | BB | AB |"),
    (["| 430 | Ann Rook | 81 |\n", "| 540 | Bo Lane | 74 |\n"], "| AB | Name | BB |"),
])
def test_player_leader_reads_target_in_same_row(rows, header):
    facts = [fact(1, players(rows, header), "https://example.org/1986_comets_season")]
    _, p = frame_question(LEAD_Q)
    found = derive(LEAD_Q, p, facts)
    assert found and found["answer"] == "430"
    assert check_leader(p["leader"], "430", facts, facts).status == "supported"
    assert check_leader(p["leader"], "540", facts, facts).status == "contradicted"


def test_leader_ignores_other_seasons_totals_and_needs_full_table():
    rows = ["| Ann Rook | 1986 | 81 | 430 |\n", "| Cy Moss | 1985 | 95 | 500 |\n",
            "| Bo Lane | 1986 | 74 | 540 |\n", "| Totals | 1986 | 612 | 5712 |\n"]
    facts = [fact(1, players(rows, "| Player | Season | BB | AB |"), "https://example.org/comets_batting_1986")]
    assert leader(facts, "walks", "at bats", "max", ["1986"], unit="individual")["value"] == "430"
    cut = fact(1, players(rows[:1], "| Player | Season | BB | AB |"), "https://example.org/comets_batting_1986",
               next_offset=3600)
    assert leader([cut], "walks", "at bats", "max", ["1986"], unit="individual")["incomplete"]


def test_single_rank_one_row_is_no_complete_ranking():
    table = "## Leaders\n| Rk | Player | BB | AB |\n| --- | --- | --- | --- |\n| 1 | Ann Rook | 81 | 430 |\n"
    found = leader([fact(1, table, "https://example.org/1986_comets")], "walks", "at bats", "max", ["1986"],
                   unit="individual")
    assert found.get("incomplete")


def test_team_totals_question_is_a_legitimate_counter_case():
    q = "How many at bats did the team with the most walks in the 1986 regular season have that same season?"
    _, p = frame_question(q)
    assert p["leader"]["unit"] == "team"
    table = ("## League batting\n| Team | BB | AB |\n| --- | --- | --- |\n| Comets | 612 | 5,712 |\n"
             "| Rockets | 588 | 5,690 |\n| League totals | 1200 | 11402 |\n")
    facts = [fact(1, table, "https://example.org/1986_league")]
    found = derive(q, p, facts)
    assert found and found["answer"].replace(",", "") == "5712"
    assert check_leader(p["leader"], "5712", facts, facts).status == "supported"


@pytest.mark.asyncio
async def test_team_table_with_approving_verifier_ends_empty(monkeypatch):
    url = "https://example.org/1986_comets"
    web(monkeypatch, {url: TEAM_TABLE})

    def plan(data):
        if not data["facts"]:
            return decision("open_source", url=url)
        return decision(answer="5712", citations=[1])

    model, _ = approving(plan)
    trace = []
    assert await core.solve(LEAD_Q, trace, llm=model) == ""
    assert not actions(trace, "late_accept")


# 4. Rank: the participant list sits in a later section of the right page ---------------

RANK_Q = ("What country had the least number of athletes at the 1932 Winter Games? If there's a tie, return "
          "the first in alphabetical order. Give the IOC country code as your answer.")
GAMES = "https://en.wikipedia.org/wiki/1932_Winter_Games"
CODES = "https://example.org/list_of_ioc_country_codes"
MEDALS = "| Rank | Nation | Gold | Silver | Bronze | Total |\n| --- | --- | --- | --- | --- | --- |\n" + "".join(
    f"| {i} | Land{i} | {9 - i % 9} | {i % 4} | {i % 3} | {9 - i % 9 + i % 4 + i % 3} |\n" for i in range(1, 60))


def games_page(order=("medals", "sports", "venues", "nations"), year="1932"):
    sections = {
        "medals": "## Medal table\n" + MEDALS,
        "sports": "## Sports\n" + "".join(f"Discipline {i} (6 events)\n" for i in range(1, 20)),
        "venues": "## Venues\n" + "Athletes from every country of the 1932 Winter Games trained in the valley. " * 110
                  + "\n",
        "nations": ("## Participating nations\nA total of 120 athletes from 6 nations took part.\n"
                    "Nordland (40)\nValdoria (1)\nOstmark (1)\nKarsten (12)\nBelmira (30)\nTessin (36)\n"),
    }
    return f"The {year} Winter Games were held in Lakeview.\n" + "\n".join(sections[k] for k in order)


CODE_PAGE = ("List of IOC country codes\n| IOC code | Nation |\n| --- | --- |\n| ZZA | Ostmark |\n"
             "| VLD | Valdoria |\n| NRD | Nordland |\n")


def test_outline_lists_headings_and_table_heads_with_offsets():
    page = games_page()
    items = outline(page)
    heads = [x["heading"] for x in items if x["kind"] == "heading"]
    assert heads[:4] == ["Medal table", "Sports", "Venues", "Participating nations"]
    nations = next(x for x in items if x.get("heading") == "Participating nations")
    assert page[nations["offset"]:].startswith("## Participating nations")
    assert any(x["kind"] == "table" and "Gold" in x["columns"] for x in items)
    read = window(page, 0, "", "", "", "")
    assert read["next_offset"] and nations["offset"] > read["next_offset"]


@pytest.mark.asyncio
@pytest.mark.parametrize("order", [("medals", "sports", "venues", "nations"),
                                   ("medals", "venues", "sports", "venues", "nations")])
async def test_later_participant_section_is_read_and_tie_sorted_by_name(monkeypatch, order):
    page = games_page(order)
    opened = web(monkeypatch, {GAMES: page, CODES: CODE_PAGE},
                 {"Ostmark IOC": [dict(url=CODES, title="List of IOC country codes", excerpt="codes")]})

    def plan(data):
        if not data["facts"]:
            return decision("open_source", url=GAMES)
        return decision("open_source", url=GAMES)  # the small model keeps reopening the medal part

    model, _ = approving(plan)
    trace = []
    assert await core.solve(RANK_Q, trace, llm=model) == "ZZA"  # Ostmark < Valdoria, although VLD < ZZA
    jumps = actions(trace, "section_jump")
    assert jumps and jumps[0]["heading"] == "Participating nations"
    assert CODES in opened


def test_rank_ignores_running_numbers_and_other_years():
    museum = fact(1, "The 1932 Winter Games: participating nations\nOstmark (1)\nValdoria (2)\nNordland (3)\n"
                     "Karsten (4)\nBelmira (5)\n", "https://museum.example.org/1932")
    assert "reason" in rank([museum], "athletes", "min", "alphabetical", "country", ["1932"])
    later = fact(2, "The 1936 Winter Games\n## Participating nations\nKarsten (1)\nNordland (50)\nValdoria (9)\n",
                 "https://en.wikipedia.org/wiki/1936_Winter_Games")
    right = fact(3, games_page(("nations",)), GAMES)
    found = rank([later, right], "athletes", "min", "alphabetical", "country", ["1932"])
    assert found["name"] == "Ostmark" and found["ties"] == ["Ostmark", "Valdoria"]


def test_selected_country_is_kept_as_partial_fact_until_code_is_found():
    _, p = frame_question(RANK_Q)
    facts = [fact(1, games_page(("nations",)), GAMES)]
    checks = code_checks(RANK_Q, p, "", facts, facts)
    partial = core.partial_facts(checks, facts)
    assert any(x["value"] == "Ostmark" and x["status"] == "candidate" and x["fact_id"] == 1 for x in partial)


def test_thousands_separator_is_reformatted_losslessly_and_still_checked():
    from gaia_agent.errors import PlannerFormatError
    from gaia_agent.validation import validate_answer

    q = "How many at bats did the team with the most walks in the 1986 regular season have that same season?"
    facts = [fact(1, "## League batting\n| Team | BB | AB |\n| --- | --- | --- |\n| Comets | 612 | 5,712 |\n"
                     "| Rockets | 588 | 5,690 |\n", "https://example.org/1986_league")]
    assert validate_answer(q, "5,712", [1], facts) == "5712"
    with pytest.raises(PlannerFormatError):
        validate_answer(q, "5,7", [1], facts)
    _, p = frame_question(q)
    assert check_leader(p["leader"], "5690", facts, facts).status == "contradicted"
    # The same reformatted value still fails the entity check for a player question.
    _, lp = frame_question(LEAD_Q)
    team = [fact(1, TEAM_TABLE, "https://example.org/1986_comets")]
    assert validate_answer(LEAD_Q, "5,712", [1], team) == "5712"
    assert check_leader(lp["leader"], "5712", team, team).status != "supported"


@pytest.mark.asyncio
async def test_budget_end_with_approving_models_keeps_the_team_total_out(monkeypatch):
    url = "https://example.org/1986_comets"
    web(monkeypatch, {url: TEAM_TABLE})
    monkeypatch.setenv("GAIA_PLANNED_STEPS", "3")

    async def model(name, prompt, data, schema, **kw):
        if schema is core.Verdict:
            return schema(supported=True, complete=True, feedback="")
        if schema is core.ShortAnswer:
            return schema(answer="5,712")  # the late draft copies the team total
        if not data["facts"]:
            return decision("open_source", url=url)
        return decision("open_source", url=f"https://stats.example.org/{data['remaining']}")

    trace = []
    assert await core.solve(LEAD_Q, trace, llm=model) == ""
    assert not actions(trace, "late_accept")
    assert actions(trace, "partial")
    assert any(c.get("code") == "WRONG_ENTITY_TYPE" for e in actions(trace, "verify") for c in e.get("conditions", []))


@pytest.mark.asyncio
async def test_budget_end_releases_a_citation_only_rejection(monkeypatch):
    """The chain answer was rejected only for a citation; after the budget ends the draft is
    not forbidden and passes with all opened evidence."""
    opened = web(monkeypatch, {CAST_URL: CAST_PAGE, FILM_URL: FILM_PAGE})
    monkeypatch.setenv("GAIA_PLANNED_STEPS", "3")
    prompts = []

    async def model(name, prompt, data, schema, **kw):
        if schema is core.Verdict:
            return schema(supported=True, complete=True, feedback="")
        if schema is core.ShortAnswer:
            prompts.append(data.get("rejected_answers", []))
            return schema(answer="Miklós")
        ids = [f["id"] for f in data["facts"]]
        return decision("open_source", url=[CAST_URL, FILM_URL, "https://example.org/x"][min(len(ids), 2)])

    trace = []
    assert await core.solve(CHAIN_Q, trace, llm=model) == "Miklós"
    assert actions(trace, "late_accept")
    assert all("Miklós" not in p for p in prompts)
