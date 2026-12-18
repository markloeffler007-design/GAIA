"""Run on 48f2811 (qwen3:4b): open tasks ended after blocked repeats with budget left.

Synthetic names, pages and numbers. The verifier approves everything, so each result depends
on the frame's work orders, the search ladder and the code checks.
"""

import pytest

from gaia_agent import core, tools
from gaia_agent.checks import code_checks
from gaia_agent.errors import ToolError
from gaia_agent.frame import frame_question
from gaia_agent.pages import window
from tests.test_false_approvals import CAST, CHAIN_Q
from tests.test_work_orders import approving, decision, web
from webagent import server


def test_instruction_sentences_stay_out_of_the_search_query():
    q = ("What country had the least number of athletes at the 1932 Winter Games? If there's a tie, return "
         "the first in alphabetical order. Give the IOC country code as your answer.")
    words = core.compact_query(q).split()
    assert {"1932", "Winter", "Games", "athletes"} <= set(words)
    assert not {"If", "there's", "return", "Give", "alphabetical"} & set(words)
    _, p = frame_question(q)
    assert core.frame_queries(p)[0] == "1932 Winter Games athletes per country"


def test_a_described_phrase_finds_the_lines_that_share_its_words():
    page = "# Games\nIntro text.\n## Participating nations\nA total of 80 athletes from 6 countries took part.\nOther."
    found = window(page, 0, "", "List of athletes per country", "", "")
    assert found.get("loose") and "80 athletes from 6 countries" in found["text"]
    assert window(page, 0, "", "re:\\bharbor", "", "")["text"] == ""


@pytest.mark.asyncio
async def test_timeout_names_the_host(monkeypatch):
    async def slow(url, entry):
        raise TimeoutError()
    monkeypatch.setattr(tools, "read_text", slow)
    with pytest.raises(ToolError, match="Timeout reading example.org"):
        await tools.open_source("https://example.org/page")


def test_chain_contradiction_orders_the_second_search():
    facts = [CAST]
    _, p = frame_question(CHAIN_Q)
    check = code_checks(CHAIN_Q, p, "Tereza", facts, facts)[0]
    assert check.status == "contradicted"
    assert check.action == {"tool": "web_search", "arguments": {"query": '"Tereza Holá" Night Harbor'},
                            "prefer": "Tereza Holá Night Harbor"}


# Leader: the season page was read as prose, then other hosts failed -----------------------

LEAD_Q = "How many at bats did the Comet with the most walks in the 1986 regular season have that same season?"
SEASON = "https://en.wikipedia.org/wiki/1986_Example_Comets_season"
TABLE = ("## Batting\n| Player | G | AB | BB |\n| --- | --- | --- | --- |\n| Ann Rook | 150 | 421 | 80 |\n"
         "| Bo Lane | 120 | 530 | 77 |\n| Team totals | 270 | 951 | 157 |")


@pytest.mark.asyncio
async def test_failed_hosts_lead_to_the_table_view_of_the_read_page(monkeypatch):
    opened = []

    async def read(url, entry):
        opened.append((url, entry["tables_only"]))
        if url != SEASON:
            raise ToolError("HTTP 403")
        return TABLE if entry["tables_only"] else "The 1986 Example Comets season was the club's tenth. " * 40

    monkeypatch.setattr(tools, "read_text", read)
    monkeypatch.setattr(server, "_cache", {})

    def plan(data):
        if not data.get("facts"):
            return decision("open_source", url=SEASON)
        return decision("open_source", url="https://stats.example.com/comets/1986")  # keeps failing
    model, _ = approving(plan)
    trace = []
    assert await core.solve(LEAD_Q, trace, llm=model) == "421"
    assert (SEASON, True) in opened
    order = next(e for e in trace if e["action"] == "work_order")
    assert "frame check open" in order["reason"]


# Rank: a failing site, then the ladder's frame query finds the page ---------------------------

RANK_Q = ("Which country had the fewest athletes at the 1932 Winter Games? If there's a tie, return the first "
          "in alphabetical order.")
GAMES = "https://en.wikipedia.org/wiki/1932_Winter_Games"


@pytest.mark.asyncio
async def test_blocked_dead_site_moves_to_the_frame_search(monkeypatch):
    opened = web(monkeypatch, {"https://games.example.org/1932": None,
                               GAMES: "## Participating nations\nSwitzerland (2)\nSweden (2)\nNorway (40)\nAustria (7)"},
                 hits={"athletes per country": [{"url": GAMES, "title": "1932 Winter Games", "excerpt": "nations"}]})
    model, _ = approving(lambda data: decision("open_source", url="https://games.example.org/1932"))
    trace = []
    assert await core.solve(RANK_Q, trace, llm=model) == "Sweden"
    order = next(e for e in trace if e["action"] == "work_order")
    assert order["tool"] == "web_search" and "frame check open" in order["reason"]
    assert GAMES in opened


# Search: providers rate-limited, the planner repeats a short query --------------------------

@pytest.mark.asyncio
async def test_repeated_failed_short_search_takes_the_next_query(monkeypatch):
    queries = []

    def providers(http, query):
        async def run():
            queries.append(query)
            if query.lower() == "harlow 2010 paper title":
                raise ToolError("HTTP 202")
            return [{"url": "https://journal.example.org/harlow2010", "title": "Harlow 2010 moths", "excerpt": "x"}]
        yield "fake", run()

    monkeypatch.setattr(server, "providers", providers)
    monkeypatch.setattr(server, "_cache", {})
    monkeypatch.setattr(core, "RETRY_PAUSE", 0)

    async def enrich(*args):
        return None
    monkeypatch.setattr(server, "enrich", enrich)
    model, _ = approving(lambda data: decision("web_search", query="Harlow 2010 paper title"))
    trace = []
    q = "Where were the moth specimens described by Ostrov in Harlow's 2010 paper deposited? Give the city name."
    await core.solve(q, trace, llm=model)
    assert len(queries) >= 2 and queries[1].lower() != "harlow 2010 paper title"
    change = next(e for e in trace if e["action"] == "strategy_change")
    assert "next untried search query" in change["reason"]
