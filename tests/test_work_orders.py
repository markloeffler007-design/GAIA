"""Incomplete derivations name the next allowed action, and the graph runs it (after run 5).

Synthetic sites and names only. The verifier approves everything, so each result
depends on the code checks and the work orders.
"""

import json

import pytest

from gaia_agent import core, tools
from gaia_agent.checks import check_award, code_checks
from gaia_agent.errors import ToolError
from gaia_agent.frame import frame_question
from gaia_agent.tables import defunct_rows, line_groups
from webagent import server


def decision(tool="", answer="", citations=None, **args):
    return core.Decision(plan=["step"], missing=[], tool=tool, arguments_json=json.dumps(args) if tool else "",
                         answer=answer, citations=citations or [])


def web(monkeypatch, pages, hits=None):
    """Fake page reads and search hits; a page value of None fails like a blocked site."""
    opened = []

    async def read(url, entry):
        opened.append(url)
        if pages.get(url) is None:
            raise ToolError("HTTP 403")
        if isinstance(pages[url], tuple):
            text, links = pages[url]
            entry["links"] = links
            return text
        return pages[url]

    async def no_enrich(*args):
        return None

    def providers(http, query):
        async def found():
            for key, result in (hits or {}).items():
                if key.lower() in query.lower():
                    return result
            return []
        yield "fake", found()

    monkeypatch.setattr(tools, "read_text", read)
    monkeypatch.setattr(server, "_cache", {})
    monkeypatch.setattr(server, "enrich", no_enrich)
    monkeypatch.setattr(server, "providers", providers)
    return opened


def approving(plan):
    calls = []

    async def model(model, prompt, data, schema, **kw):
        calls.append(schema.__name__)
        if schema is core.Verdict:
            return schema(supported=True, complete=True, feedback="")
        if schema is core.ShortAnswer:
            return schema(answer="")
        return plan(data)
    return model, calls


# Code lookup after a ranked selection ---------------------------------------------------

RANK_Q = ("Which nation had the fewest athletes at the 1932 Winter Games? If there's a tie, return the first "
          "in alphabetical order. Give the IOC country code as your answer.")
GAMES = "https://en.wikipedia.org/wiki/1932_Winter_Games"
CODES = "https://example.org/ioc_codes"


@pytest.mark.asyncio
async def test_missing_code_is_looked_up_once_and_derived(monkeypatch):
    opened = web(monkeypatch, {
        GAMES: "## Participating nations\nSwitzerland (2)\nSweden (2)\nNorway (40)",
        CODES: "List of IOC country codes\n| IOC code | Nation |\n| --- | --- |\n| SUI | Switzerland |\n"
               "| SWE | Sweden |\n| NOR | Norway |",
    }, {"Sweden IOC": [dict(url=CODES, title="List of IOC country codes", excerpt="IOC codes")]})

    def plan(data):
        if not data["facts"]:
            return decision("open_source", url=GAMES)
        return decision(answer="SE", citations=[1])  # a guessed code is never needed

    model, calls = approving(plan)
    trace = []
    assert await core.solve(RANK_Q, trace, llm=model) == "SWE"
    assert opened == [GAMES, CODES]
    orders = [e for e in trace if e["action"] == "work_order"]
    assert [o["tool"] for o in orders] == ["web_search", "open_source"]
    assert calls.count("Decision") == 1


# Linked publication, blocked at the publisher -------------------------------------------

AWARD_Q = ("On May 2, 2021, an article by Ola Brenn was published in Sky Notes. It mentions a team that "
           "produced a paper about their observations, linked at the bottom of the article. Find this paper. "
           "Under what NASA award number was the work performed by R. T. Halden supported by?")
ARTICLE = "https://skynotes.example/articles/filaments"
DOI = "https://doi.org/10.9999/abc.2021.17"
PREPRINT = "https://arxiv.org/abs/2105.00001"
TITLE = "The Distribution of Radio Filaments near the Galactic Plane"
ACK = ("Acknowledgments\nR. T. Halden was supported by NASA under award number 80ABC21M0002. "
       "J. Moor was supported by NSF grant AST-12345.")


@pytest.mark.asyncio
async def test_blocked_paper_is_found_by_title_and_acknowledgments_are_read(monkeypatch):
    link = [{"url": DOI, "title": TITLE}]
    opened = web(monkeypatch, {
        ARTICLE: ("Sky Notes. Filaments near the center. Read the paper below.", link),
        DOI: None,
        PREPRINT: TITLE + "\nAbstract. We map filaments.\n" + ACK,
    }, {TITLE[:30]: [dict(url=PREPRINT, title=TITLE, excerpt="arXiv preprint")]})

    def plan(data):
        if not data["facts"]:
            return decision("open_source", url=ARTICLE)
        paper = [f for f in data["facts"] if "Acknowledgments" in f["text"]]
        if paper:
            return decision(answer="80ABC21M0002", citations=[paper[0]["id"]])
        return decision(answer="AST-12345", citations=[1])

    model, calls = approving(plan)
    trace = []
    assert await core.solve(AWARD_Q, trace, llm=model) == "80ABC21M0002"
    assert opened == [ARTICLE, DOI, PREPRINT]


def test_award_number_needs_funder_person_and_full_identifier():
    _, p = frame_question(AWARD_Q)
    paper = [dict(id=1, source="open_source", text=ACK, url=PREPRINT)]
    status = lambda a: check_award(p["award"], a, paper).status  # noqa: E731
    assert p["award"] == {"funder": "NASA", "kind": "award", "person": "R. T. Halden"}
    assert status("80ABC21M0002") == "supported"
    assert status("AST-12345") == "contradicted"  # another funder and person
    assert status("80ABC21M000") == "open"  # digits count
    assert status("12345") == "open"  # part of a hyphenated identifier


# Multi-line list entries and present-day country names -----------------------------------

PRIZE_Q = ("What is the first name of the only Lindqvist Prize recipient from the 20th Century (after 1975) "
           "whose nationality on record is a country that no longer exists?")
ALL = ("All Winners\n2001\nAna Ruiz\nSpain\n1994\nIgor Lenz\nGermany\n1988\nPetr Novák\nCzech Republic\n"
       "1981\nMara Holt\nUnited States\n1974\nOld Name\n")
RECORD = ("| Year | Recipient | Nationality |\n| --- | --- | --- |\n| 1994 | Igor Lenz | Germany |\n"
          "| 1988 | Petr Novák | Czechoslovakia |\n| 1981 | Mara Holt | United States |")


def test_year_name_country_lines_form_rows():
    rows = line_groups(ALL)[0]["rows"]
    assert rows[0] == ["2001", "Ana Ruiz", "Spain"] and rows[-1] == ["1974", "Old Name", ""]
    assert line_groups("Intro\n2001\nA long paragraph that is not a list entry at all, it keeps going on and on.") == []


def test_present_day_names_are_not_former_states():
    _, p = frame_question(PRIZE_Q)
    facts = [dict(id=1, source="open_source", text=ALL)]
    hits, checked = defunct_rows(facts, "nationality", p["defunct"]["period"])
    assert (hits, checked) == ([], 3)
    check = code_checks(PRIZE_Q, p, "Petr", facts, facts)[0]
    assert check.status == "open" and "present-day" in check.reason
    assert check.action == {"tool": "web_search", "arguments": {"query": "Lindqvist Prize winners nationality"}}
    record = facts + [dict(id=2, source="open_source", text=RECORD)]
    assert code_checks(PRIZE_Q, p, "Petr", record, record)[0].status == "supported"


@pytest.mark.asyncio
async def test_second_time_bound_source_is_searched_and_used(monkeypatch):
    site = "https://lindqvist.example/winners"
    wiki = "https://en.wikipedia.org/wiki/Lindqvist_Prize"
    opened = web(monkeypatch, {site: ALL, wiki: RECORD},
                 {"Lindqvist Prize winners": [dict(url=wiki, title="Lindqvist Prize - Wikipedia", excerpt="winners")]})

    def plan(data):
        if not data["facts"]:
            return decision("open_source", url=site)
        return decision(answer="Igor", citations=[1])

    model, calls = approving(plan)
    trace = []
    assert await core.solve(PRIZE_Q, trace, llm=model) == "Petr"
    assert opened == [site, wiki]


# Topic of a table row --------------------------------------------------------------------

NOM_Q = "Who nominated the only Featured Article on English Wikipedia about a lizard that was promoted in March 2011?"
LIST = "https://en.wikipedia.org/wiki/Wikipedia:Featured_articles_promoted_in_2011"
SPINO = "https://en.wikipedia.org/wiki/Spinodrax"


@pytest.mark.asyncio
async def test_open_topic_check_opens_the_rows_article(monkeypatch):
    opened = web(monkeypatch, {
        LIST: "## Promoted in March 2011\n| Article | Main page date | Nominator |\n| --- | --- | --- |\n"
              "| Velvet Harbor | May 1, 2013 | Quillon |\n| Spinodrax | June 2, 2014 | Tarrow Fen |",
        SPINO: "Spinodrax is a genus of extinct lizard from the Late Cretaceous.",
    })

    def plan(data):
        if not data["facts"]:
            return decision("open_source", url=LIST)
        return decision(answer="Tarrow Fen", citations=[f["id"] for f in data["facts"]])

    model, calls = approving(plan)
    trace = []
    assert await core.solve(NOM_Q, trace, llm=model) == "Tarrow Fen"
    assert opened == [LIST, SPINO]
    task = next(e for e in trace if e["action"] == "open_task")
    assert task["next_action"] == {"tool": "open_source", "arguments": {"url": SPINO}}
    assert any(e["action"] == "work_order" for e in trace)


# Spoken items: measures go, attributes stay -------------------------------------------------

from gaia_agent.phrases import spoken_items, strip_measure  # noqa: E402

MEMO = ("First, whisk together three eggs, a cup of whole milk and a pinch of smoked paprika. "
        "Then fold in two cups of finely chopped red onions. Bake it until golden.")
SOUP_Q = ("Please listen to the attached memo and list the ingredients, not any measurements, "
          "as a comma separated list. Please alphabetize the ingredients.")


@pytest.mark.parametrize("spoken,item", [
    ("two cups of finely chopped red onions", "finely chopped red onions"),
    ("a pinch of salt", "salt"),
    ("1/2 teaspoon pure almond extract", "pure almond extract"),
    ("3 large eggs", "large eggs"),
    ("salt, to taste", "salt"),
    ("freshly grated nutmeg", "freshly grated nutmeg"),
])
def test_measure_is_removed_attributes_stay(spoken, item):
    assert strip_measure(spoken) == item


def test_spoken_enumerations_are_items():
    assert spoken_items(MEMO) == ["eggs", "whole milk", "smoked paprika", "finely chopped red onions"]


def test_shortened_items_are_restored_from_the_source():
    _, p = frame_question(SOUP_Q)
    memo = [dict(id=1, source="transcribe_file", text=json.dumps({"hits": [{"text": MEMO}]}))]
    check = code_checks(SOUP_Q, p, "eggs, milk, paprika, red onions", memo, memo)[0]
    assert check.status == "contradicted"
    assert check.repair == "eggs, finely chopped red onions, smoked paprika, whole milk"
    assert code_checks(SOUP_Q, p, check.repair, memo, memo)[0].status == "supported"
    simple = SOUP_Q + " Just the ingredient names, please."
    assert code_checks(simple, frame_question(simple)[1], "eggs, milk", memo, memo)[0].status == "supported"


@pytest.mark.asyncio
async def test_audio_list_is_repaired_by_code_and_transcript_is_not_read_twice(tmp_path, monkeypatch):
    monkeypatch.setenv("GAIA_DATA", str(tmp_path))
    (tmp_path / "memo.mp3").write_bytes(b"ID3")
    monkeypatch.setattr(tools, "speech", lambda path, mtime: ("en", [{"start": 0.0, "end": 9.0, "text": MEMO}]))
    calls = []

    async def model(model, prompt, data, schema, **kw):
        calls.append(schema.__name__)
        if schema is core.Verdict:
            return schema(supported=True, complete=True, feedback="")
        if schema is core.ShortAnswer:
            return schema(answer="eggs, milk, paprika, red onions")
        if len(calls) == 1:
            return decision("transcribe_file", name="memo.mp3")  # already done automatically
        return decision(answer="eggs, milk, paprika, red onions", citations=[1])

    trace = []
    result = await core.solve(SOUP_Q, trace, name="memo.mp3", llm=model)
    assert result == "eggs, finely chopped red onions, smoked paprika, whole milk"
    assert sum(e["action"] == "tool" and e["tool"] == "transcribe_file" for e in trace) == 0
    assert any(e["action"] == "repair_answer" for e in trace)


def test_open_task_survives_context_trimming():
    from webagent.agent import prompt_content

    task = {"missing": "IOC code of Sweden", "next": "look up Sweden", "evidence": [1],
            "action": {"tool": "web_search", "arguments": {"query": "Sweden IOC country code"}}}
    data = {"question": "q", "facts": [{"id": i, "source": "open_source", "text": "x " * 4000} for i in range(8)],
            "open_task": task}
    content = json.loads(prompt_content("plan", data, 8192))
    assert content["open_task"] == task
    assert any(len(f["text"]) <= 300 for f in content["facts"])  # the facts were trimmed, not the task


# Adaptive repeat evaluation for video frames ---------------------------------------------------

from webagent import specialists  # noqa: E402


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", [0, 1, 2])
async def test_adaptive_votes_keep_the_result_with_fewer_calls(monkeypatch, tmp_path, seed):
    frames = []
    for i in range(30):
        path = tmp_path / f"{seed}_{i}"
        path.write_bytes(bytes([i]))
        frames.append(path)
    peak = 9 + 5 * seed
    monkeypatch.setattr(specialists, "video_file", lambda *a: frames[0])
    monkeypatch.setattr(specialists, "extract_video", lambda *a: frames)
    monkeypatch.setenv("GAIA_VIDEO_FRAMES", "10")
    monkeypatch.setenv("GAIA_VIDEO_VOTES", "3")

    async def run(adaptive):
        monkeypatch.setenv("GAIA_VIDEO_ADAPTIVE", "1" if adaptive else "0")
        calls = {}

        async def vision(model, prompt, data, schema, images):
            import base64

            frame = base64.b64decode(images[0])[0]
            calls[frame] = calls.get(frame, 0) + 1
            names = ["gentoo penguin"]
            if abs(frame - peak) <= 2:
                names.append("skua")
            if frame == peak:
                names.append("snow petrel")
                if calls[frame] == 1:
                    names.append("tern")  # a single noisy pass at the peak
            return schema(species=names)

        result = await specialists.sample_species("bird species", "id", "vision", [], vision, False)
        return result, sum(calls.values())

    control, control_calls = await run(False)
    adaptive, adaptive_calls = await run(True)
    assert max(adaptive["counts"]) == max(control["counts"]) == 3
    assert adaptive_calls < control_calls
    # Frames that could raise the maximum still get every pass.
    assert adaptive["frames"][adaptive["counts"].index(3)] == peak


def test_front_page_links_are_not_followed_as_the_paper():
    """A site's front page lists other stories; following its links led to unrelated papers."""
    from gaia_agent.checks import lookups

    _, p = frame_question(AWARD_Q)
    front = dict(id=1, source="open_source", url="https://skynotes.example/", text="Sky Notes. Latest stories.",
                 links=[{"url": "https://skynotes.example/articles/other-story", "title": "Other story"},
                        {"url": "https://arxiv.org/abs/2601.00001", "title": "Unrelated preprint"}])
    assert not [o for o in lookups(AWARD_Q, p, [front]) if o["tool"] == "open_source"]
    article = dict(front, url=ARTICLE, links=[{"url": DOI, "title": TITLE}])
    assert [o["arguments"]["url"] for o in lookups(AWARD_Q, p, [article])] == [DOI]
