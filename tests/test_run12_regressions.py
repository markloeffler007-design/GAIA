"""Run 12 (qwen3:4b + qwen2.5vl:3b, 16 of 20 released): regression tests per failure pattern.

Invented names, numbers, pages and wordings. No benchmark IDs, questions or known answers.
The model fakes approve everything unless a test says otherwise, so results depend on code.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from gaia_agent import core, fetching, resources
from gaia_agent.checks import (ConditionCheck, adjudicate, answer_link, check_count, check_leader, check_program,
                               code_checks, derive, numeric_noise, numeric_value, program_output, requested_name,
                               structured_quote, validate_quotes)
from gaia_agent.counting import checked_count
from gaia_agent.frame import frame_question
from gaia_agent.quotes import relocate
from gaia_agent.spans import locate
from tests.test_run11_requirements import LOG, NOM_Q, fact, make_video
from tests.test_work_orders import decision, web


def actions(trace, name):
    return [e for e in trace if e.get("action") == name]


def claim(fid, quote, condition="the value stands in the cited evidence", status="supported"):
    return ConditionCheck(condition=condition, status=status, fact_id=fid, quote=quote)


def verdict(*conditions):
    return SimpleNamespace(supported=True, complete=True, feedback="", conditions=list(conditions))


# 1. Short numeric evidence -----------------------------------------------------------------

COUNT_Q = "How many studio albums did Nora Vale release between 2001 and 2008 (included)?"
TOC = ("Nora Vale (born 1950) is a singer.\n## Contents\n1 Life\n2 Awards\n3 Death\n4 Discography\n"
       "4.1 Studio albums\n## Life\nShe was born in 1950 and won 13 prizes, 30 medals and 3.14 points in 2003.\n"
       "She died on 3 October 2009 (see p. 3).")
CALC = {"period": ["2001", "2008"], "rows": [["2003", "Middle Road"], ["2008", "Late One"], ["2008", "Late Two"]],
        "count": 3}


def counted_fact(i=2, calc=CALC, question=COUNT_Q):
    """A section read whose text missed the table, with the tool's structured count in front (run 12)."""
    f = fact(i, json.dumps(calc) + "\n4.1 Studio albums\n4.2 Live albums\n5 References",
             "https://en.wikipedia.org/w/index.php?oldid=101", args={"section": "4.1 Studio albums"})
    rc = checked_count(calc, question)
    if rc:
        f["row_count"] = rc
    return f


def program_fact(stdout, deterministic=True, i=2, reason=""):
    summary = dict(ran=True, deterministic=deterministic, runs=2, reason=reason, stdout=stdout)
    return dict(id=i, source="python_run", arguments={"name": "prog.py"}, text=json.dumps(summary),
                stdout=stdout, deterministic=deterministic, reason=reason)


@pytest.mark.parametrize("text,value", [("3", "3"), ("12", "12"), ("0", "0"), ("-4", "-4"), ("2.50", "2.50"),
                                        ('"7"', "7"), ("3 Death", None), ("13a", None), ("", None)])
def test_numeric_value_is_one_bare_number(text, value):
    assert numeric_value(text) == value


def test_structured_count_quotes_of_one_and_two_digits_and_zero():
    assert structured_quote("3", counted_fact(), "3")
    twelve = dict(CALC, rows=[[str(2001 + i % 8), f"Album {i}"] for i in range(12)], count=12)
    assert structured_quote("12", counted_fact(calc=twelve), "12")
    none = dict(CALC, rows=[], count=0)
    assert structured_quote("0", counted_fact(calc=none), "0")
    # The value must be the fact's own count and, for a numeric answer, the answer.
    assert not structured_quote("2", counted_fact(), "2")
    assert not structured_quote("3", counted_fact(), "4")


def test_program_output_values_negative_decimal_and_zero():
    assert program_output(program_fact("Working...\r\nPlease wait\r\n0\r\n")) == "0"
    assert program_output(program_fact("step 1\n-12.5\n")) == "-12.5"
    assert program_output(program_fact("total: 42\n")) == "42"
    assert structured_quote("-12.50", program_fact("-12.5\n"), "-12.5")  # same value, other notation
    # An earlier debug number is never the final output.
    assert program_output(program_fact("debug 17\ndone\n")) is None
    assert program_output(program_fact("7\n", deterministic=False)) is None


def test_short_numbers_are_never_found_inside_other_numbers_or_words():
    prose = fact(1, TOC)
    for quote in ("3", "0", "13"[1:]):
        assert locate(quote, prose["text"]) == -1  # the length rule for text quotes stays
    model = validate_quotes([claim(1, "3")], [prose], [prose], "3")
    assert model[0].status == "open"  # a bare number in running text is no structured value
    assert not structured_quote("0", fact(1, "The page lists 100 entries and 0.75 of them are old."), "0")


def test_short_text_quotes_stay_protected():
    page = fact(1, "Ann met Bo in Oslo.")
    out = validate_quotes([claim(1, "Bo"), claim(1, "in")], [page], [page], "Bo")
    assert [c.status for c in out] == ["open", "open"]
    # A one-digit quote is never moved to another fact either.
    assert relocate("3", 1, [page, counted_fact()], answer="3") is None


@pytest.mark.parametrize("value,text,noise", [
    ("3", "3 Death", True),
    ("3", "4.1 Studio albums", False),
    ("3", "She died on 3 October 2009.", True),
    ("3", "See p. 3 for details.", True),
    ("3", "She released 3 studio albums.", False),
    ("3", "3 albums appeared in 2009.", False),
])
def test_outline_page_and_date_numbers_are_noise(value, text, noise):
    assert numeric_noise(value, text) is noise or (noise is False and not numeric_noise(value, text))


def test_answer_link_ignores_outline_numbers_for_counts():
    _, p = frame_question(COUNT_Q)
    link = answer_link(COUNT_Q, "3", [fact(1, TOC)], p)
    assert link[0].status == "open"  # "3 Death", "3 October", "p. 3", 13, 30, 3.14, 2003 prove nothing
    stated = fact(1, TOC + "\nBetween 2001 and 2008 she released 3 studio albums.")
    assert answer_link(COUNT_Q, "3", [stated], p)[0].status == "supported"
    # Other questions keep the plain link check (a year or a page number may be the answer).
    assert answer_link("In which year was the prize given?", "2003", [fact(1, TOC)], {})[0].status == "supported"


def test_count_is_checked_against_its_rows_and_period():
    assert checked_count(CALC, COUNT_Q)["count"] == 3
    assert checked_count(dict(CALC, count=4), COUNT_Q) is None  # count differs from the rows
    assert checked_count(dict(CALC, period=["2000", "2009"]), COUNT_Q) is None  # other period
    assert checked_count(dict(CALC, rows=CALC["rows"] + [["1999", "Early"]], count=4), COUNT_Q) is None
    assert checked_count(dict(CALC, count=True), COUNT_Q) is None
    assert check_count(COUNT_Q, "3", [counted_fact()]).status == "supported"
    assert check_count(COUNT_Q, "4", [counted_fact()]).status == "contradicted"
    broken = counted_fact()
    broken["row_count"] = dict(broken["row_count"], count=5)
    assert check_count(COUNT_Q, "5", [broken]).status == "open"


def test_run12_album_count_verification_replay():
    """Task pattern 1: structured rows and count -> count check -> model quote "3" -> accepted."""
    _, p = frame_question(COUNT_Q)
    toc, counted = fact(1, TOC), counted_fact()
    checks = code_checks(COUNT_Q, p, "3", [toc, counted], [toc, counted])
    assert [c.status for c in checks] == ["supported"] and checks[0].fact_id == 2
    assert not any("Death" in c.quote for c in checks)
    ok, problems, model = adjudicate(verdict(claim(2, "3", "'3' stands in one sentence or row")), checks, [],
                                     [toc, counted], None, "3", opened=[toc, counted], repairs=[])
    assert ok and not problems and model[0].status == "supported"
    # A wrong count, or the quote under the wrong fact, stays blocked.
    wrong = code_checks(COUNT_Q, p, "4", [toc, counted], [toc, counted])
    assert any(c.status == "contradicted" for c in wrong)
    ok, problems, _ = adjudicate(verdict(claim(1, "3")), checks, [], [toc, counted], None, "3",
                                 opened=[toc, counted], repairs=[])
    assert not ok and problems


PROGRAM_Q = "What is the final numeric output from the attached Python code?"


def test_program_checks_need_a_successful_reproducible_run():
    assert check_program("0", [program_fact("Working...\n0\n")]).status == "supported"
    failed = program_fact("", deterministic=False, reason="exit 1: ZeroDivisionError")
    assert check_program("0", [failed]).status == "open"
    random = program_fact("0.42\n", deterministic=False, reason="outputs differ between runs")
    assert check_program("0.42", [random]).status == "open"
    assert check_program("17", [program_fact("debug 17\ndone\n")]).status == "open"
    assert check_program("5", [program_fact("Working...\n0\n")]).status == "contradicted"
    assert derive(PROGRAM_Q, {}, [program_fact("debug 17\ndone\n")]) is None
    assert derive(PROGRAM_Q, {}, [program_fact("Working...\n0\n")])["answer"] == "0"


def test_run12_program_output_zero_replay():
    """Task pattern 12: program run -> check_program -> model quote "0" -> accepted."""
    run = program_fact("Working...\r\nPlease wait patiently...\r\n0\r\n")
    checks = code_checks(PROGRAM_Q, {}, "0", [run], [run], "prog.py")
    assert [c.status for c in checks] == ["supported"]
    cond = "the program output was obtained by a bounded run of the attached code"
    ok, problems, _ = adjudicate(verdict(claim(2, "0", cond)), checks, [], [run], None, "0", opened=[run])
    assert ok and not problems
    # The same quote under another fact ID, or a different answer, is not accepted.
    other = fact(3, "Some notes.")
    ok, _, _ = adjudicate(verdict(claim(3, "0", cond)), checks, [], [run, other], None, "0", opened=[run, other])
    assert not ok
    bad = code_checks(PROGRAM_Q, {}, "1", [run], [run], "prog.py")
    ok, problems, _ = adjudicate(verdict(claim(2, "0", cond)), bad, [], [run], None, "1", opened=[run])
    assert not ok and any(c.status == "contradicted" for c in problems)


def test_settled_needs_a_code_proof_of_the_same_fact():
    """A supported code check on one fact never settles an open model claim about another fact."""
    a = fact(1, "The survey counted 45 herons.")
    b = fact(2, "Nothing about herons.")
    checks = [SimpleNamespace(status="supported", fact_id=1, condition="x", quote="", source="code", code="")]
    doubt = claim(2, "45 herons", status="open")
    ok, problems, _ = adjudicate(verdict(doubt), checks, [], [a, b], None, "45", opened=[a, b])
    assert not ok and problems
    settled = claim(1, "counted 45 herons", status="open")
    ok, problems, _ = adjudicate(verdict(settled), checks, [], [a, b], None, "45", opened=[a, b])
    assert ok


@pytest.mark.asyncio
async def test_graph_accepts_a_tool_count_with_a_short_quote(monkeypatch):
    page = ("Nora Vale (born 1950) is a singer.\n## Contents\n1 Life\n2 Death\n3 Discography\n3.1 Studio albums\n"
            "## Life\nShe sang.\n## Death\nShe died in 2009.\n## Discography\n### Studio albums\n| Year | Album |\n"
            "| --- | --- |\n| 1998 | Early |\n| 2003 | Middle Road |\n| 2008 | Late One |\n| 2008 | Late Two |\n"
            "### Live albums\n| 2010 | Live |\n")
    url = "https://en.wikipedia.org/wiki/Nora_Vale"
    web(monkeypatch, {url: page})
    calls = []

    async def model(name, prompt, data, schema, **kw):
        calls.append(schema.__name__)
        if schema is core.Verdict:
            fid = data["evidence"][-1]["id"]
            return schema(supported=True, complete=True, feedback="", conditions=[claim(fid, data["answer"])])
        if schema is core.ShortAnswer:
            return schema(answer="")
        if not data["facts"]:
            return decision("open_source", url=url, section="3.1 Studio albums")
        return decision(answer="3", citations=[data["facts"][-1]["id"]])

    trace = []
    assert await core.solve(COUNT_Q, trace, llm=model) == "3"
    assert not actions(trace, "repeat_rejection")


@pytest.mark.asyncio
async def test_graph_accepts_program_output_zero(tmp_path, monkeypatch):
    monkeypatch.setenv("GAIA_DATA", str(tmp_path))
    (tmp_path / "prog.py").write_text("print('Working...')\nprint('Please wait')\nprint(3 - 3)\n")

    async def model(name, prompt, data, schema, **kw):
        if schema is core.Verdict:
            run = next(f["id"] for f in data["evidence"] if f["source"] == "python_run")
            return schema(supported=True, complete=True, feedback="", conditions=[claim(run, "0")])
        return decision(answer="0", citations=[2])

    trace = []
    assert await core.solve(PROGRAM_Q, trace, name="prog.py", llm=model) == "0"
    assert not actions(trace, "repeat_rejection")


# 2. Requested name part ---------------------------------------------------------------------

@pytest.mark.parametrize("question,answer,shown", [
    ("Whom did she play? Give only the first name.", "Wanda Kowal", "Wanda"),
    ("Whom did she play? Give only the last name.", "Wanda Kowal", "Kowal"),
    ("Who wrote it? Give the surname.", "Dr. Ilse Moran", "Moran"),
    ("Whom did she play? Give the full name.", "Wanda Kowal", "Wanda Kowal"),
    ("Whom did she play? Give only the first name.", "Wanda", "Wanda"),
    ("Whom did she play?", "Wanda Kowal", "Wanda Kowal"),
    ("Whom did she play? Give only the first name.", "Jean-Luc Øberg", "Jean-Luc"),
    ("Whom did she play? Give only the last name.", "Zoë Müller-Ławska", "Müller-Ławska"),
    ("Give the first name and the last name.", "Wanda Kowal", "Wanda Kowal"),
    ("Give only the first name.", "Ludwig van Beethoven", "Ludwig van Beethoven"),  # particle: unchanged
    ("Give their last names only.", "Yoshi, Ueda", "Yoshi, Ueda"),
])
def test_requested_name_part(question, answer, shown):
    assert requested_name(question, answer) == shown


@pytest.mark.asyncio
async def test_verified_role_is_given_as_the_asked_first_name(monkeypatch):
    """Task pattern 11: actor -> role -> citation repair -> first name of the verified role."""
    from tests.test_run10_requirements import CAST_PAGE, CAST_URL, CHAIN_Q, FILM_PAGE, FILM_URL
    opened = web(monkeypatch, {CAST_URL: CAST_PAGE, FILM_URL: FILM_PAGE})

    def plan(data):
        ids = [f["id"] for f in data["facts"]]
        if not ids:
            return decision("open_source", url=CAST_URL)
        if len(ids) == 1:
            return decision("open_source", url=FILM_URL)
        return decision(answer="Miklós Varga", citations=[2])  # full role name, filmography only

    async def model(name, prompt, data, schema, **kw):
        if schema is core.Verdict:
            return schema(supported=True, complete=True, feedback="")
        if schema is core.ShortAnswer:
            return schema(answer="")
        return plan(data)

    trace = []
    assert await core.solve(CHAIN_Q, trace, llm=model) == "Miklós"
    assert opened == [CAST_URL, FILM_URL]
    assert actions(trace, "repair_citations")
    shown = actions(trace, "answer_format")[0]
    assert shown["verified"] == "Miklós Varga" and shown["answer"] == "Miklós"


@pytest.mark.asyncio
async def test_actor_is_not_given_as_the_role(monkeypatch):
    from tests.test_run10_requirements import CAST_PAGE, CAST_URL, CHAIN_Q, FILM_PAGE, FILM_URL
    web(monkeypatch, {CAST_URL: CAST_PAGE, FILM_URL: FILM_PAGE})

    async def model(name, prompt, data, schema, **kw):
        if schema is core.Verdict:
            return schema(supported=True, complete=True, feedback="")
        if schema is core.ShortAnswer:
            return schema(answer="Károly Fenyvesi")
        ids = [f["id"] for f in data["facts"]]
        if len(ids) < 2:
            return decision("open_source", url=[CAST_URL, FILM_URL][len(ids)])
        return decision(answer="Károly Fenyvesi", citations=[1, 2])

    trace = []
    assert await core.solve(CHAIN_Q, trace, llm=model) == ""


def test_nominator_is_still_told_apart_from_the_promoter():
    """Task pattern 5 stays: the nominator is derived, the promoter is contradicted."""
    _, p = frame_question(NOM_Q)
    assert derive(NOM_Q, p, [fact(2, LOG)])["answer"] == "Lumen"
    assert code_checks(NOM_Q, p, "Rhea Holt", [fact(2, LOG)], [fact(2, LOG)])[0].status == "contradicted"
    assert requested_name(NOM_Q, "Rhea Holt") == "Rhea Holt"


# 3. Table replay (run 11 header form) ------------------------------------------------------

STATS = """# Player
| PLAYER PLAYER | TEAM TEAM | G G | caret-up caret-down AB caret-up caret-down AB | IBB IBB | BB BB | HR HR |
| --- | --- | --- | --- | --- | --- | --- |
| 1 Ada A Pell Pell 1B 1 | OWL | 150 | 601 | 9 | 44 | 12 |
| 2 Ben B Ruck Ruck C 2 | OWL | 140 | 522 | 2 | 71 | 30 |
| 3 Cal C Dorn Dorn LF 3 | OWL | 145 | 515 | 1 | 72 | 9 |
| 4 Dov D Esk Esk SS 4 | OWL | 101 | 330 | 14 | 20 | 2 |
| Totals | OWL | 162 | 5600 | 40 | 560 | 150 |"""
STATS_Q = "How many at bats did the Owl with the most walks in the 1985 regular season have that same season?"


def test_stat_table_header_bb_ab_and_same_row():
    _, p = frame_question(STATS_Q)
    page = fact(6, STATS, "https://stats.example.org/owls/1985", args={"tables_only": True})
    found = derive(STATS_Q, p, [page])
    assert found["answer"] == "515" and found["detail"]["metric_column"] == "BB"
    assert found["detail"]["target_column"] == "AB" and found["detail"]["metric_value"] == "72"
    assert check_leader(p["leader"], "515", [page], [page]).status == "supported"
    assert check_leader(p["leader"], "522", [page], [page]).status == "contradicted"  # the runner-up
    tie = fact(6, STATS.replace("| 72 |", "| 71 |"), "https://stats.example.org/owls/1985")
    assert derive(STATS_Q, p, [tie]) is None  # a tie gives no single row


# 4. Sources: subject relevance, paused URLs, dry section jumps -------------------------------

def test_search_noise_without_the_subject_is_not_a_lead():
    q = "How many at bats did the Owl with the most walks in the 1985 regular season have that same season?"
    search = dict(id=11, source="web_search",
                  arguments={"query": "Owl 1985 specific table data lists each player's walks regular season"})
    leads = {"11": {"https://wiki.example/Glossary_of_ball_terms": "Glossary of ball terms An alphabetical list "
                    "of terms, with examples for many entries.",
                    "https://wiki.example/Ball_game": "Ball game A sport played by two teams of nine players each.",
                    "https://wiki.example/List_of_sketch_parodies": "List of sketch parodies Many parodies."}}
    assert core.relevant_leads(search, leads, q) == []
    leads["11"]["https://stats.example.org/owls/1985"] = "1985 Owls statistics"
    assert core.relevant_leads(search, leads, q) == ["https://stats.example.org/owls/1985"]


@pytest.mark.asyncio
async def test_paused_source_is_replaced_before_a_request(monkeypatch):
    q = "How many at bats did the Owl with the most walks in the 1985 regular season have that same season?"
    blocked, good = "https://refs.example.com/owls/1985.html", "https://stats.example.org/owls/1985"
    opened = web(monkeypatch, {blocked: None, good: STATS},
                 {"owl 1985": [dict(url=blocked, title="1985 Owls Statistics", excerpt="Owls 1985 stats"),
                               dict(url=good, title="Owls 1985 batting", excerpt="Owl 1985 walks")]})

    def plan(data):
        if not data["facts"]:
            return decision("web_search", query="owl 1985 walks at bats")
        return decision("open_source", url=blocked)  # the planner insists on the refused page

    async def model(name, prompt, data, schema, **kw):
        if schema is core.Verdict:
            return schema(supported=True, complete=True, feedback="")
        if schema is core.ShortAnswer:
            return schema(answer="")
        return plan(data)

    fetching.STATS.fail(blocked, "forbidden", 403, "HTTP 403 from refs.example.com")
    trace = []
    assert await core.solve(q, trace, llm=model) == "515"
    assert blocked not in opened and good in opened
    assert not [e for e in trace if e.get("error_type") == "SourcePaused"]


def test_section_jumps_stop_after_two_reads_without_the_columns():
    want = core.section_wants("walks", "Owl", "1985 regular season", "at bats")
    url = "https://wiki.example/1985_Owls_season"
    reads = {}
    facts = []
    for i, off in enumerate((100, 200)):
        reads["section:" + core.state_key("open_source", {"url": url, "offset": off})] = 1
        facts.append(fact(i + 2, "### Regular season\n| Date | Opponent | Score |\n| --- | --- | --- |\n| 1 | A | 2-1 |",
                          url, args={"offset": off}))
    assert core.dry_section_jumps(facts, url, reads, want) == 2
    with_table = fact(4, STATS, url, args={"offset": 300})
    reads["section:" + core.state_key("open_source", {"url": url, "offset": 300})] = 1
    assert core.dry_section_jumps([with_table], url, reads, want) == 0
    assert core.shows_columns(STATS, want)


# 5. Repetition and the final compose ----------------------------------------------------------

@pytest.mark.asyncio
async def test_second_identical_resubmission_ends_the_loop(monkeypatch):
    monkeypatch.setattr(core, "derive", lambda *a, **k: None)
    web(monkeypatch, {"https://example.org/log": LOG})
    calls = []

    async def model(name, prompt, data, schema, **kw):
        calls.append(schema.__name__)
        if schema is core.Verdict:
            return schema(supported=True, complete=True, feedback="")
        if schema is core.ShortAnswer:
            return schema(answer="Rhea Holt")
        if not data["facts"]:
            return decision("open_source", url="https://example.org/log")
        return decision(answer="Rhea Holt", citations=[1])

    trace = []
    assert await core.solve(NOM_Q, trace, llm=model) == ""
    assert len(actions(trace, "repeat_rejection")) == 2
    assert actions(trace, "stop")[0]["reason"] == "no_progress"
    # No new evidence since the rejection: the final compose is not asked again.
    assert actions(trace, "compose_skipped") and "ShortAnswer" not in calls
    assert actions(trace, "draft")[-1]["answer"] == "Rhea Holt"


def test_new_uncited_evidence_does_not_release_a_rejected_answer():
    from gaia_agent.failures import fingerprint, seen_content
    page = fact(1, "Rhea Holt promoted it.")
    rejected = core.remember_rejection({}, "Rhea Holt", 1, [1], "promoter", "WRONG_ROLE", fingerprint([page]))
    assert seen_content(rejected, "Rhea Holt", fingerprint([page]))  # irrelevant new facts change nothing
    assert not seen_content(rejected, "Rhea Holt", fingerprint([page, fact(2, "Lumen nominated it.")]))
    state = {"rejected": rejected, "facts": [page]}
    assert core.stale_rejection(state)
    assert not core.stale_rejection(dict(state, facts=[page, fact(2, "More.")]))
    cite_only = core.remember_rejection({}, "Lumen", 1, [1], "cite 2", "MISSING_CITATION")
    assert not core.stale_rejection({"rejected": cite_only, "facts": [page]})


# 6. Video download diagnosis ---------------------------------------------------------------

RAW = ("\x1b[0;31mERROR:\x1b[0m \r[download] Got error: (<HTTPSConnection(host='rr1---sn-x.googlevideo.com', "
       "port=443) at 0x1f11a951310>, 'Connection to rr1---sn-x.googlevideo.com timed out. (connect timeout=15)') "
       "https://rr1---sn-x.googlevideo.com/videoplayback?expire=1&sig=SECRET&ip=1.2.3.4&key=yt8")


@pytest.mark.parametrize("text,cause", [
    (RAW, "timeout"),
    ("HTTP Error 503: Service Unavailable", "http_5xx"),
    ("HTTP Error 403: Forbidden", "access"),
    ("Sign in to confirm you're not a bot", "access"),
    ("[Errno 11001] getaddrinfo failed", "dns"),
    ("Connection reset by peer", "connection"),
    ("HTTP Error 404: Not Found", "http_404"),
    ("something odd", "other"),
])
def test_download_causes(text, cause):
    assert resources.download_cause(resources.clean_error(text)) == cause


def test_download_error_text_is_complete_and_clean():
    text = resources.clean_error(RAW)
    assert "\x1b" not in text and "\r" not in text and " at 0x" not in text
    assert "SECRET" not in text and "1.2.3.4" not in text and "yt8" not in text
    assert "timed out" in text and "googlevideo.com" in text and "connect timeout=15" in text


def raising(message, log):
    def downloader(url, folder):
        log.append(url)
        raise RuntimeError(message)
    return downloader


def test_temporary_failure_is_retried_once_then_succeeds(tmp_path, monkeypatch):
    monkeypatch.setenv("GAIA_DATA", str(tmp_path))
    source = make_video(tmp_path / "source.mp4")
    calls, waits = [], []

    def flaky(url, folder):
        calls.append(url)
        if len(calls) == 1:
            raise RuntimeError(RAW)
        target = Path(folder) / "clip.mp4"
        target.write_bytes(source.read_bytes())
        return target

    stored = resources.download_video("abcdefghijk", flaky, sleep=waits.append)
    assert stored == tmp_path / "abcdefghijk.mp4" and len(calls) == 2 and len(waits) == 1
    # Cached: a valid local file is used without a download.
    assert resources.ensure_video("abcdefghijk", download=True, downloader=raising("x", calls)) == stored
    assert len(calls) == 2


def test_lasting_and_access_failures_are_reported_with_their_cause(tmp_path, monkeypatch):
    monkeypatch.setenv("GAIA_DATA", str(tmp_path))
    calls, waits = [], []
    with pytest.raises(resources.MissingResource) as lasting:
        resources.download_video("abcdefghijk", raising(RAW, calls), sleep=waits.append)
    assert lasting.value.cause == "timeout" and lasting.value.attempts == 2 and len(calls) == 2
    assert "timed out" in str(lasting.value) and "SECRET" not in str(lasting.value)
    calls.clear()
    with pytest.raises(resources.MissingResource) as access:
        resources.download_video("abcdefghijk", raising("HTTP Error 403: Forbidden", calls), sleep=waits.append)
    assert access.value.cause == "access" and access.value.attempts == 1 and len(calls) == 1
    assert not (tmp_path / "abcdefghijk.mp4").exists()


def test_broken_download_never_replaces_a_valid_video(tmp_path, monkeypatch):
    monkeypatch.setenv("GAIA_DATA", str(tmp_path))
    good = make_video(tmp_path / "abcdefghijk.mp4")
    before = good.read_bytes()

    def broken(url, folder):
        target = Path(folder) / "clip.mp4"
        target.write_bytes(b"\x00" * 4096)
        return target

    with pytest.raises(resources.MissingResource) as invalid:
        resources.download_video("abcdefghijk", broken, sleep=lambda s: None)
    assert invalid.value.cause == "invalid_file" and good.read_bytes() == before


def test_disabled_download_never_downloads(tmp_path, monkeypatch):
    monkeypatch.setenv("GAIA_DATA", str(tmp_path))
    monkeypatch.delenv("GAIA_VIDEO_DOWNLOAD", raising=False)
    calls = []
    with pytest.raises(resources.MissingResource):
        resources.ensure_video("abcdefghijk", downloader=raising("x", calls))
    assert calls == []
