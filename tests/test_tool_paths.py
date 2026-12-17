"""Synthetic tests for evidence windows, lists, tables, sheets, audio, programs and video."""

import json
from decimal import Decimal

import pytest

from gaia_agent import core, tools
from gaia_agent.checks import code_checks, derive
from gaia_agent.classify import ItemVote, ItemVotes, classify
from gaia_agent.frame import frame_question
from gaia_agent.sandbox import analyze
from gaia_agent.spans import spoken_numbers, windows
from gaia_agent.tables import commutativity
from gaia_agent.validation import validate_answer
from webagent import specialists
from webagent.agent import prompt_content, usage_log


def decision(tool="", answer="", citations=None, **args):
    return core.Decision(plan=[], missing=[], tool=tool, arguments_json=json.dumps(args),
                         answer=answer, citations=citations or [])


def approving(answer_for_short=""):
    async def model(model, prompt, data, schema, **kw):
        if schema is core.Verdict:
            return schema(supported=True, complete=True, feedback="")
        if schema is core.ShortAnswer:
            return schema(answer=answer_for_short)
        if schema is core.Decision:
            return decision("calculate", expression="")
        raise AssertionError(schema)
    return model


# Evidence windows -------------------------------------------------------------------

def test_late_passage_survives_compaction_and_trim():
    filler = "Exercise text about measurement and units. " * 75
    key = "Around 1902, a horse doctor in northern Italy named Bellini sold a tonic."
    page = filler[:3309] + key + " " + filler
    meta = '{ "author": "Rhea Sand" } Anonymous User 2 false\n'
    shown = windows(meta + page, {"veterinarian": 2, "horse": 2, "doctor": 2, "bellini": 1}, 1350)
    assert key in shown and len(shown) <= 1400
    # Each window names its absolute start in the opened text.
    import re
    text = meta + page
    for m in re.finditer(r"\[@(\d+)\] ([^\n]+)", shown):
        assert text[int(m[1]):].startswith(m[2])
    # Ten such facts fit the payload without a later context_trim.
    trace = []
    token = usage_log.set(trace)
    try:
        prompt_content("verify", {"question": "q", "evidence": [
            {"id": i, "source": "open_source", "text": shown} for i in range(10)]})
    finally:
        usage_log.reset(token)
    assert not any(e["action"] == "context_trim" for e in trace)


def test_overlapping_reads_are_deduplicated():
    block = "Alpha line one. The answer is Quorra here. Closing line.\n"
    shown = windows(block * 40, {"quorra": 3}, 600)
    assert shown.count("Quorra") == 1


def test_table_rows_keep_their_header():
    table = "| Year | Winner |\n| --- | --- |\n" + "".join(f"| {1900 + i} | Name{i} |\n" for i in range(200))
    shown = windows(table, {"2050": 3}, 300)
    assert "| Year | Winner |" in shown and "| 2050 | Name150 |" in shown


# Validation transforms --------------------------------------------------------------

def test_documented_transforms_only():
    fact = [{"id": 1, "source": "open_source", "text": "Specimens are kept in St. Petersburg (ZISP)."}]
    q = "Where were they deposited? Just give me the city name without abbreviations."
    assert validate_answer(q, "Saint Petersburg", [1], fact) == "Saint Petersburg"
    with pytest.raises(ValueError):
        validate_answer(q, "Saint Louis", [1], fact)
    with pytest.raises(ValueError):  # "St." is not a global replacement for other words
        validate_answer("Which street?", "Street Petersburg", [1], fact)
    sheet = [{"id": 1, "source": "sheet_total", "text": '{"total": "47750"}'}]
    assert validate_answer("Total in USD with two decimal places?", "47750.00", [1], sheet) == "47750.00"
    with pytest.raises(ValueError):
        validate_answer("Total in USD with two decimal places?", "47751.00", [1], sheet)


def test_spoken_numbers_and_sentence_bounds():
    text = "Read pages one hundred thirty two and two hundred five. Skip page ninety."
    assert spoken_numbers(text) == "Read pages 132 and 205. Skip page 90."


# Operation tables -------------------------------------------------------------------

TABLE_Q = """Given this table defining # on the set T = {p, q, r, s}

|#|p|q|r|s|
|---|---|---|---|---|
|p|p|q|r|s|
|q|q|r|s|p|
|r|r|p|p|s|
|s|s|p|q|r|

provide the subset of T involved in any possible counter-examples that prove # is not commutative. Provide your answer as a comma separated list of the elements in the set in alphabetical order."""


def test_commutativity_checks_every_pair_both_ways():
    result = commutativity(TABLE_Q)
    assert result["pairs_checked"] == 6
    assert result["involved"] == ["q", "r", "s"]


@pytest.mark.asyncio
async def test_operation_table_answer_is_derived_in_code():
    trace = []
    assert await core.solve(TABLE_Q, trace, llm=approving()) == "q, r, s"
    assert any(e["action"] == "derive" and e["method"] == "operation_table" for e in trace)


# Ranking with tie rule and code lookup ----------------------------------------------

RANK_Q = ("Which nation had the fewest athletes at the 1932 Winter Games? If there's a tie, return "
          "the first in alphabetical order. Give the IOC country code as your answer.")
NATIONS = "## Participating nations\nNorway (40)\nFiji (1)\nAndorra (1)\nCanada (12)"
CODES = "| IOC code | Nation |\n| --- | --- |\n| AND | Andorra |\n| FIJ | Fiji |\n| NOR | Norway |"


def test_rank_filter_extreme_tie_then_code():
    facts = [dict(id=1, source="open_source", text=NATIONS), dict(id=2, source="open_source", text=CODES)]
    _, p = frame_question(RANK_Q)
    status = lambda a: [c.status for c in code_checks(RANK_Q, p, a, facts, facts)]  # noqa: E731
    assert status("AND")[0] == "supported"
    assert status("FIJ")[0] == "contradicted"
    assert status("Andorra")[0] == "contradicted"  # intermediate result
    only_list = [facts[0]]
    assert [c.status for c in code_checks(RANK_Q, p, "AND", only_list, only_list)][0] == "open"


def test_code_comes_from_the_requested_system_and_country_order():
    nations = "## Participating nations\nSwitzerland (2)\nSweden (2)\nNorway (40)"
    systems = ("| Nation | ISO code | IOC code |\n| --- | --- | --- |\n| Sweden | SE | SWE |\n"
               "| Switzerland | CH | SUI |\n| Norway | NO | NOR |")
    facts = [dict(id=1, source="open_source", text=nations), dict(id=2, source="open_source", text=systems)]
    _, p = frame_question(RANK_Q)
    # Ties go by country name (Sweden < Switzerland), although SUI < SWE.
    assert derive(RANK_Q, p, facts)["answer"] == "SWE"
    assert code_checks(RANK_Q, p, "SUI", facts, facts)[0].status == "contradicted"
    # A list without the requested system gives no code: the next action looks it up.
    iso_only = [facts[0], dict(id=2, source="open_source", text=systems.replace("IOC code", "FIFA name"))]
    check = code_checks(RANK_Q, p, "SE", iso_only, iso_only)[0]
    assert check.status == "open" and check.action == {
        "tool": "web_search", "arguments": {"query": "Sweden IOC country code"}}
    assert "tie with Switzerland" in check.reason


# Lists ------------------------------------------------------------------------------

LIST_Q = ("My aunt is a strict mycologist. Here's the list I have so far:\n\napples, button mushrooms, "
          "carrots, chanterelles, oat flakes, truffles\n\nPlease give me only the fungi, alphabetized, "
          "as a comma separated list.")


def votes(decide):
    """Fake small-model classifier: decide(label) -> include/exclude/open, per local ID."""
    def answer(data):
        return ItemVotes(decisions=[ItemVote(id=x["id"], decision=decide(x["label"]), reason="category")
                                    for x in data["items"]])
    return answer


FUNGI = {"button mushrooms", "chanterelles", "truffles"}


@pytest.mark.asyncio
@pytest.mark.parametrize("open_item,expected", [(False, "button mushrooms, chanterelles, truffles"), (True, "")])
async def test_list_items_are_decided_one_by_one(open_item, expected):
    items = ["apples", "button mushrooms", "carrots", "chanterelles", "oat flakes", "truffles"]
    calls = []

    async def model(model, prompt, data, schema, **kw):
        calls.append(schema.__name__)
        if schema is core.Verdict:
            return schema(supported=True, complete=True, feedback="")
        if schema is ItemVotes:
            return votes(lambda x: "open" if open_item and x == "truffles"
                         else ("include" if x in FUNGI else "exclude"))(data)
        raise AssertionError("no planner call for a list held by the question")

    trace = []
    assert await core.solve(LIST_Q, trace, llm=model) == expected
    decisions = next(e for e in trace if e["action"] == "list_decisions")["items"]
    assert [d["item"] for d in decisions] == items
    # The classification is not repeated in the final draft step.
    assert calls.count("ItemVotes") == 1


@pytest.mark.asyncio
async def test_invented_ids_and_labels_never_enter_the_answer():
    async def model(model, prompt, data, schema, **kw):
        if schema is core.Verdict:
            return schema(supported=True, complete=True, feedback="")
        if schema is ItemVotes:
            # The model retypes a label and invents an ID; only known IDs count.
            return ItemVotes(decisions=[ItemVote(id="i99", decision="include", reason="morels"),
                                        *[ItemVote(id=x["id"], decision="include" if x["label"] in FUNGI
                                                   else "exclude", reason="r") for x in data["items"][:-1]]])
        raise AssertionError(schema)

    trace = []
    assert await core.solve(LIST_Q, trace, llm=model) == ""  # last item stays open after one re-ask
    assert any(e["action"] == "classify" and e["open"] == 1 for e in trace)


@pytest.mark.asyncio
async def test_truncated_group_is_halved_not_regenerated():
    labels = [f"item{i}" for i in range(19)]
    sizes = []

    async def infer(role, prompt, data, schema):
        sizes.append(len(data["items"]))
        if len(data["items"]) > 3:
            raise ValueError("Unvollständige Modellantwort")
        return votes(lambda x: "include" if int(x[4:]) % 2 else "exclude")(data)

    trace = []
    rows = await classify(infer, "q", labels, "odd", trace)
    assert [r["item"] for r in rows] == labels and all(r["decision"] != "open" for r in rows)
    assert sizes[:2] == [6, 3] and max(sizes[1:]) <= 6
    errors = [e for e in trace if e["action"] == "classify_error"]
    assert errors and all(set(e) == {"action", "kind", "size", "reason", "error"} for e in errors)
    assert errors[0]["reason"] == "length"


# Spreadsheets -----------------------------------------------------------------------

def workbook(tmp_path, columns, rows, total=True):
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    ws = book.active
    ws.title = "Sales"
    ws.append(columns)
    for row in rows:
        ws.append(row)
    if total:
        ws.append(["Total"] + [None] * (len(columns) - 1))
    book.save(tmp_path / "sales.xlsx")
    return "sales.xlsx"


def test_sheet_total_by_column_names(tmp_path, monkeypatch):
    monkeypatch.setenv("GAIA_DATA", str(tmp_path))
    rows = [[f"Shop {i}", 100 + i, 7, 55.5, 7] for i in range(100)]  # 5 x 101 cells > one block
    rows[3][1] = None  # missing cell
    name = workbook(tmp_path, ["Location", "Wraps", "Juice", "Nachos", "Tea"], rows)
    profile = tools.sheet_profile(name)
    assert profile["complete"] and profile["row_count"] == 100 and profile["total_rows"] == [102]
    result = tools.sheet_total(name, exclude=["Juice", "Tea"])
    expected = sum(Decimal(100 + i) for i in range(100) if i != 3) + Decimal("55.5") * 100
    assert result["total"] == str(expected) and result["total_2dp"] == f"{expected:.2f}"
    assert result["excluded"] == ["Location", "Juice", "Tea"]
    wraps = next(c for c in result["columns"] if c["name"] == "Wraps")
    assert wraps["summands"] == 99 and wraps["missing"] == 1
    # Identical values in different cells are all counted.
    tea = tools.sheet_total(name, columns=["Tea"])
    assert tea["total"] == "700"
    with pytest.raises(ValueError):
        tools.sheet_total(name, columns=["Soda"])


def test_sheet_total_independent_of_column_order(tmp_path, monkeypatch):
    monkeypatch.setenv("GAIA_DATA", str(tmp_path))
    name = workbook(tmp_path, ["Tea", "Location", "Wraps"], [[1, "A", 2], [3, "B", 4]], total=False)
    assert tools.sheet_total(name, columns=["Wraps"])["total"] == "6"


@pytest.mark.asyncio
async def test_long_number_lists_are_refused_in_calculate(tmp_path, monkeypatch):
    monkeypatch.setenv("GAIA_DATA", str(tmp_path))
    name = workbook(tmp_path, ["Location", "Wraps", "Juice"], [["A", 1, 2], ["B", 3, 4]])
    expression = " + ".join(str(i) for i in range(20))

    async def model(model, prompt, data, schema, **kw):
        if schema is core.Verdict:
            return schema(supported=True, complete=True, feedback="")
        if schema is core.ShortAnswer:
            return schema(answer="")
        if not any(f["source"] == "sheet_total" for f in data["facts"]):
            if any("number lists" in str(data.get("feedback")) for _ in [0]):
                return decision("sheet_total", name=name, exclude=["Juice"])
            return decision("calculate", expression=expression)
        total = next(f for f in data["facts"] if f["source"] == "sheet_total")
        return decision(answer="4.00", citations=[total["id"]])

    trace = []
    q = "The attached file lists sales. What were the total sales from food (not drinks)? Express in USD with two decimal places."
    assert await core.solve(q, trace, name=name, llm=model) == "4.00"
    assert any("number lists" in str(e.get("detail")) for e in trace if e["action"] == "tool")
    assert any(e["action"] == "sheet_profile" for e in trace)


# Audio ------------------------------------------------------------------------------

def segments(*texts):
    return [{"start": float(i), "end": float(i + 1), "text": t} for i, t in enumerate(texts)]


@pytest.mark.asyncio
async def test_tool_name_json_is_split_and_transcript_starts_unfiltered(tmp_path, monkeypatch):
    monkeypatch.setenv("GAIA_DATA", str(tmp_path))
    (tmp_path / "memo.mp3").write_bytes(b"ID3")
    rows = segments("For the crust, mix flour and butter.",
                    "For the filling, combine two cups of ripe blueberries, a pinch of salt",
                    "and three tablespoons of honey.", "Bake for forty minutes.")
    monkeypatch.setattr(tools, "speech", lambda path, mtime: ("en", rows))
    calls = []

    async def model(model, prompt, data, schema, **kw):
        if schema is core.Verdict:
            return schema(supported=True, complete=True, feedback="")
        calls.append(data["facts"])
        if len(calls) == 1:
            # Tool name and arguments in the wrong fields, file name guessed by the model.
            return core.Decision(plan=["read the memo"], missing=[], answer="", citations=[],
                                 tool='{"name": "transcribe_file", "needle": "crumble", "offset": 0}',
                                 arguments_json='{"name": "Blueberry tart.mp3", "needle": "crumble", "offset": 0}')
        return decision(answer="honey, ripe blueberries, salt", citations=[1])

    trace = []
    q = ("Please listen to the attached voice memo and list the ingredients for the filling only, "
         "as a comma separated list in alphabetical order.")
    assert await core.solve(q, trace, name="memo.mp3", llm=model) == "honey, ripe blueberries, salt"
    assert "ripe blueberries" in calls[0][0]["text"]  # unfiltered transcript first
    assert any(e["action"] == "split_tool" for e in trace)
    call = next(e for e in trace if e["action"] == "tool" and e["tool"] == "transcribe_file")
    assert call["evidence"]["arguments"]["name"] == "memo.mp3"
    assert "fallback" in call["evidence"]["text"]  # the empty phrase filter fell back once


def test_conflicting_tool_json_is_refused():
    d = core.Decision(plan=[], missing=[], answer="", citations=[], tool='{"name": "transcribe_file", "offset": 5}',
                      arguments_json='{"offset": 0}')
    with pytest.raises(ValueError):
        core.split_tool(d, {"transcribe_file": {}})
    d = d.model_copy(update={"tool": '{"name": "unknown_tool"}'})
    with pytest.raises(ValueError):
        core.split_tool(d, {"transcribe_file": {}})


@pytest.mark.asyncio
async def test_audio_failures_are_told_apart(tmp_path, monkeypatch):
    from gaia_agent.errors import ToolError

    monkeypatch.setenv("GAIA_DATA", str(tmp_path))
    (tmp_path / "a.mp3").write_bytes(b"ID3")
    for kind, effect in [("missing_model", ToolError("missing_model: no weights")),
                         ("broken_file", ToolError("broken_file: decode")),
                         ("empty_transcript", ("en", []))]:
        def fake(path, mtime, effect=effect):
            if isinstance(effect, Exception):
                raise effect
            return effect
        monkeypatch.setattr(tools, "speech", fake)
        trace = []
        await core.solve("What is said in the attached recording?", trace, name="a.mp3",
                         llm=approving())
        assert next(e for e in trace if e["action"] == "transcribe_error")["kind"] == kind


@pytest.mark.asyncio
async def test_spoken_page_numbers(tmp_path, monkeypatch):
    monkeypatch.setenv("GAIA_DATA", str(tmp_path))
    (tmp_path / "h.mp3").write_bytes(b"ID3")
    rows = segments("Please read pages one hundred thirty two and two hundred five.", "Then page ninety.")
    monkeypatch.setattr(tools, "speech", lambda path, mtime: ("en", rows))

    async def model(model, prompt, data, schema, **kw):
        if schema is core.Verdict:
            return schema(supported=True, complete=True, feedback="")
        return decision(answer="90, 132, 205", citations=[1])

    q = "Listen to the recording and give the page numbers as a comma-delimited list in ascending order."
    assert await core.solve(q, [], name="h.mp3", llm=model) == "90, 132, 205"


# Python attachments -----------------------------------------------------------------

PROGRAM = """import random
def attempt():
    while True:
        value = random.randint(-5, 5)
        if value == 3:
            return value * 2 + 1
print("trying")
print(attempt())
"""


@pytest.mark.asyncio
async def test_program_output_from_bounded_run(tmp_path, monkeypatch):
    monkeypatch.setenv("GAIA_DATA", str(tmp_path))
    (tmp_path / "prog.py").write_text(PROGRAM)
    trace = []
    q = "What is the final numeric output from the attached Python code?"
    assert await core.solve(q, trace, name="prog.py", llm=approving()) == "7"
    assert any(e["action"] == "python_run" and e["deterministic"] for e in trace)


@pytest.mark.asyncio
async def test_constant_calculation_does_not_prove_program_output(tmp_path, monkeypatch):
    monkeypatch.setenv("GAIA_DATA", str(tmp_path))
    (tmp_path / "prog.py").write_text("import os\nprint(len(os.listdir('.')))\n")

    async def model(model, prompt, data, schema, **kw):
        if schema is core.Verdict:
            return schema(supported=True, complete=True, feedback="")
        if schema is core.ShortAnswer:
            return schema(answer="0")
        calc = [f for f in data["facts"] if f["source"] == "calculate"]
        if not calc:
            return decision("calculate", expression="0")
        return decision(answer="0", citations=[calc[0]["id"]])

    trace = []
    q = "What is the final numeric output from the attached Python code?"
    assert await core.solve(q, trace, name="prog.py", llm=model) == ""
    assert any(e["action"] == "python_run" and "not allowed" in e["reason"] for e in trace)


def test_sandbox_limits():
    assert analyze("print(sum(range(10)))")["stdout"].strip() == "45"
    assert not analyze("import socket")["ran"]
    assert not analyze("x = ().__class__.__bases__")["ran"]
    assert analyze("while True:\n    pass")["deterministic"] is False
    assert analyze("import random\nprint(random.random())")["deterministic"] is False


# Video peaks ------------------------------------------------------------------------

def test_short_real_peak_is_confirmed_by_a_neighbor():
    observed = {10: ["gull"], 20: ["gull"], 28: ["gull"], 29: ["petrel"], 30: ["gull", "petrel", "skua"],
                31: ["skua"], 40: ["gull"], 100: ["gull"]}
    stable, review = specialists.review_peaks(observed, 10, 120)
    assert len(stable[30]) == 3
    assert next(r for r in review if r["frame"] == 30)["confirmed_by"] == [28, 29, 31]


def test_single_hallucination_and_closing_list_are_excluded():
    observed = {10: ["gull"], 20: ["gull"], 30: ["gull", "owl", "crow"], 40: ["gull"],
                117: ["gull", "petrel"], 118: ["robin", "crow", "jay", "owl", "wren"]}
    stable, review = specialists.review_peaks(observed, 10, 120)
    reasons = {r["frame"]: r.get("excluded") for r in review}
    assert reasons[30] == "unconfirmed_spike"
    assert reasons[117] == "closing_zone" and reasons[118] in {"closing_zone", "unconfirmed_spike"}
    assert max(len(v) for v in stable.values()) == 1


def test_rank_ignores_other_lists_and_reads_inline_items():
    from gaia_agent.tables import rank

    text = ("## Sports\nIn parentheses is the number of events.\nRowing (1)\nSailing (2)\nShooting (1)\n"
            "| Participating nations |\n| --- |\n| Norway (40 athletes) Fiji (2) Andorra (2) Canada (12) |")
    found = rank([dict(id=1, text=text)], "athletes", "min", "alphabetical", "nation")
    assert found["name"] == "Andorra" and found["ties"] == ["Andorra", "Fiji"]
    partial = dict(id=1, text=text, offset=0, next_offset=len(text))
    assert rank([partial], "athletes", "min", "alphabetical", "nation")["incomplete"] == [1]


def test_report_separates_releases_and_drafts(tmp_path):
    from gaia_agent import benchmark

    benchmark.save(tmp_path / "config.json", dict(split="fixture"))
    for row in [dict(task_id="a", status="ok", answer="3", seconds=1, counts={"usage": 2}),
                dict(task_id="b", status="partial", answer="", draft="Lumen", seconds=2,
                     counts={"repeat_rejection": 1}),
                dict(task_id="c", status="ok", answer="X", seconds=1, counts={})]:
        benchmark.append(tmp_path / "results.jsonl", row)
    assert benchmark.report(tmp_path)["correct_releases"] is None  # no reference, no accuracy
    gold = tmp_path / "gold.json"
    gold.write_text(json.dumps({"a": "3", "b": "Lumen", "c": "Y"}))
    result = benchmark.report(tmp_path, gold=gold)
    assert (result["correct_releases"], result["false_releases"], result["rejected_correct"]) == (1, 1, 1)
    assert result["precision"] == 0.5 and result["empty_answers"] == 1


@pytest.mark.asyncio
async def test_link_text_and_target_stay_together(monkeypatch):
    async def read(url, entry):
        entry["links"] = [{"url": "https://example.org/paper.pdf", "title": "Observations of the filament (paper)"}]
        return "Article about a team. Their paper is linked below."

    monkeypatch.setattr(tools, "read_text", read)
    seen = []

    async def model(model, prompt, data, schema, **kw):
        if schema is core.Verdict:
            seen.append(data["evidence"])
            return schema(supported=False, complete=False, feedback="Open the paper.")
        if schema is core.ShortAnswer:
            return schema(answer="")
        if not data["facts"]:
            return decision("open_source", url="https://example.org/article")
        assert data["facts"][0]["links"][0]["url"].endswith("paper.pdf")
        return decision(answer="team", citations=[1])

    await core.solve("Which group wrote the article?", [], llm=model)
    assert seen and seen[0][0]["links"][0]["title"].startswith("Observations")
