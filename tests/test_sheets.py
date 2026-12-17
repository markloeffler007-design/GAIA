"""Sheet totals: robust bounds, aggregation proof and the total-answer check (after run 5).

All workbooks are synthetic. Names, sizes and column positions vary on purpose;
nothing here mirrors a benchmark file.
"""

import json
import re
import zipfile
from decimal import Decimal

import pytest

from gaia_agent import benchmark, core, tools
from gaia_agent.checks import check_aggregate, code_checks
from gaia_agent.classify import ItemVote, ItemVotes
from gaia_agent.frame import frame_question

openpyxl = pytest.importorskip("openpyxl")

DRINKS = {"lemonade", "iced tea", "cola", "juice"}


def build(tmp_path, header, rows, name="book.xlsx", dimension="normal", extra_sheet=None, total_row=False):
    book = openpyxl.Workbook()
    ws = book.active
    ws.title = "Branches"
    ws.append(header)
    for r in rows:
        ws.append(r)
    if total_row:
        ws.append(["Total"] + [None] * (len(header) - 1))
    if extra_sheet:
        other = book.create_sheet(extra_sheet[0])
        for r in extra_sheet[1]:
            other.append(r)
    path = tmp_path / name
    book.save(path)
    if dimension != "normal":
        with zipfile.ZipFile(path) as z:
            items = {n: z.read(n) for n in z.namelist()}
        xml = items["xl/worksheets/sheet1.xml"].decode()
        xml = re.sub(r"<dimension[^>]*/>", "" if dimension == "missing" else f'<dimension ref="{dimension}"/>', xml)
        items["xl/worksheets/sheet1.xml"] = xml.encode()
        with zipfile.ZipFile(path, "w") as z:
            for n, data in items.items():
                z.writestr(n, data)
    return name


def bakery(seed=0):
    header = ["Branch", "Iced Tea", "Rolls", "Pies", "Lemonade", "Tarts"]
    rows = [[f"B{i}", 300 + i + seed, 1000 + 7 * i, 455.25 + i, 300 + i + seed, 812 - i] for i in range(11)]
    food = sum(Decimal(str(r[2])) + Decimal(str(r[3])) + Decimal(str(r[5])) for r in rows)
    return header, rows, food


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setenv("GAIA_DATA", str(tmp_path))
    return tmp_path


# Bounds ---------------------------------------------------------------------------

@pytest.mark.parametrize("dimension", ["normal", "missing", "A1:A1"])
def test_dimension_entry_is_not_trusted(data, dimension):
    header, rows, food = bakery()
    name = build(data, header, rows, dimension=dimension)
    profile = tools.sheet_profile(name)
    assert profile["complete"] and profile["row_count"] == 11 and len(profile["columns"]) == 6
    assert profile["used_range"] == "A1:F12"
    assert profile["declared_range"] == {"normal": "A1:F12", "missing": "missing", "A1:A1": "A1:A1"}[dimension]
    result = tools.sheet_total(name, columns=["Rolls", "Pies", "Tarts"])
    assert Decimal(result["total"]) == food and result["summands"] == 33


def test_row_bound_reports_incomplete_and_refuses_a_total(data, monkeypatch):
    header, rows, _ = bakery()
    name = build(data, header, rows)
    monkeypatch.setattr(tools, "SHEET_ROWS", 5)
    profile = tools.sheet_profile(name)
    assert not profile["complete"] and "stopped after" in profile["incomplete_reason"]
    with pytest.raises(ValueError, match="incomplete"):
        tools.sheet_total(name, columns=["Rolls"])


def test_wide_sheet_is_not_cut_at_200_columns(data):
    header = ["Name"] + [f"C{i}" for i in range(260)]
    name = build(data, header, [["x"] + [1] * 260, ["y"] + [2] * 260])
    result = tools.sheet_total(name, columns=["C259"])
    assert result["total"] == "3" and result["columns"][0]["column"] == "JA"


# Proof contents --------------------------------------------------------------------

def test_swapped_columns_identical_values_blanks_and_total_rows(data):
    header = ["Tarts", "Branch", "Cola", "Rolls", "Total"]
    rows = [[5, "A", 5, 5, 15], [5, "B", 5, None, 10], [5, "C", 5, 5, 15]]
    name = build(data, header, rows, total_row=True)
    result = tools.sheet_total(name, exclude=["Cola"])
    # The label column is found by text, the Total column is an aggregate and never summed.
    assert result["total"] == "25" and result["summands"] == 5
    assert {e["name"] for e in result["excluded_columns"]} == {"Branch", "Cola", "Total"}
    assert next(e for e in result["excluded_columns"] if e["name"] == "Total")["aggregate"]
    rolls = next(c for c in result["columns"] if c["name"] == "Rolls")
    assert rolls["missing"] == 1 and rolls["missing_cells"] == ["D3"]
    assert result["skipped_total_rows"] == [5] and result["complete"]


def test_label_column_detected_when_not_first(data):
    name = build(data, ["Cola", "Branch", "Rolls"], [[1, "A", 2], [3, "B", 4]])
    result = tools.sheet_total(name, exclude=["Cola"])
    assert result["total"] == "6" and result["label_column"] == "B"


def test_formulas_without_cached_values_are_not_read_as_empty(data):
    book = openpyxl.Workbook()
    ws = book.active
    ws.append(["Branch", "Rolls", "Pies"])
    ws.append(["A", 10, "=B2*2"])
    ws.append(["B", 20, 7])
    book.save(data / "f.xlsx")
    assert tools.sheet_profile("f.xlsx")["uncached_formulas"] == ["C2"]
    assert tools.sheet_total("f.xlsx", columns=["Rolls"])["total"] == "30"
    with pytest.raises(ValueError, match="cached"):
        tools.sheet_total("f.xlsx", columns=["Pies"])


def test_wrong_and_second_sheet(data):
    header, rows, food = bakery()
    name = build(data, header, rows, extra_sheet=("Notes", [["Branch", "Rolls"], ["Z", 1]]))
    with pytest.raises(ValueError, match="Unknown sheet"):
        tools.sheet_total(name, sheet="Sales 2020", columns=["Rolls"])
    assert tools.sheet_total(name, sheet="Notes", columns=["Rolls"])["total"] == "1"


def test_csv_attachment_uses_the_same_proof(data):
    (data / "t.csv").write_text("Branch,Rolls,Juice\nA,1.5,9\nB,2.5,9\nTotal,4,18\n")
    result = tools.sheet_total("t.csv", exclude=["Juice"])
    assert result["total"] == "4.0" and result["skipped_total_rows"] == [4]


# The total check -------------------------------------------------------------------

Q = ("The attached spreadsheet lists weekly revenue of a bakery chain per branch. What was the total "
     "revenue from baked goods (excluding beverages)? Give the answer in USD with two decimal places.")


def facts_for(name, columns=None, exclude=None, plan=True):
    profile = tools.sheet_profile(name)
    facts = [dict(id=1, source="sheet_read", text=json.dumps(profile), profile=profile)]
    if plan:
        facts.append(dict(id=2, source="sheet_columns", text="{}", sheet="Branches",
                          include=["Rolls", "Pies", "Tarts"], exclude=["Iced Tea", "Lemonade"], open=[]))
    if columns is not None or exclude is not None:
        proof = tools.sheet_total(name, columns=columns, exclude=exclude)
        facts.append(dict(id=len(facts) + 1, source="sheet_total", text=json.dumps(proof), proof=proof))
    return facts


def test_aggregate_pattern_needs_a_sheet_and_no_explicit_cell():
    assert "aggregate" in frame_question(Q, "x.xlsx")[1]
    assert frame_question(Q, "x.xlsx")[1]["aggregate"]["exclude"] == "beverages"
    assert "aggregate" not in frame_question(Q, "")[1]
    assert "aggregate" not in frame_question("What is the total shown in cell D14?", "x.xlsx")[1]


def test_single_cell_and_number_in_wrong_field_are_contradicted(data):
    header, rows, food = bakery()
    name = build(data, header, rows, dimension="A1:A1")
    facts = facts_for(name)
    p = frame_question(Q, name)[1]
    for answer in ("1000.00", f"{rows[0][3]:.2f}"):
        check = code_checks(Q, p, answer, facts[:1], facts, name)[0]
        assert check.status == "contradicted" and "cannot prove a total" in check.reason
        assert check.action["tool"] == "sheet_total" and check.action["arguments"]["columns"] == ["Rolls", "Pies", "Tarts"]


def test_wrong_selection_and_wrong_total_are_rejected(data):
    header, rows, food = bakery()
    name = build(data, header, rows)
    p = frame_question(Q, name)[1]["aggregate"]
    every = facts_for(name, exclude=[])
    total_all = every[-1]["proof"]["total"]
    check = check_aggregate(p, total_all, every[-1:], every, name)
    assert check.status == "contradicted" and "differ from the decided selection" in check.reason
    # Without a decided selection an exclusion question still needs an excluded data column.
    plain = facts_for(name, exclude=[], plan=False)
    assert check_aggregate(p, total_all, plain[-1:], plain, name).status == "open"
    right = facts_for(name, columns=["Rolls", "Pies", "Tarts"])
    assert check_aggregate(p, "1.00", right[-1:], right, name).status == "contradicted"
    ok = check_aggregate(p, f"{food:.2f}", right[-1:], right, name)
    assert ok.status == "supported" and "Branches!C2:C12" in ok.quote and "33 cells" in ok.quote


# End to end ------------------------------------------------------------------------

def sheet_model(calls, cell_answer=None, decide=None):
    """Classifier votes per header; planner only ever proposes one cell; verifier always approves."""
    decide = decide or (lambda label: "exclude" if label.casefold() in DRINKS else "include")

    async def model(model, prompt, data, schema, **kw):
        calls.append(schema.__name__)
        if schema is core.Verdict:
            return schema(supported=True, complete=True, feedback="")
        if schema is ItemVotes:
            return ItemVotes(decisions=[ItemVote(id=x["id"], decision=decide(x["label"]), reason="menu group")
                                        for x in data["items"]])
        if schema is core.ShortAnswer:
            return schema(answer=cell_answer or "")
        sheet = next(f for f in data["facts"] if f["source"] == "sheet_read")
        return core.Decision(plan=["sum"], missing=[], tool="", arguments_json="",
                             answer=cell_answer or "", citations=[sheet["id"]])
    return model


@pytest.mark.asyncio
@pytest.mark.parametrize("dimension", ["normal", "A1:A1"])
async def test_total_is_summed_by_code_with_two_model_calls(data, dimension):
    header, rows, food = bakery(seed=3)
    name = build(data, header, rows, dimension=dimension)
    calls, trace = [], []
    assert await core.solve(Q, trace, name=name, llm=sheet_model(calls)) == f"{food:.2f}"
    assert calls == ["ItemVotes", "Verdict"]
    assert any(e["action"] == "work_order" and e["tool"] == "sheet_total" for e in trace)


@pytest.mark.asyncio
async def test_approving_verifier_cannot_release_a_single_cell(data):
    header, rows, food = bakery()
    name = build(data, header, rows, dimension="A1:A1")
    calls, trace = [], []
    # Every column stays open: no aggregation, the planner keeps proposing the first cell.
    model = sheet_model(calls, cell_answer="1000.00", decide=lambda label: "open")
    assert await core.solve(Q, trace, name=name, llm=model) == ""
    assert not any(e["action"] == "verify" and e.get("supported") and e.get("method") != "code"
                   and "1000" in json.dumps(e) for e in trace)
    assert any(e["action"] == "draft" for e in trace)


@pytest.mark.asyncio
async def test_full_run_writes_the_proved_total_to_results(data, monkeypatch):
    header, rows, food = bakery(seed=5)
    build(data, header, rows, name="weekly.xlsx", dimension="missing")
    run = data / "run"
    run.mkdir()
    calls = []
    original = benchmark.solve

    async def solve(*args, **kw):
        return await original(*args, llm=sheet_model(calls, cell_answer="1005.00"))

    monkeypatch.setattr(benchmark, "solve", solve)
    task = dict(task_id="sheet", level="1", file_name="weekly.xlsx", question=Q)
    benchmark.save(run / "config.json", dict(models=core.models(), tasks=[task], mode="planned", jobs=1,
                                             split="fixture"))
    await benchmark.execute(run)
    row = benchmark.records(run)[0]
    assert (row["status"], row["answer"]) == ("ok", f"{food:.2f}")
    events = [json.loads(line)["event"] for line in (run / "events.jsonl").read_text().splitlines()]
    proof = next(e for e in events if e.get("action") == "tool" and e.get("tool") == "sheet_total")
    assert proof["success"]


def test_counting_questions_are_not_totals():
    for q in ("How many branches sold more than 100 pies in total?", "What is the number of rows in total?"):
        assert "aggregate" not in frame_question(q, "x.xlsx")[1]
