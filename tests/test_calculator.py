from contextlib import AsyncExitStack
from unittest.mock import AsyncMock

import pytest
from fastmcp.exceptions import ToolError

from webagent.agent import REFUSAL, Decision, LocalSearch, Plan, Verdict, build_graph
from webagent.calculator import evaluate, matches_result, resolve, values

YES = Verdict(
    reference="25 Prozent",
    correct=True,
    complete=True,
    supported=True,
    confidence="high",
    feedback="",
)
FIRST = {"title": "Nord", "excerpt": "Nord hat 25 km² Fläche.", "url": "https://example.org/nord"}
SECOND = {
    "title": "Land",
    "excerpt": "Die Gesamtfläche beträgt 100 Quadratkilometer.",
    "url": "https://example.org/land",
}
QUESTION = "Wie viel Prozent der Landesfläche hat Nord?"


def action(kind, text):
    return Decision(
        action=kind, query="" if kind == "answer" else text, answer=text if kind == "answer" else ""
    )


@pytest.mark.parametrize(
    "expr, expected",
    [
        ("2+3*4", "14"),
        ("-(2+3) / 2", "-2.5"),
        ("0,1 + 0.2", "0.3"),
        ("14 / 56 * 100", "25"),
    ],
)
def test_arithmetic(expr, expected):
    assert evaluate(expr) == expected


@pytest.mark.parametrize(
    "expr",
    [
        "1/0",
        "0/0",
        "3**5",
        "3//2",
        "print(1)",
        "(1).__class__",
        "a+1",
        "1e9",
        "1+" * 130 + "1",
        "(",
    ],
)
def test_rejected(expr):
    with pytest.raises(ValueError):
        evaluate(expr)


def test_values_units_and_unverified_literals():
    table = values(
        [
            dict(FIRST, excerpt="Fläche 70.541,58 km ²"),
            dict(SECOND, excerpt="Gesamt 357.684 Quadratkilometer"),
            dict(SECOND, excerpt="Davon 10 ha"),
        ]
    )
    assert table["v1"] == {"value": "70541.58", "unit": "km²", "source": 1}
    step = resolve("v1/v2*100", table, [], QUESTION)
    assert step["expression"] == "70541.58/357684*100" and step["sources"] == [1, 2]
    for formula in ["v1/v3*100", "v1/777*100", "v1/v9", "r1*100"]:
        with pytest.raises(ValueError):
            resolve(formula, table, [], QUESTION)


@pytest.mark.asyncio
async def test_mcp_calculate():
    async with AsyncExitStack() as stack:
        tool = LocalSearch(stack)
        assert await tool.calculate("17*23") == "391"
        with pytest.raises(ToolError):
            await tool.calculate("1/0")


@pytest.mark.asyncio
async def test_plan_two_searches_then_two_calculations(capsys):
    search = AsyncMock(side_effect=[[FIRST], [SECOND]])
    llm = AsyncMock(
        side_effect=[
            Plan(searches=["Nord Fläche", "Land Fläche"]),
            action("calculate", "v1/v2"),
            action("calculate", "r1*100"),
            action("answer", "Nord hat {result} %."),
            YES,
        ]
    )
    graph = build_graph(search, llm, verbose=True)
    out = await graph.ainvoke({"question": QUESTION})
    assert [c.args[0] for c in search.await_args_list] == ["Nord Fläche", "Land Fläche"]
    assert out["result"].startswith("Nord hat 25 %. [1] [2]")
    assert FIRST["url"] in out["result"] and SECOND["url"] in out["result"]
    checked = llm.await_args_list[-1].args[2]
    assert [r["result"] for r in checked["rechnungen"]] == ["0.25", "25"]
    assert len(checked["treffer"]) == 2
    assert "Rechnung r2" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_invalid_operation_recovers():
    llm = AsyncMock(
        side_effect=[
            action("calculate", "1/0"),
            action("calculate", "14/56*100"),
            action("answer", "25 %"),
            YES,
        ]
    )
    out = await build_graph(AsyncMock(), llm).ainvoke({"question": "14 von 56?"})
    assert "25 %" in out["result"]
    assert "null" in llm.await_args_list[1].args[2]["kritik"]


@pytest.mark.asyncio
async def test_unverified_result_blocked():
    llm = AsyncMock(side_effect=[action("calculate", "14/56*100")] + [action("answer", "99 %")] * 3)
    result = await build_graph(AsyncMock(), llm).ainvoke({"question": "14 von 56?"})
    assert result["result"].startswith(REFUSAL) and "99" not in result["result"]


def test_rounding():
    assert matches_result("≈ 19,72 % [1]", "19.722")
    assert not matches_result("19,73 % [1]", "19.722")
    assert not matches_result("Falsch [1]", "1")


def test_signed_numbers_and_units():
    table = values([dict(FIRST, excerpt="Temperaturen von −5,8 °C und 12 °C.")])
    assert table["v1"]["value"] == "-5.8" and table["v1"]["unit"] == "°C"
    step = resolve("v2-v1", table, [], "Temperaturdifferenz?")
    assert evaluate(step["expression"]) == "17.8"
    with pytest.raises(ValueError):
        resolve("v1.v2", table, [], QUESTION)


@pytest.mark.asyncio
async def test_calculation_after_reviewer_feedback():
    no = YES.model_copy(update={"correct": False, "feedback": "Addiere, statt zu multiplizieren."})
    ok = YES.model_copy(update={"reference": "4"})
    llm = AsyncMock(
        side_effect=[
            action("calculate", "1*3"),
            action("answer", "{result}"),
            no,
            action("calculate", "1+3"),
            action("answer", "{result}"),
            ok,
        ]
    )
    search = AsyncMock()
    result = await build_graph(search, llm).ainvoke({"question": "1+3?"})
    assert llm.await_args_list[3].args[2]["kritik"] == no.feedback
    assert "r1" not in result["result"] and "1+3 = 4" in result["result"]
    assert len(llm.await_args_list[-1].args[2]["rechnungen"]) == 1
    search.assert_not_awaited()


@pytest.mark.asyncio
async def test_direct_math_requires_calculator():
    llm = AsyncMock(side_effect=[action("answer", "391")] * 3)
    result = await build_graph(AsyncMock(), llm).ainvoke({"question": "Was ergibt 17 mal 23?"})
    assert result["result"].startswith(REFUSAL)


@pytest.mark.asyncio
async def test_empty_web_results_cannot_be_calculated():
    calc = AsyncMock()
    llm = AsyncMock(
        side_effect=[Plan(searches=["Nord Fläche"]), action("calculate", "25/100*100")]
        + [action("answer", "25 %")] * 3
    )
    out = await build_graph(AsyncMock(return_value=[]), llm, calculator=calc).ainvoke(
        {"question": QUESTION}
    )
    calc.assert_not_awaited()
    assert out["result"].startswith(REFUSAL)


@pytest.mark.asyncio
async def test_bad_tool_result_blocked():
    llm = AsyncMock(side_effect=[action("calculate", "1+3")] + [action("answer", "99")] * 3)
    out = await build_graph(AsyncMock(), llm, calculator=AsyncMock(return_value="99")).ainvoke(
        {"question": "1+3?"}
    )
    assert out["result"].startswith(REFUSAL)


@pytest.mark.asyncio
async def test_limit_calculations():
    llm = AsyncMock(return_value=action("calculate", "1+3"))
    calc = AsyncMock(return_value="4")
    out = await build_graph(AsyncMock(), llm, calculator=calc).ainvoke({"question": "1+3?"})
    assert out["result"].startswith(REFUSAL)
    assert calc.await_count == 1
    assert llm.await_count == 4 + 3


@pytest.mark.parametrize(
    "text, lang, amount, unit, ambiguous",
    [
        ("1,98 Millionen Einwohner", "de", "1980000", "Einwohner", False),
        ("2,1 Milliarden Euro", "de", "2100000000", "€", False),
        ("1 Milliarde Einwohner", "de", "1000000000", "Einwohner", False),
        ("306.068 Einwohner", "de", "306068", "Einwohner", True),
        ("1,234 inhabitants", "en", "1234", "Einwohner", True),
        ("1,234 Einwohner", "de", "1.234", "Einwohner", True),
        ("1.234 km²", "en", "1.234", "km²", True),
        ("414,9 km²", "de", "414.9", "km²", False),
    ],
)
def test_local_numbers(text, lang, amount, unit, ambiguous):
    item = values([{"excerpt": text}], language=lang)["v1"]
    assert (item["value"], item["unit"], item.get("ambiguous", False)) == (amount, unit, ambiguous)


def test_date_noise_and_explicit_year():
    hits = [{"excerpt": "Stand 2023, am 03.04.2022 und 2021-08-05 sowie 5. Mai 2020."}]
    assert values(hits) == {}
    assert [v["value"] for v in values(hits, "Stand 2022?").values()] == ["2022"]
    assert values([{"excerpt": "2023 m"}])["v1"]["value"] == "2023"


def test_relevance_and_stable_ids():
    hits = [{"excerpt": ", ".join(str(i) for i in range(50)) + ". Wien 414,9 km²"}]
    table = values(hits, "Wien")
    assert len(table) == 40
    assert next(iter(table.values()))["value"] == "414.9"
    assert list(table.items()) == list(values(hits, "Wien").items())
    assert values(hits + [{"excerpt": "Wien 123 km²"}], "Wien")["v51"] == table["v51"]


def test_rational_cross_check():
    from webagent.calculator import verify_result

    assert verify_result("1/3", "0.3333333333")
    assert verify_result("(0.1+0.2)-0.3", "0")
    assert not verify_result("1/3", "0.333")
    assert not verify_result("1/3", "NaN")


@pytest.mark.asyncio
@pytest.mark.parametrize("retry", [action("answer", "99 %"), action("calculate", "v1/v2*100")])
async def test_retry_uses_tool_value_and_reviewer_gets_sources(retry):
    llm = AsyncMock(
        side_effect=[
            Plan(searches=["Nord Fläche", "Land Fläche"]),
            action("calculate", "v1/v2*100"),
            retry,
            action("answer", "Anteil {result} %"),
            YES,
        ]
    )
    graph = build_graph(AsyncMock(side_effect=[[FIRST], [SECOND]]), llm)
    result = await graph.ainvoke({"question": QUESTION})
    assert llm.await_args_list[3].args[2]["ergebnis"] == "25"
    assert len(llm.await_args_list[4].args[2]["treffer"]) == 2
    assert result["result"].startswith("Anteil 25 % [1] [2]")


def test_document_language_overrides_default():
    table = values(
        [{"excerpt": "1.5 billion people", "language": "en"}, {"excerpt": "1,5 Billionen Euro"}]
    )
    assert [item["value"] for item in table.values()] == ["1500000000", "1500000000000"]


def test_area_share_selects_only_documented_areas_and_converts():
    question = "Wie viel Prozent der Fläche Deutschlands nimmt Bayern ein?"
    hits = [
        {"excerpt": "Bayern hat 13 Millionen Einwohner und 7.054.158 ha."},
        {"excerpt": "Deutschland hat 83 Millionen Einwohner auf 357.684 km²."},
    ]
    table = values(hits, question, queries=["Bayern Fläche km²", "Deutschland Fläche km²"])
    assert set(table) == {"v2", "v4"}
    assert table["v2"]["value"] == "70541.58" and table["v2"]["original"] == "7054158 ha"
    step = resolve("v2/v4*100", table, [], question)
    assert evaluate(step["expression"]).startswith("19.72") and step["sources"] == [1, 2]
