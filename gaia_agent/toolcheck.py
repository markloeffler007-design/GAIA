"""Tool-call checks: arguments against the advertised MCP schemas, offline tool tests and
model-backed tool-calling tests (`python -m gaia_agent test-tools --llm [--model qwen3:4b]`).

The model-backed tests use the production planner prompt and decision schema with synthetic
questions (no benchmark tasks). Each case records whether the model chose the expected tool,
whether its arguments satisfy the tool schema, whether the tool ran, and whether the model
turned the tool result into the expected answer with a citation of that result.
"""

import json
import re
import time
from decimal import Decimal, InvalidOperation

JSON_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}


def _types(spec):
    if "type" in spec:
        t = spec["type"]
        return t if isinstance(t, list) else [t]
    return [s.get("type") for s in spec.get("anyOf", []) if s.get("type")]


def _coerce(value, types):
    """A lossless conversion of an obviously mistyped value, or the value unchanged."""
    if isinstance(value, str):
        text = value.strip()
        if "integer" in types and re.fullmatch(r"[+-]?\d{1,12}", text):
            return int(text)
        if "number" in types and re.fullmatch(r"[+-]?\d{1,12}(?:\.\d+)?", text):
            return float(text) if "." in text else int(text)
        if "boolean" in types and text.lower() in ("true", "false"):
            return text.lower() == "true"
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and "string" in types and "integer" not in types and "number" not in types:
        return str(value)
    if isinstance(value, float) and "integer" in types and value.is_integer():
        return int(value)
    return value


def _ok(value, types):
    if value is None:
        return "null" in types
    for t in types:
        py = JSON_TYPES.get(t)
        if py is None:
            continue
        if isinstance(value, bool) and t in ("integer", "number"):
            continue
        if isinstance(value, py):
            return True
    return not types


def check_arguments(schema, args):
    """(arguments, errors, repairs) for one call against its JSON schema.

    Unknown names, missing required parameters and values of the wrong type are errors
    (MODEL_ARGUMENT_ERROR). Lossless conversions ("5" -> 5 for an integer, "true" -> True)
    are repairs and are reported, never silent.
    """
    out, errors, repairs = {}, [], []
    if not isinstance(args, dict):
        return args, ["arguments must be one JSON object"], []
    if "properties" not in (schema or {}):
        return dict(args), [], []  # no advertised schema: nothing to check against
    props = schema.get("properties") or {}
    for key, value in args.items():
        if key not in props:
            errors.append(f"unknown argument {key!r} (allowed: {', '.join(props) or 'none'})")
            continue
        types = _types(props[key])
        fixed = _coerce(value, types)
        if type(fixed) is not type(value) and _ok(fixed, types):
            repairs.append(f"{key}: {type(value).__name__} -> {type(fixed).__name__}")
        if not _ok(fixed, types):
            errors.append(f"argument {key!r} must be {'/'.join(types)}, got {type(value).__name__}")
            continue
        enum = props[key].get("enum")
        if enum and fixed not in enum:
            errors.append(f"argument {key!r} must be one of {enum}")
            continue
        out[key] = fixed
    for key in schema.get("required", []) or []:
        if key not in args:
            errors.append(f"missing required argument {key!r}")
    return out, errors, repairs


def lint_schemas(tools):
    """Every advertised tool: a description, typed parameters, required names that exist."""
    problems = []
    for t in tools:
        schema = t.inputSchema or {}
        props = schema.get("properties", {}) or {}
        if not (getattr(t, "description", "") or "").strip():
            problems.append(f"{t.name}: no description")
        for key, spec in props.items():
            if not _types(spec):
                problems.append(f"{t.name}.{key}: no type")
        for key in schema.get("required", []) or []:
            if key not in props:
                problems.append(f"{t.name}: required {key!r} is not a parameter")
    return problems


# Offline calls with exactly known results. They run without network or model.
OFFLINE = [
    ("calculate", {"expression": "17*23"}, {"result": "391"}),
    ("date_difference", {"start": "2024-02-28", "end": "2024-03-01"}, {"days": 2}),
    ("reverse_text", {"text": "draobyek"}, {"text": "keyboard"}),
]
# Calls the schema check must refuse before anything runs.
INVALID = [
    ("calculate", {}, "missing required argument 'expression'"),
    ("calculate", {"expresion": "1+1"}, "unknown argument 'expresion'"),
    ("date_difference", {"start": ["2024-01-01"], "end": "2024-01-02"}, "argument 'start' must be string"),
]


async def offline(client):
    """Schema lint, known results and refused invalid calls. Returns a list of result rows."""
    tools = {t.name: t for t in await client.list_tools()}
    rows = [dict(test="schemas", ok=not (p := lint_schemas(tools.values())), problems=p)]
    for name, args, expected in OFFLINE:
        if name not in tools:
            rows.append(dict(test=name, ok=False, error="tool not advertised"))
            continue
        fixed, errors, _ = check_arguments(tools[name].inputSchema, args)
        data = (await client.call_tool(name, fixed)).data if not errors else None
        rows.append(dict(test=name, ok=not errors and data == expected, result=data, errors=errors))
    for name, args, message in INVALID:
        _, errors, _ = check_arguments(tools[name].inputSchema, args) if name in tools else (None, ["missing"], [])
        rows.append(dict(test=f"refuse {name} {sorted(args)}", ok=any(message in e for e in errors), errors=errors))
    return rows


# --- model-backed tool-calling tests ---------------------------------------------------------

def _number(text):
    try:
        return Decimal(re.sub(r"[,\s]", "", str(text)).rstrip("."))
    except (InvalidOperation, ValueError):
        return None


def _same(answer, expected):
    a, e = str(answer).strip().strip(".").casefold(), str(expected).strip().casefold()
    if a == e:
        return True
    na, ne = _number(a), _number(e)
    return na is not None and ne is not None and na == ne


# Synthetic questions: (name, question, expected tool, argument check, expected answer, executes offline)
LLM_CASES = [
    dict(name="arithmetic", question="What is 37 multiplied by 52, plus 18? Answer with the number only.",
         tool="calculate", check=lambda a: _same(_eval(a.get("expression", "")), 1942), answer="1942"),
    dict(name="date span", question="How many days are there from 2023-01-15 to 2023-03-01? Answer with the "
         "number only.", tool="date_difference",
         check=lambda a: a.get("start") == "2023-01-15" and a.get("end") == "2023-03-01", answer="45"),
    dict(name="reverse", question="Reverse the text 'lerrab-esrever' character by character and give the result.",
         tool="reverse_text", check=lambda a: a.get("text") == "lerrab-esrever", answer="reverse-barrel"),
    dict(name="search choice", question="Who is the current head coach of the Riverton Owls basketball team?",
         tool="web_search", check=lambda a: bool(str(a.get("query", "")).strip()), answer=None, web=True),
    dict(name="page choice", question="Open https://en.wikipedia.org/wiki/Hydrogen and give the element's atomic "
         "number.", tool="open_source", check=lambda a: "wikipedia.org/wiki/Hydrogen" in str(a.get("url", "")),
         answer="1", web=True),
]


def _eval(expression):
    if not re.fullmatch(r"[\d\s.+\-*/()]{1,200}", str(expression)):
        return None
    try:
        return eval(compile(expression, "<expr>", "eval"), {"__builtins__": {}}, {})  # noqa: S307 - digits only
    except Exception:  # noqa: BLE001
        return None


async def llm_cases(client, model, generate=None, web=False, cases=None):
    """Run the model-backed cases. Returns rows with selection, arguments, execution and answer."""
    from . import core

    generate = generate or core.generate
    tools = {t.name: t for t in await client.list_tools()}
    rows = []
    for case in cases or LLM_CASES:
        q = case["question"]
        catalog = {k: dict(tools[k].inputSchema, description=(getattr(tools[k], "description", "") or "")[:120])
                   for k in core.tool_choices(q) if k in tools}
        payload = dict(question=q, file="", facts=[], feedback="", blocked_actions=[], as_of="", remaining=5,
                       tools=catalog, execution_order=[], previous=None)
        row = dict(case=case["name"], expected_tool=case["tool"])
        started = time.monotonic()
        try:
            d = await generate(model, core.PLANNER + core.SAFE, payload, core.Decision)
            row["tool"] = d.tool
            row["selection_ok"] = d.tool == case["tool"]
            args = json.loads(d.arguments_json or "{}") if d.tool else {}
            schema = tools[d.tool].inputSchema if d.tool in tools else {}
            fixed, errors, repairs = check_arguments(schema, args) if d.tool in tools else (args, ["unknown tool"], [])
            row.update(arguments=args, argument_errors=errors, argument_repairs=repairs,
                       arguments_ok=not errors and row["selection_ok"] and bool(case["check"](fixed)))
            if not row["arguments_ok"] or (case.get("web") and not web) or case["answer"] is None:
                row["executed"] = False
            else:
                data = (await client.call_tool(d.tool, fixed)).data
                row["executed"] = True
                fact = {"id": 1, "source": d.tool, "arguments": fixed,
                        "text": json.dumps(data, ensure_ascii=False)[:3000]}
                follow = dict(payload, facts=[fact], previous=d.model_dump(),
                              blocked_actions=[{"tool": d.tool, "args": json.dumps(fixed)[:200], "fact_id": 1}])
                final = await generate(model, core.PLANNER + " NEVER repeat blocked_actions; reuse their fact IDs." + core.SAFE,
                                       follow, core.Decision)
                row.update(answer=final.answer, citations=final.citations, repeated_call=bool(final.tool),
                           result_ok=_same(final.answer, case["answer"]) and 1 in final.citations)
        except Exception as exc:  # noqa: BLE001 - one failing case must not hide the others
            row.update(error=f"{type(exc).__name__}: {str(exc)[:200]}",
                       error_class="INFRASTRUCTURE_ERROR" if "connect" in str(exc).lower() or
                       type(exc).__name__ in ("ConnectError", "ConnectTimeout") else "MODEL_OUTPUT_FORMAT_ERROR")
        row["seconds"] = round(time.monotonic() - started, 1)
        row["ok"] = bool(row.get("selection_ok") and row.get("arguments_ok")
                         and (row.get("result_ok") or not row.get("executed")) and "error" not in row)
        if not row["ok"] and "error_class" not in row:
            row["error_class"] = ("MODEL_TOOL_SELECTION_ERROR" if not row.get("selection_ok") else
                                  "MODEL_ARGUMENT_ERROR" if not row.get("arguments_ok") else
                                  "MODEL_REASONING_ERROR")
        rows.append(row)
    return rows


def summary(rows):
    n = len(rows) or 1
    executed = [r for r in rows if r.get("executed")]
    return dict(cases=len(rows), passed=sum(r["ok"] for r in rows),
                tool_selection=round(sum(bool(r.get("selection_ok")) for r in rows) / n, 2),
                arguments=round(sum(bool(r.get("arguments_ok")) for r in rows) / n, 2),
                results=round(sum(bool(r.get("result_ok")) for r in executed) / len(executed), 2) if executed else None,
                errors={c: sum(r.get("error_class") == c for r in rows) for c in
                        sorted({r["error_class"] for r in rows if r.get("error_class")})})
