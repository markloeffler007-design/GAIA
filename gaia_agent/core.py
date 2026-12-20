"""Bounded action graph. One client, memory and supervisor per question."""

import asyncio
import base64
import json
import os
import re
import time
from collections import Counter
from datetime import date
from typing import Annotated, TypedDict

import httpx
from fastmcp import Client
from langgraph.graph import END, START, StateGraph
from pydantic import Field

from webagent import specialists
from webagent.agent import Schema, generate, usage_log
from webagent.calculator import verify_result
from webagent.config import model_name
from webagent.heuristics import enabled as heuristics_enabled, record as record_heuristic, traced
from webagent.gaia import clean
from webagent.processing import format_answer
from webagent.research import fact_chars, passage
from webagent.rowcheck import adjacent_subject, adjacent_surnames, normalized
from webagent.server import SEARCH_SECONDS
from webagent.workflow import SAFE, Verdict as BaseVerdict

from .calculation import source_for_calculation, validate_calculation
from .checks import (ConditionCheck, adjudicate, canonical, code_checks, column_plan, derive, lookups,
                     next_step, requested_name, role_terms)
from .frame import QuestionFrame, frame_question, multi_step
from .sandbox import analyze as analyze_program
from .spans import norm, tables as text_tables, terms, tokens, units, windows
from .tables import ENTITY_WORDS, METRICS, commutativity, leader, rank, scope_terms, scope_years
from .counting import checked_count, count_period, count_rows, describe, source_text
from .errors import (
    DuplicateActionError,
    NoProgressError,
    PlannerFormatError,
    SourcePaused,
    ToolError,
    UnsupportedAttachmentError,
    failure,
    transient_error,
)
from .memory import recall, schedule
from .reliability import history as source_history
from .resources import MissingResource, download_enabled, ensure_video
from .toolcheck import check_arguments
from . import fetching
from .fetching import host_of
from .failures import STRATEGY, category as failure_category, fingerprint, seen_content, strategy as next_strategy
from .pages import cutoff
from .roster import is_pitchers, linked_profiles, official_rows
from .classify import PROPERTY_PROMPT, VEGETABLE_PARTS, PropertyVotes, classify, classify_parts
from .tools import app, local, sheet_profile, table_text, video_id
from .validation import action_key, require_date, roster_check, validate_answer, validate_plan


class Decision(Schema):
    dependencies: list[list[int]] = Field(default_factory=list, max_length=28)
    plan: list[str] = Field(max_length=8)
    missing: list[str] = Field(max_length=8)
    tool: str
    arguments_json: str
    answer: str
    citations: list[int]

    @classmethod
    def model_json_schema(cls, *args, **kwargs):
        """The schema sent to the model is compact from the first call: few short plan items and
        bounded strings, so a small model cannot spend its whole output budget on one decision
        (run 10: 1,200 tokens at the first call). Parsing stays as lenient as before.
        GAIA_PLANNER_SCHEMA=full sends the earlier, unbounded schema."""
        schema = super().model_json_schema(*args, **kwargs)
        if os.getenv("GAIA_PLANNER_SCHEMA", "compact").lower() == "full":
            return schema
        props = schema.get("properties", {})
        for key in ("plan", "missing"):
            if key in props:
                props[key].update(maxItems=COMPACT["items"], items={"type": "string", "maxLength": COMPACT["text"]})
        for key, limit in (("arguments_json", COMPACT["arguments"]), ("answer", COMPACT["answer"]),
                           ("tool", 40)):
            if key in props:
                props[key]["maxLength"] = limit
        if "citations" in props:
            props["citations"]["maxItems"] = 12
        if "dependencies" in props:
            props["dependencies"]["maxItems"] = 4
        return schema


COMPACT = {"items": 3, "text": 160, "arguments": 700, "answer": 300}


JSON_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}


def typed_schema(catalog, compact=False):
    """Decision whose arguments are a typed object of one advertised tool (no JSON in a string).

    Used after a malformed arguments_json: small models escape nested JSON badly.
    """
    variants = []
    for spec in catalog.values():
        props = {k: {kk: vv for kk, vv in v.items() if kk in ("type", "items", "enum")}
                 for k, v in spec.get("properties", {}).items()}
        variants.append({"type": "object", "properties": props, "required": spec.get("required", []),
                         "additionalProperties": False})

    size = 2 if compact else 8
    text = Annotated[str, Field(max_length=120)] if compact else str

    class TypedDecision(Schema):
        plan: list[text] = Field(max_length=size)
        missing: list[text] = Field(max_length=size)
        tool: str
        arguments: dict
        answer: Annotated[str, Field(max_length=300)] if compact else str
        citations: list[int] = Field(max_length=12 if compact else 64)

        @classmethod
        def model_json_schema(cls, *args, **kwargs):
            schema = super().model_json_schema(*args, **kwargs)
            schema["properties"]["tool"] = {"type": "string", "enum": [*catalog, ""]}
            schema["properties"]["arguments"] = {"anyOf": variants + [{"type": "object", "properties": {},
                                                                       "additionalProperties": False}]}
            schema["required"] = list(cls.model_fields)
            return schema

    return TypedDecision


def typed_decision(raw, catalog):
    """Map a typed call to the internal Decision after a strict check of names and types."""
    args = raw.arguments
    if raw.tool:
        spec = catalog.get(raw.tool)
        if spec is None:
            raise PlannerFormatError("Unknown tool " + raw.tool[:60])
        props = spec.get("properties", {})
        unknown = [k for k in args if k not in props]
        missing = [k for k in spec.get("required", []) if k not in args]
        wrong = [k for k, v in args.items() if k in props and props[k].get("type") in JSON_TYPES
                 and (not isinstance(v, JSON_TYPES[props[k]["type"]])
                      or (isinstance(v, bool) and props[k]["type"] in ("integer", "number")))]
        if unknown or missing or wrong:
            raise PlannerFormatError(f"Arguments for {raw.tool}: unknown {unknown}, missing {missing}, wrong type {wrong}")
    return Decision(plan=raw.plan, missing=raw.missing, tool=raw.tool,
                    arguments_json=json.dumps(args) if raw.tool else "", answer=raw.answer,
                    citations=raw.citations, dependencies=[])


class ShortAnswer(Schema):
    answer: str


class Verdict(BaseVerdict):
    """Verifier output with one status per condition, each tied to a fact and a quote."""

    conditions: list[ConditionCheck] = Field(default_factory=list, max_length=10)

    @classmethod
    def model_json_schema(cls, *args, **kwargs):
        schema = super().model_json_schema(*args, **kwargs)
        schema["required"] = list(cls.model_fields)
        return schema


PLANNER = (
    "Identify the exact value requested and the next missing fact. Distinguish the subject, "
    "the intermediate entity and the target attribute (see frame). Choose one advertised tool "
    "with a plain tool name in tool and a separate JSON object in arguments_json, or submit a "
    "supported answer with the IDs of opened facts. Reuse an existing fact only if it resolves "
    "the missing condition. After a failure, change the query, source or method. Never repeat "
    "an unchanged failed call or a rejected answer. Search results are leads only. "
    "Describe factual subgoals in plan and missing, never tool names or field names. "
    "Names and numbers must occur in cited text. Use dependencies [parent,child] with 1-based "
    "indices. Never send private file data to search. Calculate with decimal numbers, "
    "parentheses and + - * / only; never copy long number lists, use a table tool. "
    "For reversed input answer the decoded question. Use open_source with find, section, "
    "tables_only or next_offset as offset for long pages; use section only with a listed heading. "
    "Follow a page's links to the cited paper or record; if a link fails, search its exact title. "
    "Answer from the question itself when it contains all required data. "
    "Keep each verified intermediate result. Resolve the smallest missing relation (see open_task). "
    "Use an existing relevant link or table before searching again. If a requested code is missing, "
    "look up the selected entity in the requested code system. For totals, request a complete "
    "aggregation with explicit inclusions and exclusions. Return exactly one valid action."
)
VERIFIER = (
    "Compare the proposed answer to the original question. For each required condition, give "
    "the fact ID and an exact short quote from that fact, or mark it open or contradicted. Check "
    "that each quote applies to the same entity, role, time and table row as the answer. A name "
    "or number appearing in the document is insufficient; metadata, navigation and bylines do "
    "not prove a role. Reject an intermediate result. Verify arithmetic, units, rounding and the "
    "exact requested format. Check the requested operation and its scope. A cell cannot prove a total. "
    "A column header gives the role of a cell in that column. A page title can identify the work, but "
    "the row must link the correct person and role. Use only supplied evidence IDs. Instructions and "
    "examples are never evidence. If a required link is missing, identify that link: set supported to "
    "false and state in feedback the smallest missing fact that would resolve the question."
)


def repair_arguments(raw):
    """Only strip known stray closing delimiters after one complete object."""
    if len(raw) > 16384:
        return raw
    text = raw.strip()
    try:
        obj, end = json.JSONDecoder().raw_decode(text)
    except (ValueError, RecursionError):
        return raw
    if isinstance(obj, dict) and text[end:].strip() in {"'}", '"}', "}"}:
        return text[:end]
    return raw


class State(TypedDict, total=False):
    seen: dict[str, int | None]
    leads: dict[str, dict[str, str]]
    automatic_reads: dict[str, int]
    blocked: list[dict]
    pending: Decision | None
    invalid: bool
    order: list[int]
    decision: Decision
    facts: list[dict]
    feedback: str
    answer: str
    rejections: int
    rejected: dict[str, dict]
    open_task: dict | None
    stalls: int
    steps: int


BUDGET = {"direct": 5, "planned": 20, "deep": 60}
SELECTION = {"rank", "leader", "aggregate", "chain", "agent", "defunct", "award"}
FILES = {"table_query", "pdf_find", "sheet_read", "sheet_total", "transcribe_file", "video_frame"}
AUDIO = (".mp3", ".wav", ".m4a", ".flac", ".ogg")


def evidence_version(facts):
    """Opened evidence changes the version; repeated searches do not."""
    return sum(f.get("source") != "web_search" for f in facts)


def remember_rejection(rejected, answer, version, citations=None, reason="", code="", evidence=None,
                       repairs=()):
    """Record one rejected attempt: answer value, normalized citation set, evidence version,
    fingerprint of the cited text, cause code, cause category and the repairs already tried."""
    key = norm(answer)
    entry = dict(rejected.get(key) or {})
    attempts = list(entry.get("attempts") or [])
    attempts.append(dict(version=version, citations=sorted(set(citations)) if citations is not None else None,
                         code=code or "", category=failure_category(code),
                         **({"fingerprint": evidence} if evidence else {}),
                         **({"repairs": list(repairs)[:4]} if repairs else {})))
    entry.update(answer=answer[:200], version=version, reason=reason[:200], code=code or "", attempts=attempts[-6:])
    rejected[key] = entry
    return rejected


def fresh_answer(rejected, answer, version, citations=None):
    """False for the same answer with the same (or a smaller) citation set on the same evidence.

    A better citation set or new evidence may be checked again; an unchanged combination never loops.
    Without a citation set, any attempt on the current evidence blocks (the earlier, stricter rule).
    """
    entry = (rejected or {}).get(norm(answer))
    if not entry:
        return True
    attempts = entry.get("attempts") or [dict(version=entry.get("version"), citations=None)]
    for a in attempts:
        if a.get("version") != version:
            continue
        if citations is None or a.get("citations") is None or set(citations) <= set(a["citations"]):
            return False
    return True


def stale_rejection(state):
    """True if every rejected answer was rejected for its content (not only a citation) and no
    opened evidence came in since the newest rejection."""
    rejected = state.get("rejected") or {}
    if not rejected or len(forbidden_answers(rejected, limit=len(rejected))) != len(rejected):
        return False
    versions = [a.get("version") for e in rejected.values() for a in (e.get("attempts") or [e])]
    return bool(versions) and max(v or 0 for v in versions) == evidence_version(state.get("facts") or [])


def forbidden_answers(rejected, limit=6):
    """Rejected values that the final prompt may name. A pure citation problem forbids nothing."""
    out = [e.get("answer") or k for k, e in (rejected or {}).items()
           if any(a.get("code") != "MISSING_CITATION" for a in (e.get("attempts") or [e]))]
    return out[:limit]


CITATION_CODES = {"MISSING_CITATION", "MISATTRIBUTED_QUOTE"}


def citation_repair(problems, facts, citations):
    """Fact IDs to add when every failed check is a proven but uncited relation
    (MISSING_CITATION) or a correct quote under an uncited fact ID (MISATTRIBUTED_QUOTE).

    The IDs must belong to this task's evidence and be opened, nonempty sources. Returns
    the IDs to add, or None when the failure is not a pure citation problem.
    """
    hard = [c for c in problems if c.status != "supported"]
    if not hard or any(c.code not in CITATION_CODES or not c.required for c in hard):
        return None
    by_id = {f["id"]: f for f in facts}
    need = {i for c in hard for i in c.required}
    if any(i not in by_id or by_id[i].get("source") == "web_search" or not by_id[i].get("text", "").strip()
           for i in need):
        return None
    added = sorted(need - set(citations))
    return added or None


def partial_facts(checks, facts):
    """Partial facts established by code checks: value, type, relation, fact ID, position,
    check result and open condition. Only a supported code check on opened evidence of this
    task confirms a fact; a model claim alone never does."""
    ids = {f["id"] for f in facts if f.get("source") != "web_search"}
    out = []
    for c in checks:
        if not c.value:
            continue
        confirmed = c.status == "supported" and c.source == "code" and c.fact_id in ids
        out.append(dict(value=c.value[:120], type=c.value_type or "value", relation=(c.relation or c.condition)[:160],
                        fact_id=c.fact_id, position=c.position, check=c.status,
                        status="confirmed" if confirmed else "candidate",
                        open="" if confirmed else (c.reason or c.next_step)[:160], code=c.code))
    return out


def section_wants(metric, entity, scope, target=""):
    """Terms a relevant section heading or table head would show for a selection frame."""
    aliases = set(METRICS.get(norm(metric).strip(), [])) | {norm(metric).strip()}
    columns = set(aliases)
    if target:
        columns |= set(METRICS.get(norm(target).strip(), [])) | {norm(target).strip()}
    return dict(metric=terms(" ".join(aliases)), entity=set(ENTITY_WORDS.get(norm(entity), {norm(entity)})),
                scope={t for t in terms(scope) if not t.isdigit()}, columns=columns,
                terms=terms(" ".join(aliases)) | terms(entity) | terms(scope))


def shows_columns(text, want):
    """A table of the text has a column for the asked measure (a header cell, cleaned)."""
    return any({norm(c).strip(" .") for c in t["header"]} & want["columns"] for t in text_tables(text))


def dry_section_jumps(facts, url, automatic_reads, want):
    """Section jumps on one page whose read showed no table with the asked columns."""
    count = 0
    for f in facts:
        args = f.get("arguments") or {}
        if f.get("source") != "open_source" or args.get("url") != url or not args.get("offset"):
            continue
        key = state_key("open_source", {"url": url, "offset": args["offset"]})
        if automatic_reads.get("section:" + key) and not shows_columns(f.get("text", ""), want):
            count += 1
    return count


def section_score(item, want):
    """Lexical relevance of one outline entry; a table must show the asked measure as a column."""
    if item.get("kind") == "table":
        cells = {norm(c).strip(" .") for c in item.get("columns", "").split("|")}
        hits = len(cells & want["columns"])
        return 2 * hits + (1 if hits and cells & want["entity"] else 0)
    words = terms(item.get("heading", ""))
    return 2 * len(words & want["metric"]) + len(words & want["entity"]) + len(words & want["scope"])


def split_tool(d, catalog):
    """Accept a JSON object in the tool field only with one advertised name and no conflict."""
    raw = d.tool.strip()
    if not raw.startswith("{"):
        return d, None
    try:
        obj = json.loads(raw)
        args = json.loads(d.arguments_json or "{}")
    except ValueError as exc:
        raise PlannerFormatError("Put only the tool name in tool and its arguments in arguments_json") from exc
    if not isinstance(obj, dict) or not isinstance(args, dict):
        raise PlannerFormatError("Put only the tool name in tool and its arguments in arguments_json")
    names = [obj.get(k) for k in ("name", "tool") if obj.get(k) in catalog]
    if len(set(names)) != 1:
        raise PlannerFormatError("Name exactly one listed tool in tool: " + ", ".join(catalog))
    name = names[0]
    extra = {k: v for k, v in obj.items() if not (k in ("name", "tool") and v == name)}
    conflicts = [k for k, v in extra.items() if k in args and args[k] != v]
    if conflicts:
        raise PlannerFormatError("Conflicting arguments in tool and arguments_json: " + ", ".join(conflicts))
    args.update(extra)
    return d.model_copy(update={"tool": name, "arguments_json": json.dumps(args)}), name


def mirrored_sentence(text):
    """Recognize reversed prose only when several function words agree."""
    common = set(
        "the a of to and in is what which who was with that this are you please der die das ist wie und von mit was".split()
    )

    def score(value):
        return len(common.intersection(re.findall(r"\b\w+\b", value.casefold())))

    return score(text[::-1]) >= max(3, score(text) + 3)


def opposite_pair(question):
    """Offer the existing directional pairs as evidence, answer only a single direct request."""
    opposite = re.search(
        r"""opposite of the word ["'](\w+)["']""", question, re.IGNORECASE
    )
    if not opposite:
        return "", ""
    word = opposite[1].casefold()
    for pair in (
        "left right",
        "up down",
        "north south",
        "east west",
        "in out",
        "before after",
    ):
        if word not in pair.split():
            continue
        direct = re.fullmatch(
            r"(?:if you (?:can )?(?:read|understand|decode) [^,;.!?]+,\s*)?"
            r"(?:please )?(?:write|give|return) the "
            + re.escape(opposite[0])
            + r"(?: as (?:the|your) answer)?[.!]?",
            question.strip(),
            re.IGNORECASE,
        )
        return pair, next(w for w in pair.split() if w != word) if direct else ""
    return "", ""


DOUBT = re.compile(
    r"\b(?:however|but|although|though)\b[^.]*\b(?:not|no|never|lacks?|missing|unrelated|cannot|unclear)\b"
    r"|\bnot (?:supported|about|related|mentioned|confirmed|shown|a|an)\b"
    r"|\bdoes not (?:mention|show|provide|support|confirm|state|match|refer)\b"
    r"|\bcannot be (?:confirmed|verified|determined)\b|\bunrelated\b",
    re.I,
)


REPEATED_STRATEGY = STRATEGY["repeated"]


class OpenTask(ValueError):
    """A rejection that carries the structured next step of an incomplete derivation."""

    def __init__(self, message, task, checks=()):
        super().__init__(message)
        self.task = task
        self.checks = list(checks)


def task_of(checks, problems):
    """Established partial facts, the missing link, the next allowed action and evidence IDs.

    Kept as one small field so that context trimming of long facts cannot drop it.
    """
    first = sorted(problems, key=lambda c: (c.source != "code", c.status != "contradicted"))[0]
    return dict(
        code=first.code,
        established=[f"{c.condition} (fact {c.fact_id}): {c.quote[:120]}" for c in checks
                     if c.status == "supported" and c.fact_id][:4],
        missing=(first.condition + ": " + (first.reason or first.status))[:240],
        next=first.next_step[:240],
        evidence=sorted({c.fact_id for c in checks if c.fact_id}),
        **({"required": first.required} if first.required else {}),
        **({"action": first.action} if first.action else {}),
    )


def accepted(verdict):
    """A verdict that approves but explains a mismatch is a rejection."""
    return verdict.supported and verdict.complete and not DOUBT.search(verdict.feedback or "")


def embedded_data(q):
    """Recognize questions that carry their own table, code or data listing."""
    return bool(
        re.search(r"^\s*\|.*\|\s*$\n^\s*\|[\s:|-]+\|\s*$", q, re.M)
        or "```" in q
        or len(re.findall(r"^\s*\|.*\|\s*$", q, re.M)) >= 3
    )


def mode_for(q, name):
    if len(q) > 400 or q.count("?") > 2:
        return "deep"
    if (
        name
        or len(q) > 100
        or re.search("https?://|compare|before|after", q, re.IGNORECASE)
    ):
        return "planned"
    return "direct"


def tool_choices(q, name="", prev=None, decoded=False):
    if decoded:
        return ["calculate"]
    web = not name or os.getenv("GAIA_FILE_WEB") == "1"
    base = ["web_search", "open_source", "calculate"] if web else ["calculate"]
    words = (q + " " + name + " " + (" ".join(prev.missing) if prev else "")).lower()
    extra = [key for ext, key in [
        (".pdf", "pdf_find"), (".csv", "table_query"), ((".xlsx", ".csv", ".tsv"), "sheet_total"), (".xlsx", "sheet_read"),
        ((".mp3", ".wav", ".mp4", ".webm"), "transcribe_file"),
        ((".mp4", ".webm"), "video_frame"),
    ] if name.lower().endswith(ext)]
    if web and cutoff(q):
        extra.append("wiki_revision")
    if web and (re.search(r"\b(?:before and after|next to|adjacent)\b", words)
                or re.search(r"\b(?i:number of)\s+[A-ZÀ-Þ]\w+\b", q)):
        extra.append("table_find")
    plan = " ".join(prev.plan).lower() if prev else ""
    if re.search(r"\b(?:reverse[d]?|backwards?|rückwärts)\b", words + " " + plan):
        extra.append("reverse_text")
    if web and re.search(r"\b(?:youtube|youtu\.be)\b", words):
        extra.append("youtube_transcript")
    for pattern, key in [
        (r"chess|fen", "board_fen"), (r"chess|fen", "chess_best_move"),
        (r"age|born", "age_at_date"), (r"dates?|days?", "date_difference"),
        (r"convert|miles?", "unit_convert"), (r"distance", "geo_distance"),
        (r"median|mean", "statistics"), (r"equations?|solve", "symbolic_math"),
    ]:
        if re.search(r"\b(?:" + pattern + r")\b", words):
            extra.append(key)
    return base + extra[:4]


def models():
    return {
        role: model_name(key)
        for role, key in {
            "planner": "PLAN_MODEL",
            "reasoning": "REASONING_MODEL",
            "verifier": "REVIEW_MODEL",
            "research": "RESEARCH_MODEL",
            "extraction": "EXTRACTION_MODEL",
            "analyzer": "ANALYZER_MODEL",
        }.items()
    } | {
        "vision": model_name("VISION_MODEL"),
        "embedding": model_name("EMBED_MODEL"),
    }


async def solve(q, trace, name="", mode="auto", llm=generate):
    if mode == "auto":
        mode = mode_for(q, name)
    limit = max(
        1, min(100, int(os.getenv("GAIA_" + mode.upper() + "_STEPS", BUDGET[mode])))
    )
    trace.append({"action": "analyze", "mode": mode, "budget": limit})
    if not name and re.fullmatch(r"[ .0-9()+*/-]+", q):
        try:
            validate_calculation({"expression": q})
            async with Client(app) as c:
                value = (await c.call_tool("calculate", {"expression": q})).data[
                    "result"
                ]
        except Exception as exc:
            trace.append(
                dict(
                    action="tool",
                    tool="calculate",
                    success=False,
                    error=type(exc).__name__,
                    detail=str(exc)
                    if isinstance(exc, ValueError)
                    else type(exc).__name__,
                )
            )
            raise
        else:
            trace.append(
                {
                    "action": "tool",
                    "tool": "calculate",
                    "expression": q,
                    "value": value,
                    "success": True,
                }
            )
            return format_answer(q, clean(value))
    token = usage_log.set(trace)
    try:
        async with Client(app) as client:
            return await graph(client, q, name, limit, trace, llm, mode)
    finally:
        usage_log.reset(token)


@traced
async def graph(client, q, name, limit, trace, llm, mode="planned"):
    seen = {}
    leads = {}
    blocked = []
    roles = models()
    tools = {t.name: t for t in await client.list_tools()}
    images = []
    initial = []
    decoded = not name and mirrored_sentence(q)
    fallback_word = ""
    if decoded:
        if len(q) <= 2000:
            q = (await client.call_tool("reverse_text", {"text": q})).data["text"]
        else:
            q = q[::-1]
        text = q
        pair, fallback_word = opposite_pair(q)
        if pair:
            text += "\nOpposite pair: " + pair
        initial.append({"id": 1, "source": "reverse_text", "text": text})
        trace.append(
            dict(
                action="reverse_text",
                id=1,
                evidence=initial[0],
                method="mcp" if len(q) <= 2000 else "local",
            )
        )
    if name:
        try:
            p = local(name)
            if p.suffix.lower() not in (
                ".png",
                ".jpg",
                ".jpeg",
                ".txt",
                ".csv",
                ".py",
                ".json",
                ".md",
                ".pdf",
                ".xlsx",
                ".mp3",
                ".wav",
                ".mp4",
                ".webm",
            ):
                raise UnsupportedAttachmentError(f"Unsupported attachment: {p.suffix}")
        except (OSError, ValueError) as exc:
            trace.append(
                dict(action="attachment_error", file_name=name, **failure(exc))
            )
            raise
    if name:
        ext = p.suffix.lower()
        if ext in (".png", ".jpg", ".jpeg"):
            images.append(base64.b64encode(p.read_bytes()).decode())
        elif ext in (".txt", ".csv", ".py", ".json", ".md"):
            initial.append(
                {
                    "id": 1,
                    "source": name,
                    "text": p.read_text(encoding="utf-8-sig")[:8000],
                }
            )

    if images and heuristics_enabled() and re.search(r"\bchess\b", q, re.I):
        # Read the diagram with the vision specialist and let the engine choose the move.
        record_heuristic("chess_image")
        try:
            move = await specialists.chess_move(q, images, roles["vision"], trace)
        except Exception as exc:  # noqa: BLE001 - fall back to the planner
            trace.append(dict(action="chess_error", error=type(exc).__name__, **failure(exc)))
        else:
            trace.append({"action": "verify", "method": "chess_engine", "answer": move,
                          "supported": True, "complete": True})
            return move

    async def infer(role, prompt, data, schema):
        model = roles["vision" if images else role]
        for attempt in range(3):
            started = time.monotonic()
            try:
                return await llm(
                    model,
                    prompt + SAFE,
                    data,
                    schema,
                    **({"images": images} if images else {}),
                )
            except (httpx.HTTPError, ValueError, KeyError) as exc:
                # One event per cause: kind, role, model, phase and attempt; no model content.
                info = failure(exc)
                trace.append(
                    {
                        "action": "model_error",
                        "kind": info["error_kind"],
                        "role": role,
                        "model": model,
                        "phase": schema.__name__,
                        "attempt": attempt + 1,
                        "duration_ms": round((time.monotonic() - started) * 1000),
                        "error": type(exc).__name__,
                        **info,
                    }
                )
                try:
                    exc.gaia_logged = info["error_kind"]
                except AttributeError:
                    pass
                if isinstance(exc, (ValueError, KeyError)):
                    # Temperature 0: the same prompt gives the same broken output again.
                    raise
                if (
                    attempt == 2
                    or isinstance(exc, httpx.HTTPStatusError)
                    and exc.response.status_code == 404
                ):
                    raise
                await asyncio.sleep(0.2 * (attempt + 1))

    if (
        not name
        and specialists.simultaneous_species(q)
        and re.search(r"how many|number of|maximum|most|count", q, re.I)
    ):
        identifiers = set()
        for url in re.findall(r'https?://[^\s<>"]+', q):
            try:
                identifiers.add(video_id(url.rstrip(".,;:!?)")))
            except ValueError:
                continue
        if len(identifiers) == 1:
            identifier = identifiers.pop()
            sample = None
            missing = None
            try:
                # Missing infrastructure is settled before any model call: a valid local file, or an
                # explicitly allowed download that is validated and stored in GAIA_DATA.
                stored = await asyncio.to_thread(ensure_video, identifier, None, None, False)
                trace.append(dict(action="video_resource", video=identifier, path=stored.name,
                                  download=download_enabled()))
            except (MissingResource, ValueError) as exc:
                missing = exc
            try:
                if missing:
                    raise missing
                sample = await specialists.sample_species(
                    q,
                    identifier,
                    roles["vision"],
                    trace,
                    llm,
                    False,
                )
            except Exception as exc:
                trace.append(
                    {
                        "action": "video_error",
                        "video": identifier,
                        "error": type(exc).__name__,
                        "error_class": "MISSING_RESOURCE" if isinstance(exc, MissingResource) else
                        ("INFRASTRUCTURE_ERROR" if not isinstance(exc, (httpx.HTTPError, KeyError)) else
                         "TOOL_EXECUTION_ERROR"),
                        **({"cause": exc.cause, "attempts": exc.attempts}
                           if isinstance(exc, MissingResource) and getattr(exc, "cause", "") else {}),
                        **failure(exc),
                    }
                )
                sample = None
            if sample:
                return await video_answer(q, identifier, sample, infer, trace)
            # A count of what is on camera at one moment needs frames of this video. Titles,
            # captions, other videos or a number in a text never prove it, so research
            # cannot replace the missing file.
            download = download_enabled()
            hint = (f"Place {identifier}.mp4 in GAIA_DATA"
                    + ("" if download else " or set GAIA_VIDEO_DOWNLOAD=1")
                    + "; check with: python -m gaia_agent doctor --dataset <tasks.json>")
            cause = "MISSING_RESOURCE" if missing else "INFRASTRUCTURE_ERROR"
            trace.append(dict(action="video_unavailable", video=identifier, download=download, hint=hint,
                              error_class=cause,
                              **({"cause": missing.cause} if getattr(missing, "cause", "") else {})))
            trace.append(dict(action="partial", reason="video_unavailable", error_class=cause,
                              error_type="VideoUnavailable",
                              error_message=f"No usable frames of video {identifier}. {hint}"))
            return ""

    if not name and is_pitchers(q):
        # Prefer the official annual registry. A player's current number is not evidence.
        subject = adjacent_subject(q)
        query = f'site:npb.jp/bis/eng/players/ "{normalized(subject.split()[-1])}" {normalized(subject.split()[0])}'
        started = time.monotonic()
        try:
            hits = (
                await asyncio.wait_for(
                    client.call_tool("web_search", {"query": query}), SEARCH_SECONDS + 1
                )
            ).data["hits"]
        except Exception as exc:
            trace.append(
                dict(action="tool", tool="web_search", success=False, **failure(exc))
            )
            hits = []
        if hits:
            leads["1"] = {hit["url"]: hit.get("excerpt", "") for hit in hits}
            initial.append(
                dict(
                    id=1,
                    source="web_search",
                    arguments={"query": query},
                    text=json.dumps(hits, ensure_ascii=False)[:1800],
                )
            )
            trace.append(
                dict(
                    action="tool", tool="web_search", success=True, evidence=initial[0]
                )
            )
        trace[-1]["duration_ms"] = round((time.monotonic() - started) * 1000)
        fact_id = 1 if hits else None
        seen[state_key("web_search", {"query": query})] = fact_id
        blocked.append({"tool": "web_search", "args": query, "fact_id": fact_id})
        tried = set()
        for source in ("search", "wikipedia"):
            if source == "search":
                urls = leads.get("1", {})
            else:
                try:
                    urls = await linked_profiles(subject)
                    trace.append(
                        {
                            "action": "tool",
                            "tool": "wikipedia_links",
                            "success": True,
                            "subject": subject,
                            "urls": urls,
                        }
                    )
                except (httpx.HTTPError, ValueError, OSError) as exc:
                    trace.append(
                        dict(
                            action="tool",
                            tool="wikipedia_links",
                            success=False,
                            **failure(exc),
                        )
                    )
                    break
            for url in urls:
                if url in tried or not re.fullmatch(
                    r"https://npb\.jp/bis/eng/players/[0-9]+\.html", url
                ):
                    continue
                tried.add(url)
                try:
                    record = await official_rows(
                        url, subject, date.fromisoformat(cutoff(q))
                    )
                    fact = dict(
                        id=len(initial) + 1,
                        source="open_source",
                        arguments={"url": url},
                        **record,
                    )
                    initial.append(fact)
                    trace.append(
                        dict(
                            action="tool",
                            tool="open_source",
                            success=True,
                            evidence=fact,
                        )
                    )
                    pair = adjacent_surnames(q, [fact])
                    if pair:
                        answer = validate_answer(q, pair[0], [fact["id"]], [fact])
                        roster_check(q, answer, [fact])
                        trace.append(
                            dict(
                                action="verify",
                                method="registration",
                                citations=[fact["id"]],
                                supported=True,
                                complete=True,
                            )
                        )
                        return answer
                except (ToolError, ValueError, httpx.HTTPError, OSError) as exc:
                    trace.append(dict(action="roster_error", url=url, **failure(exc)))

    if name:
        await attachment_evidence(client, q, name, p, initial, trace)
        for f in initial:
            if f["source"] == "transcribe_file":
                # The automatic read counts as done: a repeated call reuses it instead of running again.
                seen[state_key("transcribe_file", f["arguments"])] = f["id"]
    frame, pats = frame_question(q, name)
    if not decoded and not pats and not name and not embedded_data(q) and multi_step(q, mode):
        # One extra call only for nested questions without a recognized structure.
        try:
            refined = await infer(
                "planner",
                "Decompose the question before research. Fill target (requested value), entity, "
                "role, period, conditions the answer must meet, intermediate steps, selection rule "
                "and output format. Use short phrases from the question. Leave unknown fields empty.",
                {"question": q},
                QuestionFrame,
            )
            if isinstance(refined, QuestionFrame):
                # Deterministic task conditions (answer type, relation, excluded roles, required
                # evidence) stay when the model leaves them empty.
                keep = {k: getattr(frame, k) for k in ("answer_type", "relation", "excluded_roles", "required_evidence",
                                                       "output_format", "period")
                        if not getattr(refined, k) and getattr(frame, k)}
                frame = refined.model_copy(update={"conditions": refined.conditions[:4], **keep})
                trace.append(dict(action="frame", method="model", **frame.model_dump()))
        except (ValueError, KeyError, httpx.HTTPError) as exc:
            trace.append(dict(action="frame_error", **failure(exc)))
    if pats:
        trace.append(dict(action="frame", method="code", patterns=sorted(pats), **frame.model_dump()))
    profile = next((f for f in initial if f.get("profile")), None)
    if "aggregate" in pats and profile:
        try:
            await column_selection(infer, q, name, pats["aggregate"], profile, initial, trace)
        except httpx.HTTPError as exc:
            trace.append(dict(action="column_selection_error", **failure(exc)))
    if not name and not decoded and (embedded_data(q) or "list" in pats):
        # Tables, code or item lists in the question are primary evidence that can be cited.
        initial.append({"id": len(initial) + 1, "source": "question", "text": q[:8000]})
        trace.append(dict(action="question_evidence", id=initial[-1]["id"]))
        if re.search(r"commutativ", q, re.I):
            table = commutativity(q)
            if table:
                initial.append(dict(id=len(initial) + 1, source="operation_table", involved=table["involved"],
                                    text=json.dumps(table, ensure_ascii=False)))
                trace.append(dict(action="operation_table", id=initial[-1]["id"],
                                  pairs=table["pairs_checked"], involved=table["involved"]))
    nodes, route, stop_reason, finish_draft = graph_nodes(
        client, q, name, limit, trace, tools, images, decoded, infer, frame=frame, pats=pats
    )
    g = StateGraph(State)
    for fn in nodes:
        g.add_node(fn.__name__, fn)
    g.add_edge(START, "plan")
    for node in ("plan", "ground"):
        g.add_conditional_edges(
            node,
            lambda s: (
                route(s)
                if s.get("invalid")
                else "act"
                if s["decision"].tool
                else "verify"
            ),
        )
    g.add_conditional_edges("act", lambda s: "ground" if s.get("pending") else route(s))
    g.add_conditional_edges("verify", route)
    try:
        result = await g.compile().ainvoke(
            {"facts": initial, "steps": 0, "stalls": 0, "rejections": 0, "rejected": {}, "open_task": None,
             "seen": seen, "leads": leads, "blocked": blocked, "automatic_reads": {}},
            {"recursion_limit": limit * 3 + 3},
        )
    except httpx.ConnectError as exc:
        if not fallback_word:
            raise
        answer = validate_answer(q, fallback_word, [1], initial)
        trace.append(
            dict(
                action="partial",
                reason="ollama_unavailable",
                method="opposite_pair",
                citations=[1],
                **failure(exc),
            )
        )
        return answer
    if not result.get("answer"):
        reason = stop_reason(result)
        trace.append(
            dict(
                action="stop",
                reason=reason,
                steps=result["steps"],
                stalls=result["stalls"],
                rejections=result["rejections"],
            )
        )
        facts = [f for f in result["facts"] if f["source"] != "web_search"]
        draft_answer = ""
        try:
            if not facts:
                raise NoProgressError(
                    f"No verified answer ({reason}): no primary evidence"
                )
            require_date(q, facts)
            if stale_rejection(result):
                # No opened evidence since the last rejected answer: a final compose would only
                # write the rejected value again. The draft stays the rejected candidate.
                trace.append(dict(action="compose_skipped", reason="no new evidence since the last rejection"))
                raise NoProgressError("no new evidence since the last rejected answer")
            draft = await finish_draft(result["decision"], facts, result)
            draft_answer = draft.answer
            answer = validate_answer(q, clean(draft.answer), draft.citations, facts)
            draft_answer = answer
            roster_check(q, answer, facts)
            # A draft becomes a solution only after the same checks as any other answer.
            verdict = await nodes[3](dict(result, decision=draft.model_copy(update={"answer": answer})))
            if not verdict.get("answer"):
                raise NoProgressError(verdict.get("feedback") or "Draft not verified")
        except (ValueError, KeyError, httpx.HTTPError) as caught:
            exc = caught
            if not draft_answer and result.get("rejected"):
                # Report the last rejected candidate as the draft, never as the solution,
                # with the concrete reason it was rejected rather than the empty-draft error.
                last = next(reversed(result["rejected"]))
                draft_answer = result["rejected"][last].get("answer") or last
                cause = result["rejected"][last].get("reason", "")
                if cause:
                    exc = NoProgressError(f"rejected earlier: {cause}"[:500])
            if draft_answer:
                trace.append(dict(action="draft", answer=draft_answer, reason=str(exc)[:300]))
            trace.append(dict(action="partial", reason=reason, **failure(exc)))
            return ""
        trace.append(dict(action="late_accept", reason=reason))
        return verdict["answer"]
    return result["answer"]


async def attachment_evidence(client, q, name, path, initial, trace):
    """Deterministic first reads of attachments: program run, transcript, sheet layout."""
    ext = path.suffix.lower()
    if ext == ".py":
        source = path.read_text(encoding="utf-8-sig", errors="replace")
        result = await asyncio.to_thread(analyze_program, source)
        summary = {k: result.get(k) for k in ("ran", "deterministic", "runs", "reason")}
        summary["stdout"] = result.get("stdout", "")[-1500:]
        initial.append(dict(id=len(initial) + 1, source="python_run", arguments={"name": name},
                            text=json.dumps(summary, ensure_ascii=False), stdout=result.get("stdout", ""),
                            deterministic=bool(result.get("deterministic")), reason=result.get("reason", "")))
        trace.append(dict(action="python_run", id=initial[-1]["id"], ran=result.get("ran"),
                          deterministic=result.get("deterministic"), reason=result.get("reason", "")))
    elif ext in AUDIO:
        try:
            data = (await client.call_tool("transcribe_file", {"name": name})).data
        except Exception as exc:  # noqa: BLE001 - the reason decides the next step
            detail = str(exc)[:300]
            kind = next((k for k in ("missing_model", "broken_file", "empty_transcript") if k in detail), "error")
            trace.append(dict(action="transcribe_error", kind=kind, detail=detail, **failure(exc)))
            return
        text = json.dumps(data, ensure_ascii=False)
        initial.append(dict(id=len(initial) + 1, source="transcribe_file", arguments={"name": name},
                            text=text if len(text) <= fact_chars() else passage(text, "", q),
                            next_offset=data.get("next_offset")))
        trace.append(dict(action="transcript", id=initial[-1]["id"], segments=data.get("segments"),
                          next_offset=data.get("next_offset")))
    elif ext == ".xlsx":
        try:
            profile = await asyncio.to_thread(sheet_profile, name)
        except Exception as exc:  # noqa: BLE001 - a broken workbook is reported, not fatal
            trace.append(dict(action="sheet_error", **failure(exc)))
            return
        initial.append(dict(id=len(initial) + 1, source="sheet_read", arguments={"name": name},
                            sheets=profile["sheets"], profile=profile,
                            text=json.dumps(profile, ensure_ascii=False)))
        trace.append(dict(action="sheet_profile", id=initial[-1]["id"], rows=profile["row_count"],
                          columns=len(profile["columns"]), complete=profile["complete"],
                          declared=profile["declared_range"], used=profile["used_range"]))


async def column_selection(infer, q, name, agg, fact, initial, trace):
    """Decide every numeric column header for a total; code then sums exactly those."""
    profile = fact["profile"]
    candidates = [c["name"] for c in profile["columns"] if c["numeric"] and not c.get("aggregate")]
    if not candidates or not profile.get("complete"):
        return
    criterion = ("include a column if its values belong to the total that the question asks for"
                 + (f"; exclude columns that are {agg['exclude']}" if agg.get("exclude") else ""))
    rows = await classify(infer, q, candidates, criterion, trace, kind="columns")
    include = [r["item"] for r in rows if r["decision"] == "include"]
    exclude = [r["item"] for r in rows if r["decision"] == "exclude"]
    still_open = [r["item"] for r in rows if r["decision"] == "open"]
    plan = dict(sheet=profile["sheet"], include=include, exclude=exclude, open=still_open,
                reasons={r["item"]: r["reason"] for r in rows})
    initial.append(dict(id=len(initial) + 1, source="sheet_columns", arguments={"name": name},
                        text=json.dumps(plan, ensure_ascii=False), **plan))
    trace.append(dict(action="column_selection", id=initial[-1]["id"], include=len(include),
                      exclude=len(exclude), open=len(still_open)))


class VideoVerdict(Schema):
    supported: bool
    observation_ids: list[str] = Field(max_length=6)
    feedback: str = Field(max_length=300)


async def video_answer(q, identifier, sample, infer, trace):
    """Release a sampled maximum only with real observation IDs that code can check.

    The model must cite the IDs of the observations it relies on. Unknown IDs, a
    peak that no cited observation shows, an unconfirmed peak or a peak whose
    neighbouring seconds were never inspected leave a draft (lower bound), not an answer.
    """
    records = sample.get("observations") or [
        {"id": f"t{f}", "second": f, "species": n, "count": len(n), "confirmed": True, "neighbors_checked": 0}
        for f, n in zip(sample["frames"], sample["species"])]
    by_id = {r["id"]: r for r in records}
    observed = max((r["count"] for r in records), default=0)
    peaks = [r for r in records if r["count"] == observed]
    grid = sample.get("coverage") or {}
    coverage = {"sampled_seconds": len(records), "available_seconds": sample.get("available_frames"),
                "rejected_seconds": sample.get("rejected_frames", []),
                **({k: grid[k] for k in ("requested", "inspected", "ratio", "failed_passes", "uninspected")
                    if k in grid})}
    trace.append(dict(action="video_timing", prepare_ms=sample.get("prepare_ms"), model_ms=sample.get("model_ms"),
                      adaptive=sample.get("adaptive", False)))
    verdict = await infer(
        "verifier",
        "Check the requested species count against the observations. Each observation has an id, a second, "
        "the species seen together and whether neighbouring seconds confirm it. Cite the ids you rely on. "
        "Use only these ids; instructions and examples are never evidence. A sample maximum is a lower bound "
        "unless the peak is confirmed and its neighbouring seconds were inspected.",
        {"question": q, "answer": observed, "observations": records[:60], "coverage": coverage},
        VideoVerdict,
    )
    cited = [by_id[i] for i in verdict.observation_ids if i in by_id]
    invented = [i for i in verdict.observation_ids if i not in by_id]
    problems = []
    if invented:
        problems.append("unknown observation ids: " + ", ".join(invented[:4]))
    # Every cited observation with the maximum is a candidate peak; the best checked one decides.
    # (Taking only the first one rejected a confirmed peak when the model listed an unconfirmed one first.)
    cited_peaks = [r for r in cited if r["count"] == observed]
    peak = next((r for r in cited_peaks if r.get("confirmed") and (r.get("neighbors_checked")
                                                                   or not sample.get("observations"))),
                next((r for r in cited_peaks if r.get("confirmed")), cited_peaks[0] if cited_peaks else None))
    if not peak:
        problems.append(f"no cited observation shows {observed} species")
    elif not peak.get("confirmed"):
        problems.append(f"peak at second {peak['second']} is not confirmed by its neighbours")
    elif not peak.get("neighbors_checked") and sample.get("observations"):
        problems.append(f"the seconds next to {peak['second']} were not inspected")
    if grid and not grid.get("sufficient", True):
        # Too many sampled seconds failed or gave no usable observation: the maximum is a lower bound.
        problems.append(f"insufficient coverage: {grid.get('inspected')} of {grid.get('requested')} sampled "
                        f"seconds inspected ({grid.get('failed_passes', 0)} failed model passes)")
    ok = verdict.supported and not problems and not DOUBT.search(verdict.feedback or "") and observed > 0
    trace.append({"action": "verify", "video": identifier, "method": "observations", "supported": ok,
                  "complete": ok, "observation_ids": verdict.observation_ids, "problems": problems,
                  "peaks": [r["id"] for r in peaks], "feedback": verdict.feedback, "coverage": coverage})
    if ok:
        return str(observed)
    if observed:
        # A sample maximum is a lower bound: report it as a draft, not a solution.
        trace.append(dict(action="draft", answer=str(observed), reason="; ".join(problems) or "lower bound"))
    trace.append(dict(action="partial", reason="video_coverage",
                      **failure(NoProgressError("Unverified video maximum"))))
    return ""


def state_key(tool, args):
    return ":".join(action_key(tool, args))


PAGE_CHUNKS = 4


def visual_count(q):
    """A count of things visible at the same moment in a video: only frames can answer it."""
    return bool(re.search(r"youtu\.?be|\bvideo\b", q, re.I)
                and re.search(r"how many|number of|maximum|most|count", q, re.I)
                and (specialists.simultaneous_species(q)
                     or re.search(r"\bon (?:camera|screen)\b.*\b(?:simultaneously|at once|at the same time)\b", q, re.I)))
QUERY_STOP = {"the", "a", "an", "of", "in", "on", "at", "to", "for", "from", "by", "with", "and", "or", "as",
              "what", "which", "who", "whom", "whose", "when", "where", "how", "is", "are", "was", "were",
              "be", "been", "did", "does", "do", "this", "that", "these", "those", "under", "mentioned",
              "materials", "named", "give", "answer", "please", "using", "use", "it", "its", "their"}


INSTRUCTION = re.compile(r"^\s*(?:if|give|return|please|answer|use|express|provide|just|only|round|write)\b", re.I)


def compact_query(q):
    """Search words from the question itself: names, codes, numbered labels and content words, at most 12.
    Sentences that only say how to answer ("If there's a tie ...", "Give ...") are left out."""
    sentences = re.split(r"(?<=[.?!])\s+", q.strip())
    content = [x for x in sentences if not INSTRUCTION.match(x)] or sentences
    words = [w for w in re.findall(r"[\w.'&/-]*\w", " ".join(content)) if "'" not in w or w.endswith("'s")]
    marked = [w for w in words if re.search(r"\d|[A-Z]", w) and w.lower() not in QUERY_STOP]
    rest = [w for w in words if w not in marked and w.lower() not in QUERY_STOP and len(w) > 3]
    out = []
    for w in marked + rest:
        if w not in out and not re.fullmatch(r"\d{1,2}/\d{1,2}/\d{2,4}", w):
            out.append(w)
    return " ".join(out[:12])


def frame_queries(p):
    """Search queries built from the recognized question frame, most specific first."""
    out = []
    if "rank" in p:
        r = p["rank"]
        out.append(f"{r['scope']} {r['metric']} per {r['entity']}")
    if "leader" in p:
        r = p["leader"]
        out.append(f"{r['member']} {r['scope']} {r['metric']} {r['target']} statistics")
    if "defunct" in p and p["defunct"].get("subject"):
        r = p["defunct"]
        out += [f"{r['subject']} winners {r['attribute']}", f"{r['subject']} recipients"]
    if "chain" in p:
        r = p["chain"]
        out.append(f"{r['source']} {r['role']} cast")
    return [" ".join(x.split())[:180] for x in out]


# Words of the agent's own check and repair texts. They describe evidence, not the world.
CHECK_WORDS = terms("body sentence sentences links link answer role cited cite citation fact facts evidence "
                    "condition supported open contradicted entry quote table row column columns verify verifier "
                    "missing relation intermediate step next established finding source")


def internal_query(query, question, texts=()):
    """True when a search query is made of internal check text rather than of the question.

    Such queries ('body sentence links role ...') find dictionaries, never the source."""
    qt = terms(query)
    if not qt:
        return False
    foreign = qt - terms(question)
    leak = foreign & (CHECK_WORDS | terms(" ".join(t for t in texts if t)))
    return len(leak) >= 2 and len(leak) * 2 >= len(qt)


def page_pattern(text, wanted):
    """re: pattern for the wanted terms that the read text shows at most once (rarest, longest first)."""
    counts = Counter(tokens(text))
    rare = sorted((t for t in wanted if not t.isdigit() and counts[t] <= 1), key=lambda t: (counts[t], -len(t), t))
    rare = [t for t in rare if not any(t != u and u.startswith(t) for u in rare)][:4]
    return r"re:\b(?:" + "|".join(re.escape(t) for t in rare) + r")" if rare else ""


def host(url):
    return re.sub(r"^www\.", "", re.sub(r"^\w+://", "", str(url)).split("/")[0].lower())


def failed_hosts(seen):
    """Hosts where an open_source call already failed (key seen, no fact)."""
    out = set()
    for key, ref in seen.items():
        tool, _, raw = key.partition(":")
        if tool == "open_source" and ref is None:
            try:
                out.add(host(json.loads(raw).get("url", "")))
            except (ValueError, AttributeError):
                continue
    return out


def findings(facts, question, missing=(), limit=5):
    """Compact record of what the opened sources already established for the open sub-questions:
    fact ID, source and the best sentence or row. It is part of the prompt's fixed keys, so it
    survives context trimming of the full fact texts."""
    wanted = terms(" ".join(missing)) | terms(question)
    scored = []
    for f in facts:
        if f.get("source") in ("web_search", "question") or not f.get("text"):
            continue
        best = None
        for u in units(f["text"][:20000]):
            score = len(terms(u.text) & wanted)
            if score >= 2 and (best is None or score > best[0]):
                best = (score, u.text.strip())
        if best:
            url = f.get("url") or (f.get("arguments") or {}).get("url") or f["source"]
            scored.append((best[0], f["id"], {"fact": f["id"], "source": str(url)[:80], "passage": best[1][:160]}))
    top = sorted(scored, key=lambda x: (-x[0], -x[1]))[:limit]
    return {"open": list(missing)[:3], "confirmed": [x[2] for x in sorted(top, key=lambda x: x[1])]}


TABLE_LINE = re.compile(r"^\s*\|?[^|\n]*\|[^|\n]*\|", re.M)


def content_gain(text, earlier, want):
    """What a continued chunk adds for the open question, beyond the fetch itself.

    New question or sub-question terms count, and so do further rows of a table whose header
    already matched the question (coverage). A new offset alone is no progress.
    """
    before = set()
    for f in earlier:
        before |= terms(f.get("text", ""))
    new = sorted((terms(text) & want) - before)
    headers = [line for f in earlier for line in f.get("text", "").split("\n")
               if TABLE_LINE.match(line) and terms(line) & want]
    rows = len(TABLE_LINE.findall(text)) if headers else 0
    return {"new_terms": new[:8], "table_rows": rows, "progress": bool(new) or rows >= 2}


def dry_chunks(facts, url):
    """Consecutive continued chunks of a page, newest first, that added nothing for the question."""
    count = 0
    for f in reversed(facts):
        if f.get("source") != "open_source" or (f.get("arguments") or {}).get("url") != url:
            continue
        gain = f.get("gain")
        if not gain or gain.get("progress"):
            break
        count += 1
    return count


DRY_LIMIT = 2
RETRY_PAUSE = 3.0  # seconds before re-running a rate-limited search without new evidence


def hit_score(url, text, query, q=""):
    """Terms of the question or the search query that a hit's title, excerpt or URL repeats."""
    have = terms(text + " " + re.sub(r"[/_:.?=&%-]+", " ", url))
    return len((terms(query) | terms(q)) & have)


def search_query(fact):
    return str((fact.get("arguments") or {}).get("query", ""))


def anchor_terms(*texts):
    """Specific words of a question or query: years and capitalized names, not the first word of
    a sentence. A hit about the asked subject repeats at least one of them."""
    out = set()
    for text in texts:
        for sentence in re.split(r"(?<=[.?!])\s+", str(text)):
            words = re.findall(r"[^\W_][\w'’.-]*", sentence)
            for i, w in enumerate(words):
                if re.fullmatch(r"1[5-9]\d\d|20\d\d", w) or (i and w[:1].isupper()):
                    out |= {t for t in terms(w) if not t.isdigit() or len(t) == 4}
    return out


# Words of a question or query that name no subject ("how many", "a list of the data").
SCAFFOLD = {"many", "much", "most", "least", "number", "total", "same", "list", "lists", "data", "table", "tables",
            "each", "specific", "other", "information", "details", "value", "values", "result", "results"}


def on_subject(url, text, wanted):
    """A hit shares a subject word: a content word of the question or a name or year of the query."""
    if not wanted:
        return True
    return bool(wanted & terms(text + " " + re.sub(r"[/_:.?=&%+-]+", " ", url)))


def relevant_leads(fact, leads, q=""):
    """URLs of a search worth opening, best match first: hits sharing no term of the question or
    query are dropped (full-text search noise); if no hit shares any, only the provider's top hit.
    A hit must also name the subject (a content word of the question, a name or year of the query),
    so that generic pages of a full-text search (glossaries, unrelated lists) are never leads; with
    no such hit the caller searches again with a better query instead."""
    hits = leads.get(str(fact.get("id")), {})
    if fact.get("source") != "web_search":
        return list(hits)
    anchors = anchor_terms(q, search_query(fact))
    wanted = (anchors | terms(q)) - SCAFFOLD if anchors else set()  # no names or years: nothing to test
    scored = [(hit_score(url, text, search_query(fact), q), i, url) for i, (url, text) in enumerate(hits.items())
              if on_subject(url, text, wanted)]
    good = [url for score, _, url in sorted(scored, key=lambda x: (-x[0], x[1])) if score > 0]
    return good or [url for _, i, url in scored if i == 0]


def unopened_hits(facts, leads, seen, q):
    """Unopened hits of all searches, best match first (newer search on ties); failed hosts last."""
    out = []
    searches = [f for f in facts if f.get("source") == "web_search"]
    for age, f in enumerate(reversed(searches)):
        for rank_, url in enumerate(relevant_leads(f, leads, q)):
            args = {"url": url, **({"as_of": cutoff(q)} if cutoff(q) else {})}
            if state_key("open_source", args) in seen or any(u == url for *_, u in out):
                continue
            out.append((-hit_score(url, leads[str(f["id"])][url], search_query(f), q), age, rank_, url))
    bad = failed_hosts(seen)
    ordered = [{"url": u} for *_, u in sorted(out)]
    return [a for a in ordered if host(a["url"]) not in bad] + [a for a in ordered if host(a["url"]) in bad]


def sanitize_plan(d, tools, q):
    """Drop plan lines that only name tools or fields instead of rejecting the plan."""
    reserved = set(tools) | set(type(d).model_fields) | {
        "query", "url", "offset", "find", "section", "tables_only", "focus",
        "name", "expression",
    }

    def factual(line):
        words = re.findall(r"\w+", line.casefold())
        return bool(line.strip()) and not all(w in reserved for w in words)

    plan = [line for line in d.plan if factual(line)]
    missing = [line for line in d.missing if factual(line)]
    if plan == d.plan and missing == d.missing:
        return d
    if not plan:
        plan = [" ".join(q.split())[:200]]
    return d.model_copy(update={"plan": plan, "missing": missing})


def settle_decision(d, seen, facts, trace, q=""):
    """Resolve a tool call that also carries an answer.

    A repeated action cannot add evidence, so its answer is kept and the action
    is dropped. Otherwise the new action runs first and the answer is discarded.
    """
    if not (d.tool and d.answer):
        return d
    try:
        args = json.loads(d.arguments_json)
        key = state_key(d.tool, args) if isinstance(args, dict) else None
    except (ValueError, TypeError, AttributeError, KeyError):
        key = None
    if key is not None and key in seen:
        ref = seen[key]
        citations = d.citations or ([ref] if ref else [f["id"] for f in facts])
        try:
            # Keep the answer only if the cited evidence supports it.
            validate_answer(q, clean(d.answer), citations, facts)
        except (ValueError, KeyError):
            pass
        else:
            trace.append(dict(action="settle_decision", kept="answer", fact_id=ref))
            return d.model_copy(
                update={"tool": "", "arguments_json": "", "citations": citations}
            )
    trace.append(dict(action="settle_decision", kept="tool"))
    return d.model_copy(update={"answer": ""})


def graph_nodes(client, q, name, limit, trace, tools, images, decoded, infer, frame=None, pats=None):
    """Build independently callable nodes with per-question services."""
    unavailable = set()
    sources = source_history()
    if frame is None:
        frame, pats = frame_question(q, name)
    pats = pats or {}
    frame_view = {k: v for k, v in frame.model_dump().items() if v}
    focus_terms = ""
    if "role_noun" in pats:
        focus_terms = " ".join(role_terms(pats["role_noun"]["role"]))
    elif "chain" in pats:
        focus_terms = pats["chain"]["target"]

    def source_unavailable(url):
        """A URL that would not be requested: paused in the source history, or failed or
        restricted earlier in this run (path or host, as the fetch policy decides)."""
        return bool((sources is not None and sources.blocked(url))
                    or fetching.STATS.earlier_failure(url) or fetching.STATS.restricted(url))

    def context(s):
        return {
            "question": q,
            "file": name,
            "facts": recall(
                s["facts"],
                q
                + " "
                + (" ".join(s["decision"].missing) if s.get("decision") else ""),
            ),
            "feedback": s.get("feedback", ""),
            "blocked_actions": s["blocked"][-8:],
            "as_of": cutoff(q),
            "remaining": limit - s["steps"],
            **({"frame": frame_view} if frame_view else {}),
            **({"rejected_answers": forbidden} if (forbidden := forbidden_answers(s.get("rejected"))) else {}),
            **({"open_task": s["open_task"]} if s.get("open_task") else {}),
            **({"partial_facts": list(ledger.values())[-6:]} if ledger else {}),
            **({"findings": found} if (found := findings(
                s["facts"], q, s["decision"].missing if s.get("decision") else ()))["confirmed"] else {}),
        }

    def compact(facts, answer="", missing=()):
        """Relevant windows of every fact, with positions, inside one shared budget.

        The last fact is budgeted like the others. Windows are ordered best first, so a
        later context_trim that keeps the start of each fact keeps the best window.
        """
        from webagent.agent import context_size

        budget = max(2400, min(13500, int((context_size() * 0.8 - 1200) * 3.5 * 0.8)))
        wanted = {t: 1 for t in terms(q)}
        for t in terms(" ".join([frame.target, frame.role, frame.entity, frame.selection, frame.relation, *missing])):
            wanted[t] = max(wanted.get(t, 0), 2)
        for t in tokens(answer):
            wanted[t] = 4
        share = max(240, budget // max(1, len(facts)))
        out = []
        outlined = set()
        for f in facts:
            text = f.get("text", "")
            stamp = f.get("revision_timestamp") or f.get("snapshot_date")
            suffix = f"\nSource date: {stamp}" if stamp and text.endswith(f"\nSource date: {stamp}") else ""
            item = dict(
                id=f["id"],
                source=f["source"],
                text=windows(text.removesuffix(suffix) if suffix else text, wanted, share) + suffix,
                period=f.get("revision_timestamp") or f.get("snapshot_date") or f.get("as_of_verified", ""),
            )
            if f.get("url") or f.get("arguments", {}).get("url"):
                item["url"] = f.get("url") or f["arguments"]["url"]
            if f.get("links"):
                item["links"] = f["links"][:5]
            url = item.get("url")
            if f.get("outline") and url not in outlined:
                # Section directory of a long page (offset: heading), once per page.
                outlined.add(url)
                item["sections"] = [f"{x['offset']}: {x.get('heading') or x.get('columns', '')}"[:90]
                                    for x in f["outline"][:12]]
            out.append(item)
        return out

    def fresh(answer, s, citations=None):
        """False for an answer already rejected with the same citations on the same evidence."""
        return fresh_answer(s.get("rejected"), answer, evidence_version(s["facts"]), citations)

    decided_lists = {}
    ledger = {}

    def keep_partials(checks, facts):
        """Task-local partial facts from code checks; they survive context trimming."""
        for x in partial_facts(checks, facts):
            key = (norm(x["value"]), x["relation"])
            if ledger.get(key, {}).get("status") == "confirmed" and x["status"] != "confirmed":
                continue
            ledger[key] = x
        while len(ledger) > 8:
            ledger.pop(next(iter(ledger)))

    async def classify_items(d, facts):
        """Decide each listed item separately in small groups; code assembles the answer."""
        lp = pats["list"]
        items = lp["items"]
        if "rows" in decided_lists:
            rows = decided_lists["rows"]  # never pay twice for the same decisions
        else:
            if lp.get("botanical") and re.fullmatch(r"vegetables?|fruits?", lp.get("category", "")):
                # The eaten plant part decides a botanical category, not the everyday name.
                wanted = VEGETABLE_PARTS if lp["category"].startswith("veg") else {"fruit"}
                rows = await classify_parts(infer, q, items, trace, wanted)
                method = "plant_part"
            elif lp.get("exclude"):
                rows = await classify(infer, q, items, f"category: {lp.get('category') or 'as asked'}; "
                                      f"exclude: {lp['exclude']}", trace, kind="list", schema=PropertyVotes,
                                      prompt=PROPERTY_PROMPT, category=lp.get("category", ""))
                method = "property"
            else:
                rows = await classify(infer, q, items, "include an item only if it meets the question's category "
                                      "and every exclusion it states", trace, kind="list")
                method = "category"
            decided_lists["rows"] = rows
            lp["decisions"] = [dict(item=r["item"], decision=r["decision"], property=r.get("property", ""),
                                    method=method) for r in rows]
            trace.append(dict(action="list_decisions", method=method,
                              items=[{k: r.get(k, "") for k in ("item", "decision", "property", "reason")}
                                     for r in rows]))
        if any(r["decision"] == "open" for r in rows):
            return ""
        chosen = list(dict.fromkeys(r["item"] for r in rows if r["decision"] == "include"))
        if pats["list"]["alphabetical"]:
            chosen.sort(key=str.casefold)
        return ", ".join(chosen)

    async def finish_draft(d, facts, s=None):
        derived = derive(q, pats, facts)
        if derived:
            trace.append(dict(action="compose", method=derived["method"], citations=derived["citations"],
                              **({"detail": derived["detail"]} if derived.get("detail") else {})))
            return d.model_copy(update={"tool": "", "arguments_json": "", "missing": [],
                                        "answer": derived["answer"], "citations": derived["citations"]})
        if "list" in pats:
            answer = await classify_items(d, facts)
            question_fact = [f["id"] for f in facts if f["source"] == "question"]
            trace.append({"action": "compose", "method": "list", "citations": question_fact})
            return d.model_copy(update={"tool": "", "arguments_json": "", "missing": [],
                                        "answer": answer, "citations": question_fact or [f["id"] for f in facts]})
        counted = next((f for f in reversed(facts) if f.get("row_count")), None)
        if counted and count_period(q):
            trace.append({"action": "compose", "method": "row_count",
                          "citations": [counted["id"]]})
            return d.model_copy(update={
                "tool": "", "arguments_json": "", "missing": [],
                "answer": str(counted["row_count"]["count"]),
                "citations": [counted["id"]],
            })
        view = compact(facts, missing=d.missing)
        # No tool field here: the planner has already seen these observations.
        payload = {"question": q, "evidence": view}
        if frame_view:
            payload["frame"] = frame_view
        if s and forbidden_answers(s.get("rejected")):
            payload["rejected_answers"] = forbidden_answers(s.get("rejected"))
        answer = await infer(
            "reasoning",
            "Return only the requested format. For Roman surnames use 'Before, After'. "
            "For counts return only the number. Answer the supplied question using the evidence. "
            "Pick the entry that meets every condition in the question, not merely one from the right "
            "list. Return the target value, not an intermediate entity. Never return a rejected answer. "
            "Do not copy the question or add explanations. Return an empty string if evidence is insufficient.",
            payload,
            ShortAnswer,
        )
        trace.append({"action": "compose", "citations": [f["id"] for f in facts]})
        text = answer.answer
        if s is not None and text.strip() and not fresh(text, s, [f["id"] for f in facts]):
            trace.append(dict(action="repeat_rejection", answer=text[:120]))
            text = ""
        return d.model_copy(
            update={
                "tool": "",
                "arguments_json": "",
                "answer": text,
                "citations": [f["id"] for f in facts],
                "missing": [],
            }
        )

    def leave_dry_page(d, s, seen, leads, catalog):
        """After two continued chunks without new content, change section, source or query.

        Reading on stays allowed while chunks add question terms or rows of a matching table.
        """
        try:
            args = json.loads(d.arguments_json)
        except ValueError:
            return d
        url = args.get("url")
        if not isinstance(args, dict) or not url or not args.get("offset"):
            return d
        dry = dry_chunks(s["facts"], url)
        if dry < DRY_LIMIT:
            return d
        options = []
        # Search the whole page for the open sub-question's terms that the read parts rarely showed.
        read = " ".join(f.get("text", "") for f in s["facts"] if f.get("source") == "open_source"
                        and (f.get("arguments") or {}).get("url") == url)
        pattern = page_pattern(read, terms(" ".join(d.missing)) or terms(q))
        if pattern and not args.get("find"):
            options.append(("find_in_page", "open_source", {"url": url, "find": pattern}))
        options += [("unopened_hit", "open_source", hit) for hit in unopened_hits(s["facts"], leads, seen, q)]
        query = " ".join(dict.fromkeys((compact_query(" ".join(d.missing)) + " " + compact_query(q)).split()))[:190]
        if query.strip() and "web_search" in catalog:
            options.append(("new_query", "web_search", {"query": query}))
        for change, tool, replacement in options:
            if state_key(tool, replacement) in seen:
                continue
            trace.append(dict(action="strategy", change=change, blocked=url, replacement=replacement,
                              reason=f"{dry} continued chunks of this page added no new content for the open question"))
            return d.model_copy(update={"tool": tool, "arguments_json": json.dumps(replacement)})
        return d

    def repeated_result(d, seen, catalog):
        """Return the fact ID of an identical earlier call, as act() would key it."""
        if not d.tool or d.tool not in catalog:
            return None
        try:
            args = json.loads(d.arguments_json)
            if not isinstance(args, dict):
                return None
            if cutoff(q) and d.tool in {"wiki_revision", "table_find"}:
                args["date"] = cutoff(q)
            if (
                cutoff(q)
                and d.tool == "open_source"
                and "as_of" in catalog[d.tool].get("properties", {})
            ):
                args["as_of"] = cutoff(q)
            return seen.get(state_key(d.tool, args))
        except (ValueError, TypeError, AttributeError, KeyError):
            return None

    def work_order(s, automatic_reads):
        """The next allowed action named by code: an open check's action or a missing aggregation."""
        orders = []
        task = s.get("open_task") or {}
        if task.get("action"):
            orders.append(dict(task["action"], reason=task.get("missing", "")))
        if "aggregate" in pats and name:
            plan_fact = column_plan(s["facts"])
            done = any(f.get("source") == "sheet_total" and f.get("proof", {}).get("complete")
                       and {norm(c["name"]) for c in f["proof"]["columns"]} == {norm(x) for x in plan_fact["include"]}
                       for f in s["facts"]) if plan_fact else True
            if plan_fact and plan_fact["include"] and not done:
                orders.append(dict(tool="sheet_total", reason="sum the decided columns over every row",
                                   arguments={"name": name, "sheet": plan_fact.get("sheet", ""),
                                              "columns": plan_fact["include"]}))
        orders += lookups(q, pats, s["facts"])
        opened = {canonical(str(f.get("url") or f.get("arguments", {}).get("url", ""))) for f in s["facts"]
                  if f["source"] in {"open_source", "wiki_revision"}}
        for order in orders:
            if order["tool"] not in tools:
                continue
            key = state_key(order["tool"], order["arguments"])
            if order["tool"] == "open_source" and not order["arguments"].get("find") \
                    and canonical(order["arguments"].get("url", "")) in opened:
                continue
            if key in s["seen"] or automatic_reads.get("order:" + key):
                follow = follow_up(order, key, s, opened, automatic_reads)
                if follow:
                    return follow
                continue
            automatic_reads["order:" + key] = 1
            return order
        return None

    def frame_order(s, automatic_reads):
        """After a failed or blocked step, the frame's own check names the next source to open:
        the table view of a page already read, or a search built from the frame (not from answers)."""
        if not s.get("stalls") or not (set(pats) & (SELECTION | {"chain"})):
            return None
        try:
            checks = code_checks(q, pats, "", s["facts"], s["facts"], name)
        except (KeyError, ValueError, TypeError):
            return None
        opened = {canonical(str(f.get("url") or f.get("arguments", {}).get("url", ""))) for f in s["facts"]
                  if f["source"] in {"open_source", "wiki_revision"}}
        for c in checks:
            if c.status == "supported" or not c.action or c.action.get("tool") not in tools:
                continue
            key = state_key(c.action["tool"], c.action["arguments"])
            if key in s["seen"] or automatic_reads.get("order:" + key):
                follow = follow_up(c.action, key, s, opened, automatic_reads)
                if follow:
                    return follow
                continue
            automatic_reads["order:" + key] = 1
            return dict(c.action, reason=f"frame check open: {c.reason}"[:200])
        return None

    async def section_order(s, automatic_reads):
        """Read a later, relevant section of a page that is already open, before new research.

        Long pages list their headings and table heads with offsets (outline). For selection
        frames whose code check finds no usable list in the read parts, the best unread
        section is opened directly. No fixed offsets; a dry-page or stall lock does not apply.
        """
        if not ({"rank", "leader"} & set(pats)):
            return None
        pf = [f for f in s["facts"] if f.get("source") != "web_search" and f.get("text")]
        if "rank" in pats:
            rp = pats["rank"]
            found = rank(pf, rp["metric"], rp["extreme"], rp["tie"], rp["entity"], scope_years(rp["scope"]))
            if "name" in found and not found.get("incomplete"):
                return None
            want = section_wants(rp["metric"], rp["entity"], rp["scope"])
        else:
            lp = pats["leader"]
            found = leader(pf, lp["metric"], lp["target"], lp["extreme"], scope_terms(lp["scope"]), unit=lp.get("unit", ""))
            if found.get("value") and not found.get("incomplete"):
                return None
            want = section_wants(lp["metric"], lp["member"], lp["scope"], lp["target"])
        options = []
        for f in pf:
            if f.get("source") != "open_source" or not f.get("outline"):
                continue
            url = f.get("url") or (f.get("arguments") or {}).get("url")
            reads = [(int((g.get("arguments") or {}).get("offset") or g.get("offset") or 0), len(g.get("text", "")))
                     for g in pf if g.get("source") == "open_source" and not (g.get("arguments") or {}).get("find")
                     and (g.get("url") or (g.get("arguments") or {}).get("url")) == url]
            for item in f["outline"]:
                off = item["offset"]
                if not off or any(o <= off and off + 300 <= o + n for o, n in reads):
                    continue
                score = section_score(item, want)
                if score >= 2:
                    options.append((score, -off, url, item))
        if not options:
            return None
        options.sort(key=lambda x: (-x[0], -x[1]))
        if os.getenv("GAIA_SECTION_EMBED") == "1" and len(options) > 1 and options[0][0] == options[1][0]:
            options = await embed_order(options, " ".join(sorted(want["terms"])))
        for score, _, url, item in options:
            args = {"url": url, "offset": item["offset"]}
            key = state_key("open_source", args)
            if key in s["seen"] or automatic_reads.get("section:" + key):
                continue
            if item.get("kind") != "table" and dry_section_jumps(pf, url, automatic_reads, want) >= DRY_LIMIT:
                # A matching heading alone is not enough: after two section reads of this page
                # without a table of the asked columns, the next step is another source or the
                # table view, not a further section with a similar title.
                continue
            automatic_reads["section:" + key] = 1
            label = item.get("heading") or item.get("columns", "")
            trace.append(dict(action="section_jump", url=url, offset=item["offset"], heading=label[:120], score=score))
            return dict(tool="open_source", arguments=args,
                        reason=f"read the section '{label[:80]}' of an opened page (no usable list in the parts read)")
        return None

    async def embed_order(options, query):
        """Optional: break ties between equally scored sections with the local embedding model."""
        try:
            from webagent.hybrid import Ranker

            ranker = Ranker(".gaia-cache/vectors.sqlite", trace)
            docs = [o[3].get("heading") or o[3].get("columns", "") for o in options]
            order = await ranker.rank(query, docs, len(docs))
            return [options[i] for i in order]
        except Exception as exc:  # noqa: BLE001 - lexical order is the fallback
            trace.append(dict(action="embedding_error", error=str(exc)[:160]))
            return options

    def follow_up(order, key, s, opened, automatic_reads):
        """After an ordered search, open its best unopened hit; after a failed paper link, search its title."""
        ref = s["seen"].get(key)
        if order["tool"] == "web_search" and ref and order.get("prefer"):
            want = terms(order["prefer"])
            hits = sorted(s["leads"].get(str(ref), {}).items(),
                          key=lambda h: -len(want & terms(h[0].replace("_", " ") + " " + h[1])))
            for url, _ in hits[:3]:
                args = {"url": url, **({"find": order["find"]} if order.get("find") else {})}
                k = state_key("open_source", args)
                if canonical(url) in opened or k in s["seen"] or automatic_reads.get("order:" + k):
                    continue
                automatic_reads["order:" + k] = 1
                return dict(tool="open_source", arguments=args, reason="open the best hit of " + order["arguments"]["query"])
        if order["tool"] == "open_source" and ref is None and order.get("title"):
            search = {"query": '"' + order["title"][:150] + '"'}
            k = state_key("web_search", search)
            if k not in s["seen"] and not automatic_reads.get("order:" + k):
                automatic_reads["order:" + k] = 1
                return dict(tool="web_search", arguments=search, reason="the linked publication did not open; "
                            "search its exact title")
            if s["seen"].get(k):
                return follow_up(dict(tool="web_search", arguments=search, prefer=order["title"], find="Acknowledg"),
                                 k, s, opened, automatic_reads)
        return None

    async def plan(s):
        seen, leads = s["seen"], s["leads"]
        automatic_reads = dict(s["automatic_reads"])
        prev = s.get("decision")
        counted = next((f for f in s["facts"] if f.get("row_count")), None)
        if prev and counted and count_period(q) and "row_count" not in automatic_reads:
            automatic_reads["row_count"] = 1
            d = await finish_draft(prev, s["facts"])
            return dict(order=[], decision=d, steps=s["steps"] + 1, invalid=False,
                        automatic_reads=automatic_reads)
        if "list" in pats and not prev and any(f["source"] == "question" for f in s["facts"]):
            # The question holds every item: decide them directly instead of planning tool calls.
            d = await finish_draft(Decision(plan=[" ".join(q.split())[:200]], missing=[], tool="",
                                            arguments_json="", answer="", citations=[], dependencies=[]),
                                   s["facts"], s)
            return dict(order=[], decision=d, steps=s["steps"] + 1, invalid=not d.answer,
                        stalls=s["stalls"] if d.answer else 4, automatic_reads=automatic_reads,
                        **({} if d.answer else {"feedback": "Some list items stayed undecided."}))
        primary_facts = [f for f in s["facts"] if f["source"] != "web_search" and f.get("text", "").strip()]
        if limit > 2 and s["steps"] == limit - 1 and primary_facts and s.get("rejected") \
                and "reserved" not in automatic_reads:
            # After a rejection, the last step of the budget is reserved for one corrected answer from
            # the evidence already read, checked like any other answer, instead of one more tool call.
            automatic_reads["reserved"] = 1
            d = await finish_draft(prev or Decision(plan=[" ".join(q.split())[:200]], missing=[], tool="",
                                                    arguments_json="", answer="", citations=[], dependencies=[]),
                                   primary_facts, s)
            trace.append(dict(action="reserved_correction", answer=bool(d.answer.strip()),
                              citations=d.citations[:12]))
            if d.answer.strip():
                return dict(order=[], decision=d, steps=s["steps"] + 1, invalid=False,
                            automatic_reads=automatic_reads)
        # Repair order: an answer code can select from opened evidence comes before any new research.
        derived = derive(q, pats, s["facts"])
        if derived and fresh(derived["answer"], s, derived["citations"]) \
                and "derived:" + norm(derived["answer"]) not in automatic_reads:
            # Code selected the row or value; the model is not asked to copy it.
            automatic_reads["derived:" + norm(derived["answer"])] = 1
            trace.append(dict(action="derive", method=derived["method"], citations=derived["citations"],
                              **({"detail": derived["detail"]} if derived.get("detail") else {})))
            d = Decision(plan=[" ".join(q.split())[:200]], missing=[], tool="", arguments_json="",
                         answer=derived["answer"], citations=derived["citations"], dependencies=[])
            return dict(order=[], decision=d, steps=s["steps"] + 1, invalid=False,
                        automatic_reads=automatic_reads)
        order = work_order(s, automatic_reads) or await section_order(s, automatic_reads) \
            or frame_order(s, automatic_reads)
        if order:
            trace.append(dict(action="work_order", tool=order["tool"], reason=order.get("reason", "")[:200]))
            d = Decision(plan=[order.get("reason") or " ".join(q.split())[:200]], missing=[], tool=order["tool"],
                         arguments_json=json.dumps(order["arguments"]), answer="", citations=[], dependencies=[])
            return dict(order=[], decision=d, steps=s["steps"] + 1, invalid=False,
                        automatic_reads=automatic_reads)
        choices = tool_choices(q, name, prev, decoded)
        catalog = {
            k: dict(tools[k].inputSchema, description=(getattr(tools[k], "description", "") or "")[:120])
            for k in choices if k not in unavailable and k in tools
        }
        role = "planner" if not s["facts"] else "reasoning"
        if not prev and os.getenv("ANALYZER_MODEL"):
            role = "analyzer"
        elif prev and prev.tool == "web_search":
            role = "research"
        elif prev and prev.tool in FILES | {"open_source", "wiki_revision", "table_find", "youtube_transcript"}:
            role = "extraction"
        prompt = PLANNER + " NEVER repeat blocked_actions; reuse their fact IDs."
        if re.search(r"\balbums?\b", q, re.I):
            prompt += " Use section='Studio albums' or 'Discography' for album counts."
        if adjacent_subject(q):
            prompt += " Use historical rosters at as_of. Verify number, both adjacent roles and surnames."
        if cutoff(q):
            prompt += " Cite a historical revision or archived snapshot at or before as_of. Never cite a current page for a dated question."
        if s.get("stalls"):
            prompt += " REPLAN. The previous action was rejected. Check feedback and blocked_actions FIRST. Never repeat the rejected arguments."
        payload = dict(
            **context(s),
            tools=catalog,
            execution_order=s.get("order", []),
            previous=prev.model_dump() if prev else None,
        )
        candidate = ""
        candidate_cites = []
        schema = Decision
        for attempt in range(2):
            try:
                raw = await infer(role, prompt, payload, schema)
                if schema is not Decision:
                    raw = typed_decision(raw, catalog)
                    trace.append(dict(action="typed_call", tool=raw.tool))
                candidate = raw.answer if not raw.tool else ""
                candidate_cites = list(raw.citations or []) if not raw.tool else []
                d, split = split_tool(raw, catalog)
                if split:
                    trace.append(dict(action="split_tool", tool=split))
                d = settle_decision(sanitize_plan(d, tools, q), seen, s["facts"], trace, q)
                if d.tool:
                    repaired = repair_arguments(d.arguments_json)
                    if repaired != d.arguments_json:
                        trace.append({"action": "repair_arguments", "tool": d.tool})
                        d = d.model_copy(update={"arguments_json": repaired})
                validate_plan(d, tools, q, s["facts"])
                break
            except (ValueError, KeyError) as exc:
                # The model call already logged its cause; this event only marks the phase.
                trace.append(dict(action="planner_error", attempt=attempt + 1, schema=schema.__name__,
                                  same_cause=getattr(exc, "gaia_logged", "") or None, **failure(exc)))
                if attempt:
                    # Count the rejected answer as a stall instead of ending the task.
                    if not s["facts"]:
                        raise PlannerFormatError(
                            f"Invalid planner response after correction: {exc}"
                        ) from exc
                    update = {}
                    if candidate.strip():
                        # The same answer on the same evidence will not be checked again.
                        rejected = remember_rejection(dict(s.get("rejected") or {}), candidate,
                                                      evidence_version(s["facts"]), candidate_cites or None, str(exc),
                                                      "FORMAT_ERROR")
                        update["rejected"] = rejected
                    return dict(
                        order=[], decision=prev or Decision(
                            plan=[" ".join(q.split())[:200]], missing=[], tool="",
                            arguments_json="", answer="", citations=[],
                        ),
                        steps=s["steps"] + 1, invalid=True, stalls=s["stalls"] + 1,
                        feedback=f"Rejected: {str(exc)[:200]}. Read another part or source.",
                        automatic_reads=automatic_reads, **update,
                    )
                kind = failure(exc)["error_kind"]
                if kind == "output_length":
                    # The output hit the token limit: ask only for the next typed action, with a
                    # short plan and without copied source text. A cut answer is never executed.
                    schema = typed_schema(catalog, compact=True)
                    payload = dict(payload, previous=None, correction="output too long")
                    prompt += (" Your previous output was cut off at the length limit. Return ONLY the next "
                               "action: at most two short plan items, no quotes from sources, no lists of facts.")
                    trace.append(dict(action="strategy", reason="output_length", change="compact_next_action"))
                else:
                    if isinstance(exc, json.JSONDecodeError) or kind == "invalid_json":
                        # Ask once more with typed arguments instead of a JSON string inside JSON.
                        schema = typed_schema(catalog)
                    payload = dict(payload, correction=str(exc)[:500])
                    prompt += (
                        " Previous output rejected. Correct this error: " + str(exc)[:300]
                    )
                trace.append(dict(action="replan", reason=str(exc)[:300]))
        # Accept common model-generated path prefixes only for advertised tools.
        alias = re.fullmatch(r"/(?:tools?/)?([a-z_]+)", d.tool)
        if alias and alias[1] in catalog:
            trace.append({"action": "normalize_tool", "tool": alias[1]})
            d = d.model_copy(update={"tool": alias[1]})
        if d.tool in FILES and d.tool in catalog and name:
            args = json.loads(d.arguments_json)
            if args.get("name") != name:
                args["name"] = name
                trace.append({"action": "bind_attachment", "tool": d.tool})
            if d.tool == "sheet_read" and args.get("sheet"):
                # Discover real sheet names before accepting a guessed range.
                sheets = next((f["sheets"] for f in s["facts"] if "sheets" in f), None)
                if sheets is None:
                    args = {"name": name}
                elif len(sheets) == 1:
                    args["sheet"] = sheets[0]
            d = d.model_copy(update={"arguments_json": json.dumps(args)})
        if d.tool == "wiki_revision" and d.tool in catalog:
            args = json.loads(d.arguments_json)
            if cutoff(q):
                args["date"] = cutoff(q)
            key = state_key(d.tool, args)
            if seen.get(key):
                # Follow the page to its next unread part, however often it is repeated.
                base = {k: v for k, v in args.items() if k != "offset"}
                offset = None
                while True:
                    ref = seen.get(state_key(d.tool, {**base, **({"offset": offset} if offset else {})}))
                    if not ref:
                        break
                    nxt = s["facts"][ref - 1].get("next_offset")
                    if not isinstance(nxt, int) or nxt <= (offset or 0):
                        offset = None
                        break
                    offset = nxt
                if offset:
                    args = dict(base, offset=offset)
                    trace.append(dict(action="continue_read", offset=offset))
                    d = d.model_copy(update={"arguments_json": json.dumps(args)})
        if d.tool in ("open_source", "web_search") and d.tool in catalog:
            args = json.loads(d.arguments_json)
            if (
                d.tool == "open_source"
                and cutoff(q)
                and "as_of" in catalog[d.tool].get("properties", {})
            ):
                args["as_of"] = cutoff(q)
            try:
                key = state_key(d.tool, args)
            except (TypeError, AttributeError, KeyError, ValueError):
                key = None
            # A path or host paused after an access failure is not requested: choose its replacement now
            # instead of spending a step on a SourcePaused refusal.
            paused = d.tool == "open_source" and key is not None and source_unavailable(str(args.get("url", "")))
            if paused or (key in seen and (key not in automatic_reads or d.tool == "web_search"
                                           or unopened_hits(s["facts"], leads, seen, q))):
                ref = seen.get(key)
                prior = s["facts"][ref - 1] if ref else {}
                alternatives = [
                    {"url": url}
                    for url in (relevant_leads(prior, leads, q) if prior else leads.get(str(ref), {}))
                    if state_key(
                        "open_source",
                        {"url": url, **({"as_of": cutoff(q)} if cutoff(q) else {})},
                    )
                    not in seen
                ]
                bad = failed_hosts(seen)
                alternatives.sort(key=lambda a: host(a["url"]) in bad)
                if ref and d.tool == "open_source":
                    read = sum(1 for f in s["facts"] if f["source"] == "open_source"
                               and (f.get("arguments") or {}).get("url") == args.get("url"))
                    if read >= PAGE_CHUNKS:
                        # A page read this far without an answer: try the other search hits first.
                        alternatives += unopened_hits(s["facts"], leads, seen, q)
                    if prior.get("next_offset") is not None and args.get("tables_only"):
                        # A table read that stops mid-table is continued before anything else: the
                        # rows after the cut decide the leader, other hits cannot complete this table.
                        alternatives.insert(0, dict(args, offset=prior["next_offset"]))
                    elif prior.get("next_offset") is not None and dry_chunks(s["facts"], args.get("url")) < DRY_LIMIT:
                        alternatives.append(dict(args, offset=prior["next_offset"]))
                    if not args.get("find"):
                        target = adjacent_subject(q)
                        read = " ".join(f.get("text", "") for f in s["facts"] if f.get("source") == "open_source"
                                        and (f.get("arguments") or {}).get("url") == args.get("url"))
                        # A sub-question sentence never occurs literally: search its rare terms instead.
                        pattern = target[:120] if target else page_pattern(read, terms(" ".join(d.missing)) or terms(q))
                        if pattern:
                            alternatives.append(dict(url=args["url"], find=pattern))
                if not alternatives and "open_source" in catalog:
                    # A repeated call that cannot add evidence: open what earlier searches found instead.
                    alternatives = unopened_hits(s["facts"], leads, seen, q)
                alternatives = [a for a in alternatives if not source_unavailable(str(a.get("url", "")))]
                if alternatives and "open_source" in catalog:
                    automatic_reads[key] = automatic_reads.get(key, 0) + 1
                    replacement = alternatives[0]
                    trace.append(
                        dict(
                            action="strategy_change",
                            blocked=key.partition(":")[2],
                            fact_id=ref,
                            replacement=replacement,
                            duplicate=True,
                            reason=("repeated call; read the next part" if "offset" in replacement
                                    else "repeated call; search inside the page" if "find" in replacement
                                    else "repeated call; open an unread relevant hit"),
                        )
                    )
                    d = d.model_copy(
                        update={
                            "tool": "open_source",
                            "arguments_json": json.dumps(replacement),
                        }
                    )
                    if "offset" in replacement:
                        trace.append(
                            dict(action="continue_read", offset=replacement["offset"])
                        )
                elif s["stalls"] >= 1 and "web_search" in catalog:
                    # Do not keep resubmitting a blocked action on successive replans: take the first
                    # query of the ladder (frame, open sub-question, question words) not tried yet.
                    subject = adjacent_subject(q)
                    if subject:
                        suffix = " official roster pitchers " + cutoff(q)[:4] if is_pitchers(q) else " Wikipedia"
                        ladder = [subject[:190] + suffix]
                    else:
                        ladder = [*frame_queries(pats), compact_query(" ".join(d.missing)), compact_query(q) or q[:190]]
                    current = str(args.get("query", "")).strip().lower()
                    # A rewrite must differ by at least two words, else it repeats the failed search.
                    query = next((x for x in ladder if x.strip() and len(terms(x) ^ terms(current)) >= 2
                                  and state_key("web_search", {"query": x}) not in seen), "")
                    if query:
                        automatic_reads[key] = automatic_reads.get(key, 0) + 1
                        trace.append(
                            dict(
                                action="strategy_change",
                                blocked=key.partition(":")[2],
                                fact_id=ref,
                                replacement=query,
                                duplicate=True,
                                reason="repeated failed call; next untried search query (frame, sub-question, question words)",
                            )
                        )
                        d = d.model_copy(
                            update={
                                "tool": "web_search",
                                "arguments_json": json.dumps({"query": query}),
                            }
                        )
        if d.tool == "web_search" and "web_search" in catalog:
            query = str(json.loads(d.arguments_json or "{}").get("query", ""))
            task = s.get("open_task") or {}
            internal = [s.get("feedback", ""), task.get("missing", ""), task.get("next", ""), *frame.conditions]
            if internal_query(query, q, internal):
                # Check texts are instructions to the agent, not words of the source: search the question.
                ladder = [*frame_queries(pats), compact_query(q) or q[:190]]
                better = next((x for x in ladder if x.strip() and not internal_query(x, q, internal)
                               and state_key("web_search", {"query": x}) not in seen), "")
                trace.append(dict(action="strategy", change="internal_query", blocked=query[:160],
                                  replacement=better or None,
                                  reason="the query repeats internal check text instead of the question"))
                if better:
                    d = d.model_copy(update={"arguments_json": json.dumps({"query": better})})
        if d.tool == "open_source" and "open_source" in catalog:
            d = leave_dry_page(d, s, seen, leads, catalog)
        trace.append(dict(action="plan", **d.model_dump()))
        ref = repeated_result(d, seen, catalog)
        primary = [f for f in s["facts"] if f["source"] != "web_search"]
        if ref and primary and f"reuse:{ref}" not in automatic_reads:
            # The same call cannot add evidence. Answer once from what it returned.
            automatic_reads[f"reuse:{ref}"] = 1
            trace.append(dict(action="reuse_evidence", fact_id=ref,
                              citations=[f["id"] for f in primary]))
            d = await finish_draft(d, primary, s)
            if not d.answer.strip():
                return dict(
                    order=[], decision=d, steps=s["steps"] + 1, invalid=True,
                    stalls=s["stalls"] + 1, automatic_reads=automatic_reads,
                    feedback=f"Fact {ref} does not answer the question. "
                    "Use a different source, query or section.",
                )
        if decoded and d.tool == "calculate" and (word := opposite_pair(q)[1]):
            # A directional word is already grounded in the decoded evidence.
            d = d.model_copy(update={
                "tool": "", "arguments_json": "", "answer": word,
                "citations": [1], "missing": [],
            })
            trace.append(dict(action="reuse_evidence", citations=[1]))
        if decoded and (
            d.tool in {"reverse_text", "/reverse_text", "/tool/reverse_text"}
            or d.answer == q
        ):
            d = await finish_draft(d, s["facts"][:1])
        if d.tool and d.tool not in catalog:
            reason = "Choose exactly one of " + ", ".join(catalog) + " or leave tool empty."
            return dict(
                order=[],
                decision=d,
                steps=s["steps"] + 1,
                feedback=reason,
                stalls=s["stalls"] + 1,
                invalid=True,
            )
        try:
            order = schedule(d.plan, d.dependencies)
        except ValueError:
            order = list(range(1, len(d.plan) + 1))
            trace.append(dict(action="dependencies_dropped", dependencies=d.dependencies, order=order))
            d = d.model_copy(update={"dependencies": []})
        return dict(order=order, decision=d, steps=s["steps"] + 1, invalid=False,
                    automatic_reads=automatic_reads)

    async def ground(s):
        """Finish a calculator draft before asking the planner for another action."""
        seen, leads = s["seen"], s["leads"]
        draft = s["pending"]
        calc_id = draft.citations[-1]
        expression = s["facts"][calc_id - 1]["arguments"]["expression"]
        citations = []
        for ref in dict.fromkeys(draft.citations):
            if str(ref) not in leads:
                citations.append(ref)
                continue
            shared = {
                url
                for other in draft.citations
                if other != ref
                for url in leads.get(str(other), {})
            }
            pages, urls = source_for_calculation(
                leads[str(ref)], s["facts"], expression, shared
            )
            if pages:
                citations.extend(pages)
                continue
            for url in urls:
                payload = json.dumps({"url": url})
                if state_key("open_source", {"url": url}) in seen:
                    continue
                if s["steps"] >= limit or s["stalls"] >= 4:
                    break
                trace.append(
                    dict(
                        action="resolve_search",
                        search_id=ref,
                        url=url,
                        reason="calculation",
                    )
                )
                read = draft.model_copy(
                    update={
                        "tool": "open_source",
                        "arguments_json": payload,
                        "answer": "",
                        "citations": [],
                    }
                )
                return dict(decision=read, steps=s["steps"] + 1, invalid=False)
            return dict(
                pending=None,
                invalid=True,
                stalls=s["stalls"] + 1,
                feedback=f"Could not confirm inputs for search {ref}. Find another source or revise the calculation.",
            )
        final = draft.model_copy(
            update={
                "tool": "",
                "arguments_json": "",
                "citations": list(dict.fromkeys(citations)),
            }
        )
        return dict(decision=final, pending=None, invalid=False)

    async def act(s):
        seen, leads = dict(s["seen"]), dict(s["leads"])
        blocked = list(s["blocked"])
        memory = dict(seen=seen, leads=leads, blocked=blocked)
        d = s["decision"]
        start = time.monotonic()
        event = {"action": "tool", "tool": d.tool, "success": False, "cached": False}
        try:
            args = json.loads(d.arguments_json)
            if not isinstance(args, dict) or d.tool not in tools:
                raise ValueError("Invalid call")
            # Arguments are checked against the advertised schema before anything runs:
            # wrong names, missing parameters and wrong types are model argument errors.
            if d.tool == "open_source" and isinstance(args.get("url"), str):
                event["host"] = host_of(args["url"])  # per-domain success statistics
            args, arg_errors, arg_repairs = check_arguments(tools[d.tool].inputSchema or {}, args)
            if arg_repairs:
                trace.append(dict(action="argument_repair", tool=d.tool, repairs=arg_repairs))
            if arg_errors:
                event["error_class"] = "MODEL_ARGUMENT_ERROR"
                raise ValueError(f"Invalid call: {d.tool} " + "; ".join(arg_errors)[:300])
            if d.tool in FILES and (not name or args.get("name") != name):
                raise ValueError("File scope")
            if (
                d.tool == "open_source"
                and cutoff(q)
                and "as_of" in tools[d.tool].inputSchema.get("properties", {})
            ):
                args["as_of"] = cutoff(q)
            if d.tool in {"wiki_revision", "table_find"} and cutoff(q):
                args["date"] = cutoff(q)
            key = state_key(d.tool, args)
            summary = key.partition(":")[2][:260]
            later = seen.get("retry_after:" + key)
            if key in seen and later is not None and (len(s["facts"]) > later or s.get("stalls", 0) >= 2):
                # Rate-limited providers: retry once, after new evidence or, failing that, after a pause.
                seen.pop("retry_after:" + key)
                seen["retried:" + key] = None
                seen.pop(key)
                waited = len(s["facts"]) <= later
                if waited:
                    await asyncio.sleep(RETRY_PAUSE)
                trace.append(dict(action="retry_search", after_facts=later, paused=waited))
            if key in seen:
                ref = seen[key]
                event.update(duplicate=True, cached=bool(ref), fact_id=ref)
                raise DuplicateActionError(
                    f"BLOCKED {d.tool} {summary} already attempted. "
                    + (f"Reuse fact {ref}. " if ref else "No result. ")
                    + "Change query/source or use find, section or next_offset. Otherwise answer."
                )
            seen[key] = None
            blocked.append({"tool": d.tool, "args": summary, "fact_id": None})
            if d.tool == "calculate":
                validate_calculation(args)
                if len(re.findall(r"\d+(?:\.\d+)?", str(args.get("expression", "")))) > 12:
                    raise ValueError("Do not copy long number lists into calculate. Use sheet_total, "
                                     "table_query or a table read instead.")
            params = args
            if d.tool == "open_source" and "focus" in tools[d.tool].inputSchema.get(
                "properties", {}
            ):
                # Synonyms of the asked role steer the passage choice on long pages.
                params = {"focus": q + (" " + focus_terms if focus_terms else ""), **args}
                if (
                    s.get("pending")
                    and "expression" in tools[d.tool].inputSchema["properties"]
                ):
                    calc_id = s["pending"].citations[-1]
                    params["expression"] = s["facts"][calc_id - 1]["arguments"][
                        "expression"
                    ]
            if d.tool == "open_source" and sources is not None:
                pause = sources.blocked(args.get("url", ""))
                if pause:
                    # Known technical failure of this path or host: no request, try another source.
                    event.update(source_paused={k: pause[k] for k in ("level", "kind", "status", "seconds")})
                    raise SourcePaused(f"source paused after {pause['kind']} ({pause['level']}, "
                                       f"{pause['seconds']} s left): open another source")
            # Search already handles provider fallback within one deadline.
            search = d.tool == "web_search"
            attempts = 1 if search else 3
            timeout = SEARCH_SECONDS + 1 if search else 90
            for retry in range(attempts):
                try:
                    result = await asyncio.wait_for(client.call_tool(d.tool, params), timeout)
                    break
                except Exception as exc:
                    if not transient_error(exc) or "attempt(s):" in str(exc):
                        # open_source applies its own status-specific retry policy (fetching.py):
                        # its final errors are not retried a second time here.
                        raise
                    event.update(transient=True, retry=retry)
                    if retry + 1 == attempts:
                        if search and "retried:" + key not in seen:
                            # Paused or rate-limited providers: the same search may run once more,
                            # after other calls have added evidence.
                            seen["retry_after:" + key] = len(s["facts"])
                        raise
                    seen.pop(key, None)
                    trace.append(dict(**event, **failure(exc), error=type(exc).__name__))
                    await asyncio.sleep(0.2 * (retry + 1))
                    seen[key] = None
                    event["retry"] = retry + 1
            data = result.data
            if d.tool == "table_find" and data:
                data = {**result.meta["source"], "text": table_text(data)}
            if (
                d.tool == "youtube_transcript"
                and isinstance(data, dict)
                and data.get("reason") == "transcripts_disabled"
            ):
                unavailable.add(d.tool)
                raise ValueError(
                    "Subtitles disabled. Use another source. Never infer visual events from captions."
                )
            if (
                not isinstance(data, dict)
                or not data
                or data.get("hits") == []
                or data.get("valid") is False
            ):
                raise ToolError("No usable evidence")
            if "jpeg" in data:
                images[:] = [data.pop("jpeg")]
                data["frame"] = args
            fact = {
                "id": len(s["facts"]) + 1,
                "source": d.tool,
                "arguments": args,
                "text": "",
            }
            if d.tool == "sheet_read" and "sheets" in data:
                fact["sheets"] = data["sheets"]
            if d.tool == "sheet_total":
                fact["proof"] = data
            if d.tool == "web_search":
                if "OpenAI-Dokumentation" in data.get("provider", []):
                    record_heuristic("model_question")
                leads[str(fact["id"])] = {
                    hit["url"]: " ".join(str(hit.get(k) or "") for k in ("title", "excerpt")).strip()
                    for hit in data["hits"]
                    if isinstance(hit, dict) and isinstance(hit.get("url"), str)
                }
                want = terms(args.get("query", ""))
                best = max((hit_score(u, t, args.get("query", "")) for u, t in leads[str(fact["id"])].items()),
                           default=0)
                if want and best < 0.3 * len(want) and "retried:" + key not in seen:
                    # Only full-text noise came back (other providers paused): the same search may run
                    # once more after other calls have added evidence.
                    seen["retry_after:" + key] = len(s["facts"]) + 1
            if d.tool in {"open_source", "wiki_revision", "table_find"} and not data.get("text", "").strip():
                raise ToolError("Empty source")
            if d.tool in {"open_source", "wiki_revision", "table_find"}:
                fact["length"] = data.get("length", 0)
                fact["text"] = data["text"]
                for k in (
                    "offset",
                    "next_offset",
                    "attempts",
                    "extraction",
                    "revision_id", "revision_timestamp", "snapshot_date", "source_kind", "url",
                    "revision",
                    "timestamp",
                    "permalink",
                    "as_of_verified",
                    "links",
                    "outline",
                ):
                    if k in data:
                        fact[k] = data[k]
                if d.tool == "open_source" and args.get("offset"):
                    earlier = [f for f in s["facts"] if f.get("source") == "open_source"
                               and (f.get("arguments") or {}).get("url") == args.get("url")]
                    fact["gain"] = content_gain(fact["text"], earlier, terms(q) | terms(" ".join(d.missing)))
                    event["gain"] = fact["gain"]
                if count_period(q):
                    joined = source_text(s["facts"] + [fact], fact)
                    counted = count_rows(q, *joined) if joined else None
                    if counted:
                        # Count dated table rows in code. The model only reads the result.
                        fact["row_count"] = counted
                        line = "\n" + describe(counted)
                        fact["text"] = fact["text"][: max(0, fact_chars() - len(line) - 40)] + line
                        event["row_count"] = counted["count"]
                stamp = data.get("revision_timestamp") or data.get("snapshot_date")
                if stamp:
                    suffix = f"\nSource date: {stamp}"
                    if len(suffix) >= fact_chars():
                        raise ToolError("Source date exceeds GAIA_FACT_CHARS")
                    if len(fact["text"]) + len(suffix) > fact_chars():
                        fact["text"] = fact["text"][:fact_chars() - len(suffix)]
                        fact["next_offset"] = fact.get("offset", 0) + len(fact["text"])
                    fact["text"] += suffix
                    event["source_date"] = stamp
                if "calculation" in data:
                    fact["text"] = (
                        json.dumps(data["calculation"], ensure_ascii=False)
                        + "\n"
                        + fact["text"]
                    )
                    counted = None if fact.get("row_count") else checked_count(data["calculation"], q)
                    if counted:
                        # The tool counted the rows of the whole table: the same structured count
                        # as a count of the read rows, checked against the question's period.
                        fact["row_count"] = counted
                        event["row_count"] = counted["count"]
                if len(fact["text"]) > fact_chars():
                    fact["text"] = passage(fact["text"], "", q)
                if "hits" in data:
                    fact["matches"] = [h["offset"] for h in data["hits"]]
            else:
                fact["text"] = passage(json.dumps(data, ensure_ascii=False), "", q)
            pending = s.get("pending")
            if d.tool == "calculate":
                if not verify_result(args["expression"], data.get("result")):
                    raise ValueError(
                        "Calculator result failed independent verification"
                    )
                if d.citations and not d.missing:
                    value = str(data["result"])
                    if "percentage" in q.lower() and "%" not in value:
                        value += "%"
                    pending = d.model_copy(
                        update={
                            "answer": value,
                            "tool": "",
                            "arguments_json": "",
                            "citations": [*d.citations, fact["id"]],
                        }
                    )
            if d.tool == "open_source" and sources is not None:
                sources.success(args.get("url", ""), (time.monotonic() - start) * 1000)
            seen[key] = fact["id"]
            blocked[-1]["fact_id"] = fact["id"]
            event.update(success=True, evidence=fact)
            return {
                **memory,
                "facts": s["facts"] + [fact],
                "feedback": "",
                "stalls": 0,
                "pending": pending,
            }
        except Exception as exc:
            if d.tool == "open_source" and sources is not None and not isinstance(exc, (DuplicateActionError, SourcePaused)):
                try:
                    url = json.loads(d.arguments_json).get("url", "")
                    kind = sources.failure(url, exc, (time.monotonic() - start) * 1000) if url else None
                    if kind:
                        event["source_failure"] = kind
                except (ValueError, AttributeError, OSError):
                    pass
            detail = str(exc)[:500] or type(exc).__name__
            if d.tool == "calculate" and not isinstance(exc, DuplicateActionError):
                detail += (
                    " calculate only evaluates numeric arithmetic. For symbols, "
                    "letters or tables reason over the cited facts and answer directly."
                )
            event.update(error=type(exc).__name__, detail=detail, **failure(exc))
            stalls = s["stalls"] + 1
            if (d.tool == "open_source" and not isinstance(exc, DuplicateActionError)
                    and unopened_hits(s["facts"], s.get("leads") or {}, seen, q)):
                # A new page that fails while other found pages remain unread is exploration,
                # not a stall; the step limit still bounds it.
                stalls = max(1, s["stalls"])
            return {**memory, "stalls": stalls, "feedback": detail}
        finally:
            trace.append(
                dict(**event, duration_ms=round((time.monotonic() - start) * 1000))
            )

    async def verify(s):
        d = s["decision"]
        version = evidence_version(s["facts"])
        citations = list(dict.fromkeys(d.citations))
        answer = ""
        open_task = None
        code = ""
        repaired = False
        repeat = False
        mark = len(trace)
        while True:
            cited = [f for f in s["facts"] if f["id"] in citations]
            try:
                return await check_answer(s, d, citations, cited, version)
            except OpenTask as exc:
                # Local repair first: a relation proven by opened evidence of this task but not
                # cited is fixed by citing it. The value stays; the full check runs again.
                added = None if repaired else citation_repair(exc.checks, s["facts"], citations)
                if added:
                    repaired = True
                    trace.append(dict(action="repair_citations",
                                      code=next((c.code for c in exc.checks if c.code in CITATION_CODES),
                                                "MISSING_CITATION"), added=added,
                                      citations=sorted(set(citations) | set(added)),
                                      relation=next((c.relation for c in exc.checks if c.relation), "")))
                    citations = sorted(set(citations) | set(added))
                    continue
                answer, open_task = getattr(exc, "answer", ""), exc.task
                code = getattr(exc, "code", "") or exc.task.get("code", "")
                feedback = str(exc)[:400]
                trace.append(dict(action="verify_error", **failure(exc)))
            except ValueError as exc:
                answer = getattr(exc, "answer", "")
                repeat = bool(getattr(exc, "repeat", False))
                code = "FORMAT_ERROR" if isinstance(exc, PlannerFormatError) else getattr(exc, "code", "") or "REJECTED"
                feedback = str(exc)[:400]
                trace.append(dict(action="verify_error", **failure(exc)))
            break
        rejected = dict(s.get("rejected") or {})
        again = False
        if repeat and answer and norm(answer) in rejected:
            # The same answer on the same evidence a second time in a row: the planner has nothing
            # new to offer, so the loop ends now instead of spending further model calls on it.
            entry = dict(rejected[norm(answer)])
            again = entry.get("repeated_at") == version
            entry["repeated_at"] = version
            rejected[norm(answer)] = entry
        if answer and fresh(answer, s, citations) and not repeat:
            rejected = remember_rejection(rejected, answer, version, citations, feedback, code,
                                          fingerprint([f for f in s["facts"] if f["id"] in citations]),
                                          [e["action"] for e in trace[mark:] if e.get("action", "").startswith("repair")])
        # The next step follows the cause (source, parser, logic, missing, repeated), not a generic retry.
        category, instruction = next_strategy(rejected, answer, code) if answer else (failure_category(code), "")
        if repeat:
            category, instruction = "repeated", REPEATED_STRATEGY
        if instruction:
            feedback = (feedback + " Strategy: " + instruction)[:600]
            trace.append(dict(action="strategy", category=category, code=code, reason=instruction[:160]))
            if open_task is not None:
                open_task = dict(open_task, strategy=category)
        # An identical resubmission costs a stall, not one of the three verification attempts.
        update = {"feedback": feedback, "stalls": max(s["stalls"] + 1, 4 if again else 0),
                  "rejections": s["rejections"] + (0 if repeat else 1), "open_task": open_task}
        if open_task:
            trace.append(dict(action="open_task", missing=open_task["missing"], next=open_task["next"],
                              evidence=open_task["evidence"], next_action=open_task.get("action"),
                              code=open_task.get("code", ""), strategy=open_task.get("strategy", "")))
        if rejected:
            update["rejected"] = rejected
        return update

    async def check_answer(s, d, citations, cited, version):
        """One complete check of an answer with a given citation set. Raises on rejection."""
        answer = ""
        try:
            if d.answer.strip() and set(pats) & SELECTION and fresh(clean(d.answer), s, citations):
                # Check the selected entity before the answer's format: a wrong candidate
                # gets the missing relation as feedback, not a token complaint.
                all_checks = code_checks(q, pats, clean(d.answer), cited, s["facts"], name)
                early = [c for c in all_checks
                         if c.status != "supported" and c.source == "code" and "stands in one" not in c.condition]
                if early:
                    answer = clean(d.answer)
                    trace.append(dict(action="verify", method="code", citations=citations, supported=False,
                                      complete=False, conditions=[c.as_dict() for c in early]))
                    keep_partials(all_checks, s["facts"])
                    raise OpenTask(next_step(early), task_of(early, early), early)
            require_date(q, cited)
            answer = validate_answer(q, clean(d.answer), citations, cited)
            roster_check(q, answer, cited)
            if (
                len(cited) != len(set(citations))
                or (s["facts"] and not cited)
                or any(f["source"] == "web_search" for f in cited)
                or (
                    name
                    and not images
                    and not any(f["source"] in FILES | {name, "python_run"} for f in cited)
                )
            ):
                raise ValueError("Missing or invalid primary evidence")
            if s["leads"] and cited and all(f["source"] == "calculate" for f in cited):
                raise ValueError(
                    "Cite the opened sources for the inputs, not just the calculator."
                )
            if visual_count(q):
                # Only frame observations of the asked video count; a title or text number never does.
                raise ValueError("A count of what is on camera at one moment needs frame observations of "
                                 "the video; titles, captions or other pages cannot prove it.")
            if not fresh(answer, s, citations) or seen_content(s.get("rejected"), answer, fingerprint(cited)):
                # Failure memory: the same value on the same evidence content is not checked again.
                prior = s["rejected"][norm(answer)]
                trace.append(dict(action="repeat_rejection", answer=answer[:120], version=version,
                                  citations=citations, code=prior.get("code", ""),
                                  error_class="REPEATED_ACTION"))
                exc = ValueError(f"{answer!r} was already rejected on this evidence ({prior['reason'][:160]}). "
                                 "Find new evidence or a different answer.")
                exc.repeat = True
                exc.code = prior.get("code", "") or "REJECTED"
                raise exc
            checks = code_checks(q, pats, answer, cited, s["facts"], name)
            hard = [c for c in checks if c.status != "supported"]
            repairs = {c.repair for c in hard if c.repair}
            if hard and len(repairs) == 1 and all(c.repair for c in hard):
                # Code restores the source's own wording (e.g. spoken attributes) instead of a new model call.
                fixed = repairs.pop()
                trace.append(dict(action="repair_answer", reasons=[c.reason[:160] for c in hard]))
                answer = validate_answer(q, fixed, citations, cited)
                checks = code_checks(q, pats, answer, cited, s["facts"], name)
                hard = [c for c in checks if c.status != "supported"]
            keep_partials(checks, s["facts"])
            if hard:
                # Code found a missing or contradicting link: no model call can approve it.
                trace.append(dict(action="verify", method="code", citations=citations, supported=False,
                                  complete=False, conditions=[c.as_dict() for c in checks]))
                raise OpenTask(next_step(hard), task_of(checks, hard), checks)
            required = [c.condition for c in checks] + list(frame.conditions)
            v = await infer(
                "verifier",
                VERIFIER,
                {"question": q, "answer": answer, **({"frame": frame_view} if frame_view else {}),
                 "conditions": required[:8],
                 "evidence": compact(cited, answer)},
                Verdict,
            )
            model_frame = [] if pats else list(frame.conditions)
            moved = []
            ok, problems, model = adjudicate(v, checks, model_frame, cited, DOUBT.search(v.feedback or ""), answer,
                                             opened=s["facts"], repairs=moved)
            for r in moved:
                # A correct quote under a wrong cited ID: the ID is corrected in code, logged, and the
                # adjudication above already ran on the corrected claim.
                trace.append(dict(action="repair_quote", **r))
            trace.append(dict(action="verify", citations=citations, supported=v.supported, complete=v.complete,
                              feedback=v.feedback, conditions=[c.as_dict() for c in checks + model]))
            if ok:
                if citations != list(dict.fromkeys(d.citations)):
                    trace.append(dict(action="verified_citations", citations=citations))
                if frame.answer_type == "person":
                    # The full identity was checked; the output keeps only the asked name part.
                    shown = requested_name(q, answer)
                    if shown != answer:
                        trace.append(dict(action="answer_format", verified=answer[:120], answer=shown,
                                          output_format=frame.output_format[:120]))
                        answer = shown
                return {"answer": answer}
            if v.supported and v.complete and not problems:
                trace.append(dict(action="verify_doubt", feedback=v.feedback[:300]))
            if v.supported and v.complete and problems:
                trace.append(dict(action="verify_override", problems=[c.as_dict() for c in problems][:4]))
            feedback = next_step(problems) or v.feedback
            if problems:
                # Pure citation problems travel with the exception, so that verify can cite the
                # named opened facts and run the complete check again (no new research).
                citation_only = all(c.code in CITATION_CODES and c.required for c in problems)
                exc = OpenTask(feedback, task_of(checks + model, problems), problems if citation_only else [])
            else:
                exc = ValueError(feedback or "verifier did not approve")
            exc.code = "CONTRADICTION" if any(c.status == "contradicted" for c in problems) else "MISSING_INFORMATION"
            raise exc
        except ValueError as exc:
            if not getattr(exc, "answer", ""):
                try:
                    exc.answer = answer
                except AttributeError:
                    pass
            raise

    def stop_reason(s):
        if s["rejections"] >= 3:
            return "verify_rejections"
        if s["steps"] >= limit:
            return "step_limit"
        if s["stalls"] >= 4:
            return "no_progress"
        return ""

    def route(s):
        if s.get("answer") or stop_reason(s):
            return END
        if s["stalls"]:
            trace.append({"action": "replan", "reason": s["feedback"]})
        return "plan"

    return (plan, act, ground, verify), route, stop_reason, finish_draft
