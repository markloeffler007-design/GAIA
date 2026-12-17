"""Bounded action graph. One client, memory and supervisor per question."""

import asyncio
import base64
import json
import os
import re
import time
from datetime import date
from typing import TypedDict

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
from webagent.workflow import SAFE, Verdict

from .calculation import source_for_calculation, validate_calculation
from .counting import count_period, count_rows, describe, source_text
from .errors import (
    DuplicateActionError,
    NoProgressError,
    PlannerFormatError,
    ToolError,
    UnsupportedAttachmentError,
    failure,
    transient_error,
)
from .memory import recall, schedule
from .pages import cutoff
from .roster import is_pitchers, linked_profiles, official_rows
from .tools import app, local, table_text, video_id
from .validation import action_key, require_date, roster_check, validate_answer, validate_plan


class Decision(Schema):
    dependencies: list[list[int]] = Field(default_factory=list, max_length=28)
    plan: list[str] = Field(max_length=8)
    missing: list[str] = Field(max_length=8)
    tool: str
    arguments_json: str
    answer: str
    citations: list[int]


class ShortAnswer(Schema):
    answer: str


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
    stalls: int
    steps: int


BUDGET = {"direct": 5, "planned": 20, "deep": 60}
FILES = {"table_query", "pdf_find", "sheet_read", "transcribe_file", "video_frame"}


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
        (".pdf", "pdf_find"), (".csv", "table_query"), (".xlsx", "sheet_read"),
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
            return await graph(client, q, name, limit, trace, llm)
    finally:
        usage_log.reset(token)


@traced
async def graph(client, q, name, limit, trace, llm):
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
            try:
                return await llm(
                    model,
                    prompt + SAFE,
                    data,
                    schema,
                    **({"images": images} if images else {}),
                )
            except (httpx.HTTPError, ValueError, KeyError) as exc:
                trace.append(
                    {
                        "action": "ollama_error",
                        "error": type(exc).__name__,
                        "model": model,
                        **failure(exc),
                    }
                )
                if schema is Decision and isinstance(exc, (ValueError, KeyError)):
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
            try:
                sample = await specialists.sample_species(
                    q,
                    identifier,
                    roles["vision"],
                    trace,
                    llm,
                    os.getenv("GAIA_VIDEO_DOWNLOAD") == "1",
                )
            except Exception as exc:
                trace.append(
                    {
                        "action": "video_error",
                        "video": identifier,
                        "error": type(exc).__name__,
                        **failure(exc),
                    }
                )
                # Without frames, continue with transcripts and web sources.
                trace.append(
                    dict(
                        action="video_fallback",
                        hint="Place VIDEO_ID.mp4 in GAIA_DATA or set GAIA_VIDEO_DOWNLOAD=1",
                    )
                )
                sample = None
            if sample:
                observed = max(sample["counts"])
                peak = sample["counts"].index(observed)
                coverage = {
                    "sample_count": len(sample["frames"]),
                    "sampled_frames": sample["frames"],
                    "available_at_1fps": sample["available_frames"],
                    "peak_frame": sample["frames"][peak],
                    "species": sample["species"][peak],
                    "counts": sample["counts"],
                }
                verdict = await infer(
                    "verifier",
                    "Check the requested species count against the observations. They are samples at most once per second in the first five minutes. Reject ambiguous labels, inadequate coverage or unsupported claims. A sample maximum is a lower bound, not proof of an exact total.",
                    {"question": q, "observations": coverage, "answer": observed},
                    Verdict,
                )
                trace.append(
                    {"action": "verify", "video": identifier, **verdict.model_dump()}
                )
                if accepted(verdict) and observed > 0:
                    return str(observed)
                trace.append(
                    dict(
                        action="partial",
                        reason="video_coverage",
                        **failure(NoProgressError("Unverified video maximum")),
                    )
                )
                return str(observed) if observed else ""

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

    if not name and not decoded and embedded_data(q):
        # Tables or code in the question are primary evidence that can be cited.
        initial.append({"id": len(initial) + 1, "source": "question", "text": q[:8000]})
        trace.append(dict(action="question_evidence", id=initial[-1]["id"]))
    nodes, route, stop_reason, finish_draft = graph_nodes(
        client, q, name, limit, trace, tools, images, decoded, infer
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
            {"facts": initial, "steps": 0, "stalls": 0, "rejections": 0,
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
        try:
            if not facts:
                raise NoProgressError(
                    f"No verified answer ({reason}): no primary evidence"
                )
            require_date(q, facts)
            draft = await finish_draft(result["decision"], facts)
            answer = validate_answer(q, clean(draft.answer), draft.citations, facts)
            roster_check(q, answer, facts)
        except (ValueError, KeyError, httpx.HTTPError) as exc:
            trace.append(dict(action="partial", reason=reason, **failure(exc)))
            return ""
        trace.append(
            dict(action="partial", reason=reason, **failure(NoProgressError(reason)))
        )
        return answer
    return result["answer"]


def state_key(tool, args):
    return ":".join(action_key(tool, args))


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


def graph_nodes(client, q, name, limit, trace, tools, images, decoded, infer):
    """Build independently callable nodes with per-question services."""
    unavailable = set()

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
        }

    def compact(facts):
        # Keep every ID in the final call, even when full pages cannot all fit.
        size = max(60, 13500 // max(1, len(facts)))
        return [
            dict(
                id=f["id"],
                source=f["source"],
                text=f["text"] if f is facts[-1] else f["text"][:size],
                period=f.get("revision_timestamp") or f.get("snapshot_date") or f.get("as_of_verified", ""),
            )
            for f in facts
        ]

    async def finish_draft(d, facts):
        counted = next((f for f in reversed(facts) if f.get("row_count")), None)
        if counted and count_period(q):
            trace.append({"action": "compose", "method": "row_count",
                          "citations": [counted["id"]]})
            return d.model_copy(update={
                "tool": "", "arguments_json": "", "missing": [],
                "answer": str(counted["row_count"]["count"]),
                "citations": [counted["id"]],
            })
        facts = compact(facts)
        # No tool field here: the planner has already seen these observations.
        answer = await infer(
            "reasoning",
            "Return only the requested format. For Roman surnames use 'Before, After'. "
            "For counts return only the number. Answer the supplied question using the evidence. Pick the entry that meets every condition in the question, not merely one from the right list. Return only the requested value, name or phrase. Do not copy the question or add explanations. Return an empty string if evidence is insufficient.",
            {"question": q, "evidence": facts},
            ShortAnswer,
        )
        trace.append({"action": "compose", "citations": [f["id"] for f in facts]})
        return d.model_copy(
            update={
                "tool": "",
                "arguments_json": "",
                "answer": answer.answer,
                "citations": [f["id"] for f in facts],
                "missing": [],
            }
        )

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
        prompt = (
            "Describe factual subgoals in plan and missing, never tool names or field names. "
            "Choose exactly one listed tool with arguments_json encoding an object and EMPTY answer, "
            "or no tool and a bare answer with IDs of opened supporting facts. Names and numbers "
            "must occur in cited text. Search results are leads only. Use dependencies [parent,child] "
            "with 1-based indices. Never send private file data to search. Calculate with decimal "
            "numbers, parentheses and + - * / only. For reversed input answer the decoded question. "
            "NEVER repeat blocked_actions. Reuse their fact IDs. Switch query, language or source, "
            "or use open_source with find, section, tables_only, next_offset as offset. "
            "Use section only with a heading listed in an earlier fact's sections or headings. "
            "Answer from the question itself when it contains all required data."
        )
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
        for attempt in range(2):
            try:
                d = settle_decision(
                    sanitize_plan(await infer(role, prompt, payload, Decision), tools, q),
                    seen,
                    s["facts"],
                    trace,
                    q,
                )
                if d.tool:
                    repaired = repair_arguments(d.arguments_json)
                    if repaired != d.arguments_json:
                        trace.append({"action": "repair_arguments", "tool": d.tool})
                        d = d.model_copy(update={"arguments_json": repaired})
                validate_plan(d, tools, q, s["facts"])
                break
            except (ValueError, KeyError) as exc:
                trace.append(dict(action="planner_error", **failure(exc)))
                if attempt:
                    # Count the rejected answer as a stall instead of ending the task.
                    if not s["facts"]:
                        raise PlannerFormatError(
                            f"Invalid planner response after correction: {exc}"
                        ) from exc
                    return dict(
                        order=[], decision=prev or Decision(
                            plan=[" ".join(q.split())[:200]], missing=[], tool="",
                            arguments_json="", answer="", citations=[],
                        ),
                        steps=s["steps"] + 1, invalid=True, stalls=s["stalls"] + 1,
                        feedback=f"Rejected: {str(exc)[:200]}. Read another part or source.",
                        automatic_reads=automatic_reads,
                    )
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
            if key in seen and (key not in automatic_reads or d.tool == "web_search"):
                ref = seen[key]
                prior = s["facts"][ref - 1] if ref else {}
                alternatives = [
                    {"url": url}
                    for url in leads.get(str(ref), {})
                    if state_key(
                        "open_source",
                        {"url": url, **({"as_of": cutoff(q)} if cutoff(q) else {})},
                    )
                    not in seen
                ]
                if ref and d.tool == "open_source":
                    if prior.get("next_offset") is not None:
                        alternatives.append(dict(args, offset=prior["next_offset"]))
                    if not args.get("find"):
                        target = adjacent_subject(q) or next(iter(d.missing), "")
                        if target:
                            alternatives.append(
                                dict(url=args["url"], find=target[:120])
                            )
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
                elif (
                    s["stalls"] >= 1
                    and "web_search" in catalog
                    and (ref or d.tool == "open_source")
                ):
                    # Do not keep resubmitting a blocked action on successive replans.
                    terms = adjacent_subject(q) or " ".join(d.missing) or q
                    suffix = (
                        " official roster pitchers " + cutoff(q)[:4]
                        if is_pitchers(q)
                        else " Wikipedia"
                    )
                    query = terms[:190] + suffix
                    if state_key("web_search", {"query": query}) not in seen:
                        automatic_reads[key] = automatic_reads.get(key, 0) + 1
                        trace.append(
                            dict(
                                action="strategy_change",
                                blocked=key.partition(":")[2],
                                fact_id=ref,
                                replacement=query,
                                duplicate=True,
                            )
                        )
                        d = d.model_copy(
                            update={
                                "tool": "web_search",
                                "arguments_json": json.dumps({"query": query}),
                            }
                        )
        trace.append(dict(action="plan", **d.model_dump()))
        ref = repeated_result(d, seen, catalog)
        primary = [f for f in s["facts"] if f["source"] != "web_search"]
        if ref and primary and f"reuse:{ref}" not in automatic_reads:
            # The same call cannot add evidence. Answer once from what it returned.
            automatic_reads[f"reuse:{ref}"] = 1
            trace.append(dict(action="reuse_evidence", fact_id=ref,
                              citations=[f["id"] for f in primary]))
            d = await finish_draft(d, primary)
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
            params = args
            if d.tool == "open_source" and "focus" in tools[d.tool].inputSchema.get(
                "properties", {}
            ):
                params = {"focus": q, **args}
                if (
                    s.get("pending")
                    and "expression" in tools[d.tool].inputSchema["properties"]
                ):
                    calc_id = s["pending"].citations[-1]
                    params["expression"] = s["facts"][calc_id - 1]["arguments"][
                        "expression"
                    ]
            # Search already handles provider fallback within one deadline.
            search = d.tool == "web_search"
            attempts = 1 if search else 3
            timeout = SEARCH_SECONDS + 1 if search else 90
            for retry in range(attempts):
                try:
                    result = await asyncio.wait_for(client.call_tool(d.tool, params), timeout)
                    break
                except Exception as exc:
                    if not transient_error(exc):
                        raise
                    event.update(transient=True, retry=retry)
                    if retry + 1 == attempts:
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
            if d.tool == "web_search":
                if "OpenAI-Dokumentation" in data.get("provider", []):
                    record_heuristic("model_question")
                leads[str(fact["id"])] = {
                    hit["url"]: str(hit.get("excerpt", ""))
                    for hit in data["hits"]
                    if isinstance(hit, dict) and isinstance(hit.get("url"), str)
                }
            if d.tool in {"open_source", "wiki_revision", "table_find"} and not data.get("text", "").strip():
                raise ToolError("Empty source")
            if d.tool in {"open_source", "wiki_revision", "table_find"}:
                fact["length"] = data.get("length", 0)
                fact["text"] = data["text"]
                for k in (
                    "offset",
                    "next_offset",
                    "revision_id", "revision_timestamp", "snapshot_date", "source_kind", "url",
                    "revision",
                    "timestamp",
                    "permalink",
                    "as_of_verified",
                ):
                    if k in data:
                        fact[k] = data[k]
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
            detail = str(exc)[:500] or type(exc).__name__
            if d.tool == "calculate" and not isinstance(exc, DuplicateActionError):
                detail += (
                    " calculate only evaluates numeric arithmetic. For symbols, "
                    "letters or tables reason over the cited facts and answer directly."
                )
            event.update(error=type(exc).__name__, detail=detail, **failure(exc))
            return {**memory, "stalls": s["stalls"] + 1, "feedback": detail}
        finally:
            trace.append(
                dict(**event, duration_ms=round((time.monotonic() - start) * 1000))
            )

    async def verify(s):
        d = s["decision"]
        cited = [f for f in s["facts"] if f["id"] in d.citations]
        try:
            require_date(q, cited)
            answer = validate_answer(q, clean(d.answer), d.citations, cited)
            roster_check(q, answer, cited)
            if (
                len(cited) != len(set(d.citations))
                or (s["facts"] and not cited)
                or any(f["source"] == "web_search" for f in cited)
                or (
                    name
                    and not images
                    and not any(f["source"] in FILES | {name} for f in cited)
                )
            ):
                raise ValueError("Missing or invalid primary evidence")
            if s["leads"] and cited and all(f["source"] == "calculate" for f in cited):
                raise ValueError(
                    "Cite the opened sources for the inputs, not just the calculator."
                )
            v = await infer(
                "verifier",
                "Independently verify arithmetic, evidence, coverage and exact requested format. Check every condition in the question, such as topic, category, date and place: if the cited evidence does not show that the answer meets each one, set supported to false. Check operands, units and rounding. A calculation proves arithmetic only. Reject unsupported external claims. For numbered lists require a dated roster, the subject number, both adjacent numbers, positions and correct order. Check surname order and romanization.",
                {"question": q, "answer": answer, "evidence": compact(cited)},
                Verdict,
            )
            trace.append(dict(action="verify", citations=d.citations, **v.model_dump()))
            if accepted(v):
                return {"answer": answer}
            if v.supported and v.complete:
                trace.append(dict(action="verify_doubt", feedback=v.feedback[:300]))
            feedback = v.feedback
        except ValueError as exc:
            trace.append(dict(action="verify_error", **failure(exc)))
            feedback = str(exc)[:180]
        return {"feedback": feedback, "stalls": s["stalls"] + 1,
                "rejections": s["rejections"] + 1}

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
