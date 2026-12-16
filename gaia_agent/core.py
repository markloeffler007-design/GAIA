"""Bounded action graph. One client, memory and supervisor per question."""

import asyncio
import base64
import json
import os
import re
import time
from collections import Counter
from typing import TypedDict

import httpx
from fastmcp import Client
from langgraph.graph import END, START, StateGraph
from pydantic import Field

from webagent import specialists
from webagent.agent import Schema, generate, usage_log
from webagent.calculator import verify_result
from webagent.gaia import clean
from webagent.processing import format_answer
from webagent.workflow import SAFE, Verdict

from .calculation import source_for_calculation, validate_calculation
from .memory import recall, schedule
from .tools import app, local, video_id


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
    pending: Decision | None
    invalid: bool
    order: list[int]
    decision: Decision
    facts: list[dict]
    feedback: str
    answer: str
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


def models():
    main = os.getenv("MODEL", "qwen3:4b")
    return {
        role: os.getenv(key, main)
        for role, key in {
            "planner": "PLAN_MODEL",
            "reasoning": "REASONING_MODEL",
            "verifier": "REVIEW_MODEL",
            "research": "RESEARCH_MODEL",
            "extraction": "EXTRACTION_MODEL",
            "analyzer": "ANALYZER_MODEL",
        }.items()
    } | {
        "vision": os.getenv("VISION_MODEL", "qwen2.5vl:3b"),
        "embedding": os.getenv("EMBED_MODEL", "embeddinggemma"),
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


async def graph(client, q, name, limit, trace, llm):
    seen = {}
    leads = {}
    automatic_reads = Counter()
    roles = models()
    tools = {t.name: t for t in await client.list_tools()}
    images = []
    initial = []
    decoded = not name and mirrored_sentence(q)
    if decoded:
        q = q[::-1]
        initial.append({"id": 1, "source": "reverse_text", "text": q})
        trace.append({"action": "reverse_text", "id": 1})
    if name:
        p = local(name)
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
        elif ext not in (".pdf", ".xlsx", ".mp3", ".wav", ".mp4", ".webm"):
            raise ValueError("Unsupported attachment")

    unavailable = set()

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
                    }
                )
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
                    }
                )
                raise ValueError(
                    f"Keine auswertbaren Videobilder ({type(exc).__name__}). GAIA_DATA/{identifier}.mp4 und VISION_MODEL prüfen."
                ) from exc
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
            if verdict.supported and verdict.complete and observed > 0:
                return str(observed)
            raise ValueError("No verified answer from video samples")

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
            "remaining": limit - s["steps"],
        }

    async def finish_draft(d, facts):
        facts = facts[-5:]
        # No tool field here: the planner has already seen these observations.
        answer = await infer(
            "reasoning",
            "Answer the supplied question using the evidence. Return only the requested value, name or phrase. Do not copy the question or add explanations. Return an empty string if evidence is insufficient.",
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

    async def plan(s):
        prev = s.get("decision")
        words = (
            q + " " + name + " " + (" ".join(prev.missing) if prev else "")
        ).lower()
        choices = ["web_search", "open_source", "calculate"]
        if decoded:
            choices = ["calculate"]
        elif re.search(
            r"reverse|backward|rückwärts",
            words + " " + (" ".join(prev.plan).lower() if prev else ""),
        ):
            choices.insert(0, "reverse_text")
        for pattern, key in [
            ("youtube|youtu.be", "youtube_transcript"),
            ("chess|fen", "board_fen"),
            ("chess|fen", "chess_best_move"),
            (r"\b(age|born)\b", "age_at_date"),
            ("date|days", "date_difference"),
            ("convert|miles", "unit_convert"),
            ("distance", "geo_distance"),
            ("median|mean", "statistics"),
            ("equation|solve", "symbolic_math"),
        ]:
            if re.search(pattern, words):
                choices.insert(0, key)
        if name:
            for ext, key in [
                (".pdf", "pdf_find"),
                (".csv", "table_query"),
                (".xlsx", "sheet_read"),
                ((".mp3", ".wav", ".mp4", ".webm"), "transcribe_file"),
                ((".mp4", ".webm"), "video_frame"),
            ]:
                if name.lower().endswith(ext):
                    choices.insert(0, key)
        if name and os.getenv("GAIA_FILE_WEB") != "1":
            choices = [
                k
                for k in choices
                if k not in ("web_search", "open_source", "youtube_transcript")
            ]
        catalog = {k: tools[k].inputSchema for k in choices[:6] if k not in unavailable}
        role = "planner" if not s["facts"] else "reasoning"
        if not prev and os.getenv("ANALYZER_MODEL"):
            role = "analyzer"
        elif prev and prev.tool == "web_search":
            role = "research"
        elif prev and prev.tool in FILES | {"open_source", "youtube_transcript"}:
            role = "extraction"
        d = await infer(
            role,
            "Use exact tool names without slashes. If fact 1 is the reversed input sentence, use its decoded wording as the question, retain all safety rules and return only the requested answer. For counts, cite the source listing the items. A numeric literal alone is not evidence. "
            "Update ordered subtasks and missing facts. Include dependencies as [prerequisite,dependent] pairs of one-based plan indices. Follow the previous execution order when still applicable. Choose one listed tool with JSON object encoded in arguments_json, or leave tool empty and give only final answer with fact IDs. Open search leads before citing. Never send private file contents to search. Never repeat a search. Use open_source for leads. Search separately for each missing value. Use calculate with decimal numbers, parentheses and + - * / only. Omit units, thousands separators, variables and percent signs. Cite the input pages and calculation. Leave tool empty when answering. Change strategy on failure.",
            dict(
                **context(s),
                tools=catalog,
                execution_order=s.get("order", []),
                previous=prev.model_dump() if prev else None,
            ),
            Decision,
        )
        if d.tool:
            repaired = repair_arguments(d.arguments_json)
            if repaired != d.arguments_json:
                trace.append({"action": "repair_arguments", "tool": d.tool})
                d = d.model_copy(update={"arguments_json": repaired})
        # Accept common model-generated path prefixes only for advertised tools.
        alias = re.fullmatch(r"/(?:tools?/)?([a-z_]+)", d.tool)
        if alias and alias[1] in catalog:
            trace.append({"action": "normalize_tool", "tool": alias[1]})
            d = d.model_copy(update={"tool": alias[1]})
        trace.append(dict(action="plan", **d.model_dump()))
        if decoded and (
            d.tool in {"reverse_text", "/reverse_text", "/tool/reverse_text"}
            or d.answer == q
        ):
            d = await finish_draft(d, initial)
        if not d.tool and not d.citations and decoded:
            d = d.model_copy(update={"citations": [1]})
        if d.tool == "open_source" and d.tool in catalog and d.answer and d.citations:
            try:
                requested = json.loads(d.arguments_json)
                if isinstance(requested, dict) and requested.get("offset") == 0:
                    requested.pop("offset")
            except ValueError:
                requested = None
            if (
                isinstance(requested, dict)
                and seen.get((d.tool, json.dumps(requested, sort_keys=True)))
                in d.citations
            ):
                evidence = [
                    f
                    for f in s["facts"]
                    if f["id"] in d.citations and f["source"] != "web_search"
                ]
                d = await finish_draft(d, evidence)
        if d.tool == "web_search" and {"web_search", "open_source"} <= catalog.keys():
            try:
                args = json.loads(d.arguments_json)
            except ValueError:
                args = None
            if isinstance(args, dict) and isinstance(args.get("query"), str):
                query = " ".join(args["query"].split()).casefold()
                prior = next(
                    (
                        f
                        for f in reversed(s["facts"])
                        if f["source"] == "web_search"
                        and " ".join(f["arguments"]["query"].split()).casefold()
                        == query
                    ),
                    None,
                )
                if prior:
                    ref = prior["id"]
                    # Never repeat a successful search just because the planner
                    # emitted another tool call alongside its proposed answer.
                    for url in leads.get(ref, []):
                        payload = json.dumps({"url": url})
                        if ("open_source", payload) not in seen:
                            trace.append(
                                dict(
                                    action="resolve_search",
                                    search_id=ref,
                                    url=url,
                                    reason="repeat",
                                )
                            )
                            d = d.model_copy(
                                update={
                                    "tool": "open_source",
                                    "arguments_json": payload,
                                    "answer": "",
                                    "citations": [],
                                }
                            )
                            break
                    else:
                        if d.answer and d.citations:
                            d = d.model_copy(update={"tool": "", "arguments_json": ""})
        if not d.tool and "open_source" in catalog:
            # Search snippets are leads only. Resolve stale search IDs to pages
            # actually read from that search, even if the planner repeats itself.
            citations = []
            for ref in dict.fromkeys(d.citations):
                urls = leads.get(ref)
                if not urls:
                    citations.append(ref)
                    continue
                pages = [
                    f["id"]
                    for f in s["facts"]
                    if f["source"] == "open_source" and f["arguments"]["url"] in urls
                ]
                if pages:
                    citations.extend(pages[-5:])
                    continue
                for url in urls:
                    args = json.dumps({"url": url})
                    if ("open_source", args) not in seen:
                        trace.append(
                            dict(action="resolve_search", search_id=ref, url=url)
                        )
                        d = d.model_copy(
                            update={"tool": "open_source", "arguments_json": args}
                        )
                        break
                else:
                    citations.append(ref)
                    continue
                break
            if not d.tool:
                d = d.model_copy(update={"citations": list(dict.fromkeys(citations))})
        try:
            if d.tool and d.tool not in catalog:
                raise ValueError("Select an available tool")
            order = schedule(d.plan, d.dependencies)
        except ValueError:
            reason = (
                "Choose exactly one of " + ", ".join(catalog) + " or leave tool empty."
                if d.tool and d.tool not in catalog
                else "Invalid or cyclic dependencies. Revise plan."
            )
            return dict(
                order=[],
                decision=d,
                steps=s["steps"] + 1,
                feedback=reason,
                stalls=s["stalls"] + 1,
                invalid=True,
            )
        return dict(order=order, decision=d, steps=s["steps"] + 1, invalid=False)

    async def ground(s):
        """Finish a calculator draft before asking the planner for another action."""
        draft = s["pending"]
        calc_id = draft.citations[-1]
        expression = s["facts"][calc_id - 1]["arguments"]["expression"]
        citations = []
        for ref in dict.fromkeys(draft.citations):
            if ref not in leads:
                citations.append(ref)
                continue
            shared = {
                url
                for other in draft.citations
                if other != ref
                for url in leads.get(other, {})
            }
            pages, urls = source_for_calculation(
                leads[ref], s["facts"], expression, shared
            )
            if pages:
                citations.extend(pages)
                continue
            for url in urls:
                payload = json.dumps({"url": url})
                if ("open_source", payload) in seen:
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
        d = s["decision"]
        start = time.monotonic()
        event = {"action": "tool", "tool": d.tool, "success": False, "cached": False}
        try:
            args = json.loads(d.arguments_json)
            if not isinstance(args, dict) or d.tool not in tools:
                raise ValueError("Invalid call")
            if d.tool in FILES and (not name or args.get("name") != name):
                raise ValueError("File scope")
            if d.tool == "open_source" and args.get("offset") == 0:
                args.pop("offset")
            key = (d.tool, json.dumps(args, sort_keys=True))
            if d.tool == "open_source" and seen.get(key):
                url = args["url"]
                if automatic_reads[url] >= 2:
                    event.update(duplicate=True, cached=True)
                    raise ValueError(
                        "Repeated read limit. Cite existing facts, search a different source or specify a new offset."
                    )
                previous = s["facts"][seen[key] - 1]
                length = previous.get("length", 0)
                offset = args.get("offset", 0)
                while key in seen and offset + 2000 < length:
                    offset += 2000
                    args["offset"] = offset
                    key = (d.tool, json.dumps(args, sort_keys=True))
                if key not in seen:
                    automatic_reads[url] += 1
                    trace.append(dict(action="continue_read", offset=offset))
            if key in seen:
                event.update(duplicate=True, cached=bool(seen[key]))
                if d.tool == "calculate" and seen[key] and d.answer and not d.missing:
                    # Some models only supply the draft on the second call.
                    event.update(success=True, fact_id=seen[key])
                    return {
                        "pending": d.model_copy(
                            update={"citations": [*d.citations, seen[key]]}
                        )
                    }
                if seen[key] is None:
                    raise ValueError(
                        "Already failed. Correct the arguments or choose a different tool."
                    )
                raise ValueError(
                    f"Duplicate action. Reuse fact {seen[key]} or change strategy"
                )
            seen[key] = None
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
            result = await asyncio.wait_for(client.call_tool(d.tool, params), 90)
            data = result.data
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
                raise ValueError("No usable evidence")
            if "jpeg" in data:
                images[:] = [data.pop("jpeg")]
                data["frame"] = args
            fact = {
                "id": len(s["facts"]) + 1,
                "source": d.tool,
                "arguments": args,
                "text": json.dumps(data, ensure_ascii=False)[:2400],
            }
            if d.tool == "web_search":
                leads[fact["id"]] = {
                    hit["url"]: str(hit.get("excerpt", ""))
                    for hit in data["hits"]
                    if isinstance(hit, dict) and isinstance(hit.get("url"), str)
                }
            if d.tool == "open_source" and not data.get("text", "").strip():
                raise ValueError("Empty source")
            if d.tool == "open_source":
                fact["length"] = data.get("length", 0)
                fact["text"] = data["text"][:2400]
            pending = s.get("pending")
            if d.tool == "calculate":
                if not verify_result(args["expression"], data.get("result")):
                    raise ValueError(
                        "Calculator result failed independent verification"
                    )
                if d.answer and not d.missing:
                    pending = d.model_copy(
                        update={"citations": [*d.citations, fact["id"]]}
                    )
            seen[key] = fact["id"]
            event.update(success=True, evidence=fact)
            return {
                "facts": s["facts"] + [fact],
                "feedback": "",
                "stalls": 0,
                "pending": pending,
            }
        except Exception as exc:
            detail = (
                str(exc)[:160] if isinstance(exc, ValueError) else type(exc).__name__
            )
            event.update(error=type(exc).__name__, detail=detail)
            return {"stalls": s["stalls"] + 1, "feedback": detail}
        finally:
            trace.append(
                dict(**event, duration_ms=round((time.monotonic() - start) * 1000))
            )

    async def verify(s):
        d = s["decision"]
        cited = [f for f in s["facts"] if f["id"] in d.citations]
        try:
            answer = format_answer(q, clean(d.answer))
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
            if leads and cited and all(f["source"] == "calculate" for f in cited):
                raise ValueError(
                    "Cite the opened sources for the inputs, not just the calculator."
                )
            v = await infer(
                "verifier",
                "Independently verify arithmetic, evidence, coverage and exact requested format. Check operands, units and rounding. A calculation proves arithmetic only. Reject unsupported external claims.",
                {"question": q, "answer": answer, "evidence": cited[-6:]},
                Verdict,
            )
            trace.append(dict(action="verify", citations=d.citations, **v.model_dump()))
            if v.supported and v.complete:
                return {"answer": answer}
            feedback = v.feedback
        except ValueError as exc:
            feedback = str(exc)[:180]
        return {"feedback": feedback, "stalls": s["stalls"] + 1}

    def route(s):
        if s.get("answer") or s["steps"] >= limit or s["stalls"] >= 4:
            return END
        if s["stalls"]:
            trace.append({"action": "replan", "reason": s["feedback"]})
        return "plan"

    g = StateGraph(State)
    for fn in (plan, act, ground, verify):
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
    result = await g.compile().ainvoke(
        {"facts": initial, "steps": 0, "stalls": 0}, {"recursion_limit": limit * 3 + 3}
    )
    if not result.get("answer"):
        reason = "step_limit" if result["steps"] >= limit else "no_progress"
        trace.append(
            dict(
                action="stop",
                reason=reason,
                steps=result["steps"],
                stalls=result["stalls"],
            )
        )
        raise ValueError(f"No verified answer ({reason})")
    return result["answer"]
