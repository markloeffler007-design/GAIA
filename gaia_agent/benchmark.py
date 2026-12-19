import asyncio
import json
import math
import os
import platform
import re
import statistics
import sys
import tempfile
import time
from collections import Counter
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path

import httpx

from webagent.gaia import API

from .calculation import validate_calculation
from webagent.heuristics import enabled

from .core import models, solve
from .errors import UnsupportedAttachmentError, failure
from .failures import classify_event, final_cause


def folder(run):
    if not re.fullmatch("[a-zA-Z0-9_-]+", run):
        raise ValueError("Invalid run ID")
    return Path("runs") / run


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    temp.replace(path)


def append(path, data):
    with path.open("a", encoding="utf8") as f:
        f.write(json.dumps(data, ensure_ascii=False) + "\n")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def records(root):
    path = root / "results.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def dataset_token():
    if os.getenv("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    try:
        from huggingface_hub import get_token
    except ImportError:
        return None
    return get_token()


@asynccontextmanager
async def attachment_response(http, task_id, name):
    """Course first. Only the authenticated dataset endpoint receives credentials."""
    async with http.stream(
        "GET", API + "/files/" + task_id, follow_redirects=False
    ) as response:
        if response.status_code != 404:
            response.raise_for_status()
            yield response, "course"
            return
        token = dataset_token()
        if not token:
            response.raise_for_status()

    url = httpx.URL(
        "https://huggingface.co/datasets/gaia-benchmark/GAIA/resolve/main/2023/validation/"
        + name
    )
    def hugging_face_host(host):
        # Storage and CDN hosts change. Accept only Hugging Face owned domains.
        return host == "huggingface.co" or host.endswith((".hf.co", ".huggingface.co"))

    for _ in range(5):
        if (
            url.scheme != "https"
            or not hugging_face_host(url.host)
            or url.userinfo
            or url.port not in (None, 443)
        ):
            raise ValueError(f"Unexpected dataset redirect (host={url.host!r})")
        headers = (
            {"Authorization": "Bearer " + token} if url.host == "huggingface.co" else {}
        )
        async with http.stream(
            "GET", url, headers=headers, follow_redirects=False
        ) as response:
            if response.has_redirect_location:
                url = url.join(response.headers["location"])
                continue
            response.raise_for_status()
            yield response, "huggingface"
            return
    raise ValueError("Too many dataset redirects")


async def ensure_course_file(http, task):
    """Prefer local data and bound downloads for course tasks."""
    name, task_id = task["file_name"], task["task_id"]
    if not re.fullmatch(r"[a-zA-Z0-9_-]+[.][a-zA-Z0-9]+", name) or not re.fullmatch(
        r"[a-zA-Z0-9_-]+", task_id
    ):
        raise ValueError("Invalid course attachment name or identifier")
    root = Path(os.getenv("GAIA_DATA", "gaia-files")).resolve()
    target = root / name
    if target.is_symlink() or target.resolve().parent != root:
        raise ValueError("Invalid course attachment path")
    if target.is_file():
        return "local"
    if target.suffix.lower() not in {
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
        ".webm",
        ".mp4",
    }:
        raise UnsupportedAttachmentError("Unsupported attachment type")
    root.mkdir(exist_ok=True, parents=True)
    async with attachment_response(http, task_id, name) as (response, source):
        if "text/html" in response.headers.get("content-type", "").lower():
            raise ValueError("Unexpected HTML instead of attachment")
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            part = Path(tmp) / "attachment"
            with part.open("wb") as stream:
                async for chunk in response.aiter_bytes(65536):
                    if stream.tell() + len(chunk) > 25_000_000:
                        raise ValueError("Course attachment too large")
                    stream.write(chunk)
                if not stream.tell():
                    raise ValueError("Empty course attachment")
            try:
                os.link(part, target)
            except FileExistsError:
                if target.is_symlink() or not target.is_file():
                    raise
    return source


def run_metadata():
    """Commit, model digests and limits of this run, so that runs can be compared fairly."""
    import subprocess

    from webagent.agent import NUM_PREDICT, context_size

    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=Path(__file__).resolve().parent.parent, capture_output=True,
                                  text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    digests = {}
    try:
        with httpx.Client(trust_env=False, timeout=5) as c:
            tags = c.get("http://127.0.0.1:11434/api/tags").json().get("models", [])
        wanted = set(models().values())
        digests = {m["name"]: m.get("digest", "")[:16] for m in tags if m.get("name") in wanted}
    except (httpx.HTTPError, ValueError):
        digests = {"error": "ollama unavailable"}
    knobs = ("GAIA_FACT_CHARS", "GAIA_VIDEO_FRAMES", "GAIA_VIDEO_VOTES", "GAIA_VIDEO_ADAPTIVE",
             "GAIA_VIDEO_DOWNLOAD", "GAIA_FILE_WEB", "GAIA_HEURISTICS", "OLLAMA_NUM_CTX",
             "GAIA_PLANNER_SCHEMA", "GAIA_SOURCE_HISTORY", "GAIA_SECTION_EMBED", "GAIA_VIDEO_MIN_COVERAGE",
             "GAIA_TOOL_TAPE", "GAIA_PLANNED_STEPS", "GAIA_DIRECT_STEPS", "GAIA_DEEP_STEPS")
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
            "model_digests": digests, "roles": models(), "num_ctx": context_size(), "num_predict": NUM_PREDICT,
            "settings": {k: os.environ[k] for k in knobs if k in os.environ}}


async def prepare(a):
    if a.dataset:
        raw = load(a.dataset)
    else:
        async with httpx.AsyncClient(timeout=30) as c:
            r = await c.get(API + "/questions")
            r.raise_for_status()
            raw = r.json()
    tasks = []
    for t in raw:
        k = str(t["task_id"])
        level = str(t.get("Level", t.get("level", "unknown")))
        if a.task_id and a.task_id != k or a.level and level != a.level:
            continue
        tasks.append(
            {
                "task_id": k,
                "level": level,
                "question": t.get("question") or t["Question"],
                "file_name": t.get("file_name") or "",
            }
        )
    tasks = tasks[a.start : a.end][: a.limit]
    if not tasks or len({t["task_id"] for t in tasks}) != len(tasks):
        raise ValueError(
            "No matching tasks or duplicate IDs. Level filtering requires level metadata."
        )
    root = folder(a.run_id)
    root.mkdir(parents=True)
    save(
        root / "config.json",
        {
            "tasks": tasks,
            "mode": a.mode,
            "course_files": not a.dataset,
            "models": models(),
            "heuristics": enabled(),
            "python": platform.python_version(),
            "split": a.split or ("local" if a.dataset else "course"),
            "jobs": a.jobs,
            "metadata": run_metadata(),
        },
    )
    return await execute(root)


async def execute(root):
    cfg = load(root / "config.json")
    if cfg.get("heuristics", True) != enabled():
        raise ValueError("Restore GAIA_HEURISTICS before resume")
    if cfg["models"] != models():
        raise ValueError("Restore run models before resume")
    done = {r["task_id"] for r in records(root) if r["status"] == "ok"}
    gate = asyncio.Semaphore(cfg["jobs"])

    async def one(index, t):
        k = t["task_id"]
        if k in done:
            return
        async with gate:
            label = f"[{index}/{len(cfg['tasks'])}] {k}"
            print(label, "start", file=sys.stderr, flush=True)
            trace = []
            name = t.get("file_name") or ""
            row = dict(
                task_id=k, level=t.get("level", "unknown"), answer="", **failure()
            )
            start = time.monotonic()

            def log(event):
                append(
                    root / "events.jsonl",
                    {"task_id": k, "event": {**failure(), **event}},
                )

            log(
                dict(
                    action="start",
                    file_name=name,
                    file_type=Path(name).suffix.lower(),
                    level=row["level"],
                    question=t.get("question", ""),
                )
            )
            try:
                if name and cfg.get("course_files"):
                    try:
                        async with httpx.AsyncClient(timeout=30) as http:
                            source = await asyncio.wait_for(
                                ensure_course_file(http, t), 90
                            )
                        trace.append({"action": "attachment", "source": source})
                    except Exception as exc:
                        trace.append(
                            dict(
                                action="attachment_error",
                                file_name=name,
                                **failure(exc),
                            )
                        )
                        if isinstance(exc, httpx.HTTPStatusError):
                            row.update(
                                http_status=exc.response.status_code,
                                http_host=exc.request.url.host,
                            )
                answer = ""
                if not any(e["action"] == "attachment_error" for e in trace):
                    answer = await asyncio.wait_for(
                        solve(t["question"], trace, name, cfg["mode"]), 1800
                    )
                issue = next(
                    (
                        e
                        for e in reversed(trace)
                        if e["action"] in ("partial", "attachment_error")
                    ),
                    None,
                )
                row.update(status="partial" if issue else "ok", answer=answer)
                draft = next((e for e in reversed(trace) if e["action"] == "draft"), None)
                if draft:
                    # Unverified drafts stay apart from solutions.
                    row["draft"] = draft.get("answer", "")
                if issue:
                    row.update({field: issue.get(field) for field in failure()})
            except Exception as exc:
                if isinstance(exc, httpx.HTTPStatusError):
                    row.update(
                        http_status=exc.response.status_code,
                        http_host=exc.request.url.host,
                    )
                trace.append(dict(action="task_error", **failure(exc)))
                row.update(
                    status="timeout" if isinstance(exc, TimeoutError) else "error",
                    error=type(exc).__name__,
                    **failure(exc),
                )
            counts = Counter(e["action"] for e in trace)
            for e in trace:
                log(e)
                for flag in ("duplicate", "cached"):
                    counts[flag] += int(bool(e.get(flag)))
                if e["action"] == "reverse_text" and e.get("method") == "mcp":
                    counts["tool"] += 1
                if e["action"] == "tool" and not e["success"]:
                    counts["failed_tools"] += 1
                if e["action"] == "heuristic":
                    counts["heuristic:" + e["name"]] += 1
                if e["action"] == "model_error":
                    counts["model_error:" + str(e.get("kind"))] += 1
                if e["action"] == "usage":
                    for field in ("prompt", "completion"):
                        if e[field] is not None:
                            counts[field] += e[field]
            append(
                root / "results.jsonl",
                dict(**row, seconds=time.monotonic() - start, counts=counts,
                     diagnostics=task_diagnostics(row, trace)),
            )

            print(
                label, row["status"], row.get("error", ""), file=sys.stderr, flush=True
            )

    await asyncio.gather(*(one(i, t) for i, t in enumerate(cfg["tasks"], 1)))
    return evaluate(root)


TECHNICAL = {"MISSING_RESOURCE", "INFRASTRUCTURE_ERROR", "TIMEOUT"}


def task_diagnostics(row, trace):
    """Final failure class, failure classes of events, tool success per tool and domain, repairs,
    model and tool time per phase. No answers, questions or page text."""
    tools_, domains, phases, classes = {}, {}, Counter(), Counter()
    repairs = Counter()
    for e in trace:
        action = e.get("action")
        if action == "tool":
            name = e.get("tool") or "?"
            t = tools_.setdefault(name, {"ok": 0, "failed": 0})
            t["ok" if e.get("success") else "failed"] += 1
            if e.get("host"):
                d = domains.setdefault(e["host"], {"ok": 0, "failed": 0})
                d["ok" if e.get("success") else "failed"] += 1
            phases["tool_ms"] += int(e.get("duration_ms") or 0)
        elif action == "usage":
            phases["model_ms:" + str(e.get("phase") or "other")] += int(e.get("duration_ms") or 0)
        elif action in ("repair_citations", "repair_quote", "repair_answer", "argument_repair", "section_jump",
                        "reserved_correction", "derive"):
            repairs[action] += 1
        cls = classify_event(e)
        if cls:
            classes[cls] += 1
    return dict(failure_class=final_cause(row, trace), error_classes=dict(classes), tools=tools_,
                domains=domains, repairs=dict(repairs), phases_ms=dict(phases),
                context_trims=sum(e.get("action") == "context_trim" for e in trace))


def evaluate(root, gold=None):
    rows = records(root)
    latest = {r["task_id"]: r for r in rows}
    times = sorted(r["seconds"] for r in latest.values())
    if not times:
        raise ValueError("Empty run")
    counts = Counter()
    for r in rows:
        counts.update(r["counts"])

    def ratio(a, b):
        return a / b if b else None

    m = {
        "split": load(root / "config.json")["split"],
        "heuristics": load(root / "config.json").get("heuristics", True),
        "tasks": len(times),
        "attempts": len(rows),
        "termination": Counter(r["status"] for r in latest.values()),
        "mean": statistics.mean(times),
        "median": statistics.median(times),
        "p95": times[math.ceil(0.95 * len(times)) - 1],
        "counts": dict(counts),
        "duplicate_rate": ratio(counts["duplicate"], counts["tool"]),
        "cache_rate": ratio(counts["cached"], counts["tool"]),
        "timeout_rate": sum(r["status"] == "timeout" for r in latest.values())
        / len(times),
    }
    # Answer rate, unanswered tasks and technical failures are reported apart; accuracy needs gold.
    answered = [r for r in latest.values() if r["status"] == "ok" and str(r.get("answer", "")).strip()]
    diags = [r.get("diagnostics") or {} for r in latest.values()]
    failure_classes = Counter(d.get("failure_class") for d in diags if d.get("failure_class"))
    tool_totals, domain_totals, phase_totals, repair_totals = {}, {}, Counter(), Counter()
    for d in diags:
        for name, c in (d.get("tools") or {}).items():
            t = tool_totals.setdefault(name, {"ok": 0, "failed": 0})
            t["ok"] += c.get("ok", 0)
            t["failed"] += c.get("failed", 0)
        for host, c in (d.get("domains") or {}).items():
            t = domain_totals.setdefault(host, {"ok": 0, "failed": 0})
            t["ok"] += c.get("ok", 0)
            t["failed"] += c.get("failed", 0)
        phase_totals.update(d.get("phases_ms") or {})
        repair_totals.update(d.get("repairs") or {})
    m.update(
        answered=len(answered),
        unanswered=len(times) - len(answered),
        answer_rate=len(answered) / len(times),
        technical_failures=sum(v for k, v in failure_classes.items() if k in TECHNICAL),
        failure_classes=dict(failure_classes),
        tool_success={k: dict(v, rate=ratio(v["ok"], v["ok"] + v["failed"])) for k, v in sorted(tool_totals.items())},
        domains=dict(sorted(domain_totals.items(), key=lambda kv: -kv[1]["failed"])[:20]),
        phases_ms=dict(phase_totals),
        repairs=dict(repair_totals),
    )
    config = load(root / "config.json")
    meta = config.get("metadata") or {}
    m["model_config"] = dict(roles=config.get("models"), commit=meta.get("commit"), dirty=meta.get("dirty"),
                             num_ctx=meta.get("num_ctx"), num_predict=meta.get("num_predict"))
    if gold:
        refs = load(gold)
        first = {r["task_id"]: r for r in reversed(rows)}

        def score(group):
            return ratio(
                sum(
                    r["status"] == "ok"
                    and r["answer"].strip() == str(refs[r["task_id"]]).strip()
                    for r in group
                ),
                len(group),
            )

        graded = [r for r in answered if r["task_id"] in refs]
        correct = sum(r["answer"].strip() == str(refs[r["task_id"]]).strip() for r in graded)
        m.update(
            correct=correct,
            wrong_answers=len(graded) - correct,
            scoring="exact-match",
            accuracy=score(list(latest.values())),
            pass_at_1=score(list(first.values())),
            levels={
                str(i): score([r for r in latest.values() if r["level"] == str(i)])
                for i in range(1, 4)
            },
        )
    save(root / "metrics.json", m)
    (root / "summary.md").write_text(
        "# " + root.name + "\n\n" + "\n".join(f"- {k} = {v}" for k, v in m.items()),
        encoding="utf8",
    )
    return m


def report(root, baseline=None, gold=None):
    """Per-task report: status, answer change, time, calls, tokens, tool errors, repeats.

    With an authorized gold file, answers are compared by local exact match only. That
    is not the official scorer. Without gold, correctness stays unknown.
    """
    latest = backfill(root, {r["task_id"]: r for r in records(root)})
    if not latest:
        raise ValueError("Empty run")
    before = backfill(baseline, {r["task_id"]: r for r in records(baseline)}) if baseline else {}
    refs = load(gold) if gold else {}
    rows = []
    summary = Counter()
    for k, r in latest.items():
        c = r.get("counts", {})
        row = dict(
            task_id=k, status=r["status"], answer=r.get("answer", ""), draft=r.get("draft", ""),
            seconds=round(r.get("seconds", 0), 1), model_calls=c.get("usage", 0),
            tokens=c.get("prompt", 0) + c.get("completion", 0), tool_errors=c.get("failed_tools", 0),
            repeats=c.get("duplicate", 0) + c.get("repeat_rejection", 0),
            code_rejections=c.get("verify_override", 0), tool_calls=c.get("tool", 0),
            late_accept=bool(c.get("late_accept", 0)),
            failure_class=(r.get("diagnostics") or {}).get("failure_class"),
        )
        if k in before:
            b = before[k]
            bc = b.get("counts", {})
            row["previous_answer"] = b.get("answer", "")
            row["previous_status"] = b.get("status", "")
            row["previous_seconds"] = round(b.get("seconds", 0), 1)
            row["previous_model_calls"] = bc.get("usage", 0)
            row["previous_tokens"] = bc.get("prompt", 0) + bc.get("completion", 0)
            row["answer_changed"] = row["previous_answer"].strip() != row["answer"].strip()
        released = r["status"] == "ok" and row["answer"].strip() != ""
        if k in refs:
            ref = str(refs[k]).strip()
            if released:
                row["grade"] = "correct_release" if row["answer"].strip() == ref else "false_release"
            elif row["draft"].strip() == ref:
                row["grade"] = "rejected_correct"
            else:
                row["grade"] = "empty_or_wrong_draft" if not row["answer"].strip() else "partial_answer"
        else:
            row["grade"] = "unknown"
        summary[row["grade"]] += 1
        summary["released"] += released
        summary["empty"] += not row["answer"].strip()
        rows.append(row)
    graded = summary["correct_release"] + summary["false_release"]
    result = dict(
        scoring="local-exact-match" if refs else "none (no authorized reference)",
        tasks=len(rows), released=summary["released"], empty_answers=summary["empty"],
        correct_releases=summary["correct_release"] if refs else None,
        false_releases=summary["false_release"] if refs else None,
        rejected_correct=summary["rejected_correct"] if refs else None,
        precision=summary["correct_release"] / graded if refs and graded else None,
        seconds=round(sum(r["seconds"] for r in rows), 1),
        model_calls=sum(r["model_calls"] for r in rows), tokens=sum(r["tokens"] for r in rows),
        tool_calls=sum(r["tool_calls"] for r in rows), late_accepts=sum(r["late_accept"] for r in rows),
        open_seconds=round(sum(r["seconds"] for r in rows if not r["answer"].strip()), 1),
        failure_classes=dict(Counter(r["failure_class"] for r in rows if r.get("failure_class"))),
        technical_failures=sum(r.get("failure_class") in TECHNICAL for r in rows),
        metadata=load(root / "config.json").get("metadata", {}) if (root / "config.json").exists() else {},
        rows=rows,
    )
    save(root / "report.json", result)
    return result


def backfill(root, latest):
    """Diagnostics for results recorded before they existed, rebuilt from events.jsonl."""
    missing = {k for k, r in latest.items() if "diagnostics" not in r}
    path = Path(root) / "events.jsonl"
    if not missing or not path.exists():
        return latest
    traces = {}
    with path.open(encoding="utf8") as events:
        for line in events:
            record = json.loads(line)
            k = record.get("task_id")
            if k not in missing:
                continue
            e = record["event"]
            if e.get("action") == "start":
                traces[k] = []  # only the last attempt counts
            traces.setdefault(k, []).append(e)
    for k in missing:
        latest[k] = dict(latest[k], diagnostics=task_diagnostics(latest[k], traces.get(k, [])))
    return latest


def tasks_from_run(root):
    """Task list of a recorded run, rebuilt from its start events in the original order.

    Only task ID, question, level and attachment name; no answers, drafts or gold values.
    The written file stays local (benchmark data does not belong in the repository).
    """
    config = root / "config.json"
    if config.exists() and load(config).get("tasks"):
        return [{"task_id": str(t["task_id"]), "question": t["question"], "Level": t.get("level", "unknown"),
                 "file_name": t.get("file_name") or ""} for t in load(config)["tasks"]]
    path = root / "events.jsonl"
    if not path.exists():
        raise ValueError("No events.jsonl in " + str(root))
    tasks = {}
    with path.open(encoding="utf8") as events:
        for line in events:
            record = json.loads(line)
            e = record["event"]
            if e.get("action") != "start":
                continue
            key = str(record["task_id"])
            item = {"task_id": key, "question": e.get("question", ""), "Level": e.get("level", "unknown"),
                    "file_name": e.get("file_name") or ""}
            if key in tasks and tasks[key] != item:
                raise ValueError(f"Conflicting start events for task {key}")
            tasks[key] = item
    if not tasks:
        raise ValueError("No start events")
    return list(tasks.values())


def diagnose(root):
    """Summarize the last recorded attempt without printing answers or calling models."""
    latest = {row["task_id"]: row for row in records(root)}
    if not latest:
        raise ValueError("No completed tasks")
    summaries = {
        k: {"task_id": k, "status": row["status"], "error": row.get("error")}
        for k, row in latest.items()
    }
    path = root / "events.jsonl"
    last_plan = {}
    with path.open(encoding="utf8") if path.exists() else nullcontext(()) as events:
        for line in events:
            record = json.loads(line)
            k = record["task_id"]
            if k not in latest:
                continue
            e = record["event"]
            action = e["action"]
            if action in ("start", "analyze"):
                last_plan.pop(k, None)
                summaries[k] = {
                    "task_id": k,
                    "status": latest[k]["status"],
                    "error": latest[k].get("error"),
                    "budget": e.get("budget"),
                    "plans": 0,
                    "continued_reads": 0,
                    "checks": 0,
                    "failures": [],
                    "model_calls": 0,
                    "tokens": 0,
                    "model_errors": {},
                    "strategy": [],
                }
            item = summaries[k]
            if "plans" not in item:
                continue
            if action in ("attachment_error", "task_error"):
                item["error"] = e["error_type"]
                item["error_message"] = e["error_message"]
            if action == "replan" and e.get("reason", "").startswith(
                "Invalid tool or cyclic dependencies"
            ):
                item["rejected_tool"] = last_plan.get(k, {}).get("tool")
            if action == "usage":
                item["model_calls"] = item.get("model_calls", 0) + 1
                item["tokens"] = item.get("tokens", 0) + (e.get("prompt") or 0) + (e.get("completion") or 0)
            elif action == "model_error" or (action == "planner_error" and not e.get("same_cause")):
                # One cause counts once: a planner error caused by a logged model error is not recounted.
                kind = e.get("kind") or e.get("error_kind") or "other"
                errors = item.setdefault("model_errors", {})
                errors[kind] = errors.get(kind, 0) + 1
            elif action == "model_output_error" and e.get("reason") == "length":
                # Output limit, context overflow and server errors are counted apart.
                item["output_limit"] = item.get("output_limit", 0) + 1
            elif action == "context_overflow":
                item["context_overflow"] = item.get("context_overflow", 0) + 1
            elif action in ("repair_citations", "section_jump", "reserved_correction", "derive"):
                item.setdefault("repairs", []).append(action)
            elif action in ("strategy", "strategy_change"):
                item.setdefault("strategy", []).append(str(e.get("reason", ""))[:80])
                item["strategy"] = item["strategy"][-6:]
            if action == "plan":
                last_plan[k] = e
                item["plans"] += 1
            elif action == "video_error":
                item["failures"].append(
                    {"tool": "video", "error": e["error"], "file": e["video"] + ".mp4"}
                )
            elif action == "sample_video":
                item["frames"] = len(e["frames"])
            elif action == "continue_read":
                item["continued_reads"] += 1
            elif action == "verify":
                item["checks"] += 1
                item["verified"] = e.get("supported") and e.get("complete")
            elif action == "stop":
                item["stop"] = e["reason"]
            elif action == "tool":
                item["last_tool"] = e["tool"]
                if not e["success"]:
                    failure = {"tool": e["tool"], "error": e.get("error")}
                    plan = last_plan.get(k, {})
                    if e["tool"] == "calculate" and plan.get("tool") == "calculate":
                        try:
                            validate_calculation(json.loads(plan["arguments_json"]))
                        except (ValueError, TypeError, KeyError) as exc:
                            failure["validation"] = str(exc)[:160]
                    item["failures"].append(failure)
    for k, row in latest.items():
        if "http_status" in row:
            summaries[k]["http_status"] = row["http_status"]
            if row.get("http_host"):
                summaries[k]["http_host"] = row["http_host"]
    return list(summaries.values())
