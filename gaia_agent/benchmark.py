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
    hosts = {
        "huggingface.co",
        "cas-bridge.xethub.hf.co",
        "us.aws.cdn.hf.co",
        "eu.aws.cdn.hf.co",
        "cdn-lfs.hf.co",
        "cdn-lfs.huggingface.co",
        "cdn-lfs-us-1.hf.co",
        "cdn-lfs-eu-1.hf.co",
    }
    for _ in range(5):
        if (
            url.scheme != "https"
            or url.host not in hosts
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
                if e["action"] == "usage":
                    for field in ("prompt", "completion"):
                        if e[field] is not None:
                            counts[field] += e[field]
            append(
                root / "results.jsonl",
                dict(**row, seconds=time.monotonic() - start, counts=counts),
            )

            print(
                label, row["status"], row.get("error", ""), file=sys.stderr, flush=True
            )

    await asyncio.gather(*(one(i, t) for i, t in enumerate(cfg["tasks"], 1)))
    return evaluate(root)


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

        m.update(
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
