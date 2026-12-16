import asyncio
import json
import math
import platform
import re
import statistics
import time
from collections import Counter
from pathlib import Path

import httpx

from webagent.gaia import API

from .core import models, solve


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
            "models": models(),
            "python": platform.python_version(),
            "split": a.split or ("local" if a.dataset else "course"),
            "jobs": a.jobs,
        },
    )
    return await execute(root)


async def execute(root):
    cfg = load(root / "config.json")
    if cfg["models"] != models():
        raise ValueError("Restore run models before resume")
    done = {r["task_id"] for r in records(root) if r["status"] == "ok"}
    gate = asyncio.Semaphore(cfg["jobs"])

    async def one(t):
        k = t["task_id"]
        if k in done:
            return
        async with gate:
            trace = []
            row = {"task_id": k, "level": t["level"]}
            start = time.monotonic()
            try:
                answer = await asyncio.wait_for(
                    solve(t["question"], trace, t["file_name"], cfg["mode"]), 1800
                )
                row.update(status="ok", answer=answer)
            except Exception as exc:
                row.update(
                    status="timeout" if isinstance(exc, TimeoutError) else "error",
                    error=type(exc).__name__,
                )
            counts = Counter(e["action"] for e in trace)
            for e in trace:
                append(root / "events.jsonl", {"task_id": k, "event": e})
                for flag in ("duplicate", "cached"):
                    counts[flag] += int(bool(e.get(flag)))
                if e["action"] == "tool" and not e["success"]:
                    counts["failed_tools"] += 1
                if e["action"] == "usage":
                    for field in ("prompt", "completion"):
                        if e[field] is not None:
                            counts[field] += e[field]
            append(
                root / "results.jsonl",
                dict(**row, seconds=time.monotonic() - start, counts=counts),
            )

    await asyncio.gather(*(one(t) for t in cfg["tasks"]))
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
