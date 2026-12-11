import hashlib
import json
import re
import time
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

from .data import read_entries, task_for
from .media import inspect_capabilities
from .runtime import run_task, usage
from .scoring import correct, number
from .solver import failed


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str)+"\n", encoding="utf-8")


def choose(entries, ids, levels, limit):
    if ids and len(ids) != len(set(ids)):
        raise ValueError("Doppelte ID in der Auswahl")
    available = {e.task_id: e for e in entries}
    if ids and set(ids) - available.keys():
        raise ValueError("Unbekannte task_id in der Auswahl")
    selected = [available[k] for k in ids] if ids else entries
    selected = [e for e in selected if not levels or e.level in levels]
    if limit is not None:
        if limit < 1:
            raise ValueError("limit muss positiv sein")
        selected = selected[:limit]
    if not selected:
        raise ValueError("Auswahl ist leer")
    return selected


def diagnosis(row, reference):
    status = row["status"]
    if status != "answered":
        return status
    value = row["model_answer"]
    if correct(value, reference):
        return "correct"
    # Error attribution is a hypothesis; never change the official score.
    if correct(re.sub(r"^(?:the answer is|die antwort ist)\s+", "", value, flags=re.I), reference):
        return "answer_format"
    parts = lambda s: [v.lower().strip(" .") for v in re.split(r"[,;|\n]", s)]
    if len(parts(reference)) > 1 and sorted(parts(value)) == sorted(parts(reference)):
        return "answer_format"
    if number(reference) is not None and any(e.get("tool") in {"python", "rank_sums"}
                                              and e["event"] == "tool" for e in row["events"]):
        return "calculation_suspected"
    return "facts_suspected"


def summarize(rows):
    groups = {"all": rows}
    groups.update({level: [r for r in rows if r["level"] == level] for level in sorted({r["level"] for r in rows})})
    def group(rs):
        return {"correct": sum(r["correct"] for r in rs), "total": len(rs),
                "unanswered": sum(r["status"] != "answered" for r in rs),
                "errors": dict(Counter(r["diagnosis"] for r in rs if not r["correct"]))}
    return {"scores": {k: group(v) for k, v in groups.items()},
            "seconds": sum(r["seconds"] for r in rows),
            "calls": sum(r["usage"]["calls"] for r in rows),
            "estimated_usd": (sum(r["usage"]["estimated_usd_known"] for r in rows)
                              if all(r["usage"]["calls_without_usage"] == 0 for r in rows) else None),
            "models_reported": sorted({m for r in rows for m in r["usage"]["models_reported"]}),
            **{key: sum(r["usage"][key] for r in rows) for key in
               ("input_tokens_known","output_tokens_known","estimated_usd_known","calls_without_usage")}}


def validate(root, revision, config, out, ids=None, levels=None, limit=None, synthetic=False):
    begin = time.monotonic()
    entries, sha = read_entries(root)
    selected = choose(entries, ids, levels, limit)
    caps = inspect_capabilities(config)
    out.mkdir(parents=True, exist_ok=False)
    manifest = {"dataset": "synthetic" if synthetic else "gaia-benchmark/GAIA", "split": "2023/validation",
                "revision": revision or "local-unversioned", "metadata_sha256": sha,
                "selected_ids": [e.task_id for e in selected], "model_requested": config.model,
                "started_utc": datetime.now(timezone.utc).isoformat(),
                "settings": asdict(config), "capabilities": caps}
    save_json(out/"manifest.json", manifest)
    modes = ("agent", "direct")
    records = {mode: [] for mode in modes}
    with ExitStack() as stack:
        output = {mode: stack.enter_context((out/(mode+".jsonl")).open("x", encoding="utf-8")) for mode in modes}
        traces = {mode: stack.enter_context((out/(mode+"-trace.jsonl")).open("x", encoding="utf-8")) for mode in modes}
        for entry in selected:
            t = time.monotonic()
            error = None
            try:
                task = task_for(root, entry, config.max_attachment_mb)
            except (ValueError, OSError) as exc:
                error = {**failed("attachment_error", exc), "events": [], "seconds": time.monotonic()-t}
            checksum = hashlib.sha256(task.data).hexdigest() if error is None and task.data is not None else None
            for mode in modes:
                if error is None:
                    started = time.monotonic()
                    try:
                        result = run_task(task, config, caps, mode)
                    except (OSError, EOFError, RuntimeError) as exc:
                        result = {**failed("worker_error", exc), "events": [], "seconds": time.monotonic()-started}
                else:
                    result = dict(error)
                diag = diagnosis(result, entry.reference)
                events = result.pop("events")
                row = {"task_id": entry.task_id, "level": entry.level, "question": entry.question,
                       "attachment_sha256": checksum, **result,
                       "usage": usage(events), "correct": diag == "correct", "diagnosis": diag}
                records[mode].append(row)
                output[mode].write(json.dumps(row, ensure_ascii=False)+"\n")
                trace = {"task_id": entry.task_id, "question": entry.question, "events": events,
                         "outcome": {key: row[key] for key in ("status", "model_answer", "reason", "correct", "diagnosis")}}
                traces[mode].write(json.dumps(trace, ensure_ascii=False, default=str)+"\n")
                output[mode].flush()
                traces[mode].flush()
    summaries = {mode: summarize(rows) for mode, rows in records.items()}
    report = {"dataset": manifest["dataset"], "revision": manifest["revision"], "metadata_sha256": sha, "model": config.model,
              "selected_ids": manifest["selected_ids"], **summaries, "wall_seconds": time.monotonic()-begin}
    save_json(out/"report.json", report)
    return report


def export(run, target, mode):
    expected = json.loads((run/"manifest.json").read_text(encoding="utf-8"))["selected_ids"]
    if not expected or len(expected) != len(set(expected)):
        raise ValueError("Manifest ohne eindeutige Aufgabenliste")
    rows = {}
    with (run/(mode+".jsonl")).open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            key, answer = row["task_id"], row["model_answer"]
            if key in rows:
                raise ValueError(f"Doppelte task_id {key}")
            if not isinstance(answer, str) or ((row["status"] == "answered") != bool(answer.strip())):
                raise ValueError("Status und model_answer widersprechen einander")
            rows[key] = {"task_id": key, "model_answer": answer}
    if set(expected) != rows.keys():
        raise ValueError(f"Export unvollständig oder fremde IDs: {set(expected) ^ rows.keys()}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError("Exportziel existiert bereits")
    # Exclusive publication after full validation, preserving any concurrent export.
    import os
    with NamedTemporaryFile(dir=target.parent, delete=False, mode="w", encoding="utf-8") as f:
        tmp = Path(f.name)
    try:
        with tmp.open("w", encoding="utf-8") as f:
            for key in expected:
                f.write(json.dumps(rows[key], ensure_ascii=False)+"\n")
        os.link(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return len(rows)
