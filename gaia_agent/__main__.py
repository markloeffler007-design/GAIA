import argparse
import json
import sys
import time
from pathlib import Path
from uuid import uuid4

from .config import load_config
from .data import read_task, snapshot
from .media import inspect_capabilities
from .runner import export, validate
from .runtime import run_task, usage
from .solver import failed


def main(argv=None):
    parser = argparse.ArgumentParser(description="GAIA-Agent mit getrenntem Evaluator")
    parser.add_argument("--config", type=Path, help="TOML-Konfiguration")
    commands = parser.add_subparsers(dest="command", required=True)
    ask = commands.add_parser("ask", help="Einzelfrage beantworten")
    ask.add_argument("question")
    ask.add_argument("--attachment", type=Path)
    ask.add_argument("--log", type=Path, help="Neuer lokaler Protokollpfad")
    val = commands.add_parser("validate", help="Agent und Direktmodell auf identischer Auswahl bewerten")
    val.add_argument("--snapshot", type=Path, help="Autorisierter lokaler GAIA-Repository-Wurzelpfad")
    val.add_argument("--revision", help="HF-Revision bzw. Revisionsangabe des lokalen Snapshots")
    val.add_argument("--out", required=True, type=Path, help="Neues Laufverzeichnis")
    val.add_argument("--id", action="append", help="task_id, wiederholbar")
    val.add_argument("--level", action="append", choices=["1","2","3"])
    val.add_argument("--limit", type=int)
    val.add_argument("--synthetic", action="store_true", help="Lokale Testdaten im Bericht kennzeichnen")
    exp = commands.add_parser("export", help="Eindeutige, vollständige JSONL schreiben")
    exp.add_argument("--run", required=True, type=Path)
    exp.add_argument("--out", required=True, type=Path)
    exp.add_argument("--mode", choices=["agent","direct"], default="agent")
    a = parser.parse_args(argv)
    try:
        if a.command == "export":
            n = export(a.run, a.out, a.mode)
            print(json.dumps({"rows": n, "file": str(a.out)}))
            return 0
        config = load_config(a.config)
        if a.command == "validate":
            if a.synthetic and not a.snapshot:
                raise ValueError("--synthetic verlangt einen lokalen --snapshot")
            root, rev = snapshot(a.snapshot, a.revision)
            report = validate(root, rev, config, a.out, a.id, a.level, a.limit, a.synthetic)
            print(json.dumps(report, indent=2, ensure_ascii=False))
            return 0
        caps = inspect_capabilities(config)
        log = a.log or Path("runs") / ("ask-"+uuid4().hex+".json")
        log.parent.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        with log.open("x", encoding="utf-8") as f:
            try:
                task = read_task(a.question, a.attachment, config.max_attachment_mb)
            except (OSError, ValueError) as exc:
                result = {**failed("attachment_error", exc), "events": [], "seconds": time.monotonic()-started}
            else:
                result = run_task(task, config, caps, "agent")
            json.dump({"question": a.question, "model": config.model, "capabilities": caps,
                       **result, "usage": usage(result["events"])},
                      f, ensure_ascii=False, default=str, indent=2)
        print(json.dumps({"model_answer":result["model_answer"]}, ensure_ascii=False, separators=(",", ":")))
        print(f'{result["status"]} {result["reason"]} | {log}', file=sys.stderr)
        return 0 if result["status"] == "answered" else 1
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
