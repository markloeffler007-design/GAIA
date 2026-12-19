import argparse
import asyncio
import importlib.util
import json
import os
import re
import shutil
import sys
import uuid
from pathlib import Path

import httpx
from fastmcp import Client

from .benchmark import diagnose, evaluate, execute, folder, load, prepare, report, tasks_from_run
from .core import BUDGET, models, solve
from .reliability import history as source_history
from .tools import app


def model_warnings(roles, think=False):
    warnings = []
    if roles["planner"] == roles["verifier"]:
        warnings.append("Prüfer und Planer korrelieren (PLAN_MODEL == REVIEW_MODEL).")
    small = sorted({model for role, model in roles.items() if role not in {"embedding", "vision"}
                    and (match := re.search(r"(?:^|[:-])(\d+(?:\.\d+)?)b\b", model, re.I))
                    and float(match[1]) <= 4})
    if not think and small:
        warnings.append("think=False bei höchstens 4B: " + ", ".join(small))
    return warnings


async def check_ollama(client, status):
    tags = (await client.get("/api/tags")).raise_for_status().json()
    status["installed"] = [m["name"] for m in tags["models"]]
    status["ollama"] = "available"
    model = status["roles"]["vision"]
    status["vision"] = False
    if model not in status["installed"]:
        return
    try:
        response = await client.post("/api/show", json={"model": model}, timeout=15)
        capabilities = response.raise_for_status().json()["capabilities"]
        if not isinstance(capabilities, list):
            raise ValueError("Invalid capabilities")
        status["vision"] = "vision" in capabilities
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        status["vision"] = None
        status["vision_error"] = f"{type(exc).__name__}: {exc}"


async def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    for cmd in (
        "doctor",
        "models",
        "tools",
        "test-tools",
        "ask",
        "benchmark",
        "resume",
        "evaluate",
        "diagnose",
        "compare",
        "report",
        "export-tasks",
    ):
        p = sub.add_parser(cmd)
        if cmd in ("ask", "benchmark"):
            p.add_argument("--mode", choices=["auto", *BUDGET], default="auto")
        if cmd == "test-tools":
            p.add_argument("--web", action="store_true", help="Zusätzlich die Websuche live testen")
            p.add_argument("--llm", action="store_true",
                           help="Modellgestützte Tests: wählt das Modell das richtige Tool, mit gültigen Argumenten, "
                                "und verarbeitet es das Ergebnis richtig?")
            p.add_argument("--model", default="", help="Ollama-Modell für --llm (Standard: PLAN_MODEL bzw. qwen3:4b)")
        if cmd == "doctor":
            p.add_argument("--dataset", help="Lokale Aufgabenliste (z. B. gaia20.json): Dateien, Videos, Modelle prüfen")
            p.add_argument("--no-probe", action="store_true", help="Keinen Testaufruf an das Vision-Modell senden")
            p.add_argument("--strict", action="store_true", help="Exit-Code 1 bei blockierenden Problemen")
        if cmd == "ask":
            p.add_argument("question")
            p.add_argument("--file", default="")
            p.add_argument("--trace", action="store_true")
        if cmd == "benchmark":
            for key in ("level", "task-id", "dataset", "split"):
                p.add_argument("--" + key)
            p.add_argument("--start", type=int, default=0)
            p.add_argument("--end", type=int)
            p.add_argument("--limit", type=int)
            p.add_argument("--jobs", type=int, choices=range(1, 9), default=1)
            p.add_argument("--run-id", default=uuid.uuid4().hex[:12])
        if cmd in ("resume", "evaluate", "diagnose", "report", "export-tasks"):
            p.add_argument("--run-id", required=True)
        if cmd == "export-tasks":
            p.add_argument("--out", required=True, help="Lokale JSON-Datei, z. B. gaia20.json (nicht committen)")
        if cmd in ("evaluate", "report"):
            p.add_argument("--gold")
        if cmd == "report":
            p.add_argument("--baseline", help="Run-ID der Ausgangsversion")
        if cmd == "compare":
            p.add_argument("--runs", nargs="+", required=True)
    a = parser.parse_args()
    if a.cmd == "ask":
        trace = []
        try:
            print(await solve(a.question, trace, a.file, a.mode))
        finally:
            if a.trace:
                print(json.dumps(trace, ensure_ascii=False), file=sys.stderr)
        return
    if a.cmd in ("benchmark", "resume"):
        print(a.run_id, flush=True)
        result = (
            await prepare(a)
            if a.cmd == "benchmark"
            else await execute(folder(a.run_id))
        )
        print(json.dumps(result))
        return int(result["termination"].get("ok", 0) != result["tasks"])
    if a.cmd == "diagnose":
        return print(
            json.dumps(diagnose(folder(a.run_id)), indent=2, ensure_ascii=False)
        )
    if a.cmd == "export-tasks":
        rows = tasks_from_run(folder(a.run_id))
        with Path(a.out).open("x", encoding="utf-8") as out:  # never overwrite an existing list
            json.dump(rows, out, ensure_ascii=False, indent=2)
        return print(json.dumps({"tasks": len(rows), "out": a.out}))
    if a.cmd == "evaluate":
        return print(json.dumps(evaluate(folder(a.run_id), a.gold)))
    if a.cmd == "report":
        base = folder(a.baseline) if a.baseline else None
        return print(json.dumps(report(folder(a.run_id), base, a.gold), indent=2, ensure_ascii=False))
    if a.cmd == "compare":
        return print(
            json.dumps({k: load(folder(k) / "metrics.json") for k in a.runs}, indent=2)
        )
    async with Client(app) as c:
        tools = await c.list_tools()
        if a.cmd == "tools":
            return print(json.dumps({t.name: t.inputSchema for t in tools}, indent=2))
        if a.cmd == "test-tools":
            from .toolcheck import llm_cases, offline, summary

            for row in await offline(c):
                if not row["ok"]:
                    raise RuntimeError(f"{row['test']}: {row.get('problems') or row.get('errors') or row.get('result')}")
                print(row["test"], "OK")
            if a.llm:
                model = a.model or models()["planner"]
                try:
                    async with httpx.AsyncClient(trust_env=False, timeout=4) as probe:
                        tags = (await probe.get("http://127.0.0.1:11434/api/tags")).raise_for_status().json()
                except (httpx.HTTPError, ValueError) as exc:
                    print(json.dumps({"error_class": "INFRASTRUCTURE_ERROR", "detail": f"Ollama: {type(exc).__name__}",
                                      "fix": "ollama serve"}, ensure_ascii=False))
                    return 2
                if model not in {m["name"] for m in tags.get("models", [])}:
                    print(json.dumps({"error_class": "MISSING_RESOURCE", "detail": f"model {model} not installed",
                                      "fix": f"ollama pull {model}"}, ensure_ascii=False))
                    return 2
                rows = await llm_cases(c, model, web=a.web)
                for row in rows:
                    print(json.dumps(row, ensure_ascii=False, default=str))
                result = summary(rows)
                print(json.dumps({"model": model, **result}, ensure_ascii=False))
                if result["passed"] != result["cases"]:
                    return 1
            if a.web:
                result = (await c.call_tool("web_search", {"query": "Berlin Germany"})).data
                hits = result.get("hits", [])
                if not any(hit.get("url") and hit.get("excerpt") for hit in hits):
                    raise RuntimeError("web_search: keine nutzbaren Treffer")
                print("web_search OK", json.dumps({
                    "provider": result.get("provider"), "hits": len(hits),
                    "errors": result.get("errors", {}),
                }, ensure_ascii=False))
            return
    if a.cmd == "doctor" and (a.dataset or a.strict):
        from .resources import doctor as full_doctor

        report_ = await asyncio.to_thread(full_doctor, models(), a.dataset, not a.no_probe)
        report_.update(warnings=model_warnings(report_["roles"]), python=sys.version, mcp=len(tools),
                       planner_schema=os.getenv("GAIA_PLANNER_SCHEMA", "compact"),
                       source_history=(h.summary() if (h := source_history()) else "off"))
        print(json.dumps(report_, indent=2, ensure_ascii=False))
        return 1 if a.strict and not report_["ok"] else 0
    status = {"roles": models()}
    try:
        async with httpx.AsyncClient(
            trust_env=False, timeout=4, base_url="http://127.0.0.1:11434"
        ) as client:
            await check_ollama(client, status)
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        status["ollama"] = "unavailable"
        status["ollama_error"] = f"{type(exc).__name__}: {exc}"
    if a.cmd == "doctor":
        data = Path(os.getenv("GAIA_DATA", "gaia-files"))
        status.update(
            warnings=model_warnings(status["roles"]),
            python=sys.version,
            mcp=len(tools),
            data=str(data),
            data_exists=data.is_dir(),
            writable=os.access("runs" if Path("runs").exists() else ".", os.W_OK),
            search="SearXNG" if os.getenv("SEARXNG_URL") else "DuckDuckGo/Wikipedia",
            planner_schema=os.getenv("GAIA_PLANNER_SCHEMA", "compact"),
            source_history=(h.summary() if (h := source_history()) else "off"),
            dependencies={
                x: bool(importlib.util.find_spec(x))
                for x in (
                    "faster_whisper",
                    "pypdf",
                    "openpyxl",
                    "chess",
                    "youtube_transcript_api",
                    "yt_dlp",
                    "imageio_ffmpeg",
                    "PIL",
                )
            },
            video_download=os.getenv("GAIA_VIDEO_DOWNLOAD") == "1",
            executables={
                x: bool(
                    shutil.which(
                        os.getenv("STOCKFISH_PATH", x) if x == "stockfish" else x
                    )
                )
                for x in ("stockfish", "ffmpeg", "tesseract")
            },
        )
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404 and exc.request.url.host == "127.0.0.1":
            sys.exit(
                "Ollama HTTP 404. Modellnamen mit ollama list und gaia_agent models prüfen."
            )
        sys.exit(f"HTTP {exc.response.status_code} ({exc.request.url.host})")
    except Exception as exc:
        sys.exit(f"{type(exc).__name__}: {str(exc)[:180]}")
