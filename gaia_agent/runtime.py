"""Fresh spawned worker per arm. The parent owns the clock and private dataset."""
import multiprocessing as mp
import os
import signal
import time

from .model import BudgetError
from .solver import failed, solve


def work(conn, task, config, caps, mode):
    if os.name == "posix":
        os.setsid()
    try:
        try:
            outcome = solve(task, config, caps, mode, conn.send)
        except BudgetError as exc:
            outcome = failed("budget", exc)
        except TimeoutError as exc:
            outcome = failed("timeout", exc)
        except Exception as exc:
            outcome = failed("model_error", f"{type(exc).__name__}: {exc}")
        conn.send({"event": "done", "result": outcome})
    finally:
        conn.close()


def run_task(task, config, caps, mode):
    started = time.monotonic()
    ctx = mp.get_context("spawn")
    reader, writer = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=work, args=(writer, task, config, caps, mode))
    proc.start()
    writer.close()
    events = []
    outcome = failed("timeout", "Harte Laufzeitgrenze erreicht")
    try:
        while True:
            if config.seconds > 0:
                left = config.seconds - (time.monotonic() - started)
                if left <= 0 or not reader.poll(left):
                    break
            try:
                event = reader.recv()
            except EOFError:
                outcome = failed("worker_error", "Worker ohne Abschluss beendet")
                break
            if event["event"] == "done":
                outcome = event["result"]
                break
            events.append(event)
    finally:
        reader.close()
        if proc.is_alive() and outcome["status"] != "timeout":
            proc.join(0.25)
        if proc.is_alive():
            if os.name == "posix":
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            proc.kill()
        proc.join()
        proc.close()
    return {**outcome, "seconds": time.monotonic()-started, "events": events}


def usage(events):
    calls = [e for e in events if e["event"] == "request"]
    replies = [e for e in events if e["event"] == "usage"]
    known = [e for e in replies if e["estimated_usd"] is not None]
    return {"calls": len(calls), "models_reported": sorted({e["model"] for e in replies if e["model"]}),
            "input_tokens_known": sum(e["input_tokens"] for e in known),
            "output_tokens_known": sum(e["output_tokens"] for e in known),
            "estimated_usd_known": sum(e["estimated_usd"] for e in known),
            "calls_without_usage": len(calls)-len(known)}
