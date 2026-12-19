"""Re-run the code checks of the current checkout on the evidence recorded in a local run.

    python scripts/recheck_run.py gaia-runs/<run>/events.jsonl gaia-runs/<run>/results.jsonl

For every task (last attempt, split at "start"), the opened evidence from the events and the
released answer from the results go through code_checks and derive. The output names only
statuses and booleans, never answers or page text, so it can be shared. No model is called.
Run it once with an old checkout (PYTHONPATH=<old>) and once with the new one to compare.
"""

import json
import sys
from pathlib import Path


def attempts(events):
    tasks = {}
    for line in Path(events).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        e = r["event"]
        if e.get("action") == "start":
            tasks[r["task_id"]] = dict(question=e.get("question", ""), file=e.get("file_name", ""), facts={},
                                       citations=[])
        t = tasks.get(r["task_id"])
        if t is None:
            continue
        ev = e.get("evidence")
        if isinstance(ev, dict) and isinstance(ev.get("id"), int):
            t["facts"][ev["id"]] = ev
        if e.get("action") == "verify" and e.get("supported") and e.get("citations"):
            t["citations"] = e["citations"]
    return tasks


def main(events, results):
    from gaia_agent.checks import code_checks, derive
    from gaia_agent.frame import frame_question

    released = {}
    for line in Path(results).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            released[r["task_id"]] = r.get("answer", "") if r.get("status") == "ok" else ""
    out = []
    for k, t in attempts(events).items():
        facts = [t["facts"][i] for i in sorted(t["facts"])]
        _, p = frame_question(t["question"], t["file"])
        answer = released.get(k, "")
        row = dict(task=k[:8], patterns=sorted(p), released=bool(answer), facts=len(facts))
        if p and answer:
            cited = [f for f in facts if f["id"] in t["citations"]] or facts
            try:
                checks = code_checks(t["question"], p, answer, cited, facts, t["file"])
                row["checks"] = [c.status for c in checks]
            except Exception as exc:  # noqa: BLE001 - report, do not stop
                row["checks"] = [f"error {type(exc).__name__}"]
        if p:
            try:
                d = derive(t["question"], p, facts)
                row["derived"] = None if not d else (d["answer"] == answer if answer else "candidate")
            except Exception as exc:  # noqa: BLE001
                row["derived"] = f"error {type(exc).__name__}"
        out.append(row)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
