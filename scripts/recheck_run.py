"""Re-run the code checks of the current checkout on the evidence recorded in a local run.

    python scripts/recheck_run.py gaia-runs/<run>/events.jsonl gaia-runs/<run>/results.jsonl

For every task (last attempt, split at "start"), the opened evidence from the events and the
released answer from the results go through code_checks and derive. Recorded model verdicts
are adjudicated again with the current code (quote locations, citation repairs). The output names only
statuses and booleans, never answers or page text, so it can be shared. No model is called.
Run it once with an old checkout (PYTHONPATH=<old>) and once with the new one to compare.
"""

import json
import sys
from pathlib import Path


def structured_count(ev, question):
    """The tool's structured row count in front of a page read, checked as the agent checks it."""
    try:
        from gaia_agent.counting import checked_count
    except ImportError:  # an older checkout without structured counts
        return None
    first = str(ev.get("text", "")).split("\n", 1)[0]
    if not first.startswith('{"period"'):
        return None
    try:
        return checked_count(json.loads(first), question)
    except ValueError:
        return None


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
            t["facts"][ev["id"]] = dict(ev)
            counted = structured_count(ev, t["question"])
            if counted:
                t["facts"][ev["id"]]["row_count"] = counted
        if e.get("action") == "python_run" and isinstance(e.get("id"), int):
            # The attachment run is not in the events; its output tail is in the recorded code check.
            t["facts"][e["id"]] = dict(id=e["id"], source="python_run", arguments={}, text="", stdout="",
                                       deterministic=bool(e.get("deterministic")), ran=e.get("ran"))
        if e.get("action") == "verify":
            for c in e.get("conditions", []):
                run = t["facts"].get(c.get("fact_id"))
                if c.get("source") == "code" and run and run["source"] == "python_run" and not run["stdout"]:
                    run.update(stdout=str(c.get("quote", "")), text=json.dumps({"stdout": c.get("quote", "")}))
        if e.get("action") == "verify" and e.get("supported") and e.get("citations"):
            t["citations"] = e["citations"]
        if e.get("action") == "verify" and e.get("method") != "code" and "conditions" in e:
            # A recorded model verdict, kept for re-adjudication with the current code.
            t.setdefault("verdicts", []).append(dict(e, known=sorted(t["facts"])))
    return tasks


def readjudicate(t, p, facts, answer_of):
    """Recorded model verdicts adjudicated again with the current code (no model call).

    A model claim recorded as "quote not found" was a supported claim with an unlocated quote;
    it is restored as supported, so that the current quote check decides again. Tasks without a
    frame pattern are replayed too (counts, program output); an attachment program run is
    rebuilt from the output tail of its recorded code check."""
    from types import SimpleNamespace

    from gaia_agent.checks import ConditionCheck, adjudicate, code_checks

    out = []
    for v in t.get("verdicts", []):
        opened = [f for f in facts if f["id"] in v["known"]]
        cited = [f for f in opened if f["id"] in v["citations"]]
        if len(cited) != len(set(v["citations"])):
            # Evidence that is not in the event log (question text, attachments): not replayable.
            out.append(dict(recorded=None, now=None, replayable=False))
            continue
        answer = answer_of(v)
        claims = []
        for c in v.get("conditions", []):
            if c.get("source") != "model":
                continue
            status = "supported" if str(c.get("reason", "")).startswith("quote not found") else c["status"]
            claims.append(ConditionCheck(condition=c["condition"][:200], status=status,
                                         fact_id=c.get("fact_id") or 0, quote=str(c.get("quote", ""))[:300]))
        verdict = SimpleNamespace(supported=v.get("supported"), complete=v.get("complete"), conditions=claims)
        checks = code_checks(t["question"], p, answer, cited, opened, t["file"]) if answer else []
        repairs = []
        try:
            ok, _, _ = adjudicate(verdict, checks, [], cited, None, answer, opened=opened, repairs=repairs)
        except TypeError:  # an older checkout (PYTHONPATH=<old>) without quote relocation
            ok, _, _ = adjudicate(verdict, checks, [], cited, None, answer)
        out.append(dict(recorded=bool(v.get("supported") and v.get("complete") and not
                                      any(c.get("status") != "supported" for c in v.get("conditions", []))),
                        now=ok, quote_repairs=len(repairs)))
    return out


def main(events, results):
    from gaia_agent.checks import code_checks, derive
    from gaia_agent.frame import frame_question

    released, drafts = {}, {}
    for line in Path(results).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            released[r["task_id"]] = r.get("answer", "") if r.get("status") == "ok" else ""
            drafts[r["task_id"]] = r.get("draft", "")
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
        if t.get("verdicts"):
            draft = drafts.get(k, "")
            row["verdicts"] = readjudicate(t, p, facts, lambda v: answer or draft)
        out.append(row)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
