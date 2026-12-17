"""Item-by-item decisions with small model outputs.

A long list in one structured answer overflows small models (truncated JSON).
Items therefore get local IDs and are decided in small groups with a short
schema. Only missing or invalid groups are asked again, halved on every
failure. Code assembles the answer from the original labels; the model never
retypes them.
"""

from typing import Literal

from pydantic import Field

from webagent.agent import Schema

GROUP = 6


class ItemVote(Schema):
    id: str = Field(max_length=8)
    decision: Literal["include", "exclude", "open"]
    reason: str = Field(max_length=100)


class ItemVotes(Schema):
    decisions: list[ItemVote] = Field(max_length=GROUP)


PROMPT = (
    "Decide each listed item separately against the criterion. Use general knowledge for the "
    "item's category. decision is include, exclude, or open if you cannot decide. reason names "
    "the category in a few words. Answer only for the given ids. No other text."
)


def failure_kind(exc):
    """Abort reason without model content: truncation, JSON syntax, or schema field."""
    text = str(exc)
    if "Unvollständige" in text or "length" in text:
        return "length"
    if "JSON" in text or "Expecting" in text or "delimiter" in text:
        return "json"
    return "schema"


async def classify(infer, question, labels, criterion, trace, kind="items", evidence=None, group=GROUP):
    """Return one row per label: item, decision (include/exclude/open), reason."""
    ids = {f"i{n}": label for n, label in enumerate(labels, 1)}
    queue = [list(ids)[i:i + group] for i in range(0, len(ids), group)]
    decided = {}
    asked_again = set()
    calls = 0
    budget = len(ids) // 2 + 4
    while queue and calls < budget:
        chunk = queue.pop(0)
        calls += 1
        payload = {"question": question, "criterion": criterion,
                   "items": [{"id": i, "label": ids[i]} for i in chunk]}
        if evidence:
            payload["evidence"] = evidence
        try:
            out = await infer("reasoning", PROMPT, payload, ItemVotes)
        except (ValueError, KeyError) as exc:
            trace.append(dict(action="classify_error", kind=kind, size=len(chunk), reason=failure_kind(exc),
                              error=type(exc).__name__))
            if len(chunk) > 1:
                half = len(chunk) // 2
                queue[:0] = [chunk[:half], chunk[half:]]
            continue
        got = {v.id: v for v in out.decisions if v.id in chunk}
        for i in chunk:
            if i in got:
                decided[i] = got[i]
        missing = [i for i in chunk if i not in got and i not in asked_again]
        if missing:
            asked_again.update(missing)
            queue.insert(0, missing)
    rows = []
    for i, label in ids.items():
        v = decided.get(i)
        rows.append(dict(id=i, item=label, decision=v.decision if v else "open",
                         reason=(v.reason[:100] if v else "no valid decision")))
    trace.append(dict(action="classify", kind=kind, items=len(rows), calls=calls,
                      open=sum(r["decision"] == "open" for r in rows)))
    return rows
