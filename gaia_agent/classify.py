"""Item-by-item decisions with small model outputs.

A long list in one structured answer overflows small models (truncated JSON).
Items therefore get local IDs and are decided in small groups with a short
schema. Only missing or invalid groups are asked again, halved on every
failure. Code assembles the answer from the original labels; the model never
retypes them.
"""

import re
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


class PropertyVote(Schema):
    id: str = Field(max_length=8)
    property: str = Field(max_length=60)
    decision: Literal["include", "exclude", "open"]
    reason: str = Field(max_length=100)


class PropertyVotes(Schema):
    decisions: list[PropertyVote] = Field(max_length=GROUP)


PARTS = ("leaf", "stem", "flower", "root", "tuber", "bulb", "fruit", "seed", "grain", "fungus",
         "animal", "processed", "other", "unknown")


class PartVote(Schema):
    id: str = Field(max_length=8)
    part: Literal[PARTS]
    reason: str = Field(max_length=100)


class PartVotes(Schema):
    decisions: list[PartVote] = Field(max_length=GROUP)


# Botanically a vegetable is an eaten vegetative part or flower; fruits are ripened ovaries
# (berries, pods, nuts, kernels, peppers, squashes), seeds and grains are not vegetables.
VEGETABLE_PARTS = {"leaf", "stem", "flower", "root", "tuber", "bulb"}

PART_PROMPT = (
    "For each item name the plant part that is eaten, in botanical terms. fruit means a ripened "
    "ovary: berries, pods with their beans, nuts, squashes, peppers, kernels on the cob. seed for "
    "seeds eaten alone, grain for cereal kernels and flours, processed for manufactured foods, "
    "animal for animal products, fungus for mushrooms. reason states the botanical fact in a few "
    "words. Answer only for the given ids."
)
PROPERTY_PROMPT = (
    "Decide each item separately against the category and every exclusion. property is the fact "
    "that decides it (for example what the item is made of, where it lives, which part is used), "
    "never just the item's name or the category word. decision is include, exclude, or open if you "
    "cannot decide. Answer only for the given ids."
)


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


def bare(prop, label, category):
    """A property that only repeats the item or the category decides nothing."""
    words = {w.rstrip("s") for w in re.findall(r"[a-z]+", prop.casefold())} - {"a", "an", "the", "is", "it", "not"}
    given = {w.rstrip("s") for w in re.findall(r"[a-z]+", f"{label} {category}".casefold())}
    return not words or words <= given


async def classify_parts(infer, question, labels, trace, wanted=VEGETABLE_PARTS, group=GROUP):
    """Botanical lists: the model names the eaten part per item; code decides from the part."""
    rows = await classify(infer, question, labels, "the eaten plant part", trace, kind="plant_part",
                          group=group, schema=PartVotes, prompt=PART_PROMPT)
    for r in rows:
        part = r.get("property", "")
        r["decision"] = "open" if part in ("", "unknown") else ("include" if part in wanted else "exclude")
    return rows


async def classify(infer, question, labels, criterion, trace, kind="items", evidence=None, group=GROUP,
                   schema=ItemVotes, prompt=PROMPT, category=""):
    """Return one row per label: item, decision (include/exclude/open), reason, property.

    With a property schema, a vote whose property merely repeats the item or the category is
    asked again for that item alone; if it stays bare, the item stays open.
    """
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
            out = await infer("reasoning", prompt, payload, schema)
        except (ValueError, KeyError) as exc:
            trace.append(dict(action="classify_error", kind=kind, size=len(chunk), reason=failure_kind(exc),
                              error=type(exc).__name__))
            if len(chunk) > 1:
                half = len(chunk) // 2
                queue[:0] = [chunk[:half], chunk[half:]]
            continue
        got = {v.id: v for v in out.decisions if v.id in chunk}
        weak = []
        if schema is PropertyVotes:
            weak = [i for i in got if bare(got[i].property, ids[i], category)]
            for i in weak:
                if i in asked_again or len(chunk) == 1:
                    got[i] = got[i].model_copy(update={"decision": "open",
                                                       "reason": "deciding property not stated"})
                else:
                    del got[i]
        for i in chunk:
            if i in got:
                decided[i] = got[i]
        missing = [i for i in chunk if i not in got and i not in asked_again]
        if missing:
            asked_again.update(missing)
            doubtful = [[i] for i in missing if i in weak]  # doubtful items are checked one by one
            rest = [i for i in missing if i not in weak]
            queue[:0] = doubtful + ([rest] if rest else [])
    rows = []
    for i, label in ids.items():
        v = decided.get(i)
        prop = getattr(v, "property", None) or getattr(v, "part", None) or ""
        rows.append(dict(id=i, item=label, decision=getattr(v, "decision", "open") if v else "open",
                         reason=(v.reason[:100] if v else "no valid decision"), property=prop))
    trace.append(dict(action="classify", kind=kind, items=len(rows), calls=calls,
                      open=sum(r["decision"] == "open" for r in rows)))
    return rows
