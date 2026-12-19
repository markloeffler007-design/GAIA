"""Deterministic counts of dated table rows, e.g. albums between two years."""

import re

PERIOD = re.compile(
    r"\b(?:between|from)\s+(\d{4})\s+(?:and|to|until|through)\s+(\d{4})\b", re.I
)
HEADING = re.compile(r"^(#{1,6}) +(.+?)[ \t]*$", re.M)
ROW = re.compile(r"^\|\s*(\d{4})\s*\|\s*([^|\n]*)", re.M)
STAMP = re.compile(r"\nSource date: [^\n]*$")


def count_period(question):
    """Return (first, last) year for 'how many ... between X and Y' questions."""
    if not re.search(r"\bhow many\b|\bnumber of\b", question, re.I):
        return None
    match = PERIOD.search(question)
    if not match:
        return None
    first, last = sorted((int(match[1]), int(match[2])))
    return first, last


def stem(word):
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


def source_text(facts, fact):
    """Join consecutive reads of one source so a table split by offsets is whole."""
    def identity(f):
        args = dict(f.get("arguments", {}))
        args.pop("offset", None)
        return f["source"], sorted(args.items(), key=str)

    same = [f for f in facts if identity(f) == identity(fact)]
    same.sort(key=lambda f: f.get("offset", 0))
    text, position = "", 0
    for f in same:
        start = f.get("offset", 0)
        if start > position:
            return None  # A gap in the reads. Do not count an incomplete page.
        body = STAMP.sub("", f["text"])
        text += body[position - start:]
        position = start + len(body)
    complete = any(f.get("next_offset") is None for f in same)
    return text, complete


def count_rows(question, text, complete):
    """Count rows of the table whose heading words all occur in the question."""
    period = count_period(question)
    if not period:
        return None
    wanted = {stem(w) for w in re.findall(r"\w+", question.casefold())}
    best = None
    headings = list(HEADING.finditer(text))
    for i, h in enumerate(headings):
        words = [stem(w) for w in re.findall(r"\w+", h[2].casefold())]
        if not words or not all(w in wanted for w in words):
            continue
        end = next(
            (n.start() for n in headings[i + 1:] if len(n[1]) <= len(h[1])), None
        )
        if end is None and not complete:
            continue  # The section may continue in a part not read yet.
        rows = ROW.findall(text[h.end():end])
        if not rows:
            continue
        if best is None or len(words) > best[0]:
            selected = [
                (year, name.strip()) for year, name in rows
                if period[0] <= int(year) <= period[1]
            ]
            best = (len(words), h[2], selected)
    if best is None:
        return None
    _, heading, selected = best
    return {"heading": heading, "period": list(period), "rows": selected,
            "count": len(selected)}


def describe(result):
    first, last = result["period"]
    rows = "; ".join(f"{year} {name}" for year, name in result["rows"]) or "none"
    return (
        f"Counted rows in '{result['heading']}' with year {first} to {last}: "
        f"{result['count']} ({rows})"
    )


def checked_count(result, question):
    """A structured count from a tool (period, rows, count), accepted only if it fits.

    The period must be the question's period, every row year must lie inside it, rows must not
    repeat and count must equal the number of rows. Returns the row_count form or None.
    """
    period = count_period(question)
    if not period or not isinstance(result, dict):
        return None
    try:
        first, last = (int(x) for x in result["period"])
        rows = [(str(year).strip(), str(name).strip()) for year, name in result["rows"]]
        count = result["count"]
    except (KeyError, TypeError, ValueError):
        return None
    if isinstance(count, bool) or not isinstance(count, int) or (first, last) != period:
        return None
    if count != len(rows) or len(set(rows)) != len(rows):
        return None
    if not all(re.fullmatch(r"\d{4}", year) and first <= int(year) <= last for year, _ in rows):
        return None
    return {"heading": str(result.get("heading") or ""), "period": [first, last], "rows": rows,
            "count": count}
