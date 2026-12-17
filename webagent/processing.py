"""Local processing of attachments and structured questions."""

import re
import subprocess

from .heuristics import optional


def pcm(raw, executable):
    result = subprocess.run(
        [
            executable,
            "-nostdin",
            "-v",
            "error",
            "-protocol_whitelist",
            "pipe",
            "-f",
            "mp3",
            "-i",
            "pipe:0",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "pipe:1",
        ],
        input=raw,
        capture_output=True,
        timeout=90,
        check=False,
    )
    if result.returncode or not result.stdout:
        raise ValueError(
            "MP3-Dekodierung fehlgeschlagen: "
            + result.stderr.decode(errors="replace")[:200]
        )
    return result.stdout


def decode_mp3(raw):
    import numpy as np
    from imageio_ffmpeg import get_ffmpeg_exe

    return np.frombuffer(pcm(raw, get_ffmpeg_exe()), dtype="<f4").copy()


@optional(None)
def table_counterexamples(question):
    q = question.lower()
    if not all(
        word in q
        for word in ("not commutative", "counter", "alphabetical", "elements", "subset")
    ):
        return None
    rows = [
        [x.strip() for x in line.strip().strip("|").split("|")]
        for line in question.splitlines()
        if line.strip().startswith("|")
    ]
    if len(rows) < 3:
        return None
    labels = rows[0][1:]
    if not labels or len(set(labels)) != len(labels) or len(rows) != len(labels) + 2:
        return None
    if any(len(row) != len(labels) + 1 for row in rows):
        return None
    cells = {row[0]: dict(zip(labels, row[1:], strict=True)) for row in rows[2:]}
    if set(cells) != set(labels) or any(
        x not in cells for row in cells.values() for x in row.values()
    ):
        return None
    bad = {a for a in labels for b in labels if cells[a][b] != cells[b][a]}
    return ", ".join(sorted(bad)) or None


def format_answer(question, value):
    q = question.lower()
    if "numeric output" in q or "numerical output" in q:
        numbers = re.findall(
            r"(?<![\w.])[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?!\w)", value
        )
        if len(numbers) != 1:
            raise ValueError("Return just one numeric output")
        return numbers[0]
    if "comma" in q and ("list" in q or "separated" in q or "delimited" in q):
        items = [x.strip() for x in value.split(",")]
        if not all(items):
            raise ValueError("Missing list element")
        if "alphabetiz" in q or "alphabetical" in q:
            items.sort(key=str.casefold)
        if "ascending" in q and all(x.isdecimal() for x in items):
            items.sort(key=int)
        value = ", ".join(items)
    if "without abbreviations" in q and "city" in q:
        value = re.sub(r"^St\.\s+(?=[A-Z])", "Saint ", value)
    if "without abbreviations" in q and re.search(r"\b[A-Za-z]{1,4}\.", value):
        raise ValueError("Spell out all abbreviations in the full name")
    if "award number" in q and not re.search(r"\d", value):
        raise ValueError("Find the actual award identifier with digits")
    return value


def sales_total(question, text, trace):
    """Sum item columns for simple one-sheet food sales reports."""
    from decimal import Decimal

    q = question.casefold()
    if not (
        "total sales" in q
        and "food" in q
        and "two decimal places" in q
        and re.search(r"(?:not including|excluding|without) (?:drinks|beverages)", q)
    ):
        return None
    lines = text.splitlines()
    if len(lines) < 3:
        return None
    columns = lines[1].split("\t")
    if columns[0].strip().lower() not in {"location", "store", "branch", "restaurant"}:
        return None
    food = {
        "burgers",
        "hamburgers",
        "cheeseburgers",
        "hot dogs",
        "salads",
        "fries",
        "french fries",
        "ice cream",
        "pizza",
        "sandwiches",
        "wraps",
        "nuggets",
        "tacos",
        "cookies",
        "desserts",
    }
    drinks = {
        "soda",
        "sodas",
        "water",
        "juice",
        "coffee",
        "tea",
        "iced tea",
        "soft drinks",
        "drinks",
        "beverages",
        "milkshakes",
        "lemonade",
    }
    names = [c.strip().casefold() for c in columns[1:]]
    if (
        not set(names) <= food | drinks
        or not set(names) & food
        or not set(names) & drinks
        or len(set(names)) != len(names)
    ):
        return None
    totals = {c: Decimal(0) for c, n in zip(columns[1:], names) if n in food}
    for line in lines[2:]:
        row = line.split("\t")
        if (
            len(row) != len(columns)
            or not row[0].strip()
            or re.search(r"total|average|summary", row[0], re.IGNORECASE)
        ):
            return None
        for c, x in zip(columns[1:], row[1:]):
            if c in totals:
                if not re.fullmatch(r"-?\d+(?:\.\d+)?", x):
                    return None
                totals[c] += Decimal(x)
    result = format(sum(totals.values()), ".2f")
    trace.append(
        {
            "action": "sum_columns",
            "rows": len(lines) - 2,
            "totals": {c: str(v) for c, v in totals.items()},
            "excluded": [c for c in columns[1:] if c not in totals],
            "result": result,
        }
    )
    return result
