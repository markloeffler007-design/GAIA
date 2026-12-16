"""Find source passages for values used by the calculator."""

import re
from decimal import Decimal, InvalidOperation

from webagent.calculator import NUMBER, evaluate, number


def operands(expression: str) -> set[Decimal]:
    """Read literals from an already validated calculator expression."""
    return {
        Decimal(token.replace(",", "."))
        for token in re.findall(r"\d+(?:[.,]\d*)?|[.,]\d+", expression)
    }


def matches(text: str, values: set[Decimal]):
    for match in NUMBER.finditer(text):
        # Either convention is a retrieval hint. The verifier still checks
        # the original spelling, units and context of each measurement.
        for language in ("en", "de"):
            try:
                value = Decimal(number(match.group(), language))
            except InvalidOperation:
                continue
            if value in values:
                yield value, match
                break


def measurement_windows(text: str, values: set[Decimal]) -> str:
    """Preserve the surrounding labels for operands buried deep in a page."""
    windows = {}
    for value, match in matches(text, values):
        if value not in windows:
            windows[value] = text[max(0, match.start() - 160) : match.end() + 180]
        if len(windows) >= min(4, len(values)):
            break
    return "\n[…]\n".join(windows.values())


def source_for_calculation(hits, facts, expression, shared):
    """Prefer pages whose snippets contain operands, but only cite opened text."""
    values = operands(expression)
    if len(values) > 2 and re.search(r"(?:[*/×÷]\s*100\b|\b100\s*[*×])", expression):
        values.discard(Decimal(100))
    pages = [
        f
        for f in facts
        if f["source"] == "open_source" and f["arguments"]["url"] in hits
    ]

    def overlap(text):
        return {v for v, _ in matches(text, values)}

    hints = {url: overlap(excerpt) for url, excerpt in hits.items()}
    # Prioritize the input values unique to this query. A shared source
    # can still be useful when the more specific page cannot be opened.
    expected = set().union(*(v for url, v in hints.items() if url not in shared))
    if not expected:
        expected = set().union(*hints.values())
    if not expected and pages:
        return [pages[-1]["id"]], []

    missing = expected.copy()
    ids = []
    for page in reversed(pages):
        found = overlap(page["text"])
        if found & missing:
            ids.append(page["id"])
            missing -= found
            if not missing:
                return ids, []
    ranked = sorted(hits, key=lambda url: (-len(hints[url] & missing), url in shared))
    return [], ranked


def validate_calculation(args):
    """Reuse the bounded local parser to diagnose a call without logging model input."""
    if (
        not isinstance(args, dict)
        or set(args) != {"expression"}
        or not isinstance(args["expression"], str)
    ):
        raise ValueError(
            'Expected {"expression":"(12 / 48) * 100"}. Supply only the expression string.'
        )
    if not args["expression"].strip():
        raise ValueError(
            "Empty expression. Use reverse_text for text reversal. Only calculate numeric formulas."
        )
    evaluate(args["expression"])
