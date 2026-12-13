"""Bounded arithmetic and traceable values from search excerpts."""

import ast
import operator
import re
from decimal import Decimal, DecimalException, localcontext
from fractions import Fraction

OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def _compute(expression, numeric):
    """Parse only decimal literals, parentheses, signs and four binary operators."""
    text = (
        expression.strip().replace(",", ".").replace("×", "*").replace("÷", "/").replace("−", "-")
    )
    if len(text) > 250 or not re.fullmatch(r"[0-9+*/(). \-]+", text):
        raise ValueError("Nur Zahlen, Klammern und + - * / sind erlaubt.")
    try:
        tree = ast.parse(text, mode="eval").body
    except SyntaxError:
        raise ValueError("Ungültiger Rechenausdruck.") from None
    if sum(1 for _ in ast.walk(tree)) > 100:
        raise ValueError("Ausdruck zu lang.")

    def visit(node):
        if isinstance(node, ast.Constant):
            token = ast.get_source_segment(text, node)
            if not token or len(token) > 30:
                raise ValueError("Zu viele Ziffern.")
            return numeric(token)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = visit(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](visit(node.left), visit(node.right))
        raise ValueError("Unzulässige Rechenoperation.")

    return visit(tree)


def verify_result(expression: str, result: str) -> bool:
    """Compare the tool output with exact rational arithmetic."""
    if not isinstance(result, str) or not re.fullmatch(r"-?\d{1,62}(?:\.\d{1,90})?", result):
        return False
    try:
        expected = _compute(expression, Fraction)
    except (ValueError, ZeroDivisionError):
        return False
    return abs(expected - Fraction(result)) <= abs(expected) / 10**9


def evaluate(expression: str) -> str:
    with localcontext() as ctx:
        ctx.prec = 28
        try:
            result = _compute(expression, Decimal)
        except DecimalException:
            raise ValueError("Division durch null oder ungültige Rechnung.") from None
        if not result.is_finite() or abs(result.adjusted()) > 60:
            raise ValueError("Ergebnis außerhalb des Zahlenbereichs.")
        return format(result.normalize(), "f") if result else "0"


# The search service returns mostly German excerpts. Support both de and en grouping.
NUMBER = re.compile(
    r"(?<![\w.,])[-−]?(?:\d{1,3}(?:[., \u202f\xa0 ]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?)(?!\d)"
)
AMBIGUOUS = re.compile(r"[-−]?[1-9]\d{0,2}[.,]\d{3}")
SCALE = re.compile(r"\s*(Million(?:en|s)?|Milliarden?|Billion(?:en|s)?)\b", re.IGNORECASE)
UNIT = re.compile(
    r"\s*(Quadratkilometer\w*|Quadratmeter\w*|Kilometer\w*|km\s*[²2]|m\s*[²2]|"
    r"Einwohner\w*|inhabitants?|residents?|people|Hektar|Prozent|Meter\w*|Euro|km|cm|ha|kg|m|g|%|€|°C|°F)(?!\w)",
    re.IGNORECASE,
)
DATE = re.compile(
    r"\b(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[./-]\d{1,2}[./-]\d{2,4}|\d{1,2}[/\-]\d{1,2}|\d{1,2}\.\d{1,2}(?=\.)"
    r"|\d{1,2}\.?\s+(?:Jan|Feb|Mär|Mar|Apr|Mai|May|Jun|Jul|Aug|Sep|Okt|Oct|Nov|Dez|Dec)[a-zä]*"
    r"|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2})\b",
    re.IGNORECASE,
)


def number(raw: str, language: str = "de") -> str:
    text = "".join(raw.split()).replace("−", "-")
    if "." in text and "," in text:
        group = "." if text.rfind(",") > text.rfind(".") else ","
        text = text.replace(group, "")
    elif AMBIGUOUS.fullmatch(text):
        text = text.replace("," if language.lower().startswith("en") else ".", "")
    elif text.count(",") > 1 or text.count(".") > 1:
        text = text.replace(",", "").replace(".", "")
    return text.replace(",", ".")


STOP_WORDS = {
    "der",
    "die",
    "das",
    "den",
    "des",
    "ein",
    "eine",
    "und",
    "ist",
    "von",
    "für",
    "auf",
    "in",
    "zu",
    "mit",
    "im",
    "was",
    "wie",
    "viel",
    "the",
    "of",
    "an",
    "and",
    "is",
    "to",
}


def search_terms(text):
    return set(re.findall(r"[^\W_]{2,}", text.casefold())) - STOP_WORDS


def values(hits: list[dict], question: str = "", language: str = "de", queries=()) -> dict:
    candidates = []
    terms = search_terms(" ".join([question, *queries]))
    area_share = (
        "fläche" in question.casefold()
        and re.search(r"prozent|anteil|%", question, re.IGNORECASE)
        and queries
        and all(re.search(r"fläche|km²|quadratkilometer", q, re.IGNORECASE) for q in queries)
    )
    requested = set(re.findall(r"\d+", question))
    for index, hit in enumerate(hits, 1):
        excerpt = hit["excerpt"]
        lang = hit.get("language") or hit.get("lang") or language
        dates = [m.span() for m in DATE.finditer(excerpt)]
        positions = [
            m.span() for m in re.finditer(r"\w+", excerpt) if m.group().casefold() in terms
        ]
        # Treat date separators as delimiters, including explicitly requested years.
        masked = list(excerpt)
        for start, end in dates:
            for i in range(start, end):
                if not masked[i].isdigit():
                    masked[i] = " "
        for match in NUMBER.finditer("".join(masked)):
            raw = match.group()
            scale = SCALE.match(excerpt, match.end())
            unit = UNIT.match(excerpt, scale.end() if scale else match.end())
            label = "".join(unit.group(1).lower().split()) if unit else ""
            if not (label or scale) and raw not in requested:
                if raw.isdigit() and 1900 <= int(raw) <= 2100:
                    continue
                if any(start <= match.start() < end for start, end in dates):
                    continue
            label = {"°c": "°C", "°f": "°F", "euro": "€", "prozent": "%"}.get(label, label)
            for prefix, canonical in (
                ("quadratkilometer", "km²"),
                ("quadratmeter", "m²"),
                ("kilometer", "km"),
                ("km2", "km²"),
                ("m2", "m²"),
                ("hektar", "ha"),
                ("einwohner", "Einwohner"),
                ("inhabitant", "Einwohner"),
                ("resident", "Einwohner"),
                ("people", "Einwohner"),
                ("meter", "m"),
            ):
                if label.startswith(prefix):
                    label = canonical
                    break
            value = number(raw, lang)
            if scale:
                word = scale.group(1).lower()
                power = 6 if word.startswith("million") else 9
                if word.startswith("billion") and not lang.lower().startswith("en"):
                    power = 12
                with localcontext() as ctx:
                    ctx.prec = max(28, len(value) + power)
                    value = format(Decimal(value).scaleb(power).normalize(), "f")
            item = {"value": value, "unit": label, "source": index}
            if AMBIGUOUS.fullmatch(raw):
                item["ambiguous"] = True
            distance = min(
                (max(start - match.end(), match.start() - end, 0) for start, end in positions),
                default=10000,
            )
            # Assign IDs before ranking so new hits never change existing references.
            candidates.append((distance, f"v{len(candidates) + 1}", item))
    if area_share:
        areas = []
        for distance, key, item in candidates:
            factor = {"km²": 0, "ha": -2, "m²": -6}.get(item["unit"])
            if factor is None:
                continue
            if factor:
                original = f"{item['value']} {item['unit']}"
                item["original"] = original
                item["value"] = format(Decimal(item["value"]).scaleb(factor), "f")
                item["unit"] = "km²"
            areas.append((distance, key, item))
        candidates = areas
    candidates.sort(key=lambda entry: entry[0])
    return {key: item for _, key, item in candidates[:40]}


def resolve(formula, table, history, question):
    """Expand vN and rN to numbers. Derive source links from the selected variables."""
    selected = {}
    refs = set()
    if re.search(r"\b[vr]\d+[.,]|[.,][vr]\d+\b", formula):
        raise ValueError("Zwischen Variablen ist ein Rechenzeichen erforderlich.")
    allowed = {number(m.group()).lstrip("-") for m in NUMBER.finditer(question)}
    allowed.update({"0", "1", "2", "10", "100", "1000", "10000", "1000000", "1000000000"})
    if table:
        literals = re.sub(r"\b[vr][0-9]+\b", " ", formula)
        for literal in re.findall(r"[0-9]+(?:[.,][0-9]+)?", literals):
            if literal.replace(",", ".") not in allowed:
                raise ValueError("Verwende für recherchierte Werte ihre v-Nummern.")

    def replace(match):
        key = match.group()
        if key.startswith("r"):
            n = int(key[1:])
            if not 1 <= n <= len(history):
                raise ValueError("Unbekanntes Zwischenergebnis.")
            entry = history[n - 1]
            refs.update(entry["sources"])
            value = entry["result"]
        else:
            if key not in table:
                raise ValueError("Unbekannte Zahl aus der Websuche.")
            selected[key] = table[key]
            refs.add(table[key]["source"])
            value = table[key]["value"]
        return f"({value})" if value.startswith("-") else value

    expression = re.sub(r"\b[vr][0-9]+\b", replace, formula)
    if table and not refs:
        raise ValueError("Nutze die Variablen aus den Treffern, z. B. v1/v2*100.")
    units = {item["unit"] for item in selected.values()} - {""}
    if re.search(r"prozent|anteil|%", question, re.IGNORECASE) and len(units) > 1:
        raise ValueError("Prozentvergleich erfordert gleiche Einheiten. Werte einzeln umrechnen.")
    return {
        "formula": formula,
        "expression": expression,
        "inputs": selected,
        "sources": sorted(refs),
    }


def display_result(result):
    value = Decimal(result)
    if value and abs(value) < Decimal("0.000001"):
        return result.replace(".", ",")
    text = format(value, ".6f").rstrip("0").rstrip(".")
    return text.replace(".", ",")


def active_steps(history):
    """Keep only the final calculation and its dependencies after revisions."""
    needed = {history[-1]["id"]}
    for step in reversed(history):
        if step["id"] in needed:
            needed.update(re.findall(r"\br\d+\b", step["formula"]))
    return [step for step in history if step["id"] in needed]


def render_steps(steps):
    lines = []
    seen = set()
    for step in steps:
        for key, item in step["inputs"].items():
            if key not in seen:
                amount = item["value"].replace(".", ",")
                unit = item["unit"]
                lines.append(f"{key} = {amount}{' ' + unit if unit else ''} [{item['source']}]")
                seen.add(key)
        number_text = display_result(step["result"])
        sign = "=" if Decimal(number_text.replace(",", ".")) == Decimal(step["result"]) else "≈"
        expression = step["expression"].replace(".", ",").replace("*", " × ").replace("/", " ÷ ")
        relation = (
            f"{step['formula']} → "
            if step["inputs"] or re.search(r"\br\d+\b", step["formula"])
            else ""
        )
        lines.append(f"{step['id']}: {relation}{' '.join(expression.split())} {sign} {number_text}")
    return "\n".join(lines)


def matches_result(draft, result):
    clean = re.sub(r"\[\d+\]", "", draft)
    for token in re.findall(r"(?<![\w.,])[+-]?\d+(?:[.,]\d+)?", clean):
        numeric = token.replace(",", ".")
        places = len(numeric.partition(".")[2])
        if Decimal(numeric) == Decimal(result) or (
            places >= 2 and Decimal(numeric) == Decimal(format(Decimal(result), f".{places}f"))
        ):
            return True
    return False
