"""Check answer shape and evidence without access to evaluator data."""
import re
from decimal import Decimal

CALC_WORDS = re.compile(r"\b(calculat(?:e|ion|ing)|compute|how many more|how much more|sum of|average of|"
                        r"percentage change|difference between|berechne|gesamtumsatz|aufsummiert\w*|mittelwert)\b", re.I)
NUMBER_ONLY = re.compile(r"\b(?:gib (?:ausschließlich|nur) die zahl aus|antworte nur mit der zahl|"
                         r"(?:answer|respond) (?:only with|with only) the number)\b", re.I)
NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
TABLE_ROW_COUNT = re.compile(
    r"\b(?:wie viele (?:buchungen|zeilen|einträge|datensätze)|how many (?:rows|entries|records))\b", re.I
)
BRACKET_WORD = re.compile(
    r"(?:welches wort steht (?:in|zwischen) (?:den )?eckigen klammern|"
    r"what word is (?:in|between) (?:the )?square brackets)\s*"
    r"\[\s*([^\W\d_]+(?:[-'’][^\W\d_]+)*)\s*\]\s*\?"
    r"(?:\s*(?:gib (?:ausschließlich|nur) dieses wort aus|"
    r"(?:give|output) only (?:that|this|the) word)[.!]?)?",
    re.I,
)
COMMA_LIST = re.compile(r"\b(?:comma[- ]separated|kommagetrennt)\b", re.I)
CITY_NAMES = r"(?:städte(?:namen)?|cities|city names)"
CITY_LIST = re.compile(rf"\b{CITY_NAMES}\b", re.I)
CITY_COUNT = re.compile(
    rf"\b(?:welche|nenne|gib|which(?: are)?(?: the)?|name(?: the)?|top)\s+(\d{{1,3}}|[^\W\d_]+)\s+{CITY_NAMES}\b",
    re.I,
)
COUNT_WORDS = dict(zip("eine zwei drei vier fünf sechs sieben acht neun zehn".split(), range(1, 11)))
COUNT_WORDS.update(zip("one two three four five six seven eight nine ten".split(), range(1, 11)))


CALC_TOOLS = {"python", "rank_sums", "aggregate"}


class EvidenceError(ValueError):
    pass


class CalculationError(ValueError):
    pass


def requires_calculation(task):
    return bool(CALC_WORDS.search(task.question) or (
        task.suffix in {".csv", ".tsv", ".xlsx"} and TABLE_ROW_COUNT.search(task.question)
    ))


def normalize_tabular_basis(action, observations):
    if action.get("basis") not in {"attachment", "research"}:
        return action
    answer = action.get("answer")
    if not isinstance(answer, str):
        return action
    answer = answer.strip()
    if any(tool in {"search", "open_source"} for tool, _ in observations.values()):
        return action
    refs = action.get("evidence", [])
    if not isinstance(refs, list):
        return action
    cited = [observations[ref["id"]] for ref in refs if isinstance(ref, dict)
             and type(ref.get("id")) is int and ref["id"] in observations]
    if NUMBER.fullmatch(answer) and any(
        tool == "aggregate" and Decimal(str(result["value"])) == Decimal(answer)
        for tool, result in cited
    ):
        return {**action, "basis": "calculation"}
    if action["basis"] == "research" and any(
        tool == "table" and result.get("where") and result["row_count"] == 1 and result["rows"] == [[answer]]
        for tool, result in cited
    ):
        return {**action, "basis": "attachment"}
    return action


def requested_bracket_word(question):
    match = BRACKET_WORD.fullmatch(question.strip())
    return match[1] if match else None


def clean_answer(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Leere Endantwort")
    if value.strip() == "UNSOLVED" or re.search(r"^(?:(?:final |model_|end)?answer|(?:end)?antwort|sources?|quellen?|evidence|belege)\s*:", value.strip(), re.I | re.M):
        raise ValueError("Antwort enthält ein zusätzliches Feldlabel")
    return value.strip()


def normalize_ranked_city_answer(action, task, observations):
    """Derive list format and provenance from the question and a cited local ranking."""
    question = task.question
    requested = CITY_COUNT.search(question)
    if not requested or not COMMA_LIST.search(question):
        return action
    count_text = requested[1].casefold()
    count = int(count_text) if count_text.isdecimal() else COUNT_WORDS.get(count_text)
    if count is None or not 2 <= count <= 100:
        return action
    if any(tool in {"search", "open_source"} for tool, _ in observations.values()):
        return action
    refs = action.get("evidence", [])
    if not isinstance(refs, list) or not any(
        isinstance(ref, dict) and type(ref.get("id")) is int
        and observations.get(ref["id"], (None,))[0] == "rank_sums" for ref in refs
    ):
        return action
    answer, checks = action.get("answer"), action.get("checks")
    if not isinstance(answer, str) or not isinstance(checks, dict):
        return action
    separator = "," if re.search(r"\b(?:ohne leerzeichen|without spaces)\b", question, re.I) else ", "
    basis = "calculation" if action.get("basis") == "research" else action.get("basis")
    return {**action, "answer": separator.join(part.strip() for part in answer.split(",")),
            "basis": basis, "checks": {**checks, "count": count, "separator": separator}}


def check_shape(question, answer, checks):
    for k in ("year", "entity", "unit", "rounding", "order", "separator", "language"):
        if not isinstance(checks.get(k), str):
            raise ValueError("Formatprüfung fehlt: " + k)
    count, separator = checks["count"], checks["separator"]
    if type(count) is not int or count < 0:
        raise ValueError("Ungültige Anzahl")
    if COMMA_LIST.search(question):
        if separator.strip() != "," or count < 1:
            raise ValueError("Kommaliste mit expliziter Anzahl erforderlich")
        separator = ","
    if count > 1 and not separator:
        raise ValueError("Trennzeichen fehlt")
    if count:
        parts = [part.strip() for part in answer.split(separator)] if separator else [answer]
        if len(parts) != count or not all(parts):
            raise ValueError("Ausgabe hat falsches Trennzeichen oder falsche Anzahl")
        return parts
    return [answer]


def verify(action, task, observations, *, required_passages=None):
    answer = clean_answer(action.get("answer"))
    literal = requested_bracket_word(task.question) if task.data is None else None
    checks = action["checks"]
    if literal is not None:
        if answer != literal or action.get("basis") != "given" or action.get("evidence", []) != []:
            raise EvidenceError("Gib das Wort aus den eckigen Klammern exakt mit basis given aus")
        check_shape("", answer, checks)
        return answer
    parts = check_shape(task.question, answer, checks)
    cited = set()
    cited_ids = set()
    numbers = []
    rankings = []
    cells = []
    for ref in action.get("evidence", []):
        key = ref["id"]
        if type(key) is not int or key not in observations:
            raise EvidenceError("Ungültiger Belegverweis")
        name, result = observations[key]
        if name == "search":
            raise EvidenceError(f"ID {key} is a search hit. Cite the open_source result ID and quote the exact passage.")
        if name == "open_source":
            quote = ref.get("quote", "")
            if not isinstance(quote, str) or not quote.strip() or quote not in result["text"]:
                raise EvidenceError("Zitierte Passage fehlt im Seitenabruf")
        if name in {"python", "aggregate"}:
            numbers.append(Decimal(str(result["value"])))
        if name == "rank_sums":
            rankings.append(result["ranking"])
        if name == "table" and result.get("where") and result["row_count"] == 1 and len(result["columns"]) == 1:
            cells.extend(row[0] for row in result["rows"])
        cited.add(name)
        cited_ids.add(key)
    basis = action.get("basis")
    searched = any(name == "search" for name, _ in observations.values())
    if basis == "given":
        if searched:
            raise EvidenceError("The search returned external sources. Use research, or calculation for a computed "
                                "answer, and cite the opened passages.")
        if requires_calculation(task):
            raise CalculationError("Use basis calculation and cite a successful python, rank_sums or aggregate result ID.")
        if answer.casefold() not in task.question.casefold():
            raise EvidenceError("Direkte Angabe fehlt im Fragetext")
    elif basis == "attachment":
        if not cited - {"search", "open_source", "python"}:
            raise EvidenceError("Anhangbeleg fehlt. Cite the result ID of the tool that read the attachment.")
        if cells and cited == {"table"} and answer not in cells:
            raise EvidenceError("Endantwort weicht von der belegten Tabellenzelle ab")
    elif basis == "research":
        if "open_source" not in cited:
            raise EvidenceError("Geöffnete Webpassage fehlt")
    elif basis != "calculation":
        raise EvidenceError("Unbekannte Belegart")
    if (basis == "calculation" or requires_calculation(task)) and not cited & CALC_TOOLS:
        raise CalculationError("Rechenbeleg fehlt. Cite a successful python, rank_sums or aggregate result ID.")
    if required_passages is not None and not cited_ids.intersection(required_passages):
        ids = ", ".join(map(str, sorted(required_passages)))
        raise EvidenceError(f"Cite the quote from the Wikipedia article named in the question (IDs: {ids})."
                            if ids else "Open the Wikipedia article named in the question and cite its passage.")
    if searched and "open_source" not in cited:
        raise EvidenceError("Nach Webrecherche muss eine geöffnete Passage belegt sein")
    # Use the final numeric tool value after requested rounding and unit conversion.
    numeric = answer.removesuffix("%").strip().lstrip("$€£")
    number_only = bool(NUMBER_ONLY.search(task.question))
    if numbers and number_only and not NUMBER.fullmatch(answer):
        raise ValueError("Ausgabe muss ausschließlich die Zahl enthalten")
    if numbers and (number_only or checks["count"] <= 1) and NUMBER.fullmatch(numeric):
        if Decimal(numeric) not in numbers:
            raise CalculationError("Endzahl weicht vom belegten Werkzeugwert ab; Umrechnung und Rundung berechnen")
    if rankings and checks["count"] > 1 and CITY_LIST.search(task.question):
        if not any([key for key, _ in values] == parts for values in rankings):
            raise CalculationError("Städtenamen oder Reihenfolge weichen von der Rangliste ab")
    return answer
