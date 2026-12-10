import re

from .table import csv_rows, rank


def requested_year(question):
    match = re.fullmatch(r"Welche zwei Städte hatten (?:im Jahr|im) (\d{4}) den höchsten Gesamtumsatz\?\s*"
                         r"Gib sie absteigend nach Umsatz als kommagetrennte Liste aus\.?", question.strip(), re.I)
    return match.group(1) if match else None


def solve_csv(question, data):
    year = requested_year(question)
    if year is None:
        raise ValueError("Frage passt nicht zur lokalen CSV-Routine")
    evidence = rank(csv_rows(data), "Stadt", "Umsatz", {"Jahr": year}, 2)
    return ", ".join(city for city, _ in evidence["ranking"]), evidence
