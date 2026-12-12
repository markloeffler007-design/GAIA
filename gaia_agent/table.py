"""Tabellenoperationen auf einem einzelnen, vom Runner bereitgestellten Anhang."""
import csv
import io
import re
from collections import defaultdict
from decimal import Decimal


def csv_reader(data: bytes):
    text = data.decode("utf-8-sig")
    dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|")
    return csv.reader(io.StringIO(text, newline=""), dialect)


def csv_rows(data: bytes):
    return list(csv_reader(data))


def city_booking_call(question, columns):
    """Translate explicit city/year booking lookups and row counts into validated tool inputs."""
    city = [column for column in columns if column.casefold() in {"stadt", "city"}]
    year = [column for column in columns if column.casefold() in {"jahr", "year"}]
    if len(city) != 1 or len(year) != 1:
        return None
    lookup = re.fullmatch(
        r"welche stadt steht in der einzigen (?:buchung|zeile) (?:für|aus|im jahr) (\d{4})\?"
        r"(?:\s*gib (?:ausschließlich|nur) den stadtnamen aus[.!]?)?",
        question.strip(), re.I)
    if lookup:
        return {"tool": "table", "args": {"columns": city, "where": {year[0]: lookup[1]}}}
    count = re.fullmatch(
        r"wie viele (?:buchungen|zeilen|einträge|datensätze) hat ([^.!?\r\n]+?) (?:im jahr|für) (\d{4})\?"
        r"(?:\s*gib (?:ausschließlich|nur) die zahl aus[.!]?)?",
        question.strip(), re.I)
    if count:
        return {"tool": "aggregate", "args": {
            "operation": "count", "where": {city[0]: count[1].strip(), year[0]: count[2]}}}
    return None


def require_columns(header, names):
    for name in names:
        if header.count(name) != 1:
            raise ValueError(f"Spalte fehlt oder ist mehrdeutig: {name}")


def matching_rows(header, rows, where):
    require_columns(header, where)
    if not all(type(value) in (str, int, float) for value in where.values()):
        raise ValueError("where muss Spaltennamen auf Text oder Zahlen abbilden")
    for row in rows:
        if not any(x is not None and x != "" for x in row):
            continue
        if len(row) != len(header):
            raise ValueError("Zeile und Kopf haben verschieden viele Spalten")
        item = dict(zip(header, row))
        if all(str(item[k]).strip() == str(v) for k, v in where.items()):
            yield row


def amount(value):
    number = Decimal(str(value).strip().replace(",", "."))
    if not number.is_finite():
        raise ValueError("Ungültiger Betrag")
    return number


def aggregate_rows(rows, operation, where, column):
    header, *body = rows
    if operation == "sum" and column:
        require_columns(header, [column])
        index = header.index(column)
        total, count = Decimal(0), 0
        for row in matching_rows(header, body, where):
            total += amount(row[index])
            count += 1
        if not count:
            raise ValueError("Keine passenden Zeilen für die Summe")
        return {"value": str(total), "matched_rows": count}
    if operation == "count" and column is None:
        count = sum(1 for _ in matching_rows(header, body, where))
        return {"value": count, "matched_rows": count}
    raise ValueError("aggregate erwartet operation=count ohne column oder operation=sum mit column")


def rank(rows, group, value, where, count):
    header, *body = rows
    require_columns(header, [group, value])
    totals = defaultdict(Decimal)
    matches = 0
    group_index, value_index = header.index(group), header.index(value)
    for row in matching_rows(header, body, where):
        key = str(row[group_index]).strip()
        if not key:
            raise ValueError("Leere Gruppe")
        totals[key] += amount(row[value_index])
        matches += 1
    if len(totals) < count or not 1 <= count <= 100:
        raise ValueError("Zu wenige Gruppen oder ungültige Ergebnisanzahl")
    ordered = sorted(totals.items(), key=lambda x: (-x[1], x[0]))[:count]
    return {"group": group, "value": value, "order": "sum_desc",
            "columns": list(dict.fromkeys([*where, group, value])), "where": where,
            "matched_rows": matches, "ranking": [[k, str(v)] for k, v in ordered]}
