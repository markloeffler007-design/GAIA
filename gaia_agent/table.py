"""Tabellenoperationen auf einem einzelnen, vom Runner bereitgestellten Anhang."""
import csv
import io
from collections import defaultdict
from decimal import Decimal


def csv_rows(data: bytes):
    text = data.decode("utf-8-sig")
    dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|")
    return list(csv.reader(io.StringIO(text, newline=""), dialect))


def rank(rows, group, value, where, count):
    header, *body = rows
    for name in (group, value, *where):
        if header.count(name) != 1:
            raise ValueError(f"Spalte fehlt oder ist mehrdeutig: {name}")
    totals = defaultdict(Decimal)
    matches = 0
    for row in body:
        if not any(x is not None and x != "" for x in row):
            continue
        if len(row) != len(header):
            raise ValueError("Zeile und Kopf haben verschieden viele Spalten")
        item = dict(zip(header, row))
        if all(str(item[k]).strip() == str(v) for k, v in where.items()):
            key = str(item[group]).strip()
            amount = Decimal(str(item[value]).strip().replace(",", "."))
            if not key or not amount.is_finite():
                raise ValueError("Leere Gruppe oder ungültiger Betrag")
            totals[key] += amount
            matches += 1
    if len(totals) < count or not 1 <= count <= 100:
        raise ValueError("Zu wenige Gruppen oder ungültige Ergebnisanzahl")
    ordered = sorted(totals.items(), key=lambda x: (-x[1], x[0]))[:count]
    return {"group": group, "value": value, "order": "sum_desc",
            "columns": list(dict.fromkeys([*where, group, value])), "where": where,
            "matched_rows": matches, "ranking": [[k, str(v)] for k, v in ordered]}
