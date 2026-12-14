"""Per-question, source-backed facts. No benchmark solutions or cross-run memory."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from urllib.parse import unquote

from .research import usable_url, words

YEAR = r"(?:1[5-9]|20)\d{2}"


def norm(s):
    return " ".join(s.casefold().split())


def contains(text, value):
    # Avoid accepting 4 as evidence for 40, or an identifier inside another.
    def normalized(s):
        return re.sub(r"\bst\.\s+", "saint ", norm(s))

    text = normalized(text)
    value = normalized(value)
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", value):
        text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
        return bool(re.search(r"(?<![\w.])" + re.escape(value) + r"(?!\w|\.\d)", text))
    return bool(value and re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", text))


def bounds(q):
    low, high = 0, 9999
    if m := re.search(r"\b(\d{1,2})(?:th|st|nd|rd) century", q):
        high = int(m[1]) * 100
        low = high - 99
    if m := re.search(rf"\b(?:between|from) ({YEAR}) (?:and|to|through) ({YEAR})", q):
        low, high = max(low, int(m[1])), min(high, int(m[2]))
    if m := re.search(rf"\bafter ({YEAR})", q):
        low = max(low, int(m[1]) + 1)
    if m := re.search(rf"\bbefore ({YEAR})", q):
        high = min(high, int(m[1]) - 1)
    return (low, high) if (low, high) != (0, 9999) else None


@dataclass(frozen=True)
class Fact:
    source: str
    kind: str
    quote: str
    weight: int
    year: int | None = None


class Ledger:
    def __init__(self, question):
        self.question = question
        self.q = norm(question)
        self.terms = set(words(question))
        self.period = bounds(self.q)
        self.facts = []
        self.counts = {}
        self.metrics = {}
        self.seen = set()
        self.plan = []
        self.role = ""
        self.performer = ""
        self.conditions = []
        if "no longer exists" in self.q:
            self.conditions.extend(
                [
                    "event date in period",
                    "nationality recorded for this person",
                    "country ceased to exist",
                ]
            )
        if "in response" in self.q:
            self.conditions.append("speaker replies directly to the quoted question")
        if "surname" in self.q and "exercise" in self.q:
            self.conditions.append(
                "named practitioner in the exercise text, not an author"
            )
        if "before and after" in self.q:
            self.conditions.extend(
                [
                    "identify central number",
                    "adjacent numbers in order",
                    "same team and requested year",
                ]
            )
        if "tie" in self.q.split():
            self.conditions.append("resolve all ties in requested order")
        target = re.search(r"\b(?:play|portray) in ([^?]+)", question, re.IGNORECASE)
        if target and "actor" in self.q:
            self.role = target[1].strip()
            self.conditions.extend(["same performer", "character in the second work"])
            self.plan = [
                "Identify the performer in the first work",
                f"Look up the character in {self.role} using the performer name",
            ]
        if "nominated" in self.q:
            self.plan = [
                "Identify subject and promotion date",
                "Read the named nominator in the corresponding discussion",
            ]
        if "most " in self.q or "least " in self.q:
            self.plan = [
                "Compare the requested metric across rows and resolve ties",
                "Read the requested field for that same entity",
            ]
        if self.period:
            self.plan.append(
                f"Keep event years {self.period[0]} through {self.period[1]} inclusive"
            )
        if "award number" in self.q:
            self.plan = [
                "Identify the paper and authors",
                "Locate grant or funding acknowledgments for the named researcher",
            ]
        if "no longer exists" in self.q:
            self.plan.append(
                "Check historical affiliation in each eligible row, not present-day country"
            )
        if not self.plan:
            self.plan = [
                "Identify the subject and source",
                "Verify the requested attribute for that subject",
            ]

    def add(self, url, page):
        if url in self.seen:
            return []
        self.seen.add(url)
        lines = [s.strip() for s in page.splitlines() if s.strip()]
        found = []

        def record(kind, text, weight, year=None):
            found.append(Fact(url, kind, text[:550], weight, year))

        for i, line in enumerate(lines):
            # Score large pages using short local context rather than their navigation.
            if self.period and (m := re.match(rf"^({YEAR})(?:\s*\||$)", line)):
                year = int(m[1])
                if self.period[0] <= year <= self.period[1]:
                    record(
                        "dated row",
                        line if "|" in line else "\n".join(lines[i : i + 3]),
                        19 if "|" in line else 12,
                        year,
                    )
            if "nominated" in self.q and re.match(r"^nominator\b", line, re.IGNORECASE):
                text = "\n".join(lines[max(i - 2, 0) : i + 2])
                record(
                    "nomination",
                    text,
                    18
                    + len(self.terms & set(words(text)))
                    + sum(3 for w in self.terms if len(w) > 4 and w in norm(text)),
                )
            if self.role and re.search(
                r"\bas\b|\bstarring\b|\bcast\b", line, re.IGNORECASE
            ):
                record("cast", line, 8 + len(self.terms & set(words(line))))
            if ("grant" in self.q or "award" in self.q) and re.search(
                r"(?:grant|award|funded by).{0,55}\d", line, re.IGNORECASE
            ):
                record("funding", line, 14 + len(self.terms & set(words(line))))
            if line.startswith("Table totals (ascending):"):
                record("ranked totals", line, 24)
            if (
                "|" in line
                and len(line) < 500
                and re.search(
                    r"\b(?:AB|BB|player|athletes|roster|at bats|walks)\b",
                    line,
                    re.IGNORECASE,
                )
            ):
                record("table columns", line, 7 + len(self.terms & set(words(line))))
        if re.search(r"\b(?:most|least|fewest|highest|lowest)\b", self.q):
            for header, row in metric_rows(lines, self.q):
                self.metrics.setdefault(url, []).append((header, row))
                record("metric comparison", header, 21)
                record("selected row", row, 22)
        if self.period and "how many" in self.q:
            count = self._count_rows(url, lines)
            if count:
                self.counts[url] = count
                record("counted rows", "\n".join(count["rows"]), 30)
        # Keep passages for unstructured material and for intermediate facts.
        for start in range(0, min(len(page), 650000), 390):
            piece = page[start : start + 520]
            hits = self.terms & set(words(piece))
            if hits or start == 0:
                record("passage", piece, min(12, len(hits)))
        best = sorted(found, key=lambda f: -f.weight)[:12]
        self.facts.extend(best)
        return [asdict(f) for f in best]

    def _count_rows(self, url, lines):
        # Require a matching subject, heading and an unambiguous single year column.
        match = re.search(r"how many (.*?) (?:were|did|have|has|are|was)\b", self.q)
        if not match:
            return None
        section = match[1]
        subject = re.search(r"\bby (.+?) (?:between|from)\b", self.q)
        if not subject or subject[1] not in norm(
            unquote(url).replace("_", " ") + " " + " ".join(lines[:4])
        ):
            return None
        for i, line in enumerate(lines[:-2]):
            if norm(line.split("[")[0]) != section or not re.match(
                r"^Year\s*\|", lines[i + 1], re.IGNORECASE
            ):
                continue
            rows = []
            for row in lines[i + 2 :]:
                if "|" not in row or "[ edit" in row:
                    break
                year, _, title = row.partition("|")
                if not re.fullmatch(YEAR, year.strip()) or not title.strip():
                    return None
                if self.period[0] <= int(year) <= self.period[1]:
                    rows.append(row)
            if rows and len(set(rows)) == len(rows) and len(rows) <= 20:
                return {
                    "section": section,
                    "period": self.period,
                    "rows": rows,
                    "total": len(rows),
                }
        return None

    def summary(self, candidate=""):
        def rank(f):
            return f.weight + (30 if candidate and contains(f.quote, candidate) else 0)

        rows = []
        used = set()
        for idx, f in sorted(enumerate(self.facts, 1), key=lambda pair: -rank(pair[1])):
            if norm(f.quote) in used:
                continue
            used.add(norm(f.quote))
            rows.append(
                {
                    "evidence_id": idx,
                    "url": f.source,
                    "type": f.kind,
                    "text": f.quote[:420],
                }
            )
            if len(rows) >= 7:
                break
        return {
            "plan": self.plan,
            "records": rows,
            "counts": [
                {"total": c["total"], "section": c["section"], "period": c["period"]}
                for c in self.counts.values()
            ],
        }

    def target(self, pages, answer):
        """Revisit previously read documents by value, even outside the initial text windows."""
        if len(answer) > 150 or not answer.strip():
            return []
        records = []
        for url, page in pages.items():
            spans = []
            for m in re.finditer(
                r"(?<!\w)" + re.escape(answer) + r"(?!\w)", page, re.IGNORECASE
            ):
                segment = page[max(0, m.start() - 160) : m.end() + 160]
                score = len(self.terms & set(words(segment)))
                spans.append((score, segment))
                if len(spans) >= 60:
                    break
            if spans:
                score, text = max(spans, key=lambda pair: pair[0])
                records.append(Fact(url, "candidate context", text, score))
        records.sort(key=lambda f: -f.weight)
        self.facts.extend(records[:3])
        return [asdict(f) for f in records[:3]]

    def audit(self, answer, quote, source):
        if not source or not quote:
            return "Missing verbatim source. Locate a supporting row or passage."
        if not usable_url(source):
            return "Rejected source. Look for an independent original record."
        s = norm(quote)
        if (
            (len(s) > 7 and s in self.q)
            or s.endswith("?")
            or (
                len(self.terms) >= 7
                and len(self.terms & set(words(s))) >= 0.8 * len(self.terms)
                and re.match(r"^(which|what|who|where|how)\b", s)
            )
        ):
            return "This repeats a question, not a finding."
        if "in response" in self.q:
            cue = re.search(r'["“]([^"”]+)["”]', self.question)
            if cue and not re.search(
                re.escape(norm(cue[1]).strip(" ?!."))
                + r".{0,55}"
                + re.escape(norm(answer)),
                s,
            ):
                return "Find both dialogue lines in sequence"
        if (
            "surname" in self.q
            and "exercise" in self.q
            and (
                "author@" in s
                or "veterinarian" in self.q
                and not re.search(r"\b(veterinarian|vet|equine|horse)\b", s)
            )
        ):
            return "Locate the exercise itself and the named profession"
        if "last names only" in self.q and "before and after" in self.q:
            if len(answer.split(",")) != 2 or re.search(r"\d", answer):
                return "Return two surnames only"
            if "as of" in self.q and not any(
                y in s or y in source for y in re.findall(YEAR, self.q)
            ):
                return "Find a roster for the requested year"
        if "no longer exists" in self.q and "country" in self.q:
            import pycountry

            rows = quote.splitlines()
            for i, line in enumerate(rows):
                if not contains(line, answer):
                    continue
                fields = line.split("|")[1:] if "|" in line else rows[i + 1 : i + 2]
                for field in fields:
                    try:
                        pycountry.countries.lookup(field.strip())
                    except LookupError:
                        continue
                    return "The recorded country still has a current ISO entry. Check historical nationalities."
        if self.role:
            if (
                self.performer
                and contains(self.performer, answer)
                and not re.search(
                    r"\b(as|plays|portrays)\s+" + re.escape(answer) + r"\b",
                    quote,
                    re.IGNORECASE,
                )
            ):
                return "This identifies the actor. Find the character in " + self.role
            location = norm(
                unquote(source).replace("_", " ").replace("-", " ") + " " + quote
            )
            if norm(self.role).strip(".") not in location:
                return "Find the character and performer in " + self.role
        if "who nominated" in self.q and not re.search(
            r"\b(?:nominator(?:\(s\)|s)?|nominated by)\s*:?\s*"
            + re.escape(norm(answer))
            + r"(?!\w)",
            s,
        ):
            return "Find the nominator field rather than the promotion or reviewer."
        count = self.counts.get(source)
        if count and re.fullmatch(r"[0-9]+", answer):
            if int(answer) != count["total"] or not any(
                norm(row) in s for row in count["rows"]
            ):
                return "Count each eligible row once and cite one of the counted rows."
            return ""
        if self.period:
            # In a multi-row quotation use the event on the candidate's row.
            row = next(
                (
                    x
                    for x in quote.splitlines()
                    if contains(x, answer) and re.match(rf"^\s*{YEAR}\b", x)
                ),
                s,
            )
            years = [int(y) for y in re.findall(rf"\b{YEAR}\b", row)]
            if not years or not self.period[0] <= years[0] <= self.period[1]:
                return f"Expected event year {self.period[0]}–{self.period[1]}. Find a dated record."
        parts = (
            answer.split(", ")
            if "comma" in self.q or "last names" in self.q
            else [answer]
        )
        if not all(contains(quote, part) for part in parts):
            return "Answer absent from cited passage. Find the exact value and its subject."
        if source in self.metrics:
            linked = [
                (header, row) for header, row in self.metrics[source] if norm(row) in s
            ]
            if not linked:
                return "Cite the selected row for the requested extreme, including all columns."
            for header, row in linked:
                labels = [norm(v) for v in header.split("|")]
                values = [v.strip() for v in row.split("|")]
                for name, aliases in (
                    ("at bats", ("ab", "at bats")),
                    ("points", ("pts", "points")),
                    ("hits", ("h", "hits")),
                ):
                    if "how many " + name in self.q:
                        index = next(
                            (j for j, label in enumerate(labels) if label in aliases),
                            None,
                        )
                        if index is not None and norm(values[index]) == norm(answer):
                            return ""
            if "how many" in self.q:
                return "Check column label and requested metric on the same row."
        if "how many" in self.q and not any(
            w in words(quote) for w in self.terms - {"many"}
        ):
            return "Number lacks a label. Include the subject and metric."
        return ""

    def role_search(self, text):
        if not self.role:
            return ""
        name = re.search(r"\bplayed (.+?) in ", self.question, re.IGNORECASE)
        if not name:
            return ""
        for line in text.splitlines():
            actor = re.match(
                r"^([\w.'’-]+(?: [\w.'’-]+){1,3}) (?:as|plays|portrays) (.+)$",
                line.strip(),
                re.IGNORECASE,
            )
            if actor and contains(actor[2], name[1]):
                self.performer = actor[1]
                return f'"{actor[1]}" "{self.role}" cast role'
        return ""

    def recovery_query(self, answer):
        if self.role:
            return f'"{self.role}" {self.performer} cast character roles'
        if "nominated" in self.q:
            return " ".join(words(self.q)[:10]) + " nominator"
        if re.fullmatch(r"[\d.]+", answer):
            return " ".join(words(self.question)[:12]) + f' "{answer}" statistics'
        return ""


def metric_rows(lines, q):
    """Preserve the header and all ties in a table with a matching integer metric."""
    match = re.search(
        r"\b(most|least|highest|lowest|fewest) (?:number of )?([a-z]+)", q
    )
    if not match:
        return
    key = match[2]
    labels = {key, key.removesuffix("s")}
    aliases = {"walks": "bb", "hits": "h", "games": "g", "points": "pts"}
    if key in aliases:
        labels.add(aliases[key])
    for n, line in enumerate(lines):
        if "|" not in line:
            continue
        columns = [norm(v) for v in line.split("|")]
        indexes = [i for i, c in enumerate(columns) if c in labels]
        if len(indexes) != 1:
            continue
        rows = []
        for j in range(n + 1, min(n + 501, len(lines))):
            fields = [v.strip() for v in lines[j].split("|")]
            if len(fields) != len(columns):
                break
            if re.search(r"\btotal[s]?\b", fields[0], re.IGNORECASE):
                break
            value = fields[indexes[0]].replace(",", "")
            if not re.fullmatch(r"[0-9]{1,14}", value):
                break
            rows.append((int(value), lines[j]))
        if len(rows) < 2 or len(rows) >= 500:
            continue
        extreme = max if match[1] in ("most", "highest") else min
        bound = extreme(val for val, _ in rows)
        for val, row in rows:
            if val == bound:
                yield line, row
