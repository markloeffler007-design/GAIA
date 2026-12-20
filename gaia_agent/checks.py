"""Condition checks in code. A model approval never replaces a failed check.

Each check returns a status per condition: supported (with fact ID, position and
the original span), open (evidence missing) or contradicted (evidence points
elsewhere). Open checks name the smallest missing fact as the next step.
"""

import json
import re
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from typing import Literal

from pydantic import Field

from webagent.agent import Schema

from .phrases import full_form, spoken_items, strip_measure
from .spans import body_units, boilerplate, entries, is_metadata, locate, norm, spoken_numbers, tables, terms, tokens, units
from .tables import code_for, defunct_rows, leader, number, rank, scope_terms, scope_years

PRIMARY_EXEMPT = {"calculate", "sheet_total", "python_run", "operation_table", "reverse_text",
                  "row_count", "question", "transcribe_file", "board_fen", "chess_best_move"}
# Sources whose text is rendered prose or tables. Tool outputs are JSON and are
# checked by their own validators.
PROSE = {"open_source", "wiki_revision", "table_find", "pdf_find"}
# Place-name abbreviations only. "St." for Street is ambiguous and not expanded.
ABBREVIATIONS = {"saint": "st", "mount": "mt", "fort": "ft", "saints": "sts"}
ROLE_WORDS = {
    "veterinarian": ["veterinarian", "veterinary", "vet", "horse doctor", "animal doctor", "farrier"],
    "doctor": ["doctor", "physician", "surgeon", "medic"],
    "physician": ["physician", "doctor", "medic"],
    "lawyer": ["lawyer", "attorney", "solicitor", "barrister", "counsel"],
    "teacher": ["teacher", "instructor", "professor", "tutor"],
    "scientist": ["scientist", "researcher", "chemist", "physicist", "biologist"],
    "chemist": ["chemist", "pharmacist", "apothecary"],
    "farmer": ["farmer", "rancher", "grower"],
    "writer": ["writer", "author", "novelist", "poet"],
    "painter": ["painter", "artist"],
    "engineer": ["engineer"],
    "priest": ["priest", "cleric", "vicar", "pastor", "minister"],
}
CONNECT = r"(?:\(s\))?[\s:()\[\]\-–,]*(?:by\s+)?(?:(?:the|user|editor|was|is|were)\s+)*"


class ConditionCheck(Schema):
    condition: str = Field(max_length=200)
    status: Literal["supported", "open", "contradicted"]
    fact_id: int
    quote: str = Field(max_length=300)


@dataclass
class Check:
    condition: str
    status: str
    fact_id: int | None = None
    position: int | None = None
    quote: str = ""
    reason: str = ""
    next_step: str = ""
    source: str = "code"
    action: dict | None = None
    repair: str = ""
    # Machine-readable failure: MISSING_CITATION, MISATTRIBUTED_QUOTE, WRONG_ENTITY_TYPE,
    # WRONG_AGGREGATION, WRONG_ROLE, CONTRADICTION, MISSING_INFORMATION or FORMAT_ERROR. Control flow reads these fields,
    # never the English reason text.
    code: str = ""
    required: list | None = None  # fact IDs that must be cited together (MISSING_CITATION)
    relation: str = ""  # the relation the check is about, e.g. "X played Y in Z"
    value: str = ""  # an established partial value (selected row, person, entity)
    value_type: str = ""  # person, entity, row_value ...

    def __post_init__(self):
        if not self.code and self.status == "contradicted":
            self.code = "CONTRADICTION"
        elif not self.code and self.status == "open":
            self.code = "MISSING_INFORMATION"

    def as_dict(self):
        return {k: v for k, v in asdict(self).items() if v not in ("", None)}


def primary(facts):
    return [f for f in facts if f.get("source") != "web_search" and f.get("text", "").strip()]


def same_number(a, b):
    try:
        return Decimal(a) == Decimal(b)
    except (InvalidOperation, ValueError):
        return False


NUMBER = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"


def numeric_value(text):
    """The value of a quote or answer that is one bare number ("3", "-2.5", "0"), else None."""
    m = re.fullmatch(r"\s*[\"'\u201c\u201d]?\s*(" + NUMBER + r")\s*[\"'\u201c\u201d]?\s*", str(text))
    return m[1] if m else None


def program_output(f):
    """The final printed number of a successful, reproducible program run, else None.

    Only the last non-empty output line counts: a number printed earlier (progress, debug
    output, an error text) is never the final output.
    """
    if f.get("source") != "python_run" or not f.get("deterministic"):
        return None
    lines = [line.strip() for line in str(f.get("stdout", "")).splitlines() if line.strip()]
    numbers = re.findall(r"(?<![\w.])" + NUMBER + r"(?![\w]|\.\d)", lines[-1]) if lines else []
    return numbers[-1] if numbers else None


def structured_values(f):
    """Values a fact holds as deterministic data: a final program output or a checked row count."""
    out = []
    value = program_output(f)
    if value is not None:
        out.append(value)
    counted = f.get("row_count")
    if isinstance(counted, dict) and isinstance(counted.get("count"), int) \
            and counted["count"] == len(counted.get("rows") or []):
        out.append(str(counted["count"]))
    return out


def structured_quote(quote, f, answer=""):
    """A bare-number quote is backed by the fact's own structured value (never by any
    occurrence in its text); with a numeric answer, the value must also be the answer."""
    value = numeric_value(quote)
    if value is None or not f:
        return False
    if numeric_value(answer) is not None and not same_number(value, numeric_value(answer)):
        return False
    return any(same_number(value, v) for v in structured_values(f))


MONTH_NAMES = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|" \
              r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?"


def numeric_noise(value, text):
    """True if every digit occurrence of value in text is an outline number, a page number or a
    day of a date: such numbers never prove a counted or computed answer."""
    hits = [m for m in re.finditer(r"(?<![\w.,])" + re.escape(value) + r"(?![\w]|[.,]\d)", text)]
    if not hits:
        return False
    outline = re.fullmatch(r"\s*" + re.escape(value) + r"(?:\.\d+)*\.?\s+[^\d|.!?]{1,60}", text)

    def noise(m):
        before, after = text[:m.start()], text[m.end():]
        if outline and m.start() == len(text) - len(text.lstrip()):
            return True
        if re.search(r"\b(?:p|pp|page|pages|s)\.?\s*$", before, re.I):
            return True
        return bool(re.match(r"\s*(?:st|nd|rd|th)?\s+" + MONTH_NAMES + r"\b", after, re.I)
                    or re.search(r"\b" + MONTH_NAMES + r"\s+$", before, re.I))

    return all(noise(m) for m in hits)


def variants(answer):
    """Answer phrasings with documented abbreviations, e.g. Saint <-> St. Never global."""
    words = tokens(answer)
    out = [words]
    swapped = [ABBREVIATIONS.get(w, w) for w in words]
    if swapped != words:
        out.append(swapped)
    back = {v: k for k, v in ABBREVIATIONS.items()}
    reverse = [back.get(w, w) for w in words]
    if reverse != words:
        out.append(reverse)
    return out


def phrase_in(answer, text):
    """All answer tokens occur in text; multi-word variants must be contiguous.

    Numbers match by value ("47750.00" == "47750"). Spelled numbers count as digits.
    """
    have = tokens(spoken_numbers(text))
    if not have:
        return False
    joined = " " + " ".join(have) + " "
    numbers = [t for t in have if t[0].isdigit()]
    # "4,321" in the source is the number 4321 (unambiguous groups of three digits only).
    numbers += [m.replace(",", "") for m in re.findall(r"(?<![\d.,])\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\d,])", text)]
    for words in variants(answer):
        if not words:
            continue
        ok = True
        for w in words:
            if w[0].isdigit():
                if f" {w} " not in joined and not any(same_number(w, n) for n in numbers):
                    ok = False
                    break
            elif f" {w} " not in joined:
                ok = False
                break
        if not ok:
            continue
        if len(words) > 1 and words != tokens(answer) and " " + " ".join(words) + " " not in joined:
            # An abbreviation is accepted only in place, followed by the same words.
            continue
        return True
    return False


def answer_items(question, answer, p):
    """Comma-separated answers are lists; each item needs its own span."""
    items = [x.strip() for x in re.split(r",\s+|;\s*", answer) if x.strip()]
    return items if len(items) > 1 else [answer]


def answer_link(question, answer, cited, p):
    """Each answer item must sit in one sentence or table row of a cited source."""
    texts = [f for f in primary(cited) if f["source"] in PROSE]
    if not texts or any(f["source"] in PRIMARY_EXEMPT or f.get("row_count") for f in primary(cited)):
        return []
    out = []
    # A counted or computed number needs a statement of it, not an outline, page or date number.
    computed = bool(re.search(r"\bhow many\b|\bnumber of\b", question, re.I))
    for item in answer_items(question, answer, p):
        found = None
        metadata_only = None
        value = numeric_value(item) if computed else None
        for f in texts:
            for u in units(f["text"]):
                if phrase_in(item, u.text):
                    if value is not None and (u.kind == "heading" or numeric_noise(value, u.text)
                                              or (u.kind == "sentence" and not re.search(r"[^\W\d_]", u.text))):
                        continue
                    if u.kind == "sentence" and is_metadata(u.text):
                        metadata_only = metadata_only or (f, u)
                        continue
                    found = (f, u)
                    break
            if found:
                break
        if found:
            f, u = found
            out.append(Check(f"'{item}' stands in one sentence or row", "supported", f["id"], u.start,
                             u.text[:240]))
        elif metadata_only:
            f, u = metadata_only
            out.append(Check(f"'{item}' stands in one sentence or row", "contradicted", f["id"], u.start,
                             u.text[:160], "the value occurs only in page metadata, navigation or a byline",
                             "find the value in the body text"))
        else:
            out.append(Check(f"'{item}' stands in one sentence or row", "open",
                             reason="answer words are scattered or absent; no single sentence or row holds them",
                             next_step=f"find one sentence or table row that states {item!r} with the asked relation"))
    return out


def _gap_ok(gap, other_role):
    return len(gap) <= 40 and re.fullmatch(CONNECT, gap, re.I) and not other_role.search(gap)


def role_binding(text, answer, stem):
    """Positions where the answer is the agent of the role inside one line."""
    role = re.compile(r"\b" + re.escape(stem) + r"\w*", re.I)
    other = re.compile(r"\b\w+(?:ed|ing)\b", re.I)
    out = []
    for u in units(text):
        line = u.text
        for r in role.finditer(line):
            after = line[r.end():]
            m = re.match(r"(" + CONNECT + r")(.{0,80})", after, re.I)
            if m and _gap_ok(m[1], other) and phrase_in(answer, " ".join(m[2].split()[:4])) \
                    and norm(m[2]).startswith(tokens(answer)[0][:3]):
                out.append(u)
                break
            before = line[: r.start()]
            if phrase_in(answer, before[-60:]):
                tail = before[-60:]
                last = tokens(answer)[-1]
                cut = norm(tail).rfind(last)
                gap = norm(tail)[cut + len(last):] if cut >= 0 else tail
                if len(gap) <= 30 and not re.search(r"\b(?:by|via)\b", gap) and not other.search(gap):
                    out.append(u)
                    break
    return out


def agent_names(text, stem):
    names = []
    # The role word may start a line ("Nominator(s): X"): its case is free, the name's is not.
    for m in re.finditer(r"\b(?i:" + re.escape(stem) + r")\w*((?i:" + CONNECT + r"))([A-Z][\w.'’-]+(?:\s+[A-Z][\w.'’-]+){0,2})", text):
        if len(m[1]) <= 40:
            names.append(m[2])
    return names


def agent_candidates(facts, p):
    """Agents of the asked action ('Nominator(s): X', 'nominated by X') inside entries about the
    topic, grouped by normalized name. Lines naming another action (promoted by) never count."""
    out = {}
    for f in primary(facts):
        text = f["text"]
        for a, b in entries(text):
            block = text[a:b]
            if not p["topic"] or not topic_in(block, p["topic"]):
                continue
            heading = block.split("\n", 1)[0].lstrip("# ").strip()
            for name in agent_names(block, p["verb"]):
                if not role_binding(block, name, p["verb"]):
                    continue
                out.setdefault(norm(name), []).append(dict(name=name, fact_id=f["id"], heading=heading))
    return out


def topic_in(block, topic):
    have = terms(block)
    return not topic or any(t in have or t + "s" in have for t in topic)


MONTHS = "january february march april may june july august september october november december".split()


def asked_period(question):
    """'November 2016' or '2016' from the question, as lowercase words."""
    m = re.search(r"\b(" + "|".join(MONTHS) + r")\s+(1[5-9]\d\d|20\d\d)\b", question, re.I)
    if m:
        return [m[1].lower(), m[2]]
    m = re.search(r"\b(1[5-9]\d\d|20\d\d)\b", question)
    return [m[1]] if m else []


def page_link(f, subject):
    """A link of the opened page to the row's subject, else the same site's page of that title."""
    for link in f.get("links") or []:
        if norm(link.get("title", "")) == norm(subject) or norm(subject) in norm(link.get("url", "").replace("_", " ")):
            return link["url"]
    url = f.get("url") or f.get("arguments", {}).get("url", "")
    m = re.match(r"(https://[a-z]{2,3}\.wikipedia\.org)/wiki/", url)
    return f"{m[1]}/wiki/{subject.replace(' ', '_')}" if m and subject else ""


def about(row, topic, f, cited):
    """The row's subject concerns the topic: in the row, or in one entry of another cited source."""
    if topic_in(" ".join(row), topic):
        return True
    subject = norm(row[0])
    if len(subject) < 3:
        return False
    for g in primary(cited):
        if g is f:
            continue
        if subject in norm(str(g.get("url", "")).replace("_", " ")) and topic_in(g["text"][:3000], topic):
            return True
        for a, b in entries(g["text"]):
            block = g["text"][a:b]
            if subject in norm(block[:400]) and topic_in(block, topic):
                return True
    return False


def table_role(f, answer, stem, topic, period, cited):
    """The answer in a table cell whose column header names the role.

    The header gives the role of every cell in its column. The row's subject
    (first cell) must be the topic, shown in the row or in another cited source
    about the same subject, and the table's section must carry the asked period.
    A date in another column (e.g. a main page date) is not the asked period.
    """
    role = re.compile(r"\b" + re.escape(stem), re.I)
    for t in tables(f["text"]):
        cols = [j for j, h in enumerate(t["header"]) if role.search(h)]
        if not cols:
            continue
        for row, pos in zip(t["rows"], t["positions"]):
            j = cols[0]
            if j >= len(row) or not phrase_in(answer, row[j]):
                continue
            subject = row[0]
            path = (f"{t['heading'] or 'table'} > {t['header'][j]} > row '{subject}'")[:200]
            quote = "| " + " | ".join(t["header"]) + " |\n| " + " | ".join(row) + " |"
            heading = norm(t["heading"] + " " + str(f.get("url", "")).replace("_", " "))
            if period and not all(w in heading.split() for w in period):
                return Check("the row lies in the asked period", "open", f["id"], pos, quote[:300],
                             f"the section '{t['heading']}' does not give {' '.join(period)}; another date "
                             "column is not the asked event", f"open the list section for {' '.join(period)}")
            if about(row, topic, f, cited):
                return Check(path, "supported", f["id"], pos, quote[:300])
            other = [r for r in t["rows"] if r is not row and j < len(r) and about(r, topic, f, cited)]
            if other:
                return Check(path, "contradicted", f["id"], pos, quote[:300],
                             f"the row about {', '.join(topic)} is '{other[0][0]}', {t['header'][j]} {other[0][j]}",
                             f"answer from the row of '{other[0][0]}'")
            url = page_link(f, subject)
            return Check(path, "open", f["id"], pos, quote[:300],
                         f"the row's subject '{subject}' is not shown to be about {', '.join(topic)}",
                         f"open '{subject}' and confirm that it is about {', '.join(topic)}",
                         action={"tool": "open_source", "arguments": {"url": url}} if url else None)
    return None


def table_hint(cited, stem, topic):
    """Role-column cells of rows that concern the topic."""
    role = re.compile(r"\b" + re.escape(stem), re.I)
    out = []
    for f in primary(cited):
        for t in tables(f["text"]):
            cols = [j for j, h in enumerate(t["header"]) if role.search(h)]
            out += [r[cols[0]] for r in t["rows"] if cols and cols[0] < len(r) and topic_in(" ".join(r), topic)]
    return out


def check_agent(p, answer, cited, question="", opened=()):
    stem, topic = p["verb"], p["topic"]
    condition = f"answer is who {stem}ed the item, in the same entry as the topic"
    period = asked_period(question)
    tabled = [c for f in primary(cited) if (c := table_role(f, answer, stem, topic, period, cited))]
    if tabled:
        best = min(tabled, key=lambda c: c.status != "supported")
        if best.status in ("supported", "contradicted"):
            return best
    seen_other = None
    for f in primary(cited):
        text = f["text"]
        for a, b in entries(text):
            block = text[a:b]
            if not phrase_in(answer, block):
                continue
            bound = role_binding(block, answer, stem)
            if not bound:
                for u in units(block):
                    if phrase_in(answer, u.text):
                        seen_other = (f, a + u.start, u.text)
                        break
                continue
            u = bound[0]
            heading = block.split("\n", 1)[0].lstrip("# ").strip()
            linked = topic_in(block, topic) or any(
                g is not f and heading and norm(heading) in norm(g["text"]) and topic_in(g["text"], topic)
                for g in primary(cited)
            )
            if linked:
                return Check(condition, "supported", f["id"], a + u.start, u.text[:240])
            return Check(condition, "open", f["id"], a + u.start, u.text[:200],
                         f"the entry does not show that it concerns {', '.join(topic)}",
                         f"confirm that '{heading[:80]}' is about {', '.join(topic)} or find the matching entry")
    if tabled:
        return tabled[0]
    if seen_other:
        f, pos, line = seen_other
        hint = table_hint(cited, stem, topic)
        cited_ids = {g["id"] for g in cited}
        # The hint may come from any opened fact of the task: the right agent is often already read.
        for g in primary(cited) + [g for g in primary(opened) if g["id"] not in cited_ids]:
            for a, b in entries(g["text"]):
                if topic_in(g["text"][a:b], topic):
                    hint += agent_names(g["text"][a:b], stem)
        return Check(condition, "contradicted", f["id"], pos, line[:200],
                     f"the answer is not linked to '{stem}' in its line (another role is named)",
                     ("entries about the topic name: " + ", ".join(dict.fromkeys(hint))[:200]) if hint
                     else f"find the entry that states who {stem}ed it")
    return Check(condition, "open", reason=f"no cited entry links the answer to '{stem}'",
                 next_step=f"open the record that lists who {stem}ed the item")


def role_terms(role):
    words = role.split()
    head = words[-1]
    names = list(ROLE_WORDS.get(head, [head]))
    if head.endswith("s"):
        names.append(head[:-1])
    return names


NAME = r"[A-ZÀ-Þ][\w'’-]+(?:[ \t]+(?:[A-ZÀ-Þ][\w'’-]+|d[aeiou]s?|de la|van|von|le|la)){0,3}"
NOT_NAME = {"the", "a", "an", "in", "on", "at", "he", "she", "they", "it", "his", "her", "this", "that",
            "around", "about", "after", "before", "when", "problem", "exercise", "question", "chapter"}
NEGATION = re.compile(r"\b(?:not|never|no longer|neither|nor|no|isn't|wasn't|weren't|aren't|without)\b", re.I)


def _role_relations(role_alt):
    """Explicit relations between a role phrase and a name. Only the role and the function words
    match case-insensitively; a name must be capitalized in the source."""
    r = r"(?P<role>(?i:" + role_alt + r")(?i:s)?)"
    art = r"(?i:the|a|an)"
    return [
        # "a horse doctor in northern Spain named Ortega", "the vet called Ines Moor"
        re.compile(r"\b" + r + r"\b[^.;:!?\n]{0,48}?\b(?i:named|called|by the name of)\s+(?P<name>" + NAME + ")"),
        # "the harbor pilot, Ferris Quade, ..." / "the horse doctor Ortega"
        re.compile(r"\b" + art + r"\s+(?:[a-z-]+\s+){0,2}" + r + r"\b,?\s+(?P<name>" + NAME + ")"),
        # "Ortega, a horse doctor from Leon"
        re.compile(r"(?P<name>" + NAME + r"),\s+" + art + r"\s+(?:[a-z-]+\s+){0,3}" + r + r"\b"),
        # "Ortega was a horse doctor", "Ortega worked as a veterinarian"
        re.compile(r"(?P<name>" + NAME + r")\s+(?:was|is|became|worked as|served as)\s+" + art + r"\s+"
                   r"(?:[a-z-]+\s+){0,3}" + r + r"\b"),
    ]


def role_candidates(facts, role):
    """Structured candidates: an explicit role relation in a body sentence of opened text.

    Each candidate carries the fact ID, the sentence position, the role phrase found and the
    name span (absolute positions in the fact text). Metadata, licence lines, navigation and
    author fields are left out; a negated role ("was not a vet") is no candidate.
    """
    names = role_terms(role)
    alt = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
    relations = _role_relations(alt)
    out = []
    for f in primary(facts):
        text = f["text"]
        for u in body_units(text):
            seen = set()
            for rx in relations:
                for m in rx.finditer(u.text):
                    name = m["name"].strip()
                    if norm(name.split()[0]) in NOT_NAME:
                        continue
                    words = name.split()
                    while words and norm(words[-1]) in NOT_NAME | {"and", "or"}:
                        words.pop()
                    name = " ".join(words)
                    if not name or norm(name) in {norm(n) for n in names}:
                        continue
                    lo = min(m.start("role"), m.start("name"))
                    before = u.text[max(0, lo - 24):m.start("role")]
                    between = u.text[min(m.end("role"), m.end("name")):max(m.start("role"), m.start("name"))]
                    if NEGATION.search(before) or NEGATION.search(between):
                        continue
                    key = norm(name)
                    if key in seen:
                        continue
                    seen.add(key)
                    start = u.start + m.start("name")
                    out.append(dict(fact_id=f["id"], position=u.start, role=m["role"].lower(), name=name,
                                    name_start=start, name_end=start + len(name), sentence=u.text[:240]))
    return out


def name_field(question, name):
    """The requested part of a person's name (surname, first name or the full name)."""
    words = name.split()
    if re.search(r"\b(?:surname|last name|family name)\b", question, re.I):
        return words[-1]
    if re.search(r"\b(?:first name|given name)\b", question, re.I):
        return words[0]
    return name


NAME_TITLES = {"dr", "mr", "mrs", "ms", "prof", "sir", "dame", "rev", "lord", "lady"}


def requested_name(question, answer):
    """The name part an explicit format asks for ("Give only the first name"), taken from the
    verified full name. Anything that does not look like one personal name stays unchanged:
    lists, numbers, lowercase particles, both parts or the full name asked."""
    first = re.search(r"\b(?:first|given) name\b", question, re.I)
    last = re.search(r"\b(?:surname|last name|family name)\b", question, re.I)
    if bool(first) == bool(last) or re.search(r"\bfull name\b", question, re.I):
        return answer
    if re.search(r"[,;\d]", answer):
        return answer
    words = answer.split()
    while len(words) > 1 and words[0].rstrip(".").lower() in NAME_TITLES:
        words = words[1:]
    if not 2 <= len(words) <= 4 or not all(w[:1].isupper() for w in words):
        return answer
    return name_field(question, " ".join(words))


def distinct_people(cands):
    return list(dict.fromkeys(tokens(c["name"])[-1] for c in cands if tokens(c["name"])))


def check_role_noun(p, answer, cited):
    names = role_terms(p["role"])
    pattern = re.compile(r"\b(?:" + "|".join(re.escape(n) for n in names) + r")s?\b", re.I)
    condition = f"a body sentence links the answer to the role '{p['role']}'"
    cands = role_candidates(cited, p["role"])
    people = distinct_people(cands)
    mine = [c for c in cands if phrase_in(answer, c["name"])]
    if mine and len(people) == 1:
        c = mine[0]
        return Check(condition, "supported", c["fact_id"], c["position"], c["sentence"], value=c["name"],
                     relation=f"{c['name']} is a {c['role']}")
    if mine:
        return Check(condition, "open", mine[0]["fact_id"], mine[0]["position"], mine[0]["sentence"][:200],
                     f"several people are named as {p['role']}: " + ", ".join(people)[:120],
                     "read the surrounding sentences to tell which person the question means")
    in_metadata = None
    in_body = None
    for f in primary(cited):
        for u in units(f["text"]):
            if not phrase_in(answer, u.text):
                continue
            if boilerplate(u.text):
                in_metadata = in_metadata or (f, u)
                continue
            role = pattern.search(u.text)
            if role and not cands:
                a = norm(u.text).find(tokens(answer)[-1])
                lo, hi = sorted((a, role.start()))
                negated = NEGATION.search(norm(u.text)[max(0, lo - 24):hi])
                if (a < 0 or abs(a - role.start()) <= 90) and not negated:
                    return Check(condition, "supported", f["id"], u.start, u.text[:240])
            in_body = in_body or (f, u)
    if len(people) == 1:
        c = cands[0]
        # The evidence names the person: a concrete repair from opened text, no new research.
        step = f"answer {c['name']} (fact {c['fact_id']}): {c['sentence'][:160]}"
        status = "contradicted" if (in_body or in_metadata) else "open"
        return Check(condition, status, c["fact_id"], c["position"], c["sentence"][:200],
                     f"the sentence with the role names {c['name']}", step, value=c["name"],
                     required=[c["fact_id"]], relation=f"{c['name']} is a {c['role']}")
    hint = []
    for f in primary(cited):
        for u in units(f["text"]):
            if pattern.search(u.text) and not boilerplate(u.text):
                hint.append(u.text[:160])
    step = ("sentences with the role: " + " | ".join(hint[:2])) if hint else \
        f"find the sentence that names the {p['role']}"
    if in_metadata and not in_body:
        f, u = in_metadata
        return Check(condition, "contradicted", f["id"], u.start, u.text[:160],
                     "the name occurs only in metadata, navigation or a byline", step)
    if in_body:
        f, u = in_body
        return Check(condition, "open", f["id"], u.start, u.text[:160],
                     f"no sentence connects the name with '{p['role']}'", step)
    return Check(condition, "open", reason="the answer is not in the cited text", next_step=step)


def intermediates(facts, role, with_ids=False):
    """Names linked to a role as 'Name as Role' or 'Role ... played by Name'."""
    found = {}
    r = re.escape(role.strip())
    for f in primary(facts):
        text = f["text"]
        for m in re.finditer(r"([A-ZÀ-Þ][\w'’.-]+(?:[ \t]+[A-ZÀ-Þ][\w'’.-]+){0,3})[ \t]+(?:as|plays|played|portrays|portrayed)\s+[^\n|]{0,40}?\b" + r + r"\b", text):
            found.setdefault(m[1], f["id"])
        for m in re.finditer(r"\b" + r + r"\b[^\n|]{0,40}?\b(?:played|portrayed|voiced) by\s+([A-ZÀ-Þ][\w'’.-]+(?:[ \t]+[A-ZÀ-Þ][\w'’.-]+){0,3})", text):
            found.setdefault(m[1], f["id"])
    return list(found.items()) if with_ids else list(found)


def page_head(f):
    from urllib.parse import unquote

    url = str(f.get("url") or f.get("arguments", {}).get("url", ""))
    slug = unquote(url.rstrip("/").rsplit("/", 1)[-1]).replace("_", " ")
    return slug + " " + f["text"].lstrip().split("\n", 1)[0][:150]


def work_terms(f, person):
    """Title words of the page that established the intermediate, without the person's name."""
    return terms(page_head(f)) - set(tokens(person)) - {"wikipedia", "series", "film", "television", "cast"}


def same_person(full, name, facts, source_fact):
    """'same', 'variant' (a short form shown with the same work), or '' (unverified).

    A shared surname alone is not enough: the other form must occur in one unit
    together with the source work's title, or both forms must occur together.
    """
    a, b = tokens(full), tokens(name)
    if a == b:
        return "same"
    if not a or not b or a[-1] != b[-1] or len(b) < 2:
        return ""
    work = work_terms(source_fact, full) if source_fact else set()
    for f in facts:
        if not f.get("text"):
            continue
        for u in units(f["text"]):
            if not phrase_in(name, u.text):
                continue
            if phrase_in(full, u.text) or (len(work) >= 2 and len(work & terms(u.text)) >= 2):
                return "variant"
        for link in f.get("links") or []:
            if phrase_in(name, link.get("title", "")) and phrase_in(full, link.get("url", "").replace("_", " ")):
                return "variant"
    return ""


def names_with_surname(text, surname):
    """Capitalized name sequences in text whose last word folds to surname."""
    out = []
    for m in re.finditer(r"[A-ZÀ-Þ][\w'’.-]+(?:[ \t]+[A-ZÀ-Þ][\w'’.-]+)+", text):
        words = m[0].split()
        for k in range(1, len(words)):
            if tokens(words[k]) == [surname]:
                out.append(" ".join(words[k - 1:k + 1]))
    return list(dict.fromkeys(out))


def filmography_role(p, facts):
    """Propose a unique dated credit on the identified actor's own page."""
    people = intermediates(facts, p["role"], with_ids=True)
    if len(people) != 1:
        return None
    person, cast_id = people[0]
    cast = next(f for f in facts if f["id"] == cast_id)
    source = re.sub(r"^(?:the )?\S+-language version of ", "", p["source"], flags=re.I)
    if not phrase_in(source, page_head(cast) + "\n" + cast["text"]):
        return None
    credit = re.compile(
        r"\s*\d{4}(?:\s*[-–—−]\s*\d{4})?\s*:\s*(?i:" + re.escape(p["target"]) +
        r")\s+[-–—−]\s+(?:as\s+)?(" + NAME + r")(?:,\s+[a-z].*)?\s*"
    )
    roles = {}
    for f in facts:
        if f["id"] == cast_id or not phrase_in(person, page_head(f)):
            continue
        for line in f["text"].splitlines():
            match = credit.fullmatch(line)
            if match:
                roles.setdefault(norm(match[1]), (match[1], f))
    if len(roles) != 1:
        return None
    role, film = next(iter(roles.values()))
    if check_chain(p, role, [cast, film], facts).status == "supported":
        return dict(answer=role, citations=[cast_id, film["id"]], method="filmography_role")


def check_chain(p, answer, cited, facts):
    condition = f"answer is the role in {p['target']}, reached through the {p['intermediate']}"
    people = intermediates(facts, p["role"], with_ids=True)
    by_id = {f["id"]: f for f in facts}
    for person, _ in people:
        if set(tokens(answer)) <= set(tokens(person)):
            return Check(condition, "contradicted", reason=f"'{answer}' is the {p['intermediate']} ({person}), the intermediate step",
                         next_step=f"find the role that {person} played in {p['target']}",
                         action=search_action(f'"{person}" {p["target"]}', f"{person} {p['target']}"))
    if not people:
        return Check(condition, "open", reason=f"the {p['intermediate']} who played {p['role']} is not established",
                     next_step=f"find the {p['intermediate']} who played {p['role']} in {p['source']}",
                     action=search_action(f"{p['source']} {p['role']} cast", p["source"]))
    target = norm(p["target"]).strip(" .")
    cited_ids = {f["id"] for f in cited}
    unverified = None
    for f in primary(cited):
        head = norm(page_head(f))
        for a, b in entries(f["text"]):
            block = f["text"][a:b]
            section = norm(block.split("\n", 1)[0])
            for u in units(block):
                if not phrase_in(answer, u.text):
                    continue
                line = norm(u.text)
                # The title may come from the page or section the line belongs to.
                in_target = target in line or target in head or target in section
                if not in_target:
                    continue
                for person, source_id in people:
                    surname = tokens(person)[-1]
                    forms = [person] if phrase_in(person, u.text) else names_with_surname(u.text, surname)
                    if not forms and phrase_in(person, page_head(f)):
                        forms = [person]  # the person's own filmography page
                    for form in forms:
                        kind = same_person(person, form, facts, by_id.get(source_id))
                        if not kind:
                            unverified = unverified or (f, a + u.start, u.text, form, person)
                            continue
                        if set(tokens(answer)) <= set(tokens(form)):
                            # The answer is a name form of the person itself ("Bartek X" = "Bartłomiej X"),
                            # not the role that this line names.
                            return Check(condition, "contradicted", f["id"], a + u.start, u.text[:200],
                                         f"'{answer}' is the {p['intermediate']} ({form} = {person}), "
                                         "the intermediate step",
                                         f"find the role that {person} played in {p['target']}",
                                         action=search_action(f'"{person}" {p["target"]}',
                                                              f"{person} {p['target']}"))
                        if source_id not in cited_ids:
                            if len({norm(x) for x, _ in people}) > 1:
                                # Two people are linked to the role: citing one of them proves nothing.
                                return Check(condition, "open", f["id"], a + u.start, u.text[:240],
                                             f"several people are named for {p['role']}: "
                                             + ", ".join(x for x, _ in people)[:120],
                                             f"find which of them played {p['role']} in {p['source']}")
                            return Check(condition, "open", f["id"], a + u.start, u.text[:240],
                                         f"the step '{person} played {p['role']}' (fact {source_id}) is not cited",
                                         f"cite fact {source_id} together with fact {f['id']}",
                                         code="MISSING_CITATION", required=sorted({source_id, f["id"]}),
                                         relation=f"{person} played {p['role']} in {p['source']}",
                                         value=answer)
                        return Check(condition, "supported", f["id"], a + u.start,
                                     u.text[:200] + (f" [{form} = {person}]" if kind == "variant" else ""))
    if unverified:
        f, pos, line, form, person = unverified
        return Check(condition, "open", f["id"], pos, line[:200],
                     f"'{form}' is not shown to be {person}; a shared surname is not enough",
                     f"find a source that names {form} in {p['source']}",
                     action={"tool": "web_search", "arguments": {"query": f'"{form}" {p["source"]}'[:180]}})
    who = people[0][0]
    return Check(condition, "open", reason=f"no cited line links the answer to {p['target']}",
                 next_step=f"open the filmography of {who} and read the role in {p['target']}",
                 action=search_action(f'"{who}" {p["target"]}', f"{who} {p['target']}"))


def search_action(query, prefer=""):
    """Work order for a search built from the question frame (never from expected answers).
    With prefer, the best matching hit of that search is opened next."""
    query = " ".join(str(query).split())[:180]
    if not query:
        return None
    return {"tool": "web_search", "arguments": {"query": query}, **({"prefer": prefer} if prefer else {})}


def prose_scope_page(facts, scope, skip=None):
    """The latest opened page about the scope (its years in the URL) that was read only as prose,
    so its tables were never parsed as tables. skip(f) leaves out pages already known to be wrong."""
    tabled = {canonical(str((f.get("arguments") or {}).get("url", ""))) for f in primary(facts)
              if (f.get("arguments") or {}).get("tables_only")}
    return next((f for f in reversed(primary(facts)) if f.get("source") == "open_source"
                 and not (f.get("arguments") or {}).get("tables_only")
                 and canonical(str((f.get("arguments") or {}).get("url", ""))) not in tabled
                 and all(t in norm(str((f.get("arguments") or {}).get("url", "")).replace("_", " "))
                         for t in scope if t.isdigit())
                 and not (skip and skip(f))), None)


def check_leader(p, answer, cited, facts):
    condition = f"row with the {p['extreme']} {p['metric']} for {p['member']} in {p['scope']}; {p['target']} from that row"
    scope = scope_terms(p["scope"]) + [t for t in terms(p["member"]) if not t.isdigit()][:1]
    unit = p.get("unit", "")
    found = leader(primary(cited), p["metric"], p["target"], p["extreme"], scope, unit=unit)
    if "reason" in found and found.get("code") in ("WRONG_ENTITY_TYPE", "WRONG_AGGREGATION"):
        # The cited table compares the wrong kind of rows: ask for an individual statistic.
        hint = leader(primary(facts), p["metric"], p["target"], p["extreme"], scope, unit=unit)
        if "fact_id" in hint:
            return Check(condition, "open", reason=found["reason"], code=found["code"],
                         next_step=f"fact {hint['fact_id']} has the {unit} table: cite it",
                         required=hint["fact_ids"])
        kind = "player" if unit == "individual" else "team"
        # Another opened page about the scope was read only as prose: read its tables before a new
        # search (pages whose own table has the wrong kind of rows are left out).
        def known_wrong(f):
            url = canonical(str((f.get("arguments") or {}).get("url", "")))
            same = [g for g in primary(facts) if canonical(str((g.get("arguments") or {}).get("url", ""))) == url]
            return "|" not in " ".join(g.get("text", "") for g in same) or leader(
                same, p["metric"], p["target"], p["extreme"], scope, unit=unit).get("code") in (
                "WRONG_ENTITY_TYPE", "WRONG_AGGREGATION")

        page = prose_scope_page(facts, scope, known_wrong)
        return Check(condition, "open", reason=found["reason"], code=found["code"],
                     next_step=f"open a per-{kind} {p['scope']} table for {p['member']} with columns "
                               f"{p['metric']} and {p['target']} (not team totals)",
                     action={"tool": "open_source", "arguments": {"url": page["arguments"]["url"], "tables_only": True}}
                     if page else search_action(f"{p['scope']} {p['member']} {kind} statistics {p['metric']} {p['target']}",
                                          f"{p['scope']} {p['member']} {kind} batting statistics"))
    if "reason" in found:
        hint = leader(primary(facts), p["metric"], p["target"], p["extreme"], scope, unit=unit)
        step = (f"fact {hint['fact_id']} has the table: cite it" if "fact_id" in hint else
                f"open a {p['member']} {p['scope']} statistics table with columns for {p['metric']} and {p['target']} "
                "(use tables_only)")
        action = None
        if "fact_id" not in hint:
            # A page about the scope was read as prose: read its tables next, else search for one.
            page = prose_scope_page(facts, scope)
            action = ({"tool": "open_source", "arguments": {"url": f["arguments"]["url"], "tables_only": True}}
                      if (f := page) else
                      search_action(f"{p['member']} {p['scope']} {p['metric']} {p['target']} statistics",
                                    f"{p['scope']} {p['member']}"))
        return Check(condition, "open", reason=found["reason"], next_step=step, action=action,
                     code=found.get("code", ""))
    if found["ties"] > 1:
        return Check(condition, "open", found["fact_id"], reason=f"{found['ties']} rows tie on {found['metric_column']}",
                     next_step="find the tie rule or a more specific table")
    if found.get("incomplete"):
        return Check(condition, "open", found["fact_id"],
                     reason=f"only {found['compared']} complete rows were read; the table goes on or rows are cut",
                     next_step=f"read the rest of the table (next_offset of fact {found['fact_ids'][-1]})")
    row = found["rows"][0]
    quote = "| " + " | ".join(row) + " |"
    a, v = number(answer), number(found["value"])
    if (a is not None and v is not None and a == v) or norm(answer) == norm(found["value"]):
        return Check(condition, "supported", found["fact_id"], None, quote, value=found["value"],
                     value_type="row_value", relation=f"{found['target_column']} in the row with the "
                                                      f"{p['extreme']} {found['metric_column']}")
    return Check(condition, "contradicted", found["fact_id"], None, quote,
                 f"leading row by {found['metric_column']} gives {found['target_column']}={found['value']}",
                 f"answer {found['value']} from that row", value=found["value"], value_type="row_value")


def selected(sel, *args, **kw):
    """A rank check that carries the selected entity as a partial fact."""
    return Check(*args, **{**sel, **kw})


def is_code(name):
    return bool(re.fullmatch(r"[A-Z]{2,3}", name.strip()))


def check_rank(p, answer, cited, facts):
    condition = f"{p['extreme']} {p['metric']} in {p['scope']}" + (", ties alphabetical" if p["tie"] else "")
    found = rank(primary(cited) or primary(facts), p["metric"], p["extreme"], p["tie"], p["entity"],
                 scope_years(p["scope"]))
    if "reason" in found:
        return Check(condition, "open", reason=found["reason"],
                     next_step=f"open the list of {p['metric']} per {p['entity']} for {p['scope']}",
                     action=search_action(f"{p['scope']} {p['metric']} per {p['entity']}", p["scope"]))
    name = found["name"]
    sel = dict(value=name, value_type="entity",
               relation=f"{p['extreme']} {p['metric']} per {p['entity']} in {p['scope']}")
    if found.get("incomplete"):
        return selected(sel, condition, "open", found["fact_id"], found["position"], name,
                        "the list continues beyond the part that was read",
                        f"read the next part (next_offset) of fact {found['incomplete'][0]}")
    if p["code"] and is_code(name):
        # The list itself is keyed by codes: the selected entry is the code.
        status = "supported" if norm(answer) == norm(name) else "contradicted"
        return selected(sel, condition, status, found["fact_id"], found["position"], f"{name} = {found['value']}",
                        "" if status == "supported" else f"the selected entry is {name} ({found['value']})",
                        "" if status == "supported" else f"answer {name}")
    if p["code"]:
        code = code_for(primary(cited) or primary(facts), name, p["code"])
        if norm(answer) == norm(name):
            return selected(sel, condition, "contradicted", found["fact_id"], found["position"], name,
                            f"'{name}' is the selected {p['entity']}, but the {p['code']} is requested",
                            f"find the {p['code']} of {name}")
        if not code:
            return selected(sel, condition, "open", found["fact_id"], found["position"], name,
                            f"selected {name} ({found['value']}"
                            + (f", tie with {', '.join(t for t in found['ties'] if t != name)}"
                            if isinstance(found.get("ties"), list) and len(found["ties"]) > 1 else "")
                            + f"); its {p['code']} is not in the evidence",
                            f"look up {name} in the {p['code']} list",
                            action={"tool": "web_search", "arguments": {"query": f"{name} {p['code']}"}})
        status = "supported" if norm(answer) == norm(code["code"]) else "contradicted"
        return selected(sel, condition, status, code["fact_id"], code["position"], f"{name} ({code['code']})",
                        "" if status == "supported" else f"selected {name} ({found['value']}), code {code['code']}",
                        "" if status == "supported" else f"answer {code['code']}")
    status = "supported" if norm(answer) == norm(name) else "contradicted"
    return selected(sel, condition, status, found["fact_id"], found["position"], name,
                    "" if status == "supported" else f"the selected entry is {name} ({found['value']})")


def check_defunct(p, answer, cited, facts):
    condition = f"row in {p['period']} whose {p['attribute']} was a state that no longer exists"
    hits, checked = defunct_rows(primary(cited), p["attribute"], p["period"])
    if not checked:
        return Check(condition, "open", reason="no cited table gives years and " + p["attribute"],
                     next_step=f"open the table of recipients with year and {p['attribute']}",
                     action=search_action(f"{p['subject']} winners {p['attribute']}", p["subject"]) if p.get("subject") else None)
    if not hits:
        query = (p.get("subject") + " winners " + p["attribute"]).strip()
        return Check(condition, "open", reason=f"none of {checked} rows names a state of that time that no longer "
                     "exists; present-day country names are not equated with former states",
                     next_step=f"find a second source with the {p['attribute']} on record at the time",
                     action={"tool": "web_search", "arguments": {"query": query}} if p.get("subject") else None)
    if p["only"] and len(hits) > 1:
        return Check(condition, "open", reason=f"{len(hits)} rows qualify, the question says only one",
                     next_step="check the period boundaries")
    for h in hits:
        if phrase_in(answer, " ".join(h["row"])):
            return Check(condition, "supported", h["fact_id"], h["position"], "| " + " | ".join(h["row"]) + " |")
    h = hits[0]
    return Check(condition, "contradicted", h["fact_id"], h["position"], "| " + " | ".join(h["row"]) + " |",
                 f"the qualifying row is {h['name']} ({h['year']})", f"answer from the row of {h['name']}")


def check_list(p, question, answer):
    condition = "items come from the given list, without duplicates, in the requested order"
    allowed = {norm(x): x for x in p["items"]}
    items = [x.strip() for x in answer.split(",") if x.strip()]
    unknown = [x for x in items if norm(x) not in allowed]
    if unknown:
        return Check(condition, "contradicted", reason="not in the given list: " + ", ".join(unknown)[:160],
                     next_step="use only items from the question's list")
    if len({norm(x) for x in items}) != len(items):
        return Check(condition, "contradicted", reason="duplicate items")
    if p["alphabetical"] and [norm(x) for x in items] != sorted(norm(x) for x in items):
        return Check(condition, "contradicted", reason="items are not in alphabetical order")
    if p.get("exclude") or p.get("botanical"):
        # Membership in the input list says nothing about the category: every item needs a
        # recorded decision with the property that decides it.
        decisions = {norm(d["item"]): d for d in p.get("decisions") or []}
        if not decisions:
            return Check(condition, "open", reason="no per-item decision with the deciding property",
                         next_step="decide each item by the property the exclusion names")
        chosen = {norm(x) for x in items}
        wrong = [d["item"] for k, d in decisions.items() if k in chosen and d["decision"] != "include"]
        left = [d["item"] for k, d in decisions.items() if k not in chosen and d["decision"] == "include"]
        unsure = [d["item"] for d in decisions.values() if d["decision"] == "open"]
        if wrong or left:
            why = "; ".join(x for x in (
                "listed although excluded: " + ", ".join(f"{d} ({decisions[norm(d)]['property']})" for d in wrong)
                if wrong else "",
                "left out although included: " + ", ".join(left) if left else "") if x)
            return Check(condition, "contradicted", reason=why[:200], next_step="list exactly the included items")
        if unsure:
            return Check(condition, "open", reason="undecided: " + ", ".join(unsure)[:160],
                         next_step="decide the open items one by one")
    return Check(condition, "supported", quote=", ".join(items)[:240])


def check_program(answer, cited):
    condition = "the program output was obtained by a bounded run of the attached code"
    runs = [f for f in cited if f.get("source") == "python_run"]
    if not runs:
        consts = [f for f in cited if f.get("source") == "calculate"
                  and re.fullmatch(r"\s*[+-]?\d+(?:\.\d+)?\s*", str(f.get("arguments", {}).get("expression", "")))]
        return Check(condition, "contradicted" if consts else "open",
                     reason="a calculator call with a constant proves nothing about the program" if consts
                     else "no run or trace of the program is cited",
                     next_step="cite the bounded program run")
    run = runs[-1]
    if not run.get("deterministic", False):
        return Check(condition, "open", run["id"], reason=run.get("reason") or "program output was not reproducible")
    final = program_output(run)
    if final is None:
        return Check(condition, "open", run["id"], None, run.get("stdout", "")[-120:],
                     "the last output line holds no number", "cite the bounded program run")
    if same_number(answer, final):
        return Check(condition, "supported", run["id"], None, run.get("stdout", "")[-120:], value=final,
                     value_type="program_output")
    return Check(condition, "contradicted", run["id"], None, run.get("stdout", "")[-120:],
                 "the answer differs from the final printed number")


def check_count(question, answer, cited):
    """A counted answer equals the checked row count of the cited table (rows in the asked period)."""
    from .counting import checked_count, describe

    counted = [f for f in primary(cited) if f.get("row_count")]
    if not counted:
        return None
    condition = "the answer is the number of table rows in the asked period"
    f = counted[-1]
    rc = checked_count(f["row_count"], question)
    if rc is None:
        return Check(condition, "open", f["id"], reason="the row count does not match its rows or the asked period",
                     next_step="read the complete table of the asked period", code="WRONG_AGGREGATION")
    quote = describe(dict(rc, heading=rc["heading"] or "table"))[:240]
    if same_number(answer, str(rc["count"])):
        return Check(condition, "supported", f["id"], None, quote, value=str(rc["count"]), value_type="row_count")
    return Check(condition, "contradicted", f["id"], None, quote, f"the cited rows give {rc['count']}",
                 code="WRONG_AGGREGATION")


def amount(text):
    """Decimal value of a money or plain number answer, else None."""
    cleaned = re.sub(r"[\s$€£,]|usd|eur", "", str(text), flags=re.I)
    try:
        return Decimal(cleaned) if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", cleaned) else None
    except InvalidOperation:
        return None


def column_plan(facts):
    """Included and excluded headers decided for the question, if decided."""
    plan = next((f for f in reversed(facts) if f.get("source") == "sheet_columns"), None)
    if not plan or plan.get("open"):
        return None
    return plan


def sheet_order(plan, name, sheet=""):
    """The work order that closes a missing aggregation."""
    if plan:
        args = {"name": name, "columns": plan["include"], **({"sheet": plan["sheet"]} if plan.get("sheet") else {})}
        return f"call sheet_total with columns {plan['include']} (excluded: {plan['exclude']})", \
            {"tool": "sheet_total", "arguments": args}
    return "call sheet_total with the columns of the asked category, or exclude the others", None


def check_aggregate(p, answer, cited, facts, name=""):
    """A total needs a complete aggregation proof; one cell or a partial read is never enough."""
    condition = "the answer is the complete total of every data row in the selected columns"
    plan = column_plan(facts)
    step, action = sheet_order(plan, name)
    proofs = [f for f in cited if f.get("source") == "sheet_total" and isinstance(f.get("proof"), dict)]
    value = amount(answer)
    if not proofs:
        reads = [f for f in cited if f.get("source") in ("sheet_read", "table_query", name)]
        return Check(condition, "contradicted" if reads else "open", reads[0]["id"] if reads else None,
                     reason="a cell or a partial read cannot prove a total" if reads
                     else "no aggregation over the sheet is cited", next_step=step, action=action)
    proof = proofs[-1]["proof"]
    fid = proofs[-1]["id"]
    if not proof.get("complete"):
        return Check(condition, "open", fid, reason="the aggregation did not read every row", next_step=step,
                     action=action)
    if value is None or value != amount(proof.get("total")):
        return Check(condition, "contradicted", fid, quote=f"total {proof.get('total')}",
                     reason=f"the cited aggregation gives {proof.get('total')}",
                     next_step=f"answer {proof.get('total_2dp') or proof.get('total')}")
    chosen = [c["name"] for c in proof.get("columns", [])]
    data_excluded = [e["name"] for e in proof.get("excluded_columns", [])
                     if not e.get("aggregate") and e.get("column") != proof.get("label_column")]
    if plan:
        want = {norm(x) for x in plan["include"]}
        have = {norm(x) for x in chosen}
        if want != have:
            return Check(condition, "contradicted", fid, quote="summed: " + ", ".join(chosen)[:200],
                         reason="summed columns differ from the decided selection "
                         f"(include {plan['include']}, exclude {plan['exclude']})", next_step=step, action=action)
    elif p.get("exclude") and not data_excluded:
        return Check(condition, "open", fid, quote="summed: " + ", ".join(chosen)[:200],
                     reason=f"the question excludes {p['exclude']}, but no data column was excluded",
                     next_step=step)
    ranges = ", ".join(c["cells"] for c in proof.get("columns", []))
    quote = (f"{proof.get('sheet')}!{ranges}: {proof.get('summands')} cells, excluded "
             f"{', '.join(data_excluded) or 'none'}, skipped total rows {proof.get('skipped_total_rows') or 'none'}, "
             f"total {proof.get('total')}")
    return Check(condition, "supported", fid, None, quote[:300])


def check_ingredients(p, answer, cited):
    """Each item as spoken without its measure; attributes stay unless the task drops them."""
    condition = "each item is named as in the source, without measures" + (", alphabetical" if p["alphabetical"] else "")
    sources = [f for f in primary(cited) if f["source"] in PROSE | {"transcribe_file", "question"} or "hits" in f["text"][:40]]
    spoken = []
    for f in sources:
        spoken += [(x, f["id"]) for x in spoken_items(_plain(f["text"]))]
    if not spoken:
        return None  # a plain list without spoken measures is checked like any other answer
    names = [x for x, _ in spoken]
    items = [x.strip() for x in answer.split(",") if x.strip()]
    repaired, problems = [], []
    for item in items:
        bare = strip_measure(item)
        longer = None if p["simplify"] else full_form(bare, names)
        if longer:
            problems.append(f"'{item}' is spoken as '{longer}'")
            repaired.append(longer)
        elif bare != item:
            problems.append(f"'{item}' contains a measure")
            repaired.append(bare)
        else:
            repaired.append(item)
    if p["alphabetical"]:
        repaired.sort(key=str.casefold)
    fid = spoken[0][1]
    if problems:
        return Check(condition, "contradicted", fid, quote=", ".join(names)[:240], reason="; ".join(problems)[:240],
                     next_step="answer " + ", ".join(repaired), repair=", ".join(repaired))
    if p["alphabetical"] and items != sorted(items, key=str.casefold):
        return Check(condition, "contradicted", fid, reason="items are not in alphabetical order",
                     next_step="answer " + ", ".join(repaired), repair=", ".join(repaired))
    return Check(condition, "supported", fid, quote=", ".join(names)[:240])


def _plain(text):
    """Segment texts of a JSON transcript, else the text itself."""
    found = re.findall(r'"text":\s*"((?:[^"\\]|\\.)*)"', text)
    return " ".join(found) if found else text


def person_initials(person):
    """Acknowledgments abbreviate authors to their initials: "R. G. Arendt" -> "R.G.A." (two or more letters)."""
    letters = [w[0] for w in re.findall(r"[A-Za-z][\w'-]*", person or "")]
    if len(letters) < 2:
        return None
    body = r"\.?\s?".join(re.escape(c.upper()) for c in letters)
    return re.compile(r"(?<![\w.])" + body + r"\.?(?![\w])")


def check_award(p, answer, cited):
    """The full identifier stands next to the funder and the named person's attribution."""
    condition = f"the {p['funder']} {p['kind']} number is attributed to {p['person'] or 'the named work'}".replace("  ", " ")
    exact = re.compile(r"(?<![\w-])" + re.escape(answer.strip()) + r"(?![\w-])", re.I)
    surname = tokens(p["person"])[-1] if p["person"] else ""
    initials = person_initials(p["person"])
    seen = None
    for f in primary(cited):
        if f["source"] not in PROSE:
            continue
        for u in units(f["text"]):
            m = exact.search(u.text)
            if not m:
                continue
            before = u.text[max(0, m.start() - 160):m.start()]
            funder_ok = not p["funder"] or re.search(r"\b" + re.escape(p["funder"]), before, re.I)
            person_ok = not surname or surname in tokens(u.text) or bool(initials and initials.search(u.text))
            if funder_ok and person_ok:
                return Check(condition, "supported", f["id"], u.start + m.start(), u.text[:240])
            seen = seen or (f, u, funder_ok, person_ok)
    if seen:
        f, u, funder_ok, person_ok = seen
        why = "another funder precedes the number" if not funder_ok else f"the sentence does not name {p['person']}"
        return Check(condition, "contradicted", f["id"], u.start, u.text[:200], why,
                     "read the acknowledgments sentence that names the person and the funder")
    return Check(condition, "open", reason="the exact identifier is not in an opened source (digits and hyphens count)",
                 next_step="open the publication's acknowledgments")


SPOKEN = {"youtube_transcript", "audio_transcribe", "transcribe_audio"}


VIDEO_ID = re.compile(r"(?:[?&]v=|youtu\.be/|/shorts/|/embed/)([\w-]{11})")
NON_SPEECH = re.compile(r"^\s*[\[(][^\])]*[\])]\s*$|^\s*$")
REPLY_GAP = 8.0


def _video_of(f, data):
    for value in (data.get("video"), (f.get("arguments") or {}).get("video"),
                  *(h.get("url", "") for h in data.get("hits") or [] if isinstance(h, dict))):
        value = str(value or "")
        if re.fullmatch(r"[\w-]{11}", value):
            return value
        m = VIDEO_ID.search(value)
        if m:
            return m[1]
    return ""


def _replies(rows, want, answer, consecutive=True):
    """(said, reply text, line segment, reply segment) for each segment that speaks the quoted line."""
    out = []
    for i, r in enumerate(rows):
        if len(want & terms(str(r.get("text", "")))) < 0.6 * len(want):
            continue
        if "following" in r:
            following = str(r.get("following", ""))
            # Search hits carry the next segments as context: the reply must open them.
            m = re.search(re.escape(answer.strip()), following, re.I) if answer.strip() else None
            said = bool(following) and phrase_in(answer, following) and (m is None or m.start() <= 80)
            out.append((said, following, r, None))
            continue
        nxt = next((x for x in rows[i + 1:] if not NON_SPEECH.match(str(x.get("text", "")))), None)
        if nxt is None or not consecutive:
            # Filtered search hits are not neighbours: the next hit is not the reply.
            out.append((False, "", r, None))
            continue
        gap = float(nxt.get("start", 0) or 0) - float(r.get("end", r.get("start", 0)) or 0)
        first = str(nxt.get("text", ""))
        k = rows.index(nxt)
        second = next((x for x in rows[k + 1:] if not NON_SPEECH.match(str(x.get("text", "")))), None)
        both = first + " " + str(second.get("text", "")) if second else first
        said = gap <= REPLY_GAP and (phrase_in(answer, first) or (
            second is not None and phrase_in(answer, both) and not phrase_in(answer, str(second.get("text", "")))))
        out.append((said, first if gap <= REPLY_GAP else "", r, nxt))
    return out


def check_reply(p, answer, cited):
    """The answer is spoken right after the quoted line, in the asked video's transcript.

    Two formats: search hits with the following segments attached, and a complete,
    time-ordered transcript where the reply is the next spoken segment (automatic captions
    may overlap). The video ID must match the question's, a long pause breaks the link,
    and a line said twice with different replies stays open.
    """
    condition = f"the answer is the reply that follows \"{p['line']}\" in the transcript"
    want = terms(p["line"])
    if not want:
        return None
    asked = p.get("video", "")
    found, other_video = [], False
    for f in primary(cited):
        try:
            data = json.loads(f["text"])
        except (TypeError, ValueError):
            continue
        if not isinstance(data, dict) or not isinstance(data.get("hits"), list):
            continue
        vid = _video_of(f, data)
        if asked and vid and vid != asked:
            other_video = True
            continue
        rows = [h for h in data["hits"] if isinstance(h, dict)]
        needle = str((f.get("arguments") or {}).get("needle", "")).strip()
        consecutive = data["consecutive"] if isinstance(data.get("consecutive"), bool) else not needle
        found += [(f, *r) for r in _replies(rows, want, answer, consecutive)]
    if not found:
        if other_video:
            return Check(condition, "open", reason="the transcript belongs to another video",
                         next_step="read the transcript of the video named in the question")
        return None
    good = [x for x in found if x[1]]
    replies = {norm(x[2]) for x in found if x[2]}
    if good and len(good) == len(found):
        f, _, reply, line, nxt = good[0]
        pos = max(0, f["text"].find(reply[:40]))
        when = f" at {nxt.get('start')}s after the line at {line.get('start')}s" if nxt else ""
        return Check(condition, "supported", f["id"], pos, reply[:240], f"reply{when}")
    f, _, reply, line, _ = (good or found)[0]
    if good and len(replies) > 1:
        return Check(condition, "open", f["id"], quote=reply[:200],
                     reason=f"the line is said {len(found)} times with different replies",
                     next_step="read the context of each occurrence to tell which one the question means")
    return Check(condition, "open", f["id"], quote=reply[:200],
                 reason="the words right after the quoted line do not contain the answer"
                 if reply else "no spoken reply follows the quoted line closely",
                 next_step="read the transcript segment right after the quoted line")


ADDRESS = re.compile(r"\b(?:address|e-?mail|correspond\w*|affiliation|tel\.?|fax)\b", re.I)


def check_place(p, answer, cited):
    """The place sits in the sentence that states the asked event, not in an address line."""
    stem = re.compile(r"\b" + re.escape(p["stem"]), re.I)
    condition = f"the place stands in the sentence that says where it was {p['verb']}"
    other = None
    for f in primary(cited):
        if f["source"] not in PROSE:
            continue
        for u in units(f["text"]):
            if not phrase_in(answer, u.text):
                continue
            if stem.search(u.text) and not ADDRESS.search(u.text):
                return Check(condition, "supported", f["id"], u.start, u.text[:240])
            other = other or (f, u)
    if other:
        f, u = other
        address = bool(ADDRESS.search(u.text))
        return Check(condition, "contradicted" if address else "open", f["id"], u.start, u.text[:200],
                     "the place occurs in an address or affiliation" if address
                     else f"the sentence with the place does not say it was {p['verb']} there",
                     f"find the sentence that says where it was {p['verb']}")
    return Check(condition, "open", reason="the place is not in a cited source text",
                 next_step=f"find the sentence that says where it was {p['verb']}")


def check_excluded_role(question, answer, cited):
    """The answer is bound only to a role the question excludes (editor for author, CEO for
    founder, promoter for nominator ...): contradicted with WRONG_ROLE. None when the evidence
    binds the answer to the asked relation, or binds it to no role at all."""
    from .frame import role_constraints

    relation, excluded = role_constraints(question)
    if not relation or not excluded or not answer.strip():
        return None
    wrong = []
    for f in primary(cited):
        text = f["text"]
        if any(role_binding(text, answer, stem) for stem in relation):
            return None
        for stem, label in excluded.items():
            units_ = role_binding(text, answer, stem)
            if units_:
                wrong.append((f, label, units_[0]))
    if not wrong:
        return None
    f, label, u = wrong[0]
    return Check(f"the answer has the asked role ({relation[0]}), not an excluded one", "contradicted", f["id"],
                 u.start, u.text[:200], f"the evidence names the answer only as {label}", code="WRONG_ROLE",
                 next_step=f"find who is named with the asked role ({relation[0]}) in the same source")


def code_checks(question, p, answer, cited, facts, name=""):
    out = []
    if not {"agent", "chain", "leader", "rank", "list", "aggregate"} & set(p):
        wrong_role = check_excluded_role(question, answer, cited)
        if wrong_role:
            out.append(wrong_role)
    if "reply" in p:
        out += [c for c in [check_reply(p["reply"], answer, cited)] if c]
    if "place" in p:
        out.append(check_place(p["place"], answer, cited))
    if "award" in p:
        out.append(check_award(p["award"], answer, cited))
    if "ingredients" in p:
        out += [c for c in [check_ingredients(p["ingredients"], answer, cited)] if c]
    if "aggregate" in p:
        out.append(check_aggregate(p["aggregate"], answer, cited, facts, name))
    if "agent" in p:
        out.append(check_agent(p["agent"], answer, cited, question, facts))
    if "role_noun" in p:
        out.append(check_role_noun(p["role_noun"], answer, cited))
    if "chain" in p:
        out.append(check_chain(p["chain"], answer, cited, facts))
    if "leader" in p:
        out.append(check_leader(p["leader"], answer, cited, facts))
    keyed = False
    if "rank" in p:
        out.append(check_rank(p["rank"], answer, cited, facts))
        # A code-keyed total ("CUB = 1") is the row itself; the sentence link check does not apply.
        keyed = out[-1].status == "supported" and is_code(answer)
    if "defunct" in p:
        out.append(check_defunct(p["defunct"], answer, cited, facts))
    if "list" in p:
        out.append(check_list(p["list"], question, answer))
    if name.lower().endswith(".py"):
        out.append(check_program(answer, cited))
    from .counting import count_period
    if count_period(question):
        out += [c for c in [check_count(question, answer, cited)] if c]
    structured = any(c.status == "supported" and c.fact_id for c in out if c.quote.startswith("|"))
    spoken = any(c.condition.startswith(("each item is named as in the source", "the answer is the reply"))
                 and c.status == "supported" for c in out)
    if not structured and not spoken and not keyed and not {"list", "aggregate"} & set(p):
        out += answer_link(question, answer, cited, p)
    return out


def derive(question, p, facts):
    """Answers that code can select from opened evidence, with their citations."""
    pf = primary(facts)
    if "chain" in p:
        credit = filmography_role(p["chain"], pf)
        if credit:
            return credit
    if "role_noun" in p:
        cands = role_candidates(pf, p["role_noun"]["role"])
        if len(distinct_people(cands)) == 1:
            # One explicit role sentence names one person: code reads the requested name field.
            c = cands[0]
            return dict(answer=name_field(question, c["name"]), citations=[c["fact_id"]], method="role_sentence",
                        detail={"name": c["name"], "role": c["role"], "position": c["position"]})
    if "agent" in p:
        found = agent_candidates(pf, p["agent"])
        if len(found) == 1:
            # Every entry about the topic names the same agent of the asked action.
            (name, hits), = found.items()
            return dict(answer=hits[0]["name"], citations=[hits[0]["fact_id"]], method="agent_entry",
                        detail={"heading": hits[0]["heading"][:80], "entries": len(hits)})
    if "aggregate" in p:
        plan = column_plan(facts)
        for f in reversed(pf):
            proof = f.get("proof") if f.get("source") == "sheet_total" else None
            if not proof or not proof.get("complete"):
                continue
            if plan and {norm(c["name"]) for c in proof["columns"]} != {norm(x) for x in plan["include"]}:
                continue
            if not plan and p["aggregate"].get("exclude"):
                continue
            value = proof["total_2dp"] if p["aggregate"].get("decimals") == 2 else proof["total"]
            return dict(answer=value, citations=[f["id"]], method="sheet_total",
                        detail={"columns": [c["name"] for c in proof["columns"]], "summands": proof["summands"]})
        return None
    if "leader" in p:
        lp = p["leader"]
        scope = scope_terms(lp["scope"]) + [t for t in terms(lp["member"]) if not t.isdigit()][:1]
        found = leader(pf, lp["metric"], lp["target"], lp["extreme"], scope, unit=lp.get("unit", ""))
        if found.get("value") and found["ties"] == 1 and not found.get("incomplete"):
            return dict(answer=found["value"], citations=found["fact_ids"], method="table_leader",
                        detail={k: found[k] for k in ("metric_column", "target_column", "metric_value")})
    if "rank" in p and not p["rank"]["code"]:
        rp = p["rank"]
        found = rank(pf, rp["metric"], rp["extreme"], rp["tie"], rp["entity"], scope_years(rp["scope"]))
        if "name" in found and not found.get("incomplete"):
            return dict(answer=found["name"], citations=[found["fact_id"]], method="rank",
                        detail={"ties": found["ties"]})
    if "rank" in p and p["rank"]["code"]:
        rp = p["rank"]
        found = rank(pf, rp["metric"], rp["extreme"], rp["tie"], rp["entity"], scope_years(rp["scope"]))
        if "name" in found and not found.get("incomplete"):
            if is_code(found["name"]):
                return dict(answer=found["name"], citations=[found["fact_id"]], method="rank_code",
                            detail={"selected": found["name"], "ties": found["ties"],
                                    "tie_basis": found.get("tie_basis")})
            code = code_for(pf, found["name"], rp["code"])
            if code:
                return dict(answer=code["code"], citations=sorted({found["fact_id"], code["fact_id"]}),
                            method="rank_code", detail={"selected": found["name"], "ties": found["ties"]})
        return None
    if "defunct" in p:
        dp = p["defunct"]
        hits, _ = defunct_rows(pf, dp["attribute"], dp["period"])
        names = {norm(h["name"]) for h in hits}
        if len(names) == 1 and dp["only"]:
            h = hits[0]
            value = h["name"]
            if re.search(r"\bfirst name\b", question, re.I):
                value = value.split()[0]
            elif re.search(r"\b(?:last name|surname)\b", question, re.I):
                value = value.split()[-1]
            return dict(answer=value, citations=[h["fact_id"]], method="defunct_row",
                        detail={"year": h["year"], "row": h["row"]})
    for f in reversed(pf):
        if f.get("source") == "operation_table" and f.get("involved"):
            return dict(answer=", ".join(f["involved"]), citations=[f["id"]], method="operation_table")
        if f.get("source") == "python_run" and f.get("deterministic"):
            final = program_output(f)
            if final is not None and re.search(r"\bnumeric|number|output\b", question, re.I):
                return dict(answer=final, citations=[f["id"]], method="python_run")
    return None


PUBLICATION = re.compile(r"doi\.org/|/doi/|arxiv\.org/|iopscience|/article/|/articles/|/paper/|\.pdf\b|"
                         r"nature\.com/|science\.org/|springer|wiley|elsevier|sciencedirect|academic\.oup", re.I)


def canonical(url):
    """DOI if present, else the URL without query, fragment and trailing slash."""
    doi = re.search(r"\b(10\.\d{4,9}/[^\s?#\]\)\"']+)", url)
    if doi:
        return "doi:" + re.sub(r"/(?:pdf|epub|full|meta|abstract|html)$", "", doi[1].lower().rstrip("./"))
    return re.sub(r"[?#].*$", "", url).rstrip("/").lower().replace("http://", "https://")


GENERIC_TITLE = re.compile(r"\b(?:pdf|epub|e-?pub|full[ -]?text|download|html|view|abstract|supplement\w*|"
                           r"article|references?|cite|share|figures?|tables?)\b", re.I)


def descriptive(title):
    """A link text that names a work (worth an exact-title search), not a format or button label."""
    words = re.findall(r"[^\W\d_][\w'-]*", title or "")
    rest = [w for w in words if not GENERIC_TITLE.fullmatch(w)]
    return len(rest) >= 4


def front_page(f):
    """A site's front page (no path): it lists links to many stories, none of them is the asked paper."""
    from urllib.parse import urlsplit

    url = str(f.get("url") or (f.get("arguments") or {}).get("url", ""))
    return not urlsplit(url).path.strip("/")


def publication_links(facts):
    """Links of opened pages that point to a paper, best first, without duplicates."""
    out, keys = [], set()
    for f in primary(facts):
        if front_page(f):
            continue
        for link in f.get("links") or []:
            url, title = link.get("url", ""), link.get("title", "")
            if not PUBLICATION.search(url) and len(title.split()) < 6:
                continue
            if re.search(r"epub|\.(?:zip|ris|bib|enw)\b|/cite\b|/citation", url, re.I):
                continue
            key = canonical(url)
            if key in keys:
                continue
            keys.add(key)
            out.append(dict(url=url, title=title, key=key, count=sum(
                canonical(x.get("url", "")) == key for g in primary(facts) for x in g.get("links") or [])))
    return sorted(out, key=lambda x: -x["count"])


def lookups(question, p, facts):
    """Next allowed actions for an incomplete derivation, smallest open sub-problem first."""
    pf = primary(facts)
    out = []
    if "rank" in p and p["rank"]["code"]:
        rp = p["rank"]
        found = rank(pf, rp["metric"], rp["extreme"], rp["tie"], rp["entity"], scope_years(rp["scope"]))
        if "name" in found and not found.get("incomplete") and not is_code(found["name"]) \
                and not code_for(pf, found["name"], rp["code"]):
            out.append(dict(tool="web_search", arguments={"query": f"{found['name']} {rp['code']}"},
                            prefer=f"{rp['code']} {found['name']} list", find=found["name"],
                            reason=f"selected {found['name']}; look up its {rp['code']}"))
    if "follow" in p:
        for link in publication_links(facts)[:2]:
            read = [f for f in pf if f["source"] in PROSE
                    and canonical(str(f.get("url") or f.get("arguments", {}).get("url", ""))) == link["key"]]
            if read:
                text = " ".join(f["text"] for f in read)
                if descriptive(link["title"]) and \
                        len(terms(link["title"]) & terms(text)) < 0.5 * len(terms(link["title"])):
                    out.append(dict(tool="web_search", arguments={"query": '"' + link["title"][:150] + '"'},
                                    prefer=link["title"], find="Acknowledg",
                                    reason="the opened page does not carry the publication's title"))
                elif "award" in p and not re.search(r"acknowledg|award|grant|support", text, re.I):
                    out.append(dict(tool="open_source", arguments={"url": read[0]["arguments"]["url"],
                                                                   "find": "Acknowledg"},
                                    reason="read the acknowledgments of the publication"))
                continue
            out.append(dict(tool="open_source", arguments={"url": link["url"]},
                            title=link["title"] if descriptive(link["title"]) else "", key=link["key"],
                            reason="open the publication linked from the article"))
    if "defunct" in p and p["defunct"].get("subject"):
        dp = p["defunct"]
        hits, checked = defunct_rows(pf, dp["attribute"], dp["period"])
        if checked and not hits:
            out.append(dict(tool="web_search", arguments={"query": f"{dp['subject']} winners {dp['attribute']}"},
                            prefer=f"{dp['subject']} wikipedia", find="",
                            reason="the opened list gives present-day countries; find the nationality on record"))
    return out


def validate_quotes(conditions, cited, opened=(), answer="", anchors=(), repairs=None, unlocated=None):
    """Model claims are checked against the text that was actually opened.

    A quote that is not in its claimed fact is searched in the other opened facts
    (quotes.relocate). A unique, meaning-preserving place in a cited fact corrects the ID
    (logged in repairs); a place in an uncited opened fact becomes MISATTRIBUTED_QUOTE with
    the fact IDs to cite, so the whole answer is checked again with them. Contradicted or
    open claims are never changed. Claims the model called supported whose quote is found
    nowhere are also collected in unlocated (if given).
    """
    from .quotes import CODE, relocate

    by_id = {f["id"]: f for f in primary(cited)}
    out = []
    for c in conditions:
        if c.status != "supported":
            out.append(Check(c.condition, c.status, c.fact_id or None, quote=c.quote[:200], source="model",
                             reason="verifier marked it " + c.status, next_step=c.condition))
            continue
        f = by_id.get(c.fact_id)
        pos = locate(c.quote, f["text"]) if f else -1
        if pos >= 0:
            out.append(Check(c.condition, "supported", c.fact_id, pos, c.quote[:200], source="model"))
            continue
        if structured_quote(c.quote, f, answer):
            # A bare number ("0", "3") is too short to locate in text; it counts only as the
            # cited fact's own deterministic value (final program output, checked row count).
            out.append(Check(c.condition, "supported", c.fact_id, None, c.quote[:200], source="model",
                             relation=f"structured value of fact {c.fact_id}"))
            continue
        found = relocate(c.quote, c.fact_id, cited, opened, answer, c.condition, anchors)
        if found and found["status"] == "moved":
            if repairs is not None:
                repairs.append(dict(code=CODE, condition=c.condition[:160], from_id=c.fact_id,
                                    to_id=found["fact_id"], position=found["position"],
                                    candidates=found["candidates"]))
            out.append(Check(c.condition, "supported", found["fact_id"], found["position"], c.quote[:200],
                             source="model", relation=f"quote moved from fact {c.fact_id}"))
            continue
        if found and found["status"] == "uncited":
            out.append(Check(c.condition, "open", c.fact_id, quote=c.quote[:200], source="model", code=CODE,
                             required=found["required"],
                             reason=f"quote is in opened fact {found['fact_id']}, not in fact {c.fact_id}",
                             next_step=f"cite fact {found['fact_id']} for this condition"))
            continue
        if found and found["status"] == "ambiguous":
            ids = ", ".join(str(x["fact_id"]) for x in found["candidates"])
            out.append(Check(c.condition, "open", c.fact_id, quote=c.quote[:200], source="model", code=CODE,
                             reason=f"quote not in fact {c.fact_id}; found in facts {ids} with different context",
                             next_step=c.condition))
            if unlocated is not None:
                unlocated.append(out[-1])  # dropped only if the condition is proven elsewhere
            continue
        reason = (f"fact {c.fact_id} is not cited opened evidence" if not f
                  else f"quote not found in fact {c.fact_id}")
        out.append(Check(c.condition, "open", c.fact_id, quote=c.quote[:200], source="model",
                         reason=reason, next_step=c.condition))
        if unlocated is not None:
            unlocated.append(out[-1])
    return out


def adjudicate(verdict, checks, frame_conditions, cited, doubt, answer="", opened=(), repairs=None):
    """Accept only with model approval, no failed code check and no open model claim.

    One exception: the model approved overall but left a condition "open" while quoting
    opened text that holds the answer, and a code check already proves that answer. The
    model's hesitation then adds nothing the code did not check. Contradictions always block.
    Quotes with a wrong fact ID are corrected only by validate_quotes (exact text, same meaning).
    """
    anchors = {c.fact_id for c in checks if c.status == "supported" and c.fact_id}
    unlocated = []
    model = validate_quotes(getattr(verdict, "conditions", []) or [], cited, opened, answer, anchors, repairs,
                            unlocated)
    # A condition already proven by a quote located in a cited fact (code or model) stays proven when
    # the model repeats it with one more quote that cannot be found: that extra claim adds nothing.
    # Contradicted or open claims of the model are never dropped.
    proven = {norm(c.condition) for c in checks + model
              if c.status == "supported" and c.fact_id
              and (getattr(c, "position", None) is not None or getattr(c, "relation", ""))}
    # The model may split a proven compound condition ("a; b") into its parts.
    proven |= {norm(part) for c in proven for part in c.split(";") if part.strip()}
    model = [c for c in model if not (any(c is u for u in unlocated) and norm(c.condition) in proven)]
    problems = [c for c in checks if c.status != "supported"]
    by_id = {f["id"]: f for f in primary(cited)}

    def settled(c):
        # Only a code check that proves the answer from the same fact settles the model's doubt.
        if not (answer and c.fact_id in anchors and c.status == "open" and c.source == "model" and c.quote
                and not c.code == "MISATTRIBUTED_QUOTE"):
            return False
        f = by_id.get(c.fact_id)
        quote = c.quote.strip().strip('"\u201c\u201d')
        return bool(f) and phrase_in(answer, quote) and (locate(quote, f["text"]) >= 0
                                                         or structured_quote(quote, f, answer))

    problems += [c for c in model if c.status != "supported" and not settled(c)]
    for wanted in frame_conditions:
        if not any(c.status == "supported" and _covers(c.condition, wanted) for c in model):
            problems.append(Check(wanted, "open", source="model", reason="condition not confirmed with a quote",
                                  next_step=wanted))
    approved = verdict.supported and verdict.complete and not doubt
    return approved and not problems, problems, model


def _covers(a, b):
    ta, tb = terms(a), terms(b)
    return bool(tb) and len(ta & tb) / len(tb) >= 0.5


def next_step(problems):
    """The smallest missing fact, taken from the first unresolved condition."""
    for c in sorted(problems, key=lambda c: (c.source != "code", c.status != "contradicted")):
        text = c.reason + (". Next: " + c.next_step if c.next_step else "")
        return f"{c.condition}: {c.status}. {text}"[:400]
    return ""
