"""Deterministic table work: column matching, filters, extremes, ties and lookups.

The model chooses sources. Code selects rows and cells, so that a value from one
row can never be combined with a selection made on another row.
"""

import re
from decimal import Decimal, InvalidOperation

from .spans import norm, tables, terms

# Common statistic names and their abbreviations in sports tables.
METRICS = {
    "walks": ["bb", "walks", "bases on balls", "base on balls"],
    "at bats": ["ab", "at bats", "at-bats", "at bat"],
    "hits": ["h", "hits"],
    "home runs": ["hr", "home runs", "homers"],
    "runs batted in": ["rbi", "runs batted in"],
    "runs": ["r", "runs"],
    "strikeouts": ["so", "k", "strikeouts"],
    "stolen bases": ["sb", "stolen bases"],
    "games": ["g", "gp", "games", "games played"],
    "goals": ["g", "gls", "goals"],
    "assists": ["a", "ast", "assists"],
    "points": ["pts", "p", "points"],
    "wins": ["w", "wins"],
    "losses": ["l", "losses"],
    "athletes": ["athletes", "competitors", "number of athletes", "no. of athletes"],
    "saves": ["sv", "saves"],
    "innings": ["ip", "innings pitched", "innings"],
}

# States that no longer exist, with the years they existed. Renamed states that
# continue to exist (e.g. a new official name) are deliberately not listed.
DEFUNCT = {
    "soviet union": (1922, 1991), "ussr": (1922, 1991),
    "east germany": (1949, 1990), "german democratic republic": (1949, 1990), "gdr": (1949, 1990),
    "west germany": (1949, 1990), "federal republic of germany (west)": (1949, 1990),
    "czechoslovakia": (1918, 1992),
    "yugoslavia": (1918, 2003), "sfr yugoslavia": (1945, 1992), "fr yugoslavia": (1992, 2003),
    "serbia and montenegro": (2003, 2006),
    "south vietnam": (1955, 1975), "north vietnam": (1945, 1976),
    "south yemen": (1967, 1990), "north yemen": (1918, 1990),
    "zaire": (1971, 1997), "rhodesia": (1965, 1979),
    "united arab republic": (1958, 1971), "tanganyika": (1961, 1964),
    "austria-hungary": (1867, 1918), "ottoman empire": (1299, 1922),
    "prussia": (1701, 1947), "kingdom of sardinia": (1720, 1861),
    "netherlands antilles": (1954, 2010), "persia": (1501, 1935),
}


def number(cell):
    """A cell's number. Thousands separators are removed only where the writing is unambiguous
    (groups of three digits: 4,321 or 4 321); '5,6' is no number here."""
    text = re.sub(r"\[[^\]]*\]|[$€£%]", "", str(cell)).replace("\u00a0", " ").replace("\u202f", " ").strip()
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|[+-]?\d{1,3}(?: \d{3})+(?:\.\d+)?", text):
        text = text.replace(",", "").replace(" ", "")
    try:
        return Decimal(text) if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", text) else None
    except InvalidOperation:
        return None


def column(header, name):
    """Index of the column that names the requested statistic, or None."""
    wanted = norm(name).strip()
    names = METRICS.get(wanted) or next(
        (v for k, v in METRICS.items() if k in wanted or wanted in v), [wanted]
    )
    folded = [norm(h).strip(" .") for h in header]
    for alias in names:
        if alias in folded:
            return folded.index(alias)
    for i, h in enumerate(folded):
        if len(wanted) > 3 and (wanted in h or h in names):
            return i
    return None


def name_column(header):
    for i, h in enumerate(header):
        if re.search(r"\b(?:name|player|recipient|winner|nation|country|team|person|athlete|noc)\b", norm(h)):
            return i
    return 0


def joined_pages(facts):
    """Consecutive reads of one page (offset chunks) joined into one text, overlap removed,
    so a table that crosses a chunk boundary is parsed as one table. Other facts pass through."""
    groups, out = {}, []
    for f in facts:
        args = f.get("arguments") or {}
        url = f.get("url") or args.get("url")
        if f.get("source") != "open_source" or not url:
            out.append(f)
            continue
        key = (url, bool(args.get("tables_only")), args.get("find", ""), args.get("section", ""))
        groups.setdefault(key, []).append(f)
    for chunks in groups.values():
        chunks.sort(key=lambda f: int((f.get("arguments") or {}).get("offset") or f.get("offset") or 0))
        text, end, ids = "", None, []
        for f in chunks:
            start = int((f.get("arguments") or {}).get("offset") or f.get("offset") or 0)
            part = f.get("text", "")
            if end is not None and start < end:
                part = part[end - start:]  # remove the part read twice
            elif end is not None and start > end:
                part = "\n" + part  # a gap: never glue two distant rows together
            text += part
            end = start + len(f.get("text", "")) if end is None or start + len(f.get("text", "")) > end else end
            ids.append(f["id"])
        last = chunks[-1]
        out.append(dict(chunks[0], text=text, ids=ids, next_offset=last.get("next_offset")))
    return out


PERSON_HEAD = re.compile(r"\b(?:name|player|players|batter|pitcher|athlete|person|recipient|winner|"
                         r"driver|rider|competitor)\b")
TEAM_HEAD = re.compile(r"\b(?:team|tm|club|franchise|nation|country|noc|squad)\b")
TOTAL_ROW = re.compile(r"\b(?:total|totals|team|average|league|sum|overall)\b")
PERSON_CELL = re.compile(r"^[A-ZÀ-Þ][\w'’.-]+(?: [A-ZÀ-Þ][\w'’.-]+){1,3}\*?$")


def identity(header, rows):
    """'person', 'team' or '' for the column that identifies a table row."""
    heads = [norm(h).strip(" .") for h in header]
    if any(PERSON_HEAD.search(h) for h in heads):
        return "person"
    if any(TEAM_HEAD.search(h) for h in heads):
        return "team"
    # No identifying header: rows named like people ("Ann Rook") are people.
    texts = [c for r in rows for c in r if c.strip() and number(c) is None]
    if texts and sum(bool(PERSON_CELL.match(c.strip())) for c in texts) >= max(1, len(rows) // 2 + 1):
        return "person"
    return ""


SEASON = re.compile(r"\b(?:season|year|yr)\b", re.I)
RANK_HEAD = re.compile(r"^(?:#|rk|rank|no\.?|)$", re.I)


def _ordered_by_rank(t, m, extreme):
    """The table lists rows by rank (1, 2, 3 ...) and the metric never improves down the list:
    then the first row leads even if later rows were not read."""
    if len(t["rows"]) < 2 or not RANK_HEAD.match(norm(t["header"][0]).strip(" .")):
        return False
    ranks = [number(r[0]) for r in t["rows"]]
    values = [number(r[m]) if m < len(r) else None for r in t["rows"]]
    if any(v is None for v in ranks) or ranks[0] != 1 or ranks != sorted(ranks):
        return False
    known = [v for v in values if v is not None]
    worse = (lambda a, b: a >= b) if extreme == "max" else (lambda a, b: a <= b)
    return all(worse(a, b) for a, b in zip(known, known[1:]))


def leader(facts, metric, target, extreme, scope_terms=(), unit=""):
    """Select the leading row by metric and read target in the same row.

    Consecutive chunks of a page are joined first. Rows of another season are left out,
    total rows never compete, and a maximum over an incomplete row set (cut rows, unread
    continuation) is reported as incomplete unless the table proves its order by rank.
    unit ('individual' or 'team') is the kind of entity the question compares: a table whose
    rows are teams cannot answer a question about the leading player (WRONG_ENTITY_TYPE), and
    a table with only total rows has the wrong aggregation level (WRONG_AGGREGATION). One row
    alone proves no extreme.
    Returns a dict with fact id, table heading, row, value and ties, or a reason (with code).
    """
    best = None
    reasons = []
    codes = []
    years = [s for s in scope_terms if re.fullmatch(r"1[89]\d\d|20\d\d", s)]
    for f in joined_pages(facts):
        source = norm(" ".join(str(f.get(k, "")) for k in ("url", "title")) + " " + f.get("text", "")[:400])
        found = tables(f.get("text", ""))
        for t in found:
            m, c = column(t["header"], metric), column(t["header"], target)
            if m is None or c is None or m == c:
                continue
            # Rows split off by a gap in the text form a "table" whose header is a data row:
            # the table above is then only partly visible.
            fragments = [u for u in found if u is not t and u["start"] > t["start"]
                         and sum(number(x) is not None for x in u["header"]) >= 2]
            missing = [s for s in scope_terms if s not in source and s not in norm(t["heading"])]
            if missing:
                reasons.append(f"fact {f['id']}: table lacks scope {', '.join(missing)}")
                continue
            kind = identity(t["header"], t["rows"])
            if unit == "individual" and kind != "person":
                reasons.append(f"fact {f['id']}: the table compares {kind or 'unnamed'} rows, not individual players")
                codes.append("WRONG_ENTITY_TYPE")
                continue
            if unit == "team" and kind == "person":
                reasons.append(f"fact {f['id']}: the table compares individual players, not teams")
                codes.append("WRONG_ENTITY_TYPE")
                continue
            season = next((i for i, h in enumerate(t["header"]) if SEASON.search(norm(h))), None)
            complete, cut, other, totals = [], 0, 0, 0
            name_col = next((i for i, h in enumerate(t["header"]) if i not in (m, c)
                             and (PERSON_HEAD if kind == "person" else TEAM_HEAD).search(norm(h))), None)
            for r in t["rows"]:
                label = norm(" ".join(r[:3]) if name_col is None or name_col >= len(r) else r[name_col])
                if TOTAL_ROW.search(label) if unit != "team" else re.search(r"\b(?:total|totals|average|league|sum)\b", label):
                    totals += 1
                    continue
                if len(r) != len(t["header"]):
                    # A data row with missing cells (cut at a chunk end) leaves its value unknown.
                    cut += len(r) < len(t["header"]) and any(number(x) is not None for x in r)
                    continue
                if season is not None and years and not any(y in r[season] for y in years):
                    other += 1
                    continue
                if number(r[m]) is not None:
                    complete.append(r)
            if not complete:
                if totals:
                    reasons.append(f"fact {f['id']}: only total rows, no {unit or 'individual'} rows")
                    codes.append("WRONG_AGGREGATION")
                continue
            pick = max if extreme == "max" else min
            top = pick(number(r[m]) for r in complete)
            ties = [r for r in complete if number(r[m]) == top]
            ordered = _ordered_by_rank(dict(t, rows=[r for r in t["rows"] if len(r) == len(t["header"])]),
                                       m, extreme)
            text = f.get("text", "")
            last = t["positions"][-1] if t["positions"] else t["start"]
            at_end = not text[last:].split("\n", 1)[-1].strip() if "\n" in text[last:] else True
            # The table may go on beyond what was read: the page continues right after its last row.
            unread = f.get("next_offset") is not None and at_end
            incomplete = ((cut > 0 or unread or bool(fragments)) and not ordered) or len(complete) < 2
            result = dict(fact_id=f["id"], fact_ids=f.get("ids") or [f["id"]], header=t["header"], heading=t["heading"], metric_column=t["header"][m],
                          target_column=t["header"][c], rows=ties, metric_value=str(top),
                          value=ties[0][c].strip() if len(ties) == 1 else "", ties=len(ties),
                          compared=len(complete), other_season=other, cut_rows=cut,
                          incomplete=bool(incomplete), ordered=ordered)
            if best is None or (not result["incomplete"], len(complete)) > (not best["incomplete"], best["compared"]):
                best = result
    if best:
        return best
    out = {"reason": "; ".join(reasons) or f"no opened table has columns for {metric} and {target}"}
    if codes:
        out["code"] = "WRONG_ENTITY_TYPE" if "WRONG_ENTITY_TYPE" in codes else codes[0]
    return out


ENTITY_WORDS = {
    "country": {"country", "countries", "nation", "nations", "noc", "nocs", "committees", "participating", "team", "teams"},
    "nation": {"country", "countries", "nation", "nations", "noc", "nocs", "committees", "participating"},
    "team": {"team", "teams", "club", "clubs"},
    "player": {"player", "players", "roster", "squad"},
}
ITEM = re.compile(r"([A-ZÀ-Þ][^\n()|]{1,60}?)\s*\((\d{1,6})(?:\s+[a-z]+)?\)")


CODE_ITEM = re.compile(r"\b([A-Z]{2,3})\s*[=:]\s*(\d{1,6})\b")


def counted_items(text):
    """Pairs like 'Cuba (1)', 'Name (12 athletes)' or 'CUB = 1', one per line or several in one line."""
    out = []
    pos = 0
    for line in text.split("\n"):
        codes = list(CODE_ITEM.finditer(line))
        if len(codes) >= 3:
            out += [(m[1], int(m[2]), pos + m.start()) for m in codes]
            pos += len(line) + 1
            continue
        found = list(ITEM.finditer(line))
        single = re.fullmatch(r"\s*(?:[-*•|]\s*)?" + ITEM.pattern + r"\s*\|?\s*", line)
        if single or len(found) >= 3:
            for m in found:
                name = re.sub(r"^\W+", "", m[1]).strip()
                if name:
                    out.append((name, int(m[2]), pos + m.start()))
        pos += len(line) + 1
    return out


def context_of(text, pos):
    """Nearest heading or table header above a position (else the page's first line),
    plus the prose between it and the position, which often says what the numbers count."""
    above = text[:pos]
    marks = list(re.finditer(r"^#{1,6} (.+)$|^\|([^\n]*)\|\s*\n\|\s*-{3}", above, re.M))
    if marks:
        h = marks[-1]
        title, start = h[1] or h[2], h.end()
    else:
        title, start = text.lstrip().split("\n", 1)[0][:200], 0
    line_start = above.rfind("\n") + 1
    prose = above[max(start, line_start - 300):line_start]
    prose = " ".join(x for x in prose.split("\n") if not ITEM.search(x) and len(CODE_ITEM.findall(x)) < 3)
    return (title + " " + prose + " " + above[line_start:])[:600]


def other_count(context, metric, entity):
    """True when the list says it counts something else ('number of events per discipline')."""
    m = re.search(r"\bnumber of (\w+)(?: per (\w+))?", norm(context))
    if not m:
        return False
    counted = terms(m[1])
    return bool(counted) and not counted & terms(metric)


def scope_years(scope):
    return re.findall(r"\b(?:1[5-9]\d\d|20\d\d)\b", scope or "")


def other_year(text, years):
    """The text names a year, but none of the asked years: it is about another edition."""
    found = set(re.findall(r"\b(?:1[5-9]\d\d|20\d\d)\b", text))
    return bool(years) and bool(found) and not found & set(years)


def running_numbers(values):
    """1, 2, 3, ... n in list order: ordinal numbers of a list, not counts."""
    return len(values) >= 4 and values == list(range(values[0], values[0] + len(values))) and values[0] in (0, 1)


def rank(facts, metric, extreme, tie="", entity="", years=()):
    """Filter, extreme and tie rule, in that order, over lists or tables.

    Lists are grouped by their heading. When a heading names the entity or metric,
    only those groups count, so per-sport event counts never compete with nations.
    With years, a source or list about another year (another edition) does not count,
    and a list whose numbers run 1, 2, 3 ... is a numbering, not a count.
    """
    candidates = []
    for f in facts:
        text = f.get("text", "")
        url = str(f.get("url") or (f.get("arguments") or {}).get("url", ""))
        if other_year(url.replace("_", " ") + " " + text[:300], years):
            continue
        groups = {}
        for name, value, pos in counted_items(text):
            context = context_of(text, pos)
            heading = ([m.start() for m in re.finditer(r"^#{1,6} ", text[:pos], re.M)] or [0])[-1]
            groups.setdefault(heading, []).append((name, value, pos, context))
        for items in groups.values():
            if running_numbers([v for _, v, _, _ in items]):
                continue
            for name, value, pos, context in items:
                if other_year(context[:200], years):
                    continue
                candidates.append((name, Decimal(value), f["id"], pos, context))
        for t in tables(text):
            m = column(t["header"], metric)
            if m is None:
                continue
            n = name_column(t["header"])
            for r, pos in zip(t["rows"], t["positions"]):
                if len(r) == len(t["header"]) and number(r[m]) is not None and r[n].strip():
                    if re.search(r"\btotal\b", norm(r[n])):
                        continue
                    candidates.append((r[n].strip(), number(r[m]), f["id"], pos, " ".join(t["header"])))
    if not candidates:
        return {"reason": f"no opened list or table gives {metric} per entry"}
    wanted = ENTITY_WORDS.get(entity, {entity}) | terms(metric)
    scored = [(len(terms(c[4]) & wanted), c) for c in candidates if not other_count(c[4], metric, entity)]
    best = max((s for s, _ in scored), default=0)
    if not best:
        # Lists of other counts (events per sport) never stand in for the asked list.
        return {"reason": f"no opened list or table gives {metric} per {entity or 'entry'}"}
    candidates = [c for s, c in scored if s == best]
    by_name = {}
    for name, value, fid, pos, _ in candidates:
        by_name.setdefault(norm(name), (name, value, fid, pos))
    pick = max if extreme == "max" else min
    top = pick(v for _, v, _, _ in by_name.values())
    ties = sorted((x for x in by_name.values() if x[1] == top), key=lambda x: norm(x[0]))
    if len(ties) > 1 and tie != "alphabetical":
        return {"reason": "tie without a tie rule: " + ", ".join(x[0] for x in ties), "ties": [x[0] for x in ties]}
    basis = "name"
    if len(ties) > 1 and all(re.fullmatch(r"[A-Z]{2,3}", x[0]) for x in ties):
        # Codes stand for names: break the tie by the names when the evidence gives them.
        names = {x[0]: name_for_code(facts, x[0]) for x in ties}
        if all(names.values()):
            ties = sorted(ties, key=lambda x: norm(names[x[0]]))
        else:
            basis = "code"
    name, value, fid, pos = ties[0]
    # A list that runs to the end of a partial read may continue in an unread part.
    offsets = {f.get("offset") for f in facts}
    cut = [f["id"] for f in facts
           if f.get("next_offset") and f["next_offset"] not in offsets
           and any(c[2] == f["id"] and c[3] > len(f.get("text", "")) - 300 for c in candidates)]
    result = {"name": name, "value": str(value), "fact_id": fid, "position": pos,
              "ties": [x[0] for x in ties], "entries": len(by_name), "tie_basis": basis}
    if cut:
        result["incomplete"] = cut
    return result


def name_for_code(facts, code):
    """The name given for a code in the evidence: 'Name (ABC)' or a table row with both."""
    for f in facts:
        text = f.get("text", "")
        m = re.search(r"([A-ZÀ-Þ][^\n()|,;]{1,60}?)\s*\(" + re.escape(code) + r"\)", text)
        if m:
            return m[1].strip()
        for t in tables(text):
            for r in t["rows"]:
                cells = [c.strip() for c in r]
                if code in cells:
                    names = [c for c in cells if c != code and re.search(r"[a-z]", c)]
                    if names:
                        return names[0]
    return ""


def code_for(facts, name, system=""):
    """A code of the requested system given for a name: 'Name (ABC)' or a table row.

    With a system (IOC, ISO, FIFA ...), a table must name it in the code column and an
    inline 'Name (ABC)' must stand on a page or line that names the system.
    """
    key = norm(name)
    word = norm(system).split()[0] if system and norm(system).split() else ""
    word = "" if word in {"country", "code"} else word
    for f in facts:
        text = f.get("text", "")
        url = f.get("url") or (f.get("arguments") or {}).get("url", "")
        head = norm(str(url).replace("_", " ") + " " + text[:200])
        for m in re.finditer(r"([A-ZÀ-Þ][^\n()|]{1,60}?)\s*\(([A-Z]{2,3})\)", text):
            if norm(m[1]).strip() != key:
                continue
            near = norm(text[max(0, m.start() - 200):m.end() + 60])
            if word and word not in head.split() and word not in near.split():
                continue
            return {"code": m[2], "fact_id": f["id"], "position": m.start()}
        for t in tables(text):
            codes = [i for i, h in enumerate(t["header"]) if re.search(r"\bcode\b", norm(h))
                     or (word and word in norm(h).split())]
            if word:
                named = [i for i in codes if word in norm(t["header"][i]).split()]
                codes = named or ([i for i in codes] if word in head.split() else [])
            for r, pos in zip(t["rows"], t["positions"]):
                if len(r) != len(t["header"]):
                    continue
                if any(norm(c).strip() == key for c in r):
                    for i in codes:
                        if re.fullmatch(r"[A-Z]{2,3}", r[i].strip()):
                            return {"code": r[i].strip(), "fact_id": f["id"], "position": pos}
        # A window cut from a code list loses its header: then the page itself must be a list
        # of codes of the requested system, and the row's first cell is the code.
        if "code" in head.split() or "codes" in head.split():
            if word and word not in head.split():
                continue
            pos = 0
            for line in text.split("\n"):
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                if len(cells) >= 2 and re.fullmatch(r"[A-Z]{2,3}", cells[0]) \
                        and any(norm(c).strip() == key for c in cells[1:3]):
                    return {"code": cells[0], "fact_id": f["id"], "position": pos}
                pos += len(line) + 1
    return None


YEAR_LINE = re.compile(r"^\s*(1[5-9]\d\d|20\d\d)\s*$")


def line_groups(text):
    """Entries written as a year line followed by one or two short lines (name, country).

    Returned like a table with header Year | Name | Country, only when the structure
    is unambiguous: at least three groups and most groups of the same length.
    """
    lines = text.split("\n")
    pos, offsets = 0, []
    for line in lines:
        offsets.append(pos)
        pos += len(line) + 1
    groups = []
    k = 0
    while k < len(lines):
        if YEAR_LINE.match(lines[k]):
            body = []
            j = k + 1
            while j < len(lines) and len(body) < 3 and not YEAR_LINE.match(lines[j]) and lines[j].strip():
                if len(lines[j].strip()) > 60 or lines[j].lstrip().startswith(("#", "|")):
                    break
                body.append(lines[j].strip())
                j += 1
            groups.append((offsets[k], lines[k].strip(), body))
            k = j
        else:
            k += 1
    if len(groups) < 3:
        return []
    sizes = [len(b) for _, _, b in groups]
    common = max(set(sizes), key=sizes.count)
    if common not in (1, 2) or sizes.count(common) < 0.7 * len(groups):
        return []
    rows = [[y] + (b + [""] * (2 - len(b)))[:2] for _, y, b in groups if 1 <= len(b) <= 2]
    positions = [p for p, _, b in groups if 1 <= len(b) <= 2]
    return [{"header": ["Year", "Name", "Country"], "rows": rows, "positions": positions,
             "heading": "", "kind": "lines"}]


def defunct_state(value, year=None):
    """True when value names a state that no longer exists and existed in year."""
    key = norm(re.sub(r"\[[^\]]*\]", "", value)).strip(" .")
    span = DEFUNCT.get(key)
    if not span:
        return False
    return year is None or span[0] <= year <= span[1]


def defunct_rows(facts, attribute, period):
    """Rows within the period whose attribute names a defunct state of that time."""
    hits, checked = [], 0
    for f in facts:
        for t in tables(f.get("text", "")) + line_groups(f.get("text", "")):
            header = [norm(h) for h in t["header"]]
            col = next((i for i, h in enumerate(header) if attribute in h or h in {"country", "nationality", "nation"}), None)
            year_col = next((i for i, h in enumerate(header) if re.search(r"\b(?:year|season|date)\b", h)), None)
            if col is None or year_col is None:
                continue
            for r, pos in zip(t["rows"], t["positions"]):
                if len(r) != len(t["header"]):
                    continue
                y = re.search(r"\b(\d{4})\b", r[year_col])
                if not y:
                    continue
                year = int(y[1])
                if period and not (period[0] <= year <= period[1]):
                    continue
                checked += 1
                if defunct_state(r[col], year):
                    hits.append(dict(fact_id=f["id"], row=r, header=t["header"], year=year, position=pos,
                                     name=r[name_column(t["header"]) if name_column(t["header"]) != col else 1]))
    return hits, checked


def operation_table(text):
    """Parse a binary operation table '|*|a|b|...' with labelled rows."""
    rows = [[c.strip() for c in line.strip().strip("|").split("|")]
            for line in text.splitlines() if line.strip().startswith("|")]
    rows = [r for r in rows if not all(re.fullmatch(r":?-{2,}:?", c) for c in r)]
    if len(rows) < 3:
        return None
    labels = rows[0][1:]
    if not labels or len(set(labels)) != len(labels):
        return None
    table = {}
    for r in rows[1:]:
        if len(r) != len(labels) + 1 or r[0] not in labels:
            return None
        table[r[0]] = dict(zip(labels, r[1:]))
    if set(table) != set(labels):
        return None
    return labels, table


def commutativity(text):
    """Compare every unordered pair in both directions and report all operands involved."""
    parsed = operation_table(text)
    if not parsed:
        return None
    labels, table = parsed
    pairs = []
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            if table[a][b] != table[b][a]:
                pairs.append((a, b, table[a][b], table[b][a]))
    involved = sorted({x for a, b, _, _ in pairs for x in (a, b)}, key=labels.index)
    return {"elements": labels, "pairs_checked": len(labels) * (len(labels) - 1) // 2,
            "counterexamples": [f"{a}*{b}={x}, {b}*{a}={y}" for a, b, x, y in pairs],
            "involved": involved}


def scope_terms(scope):
    """Distinctive words of a scope like '1977 regular season' or 'the 2001 Giants'."""
    return sorted(t for t in terms(scope) if t not in {"regular", "season", "postseason"})
