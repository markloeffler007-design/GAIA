"""Check historical numbered lists against source text before model approval."""
import re
import unicodedata


def normalized(text):
    return "".join(c for c in unicodedata.normalize("NFKD", text.casefold())
                   if not unicodedata.combining(c))


def requested_year(question):
    match = re.search(r"\bas of\s+(?:[a-z]+\s+)?((?:19|20)\d{2})\b", question, re.I)
    return match[1] if match else ""


def adjacent_subject(question):
    found = re.search(r"\bnumber\s+(?:immediately\s+)?before and after\s+(.+?)['’]s number\b",
                      question, re.I)
    return found[1] if found else ""


def scope_lines(page):
    return [s.strip()[:240] for s in page.splitlines()
            if len(s.strip()) <= 240
            and not re.search(r"\bselect\s+(?:a\s+)?season\b|\bstatistics\s*\(through", s, re.I)
            and re.search(
                r"\b(?:season|roster|squad|kader|as of|update|player list)\b", s, re.I)
            and re.search(r"\b(?:19|20)\d{2}\b", s)][:12]


def numbered_rows(text):
    # Number / role / name on consecutive lines, or a pipe-delimited row.
    token = r"[^\W\d_][^\n|]{0,80}"
    row = rf"^\s*(\d{{1,3}})[ \t]*(?:\n|\|)[ \t]*({token})[ \t]*(?:\n|\|)[ \t]*({token})"
    for m in re.finditer(row, text, re.M):
        yield int(m[1]), normalized(m[2].strip()), set(re.findall(r"[^\W\d_]+", normalized(m[3])))


def check_rows(question, answer, sources):
    subject = adjacent_subject(question)
    if not subject:
        return ""
    year = requested_year(question)
    names = [set(re.findall(r"[^\W\d_]+", normalized(x))) for x in answer.split(",")]
    subject_words = set(re.findall(r"[^\W\d_]+", normalized(subject)))
    if len(names) != 2 or not all(names):
        return "Return the two names in ascending number order."
    for url in {s["url"] for s in sources}:
        group = [s for s in sources if s["url"] == url]
        text = "\n".join(s["text"] for s in group)
        scopes = scope_lines(text) + [line for s in group for line in s.get("period_context", [])]
        years = set(re.findall(r"\b(?:19|20)\d{2}\b", " ".join(scopes)))
        if year and years != {year}:
            continue
        rows = [r for s in group for r in numbered_rows(s["text"])]
        for number, role, owner in rows:
            if not subject_words <= owner:
                continue
            neighbors = [{frozenset(w) for n, r, w in rows if n == wanted and r == role}
                         for wanted in (number-1, number+1)]
            if all(len(matches)==1 and expected <= next(iter(matches))
                   for expected,matches in zip(names,neighbors)):
                return ""
    return (f"Find a dated {year} roster or numbered list showing {subject} and both "
            "adjacent numbers with the corresponding names and roles in readable rows.")


def archive_priority(url, year):
    """Reserve a read for a dated collection when the URL identifies one."""
    from urllib.parse import unquote, urlsplit

    path = unquote(urlsplit(url).path).lower()
    return bool(year and re.search(r"(?:^|[/_-])" + year + r"(?:[/_.-]|$)", path)
                and re.search(r"(?:^|/)(?:rosters?|squads?|kader|lineups?)(?:/|\.|$)", path))


def historical_order(order, candidates, seeds, question):
    if not adjacent_subject(question):
        return order
    year = requested_year(question)
    archive = next((i for i in order if archive_priority(candidates[i]["url"], year)), None)
    if archive is None:
        return order
    preferred = [i for i in order if candidates[i]["url"] in seeds]
    return list(dict.fromkeys(preferred + [archive] + order))


def missing_number_query(question, page):
    """Use a dated roster heading to search for its missing uniform-number column."""
    year = requested_year(question)
    if not year or not adjacent_subject(question):
        return ""
    header = re.search(r"^Player\s*\|([^\n]+)$", page, re.M | re.I)
    if not header or re.search(r"#|jersey|uniform|number|背番号|\bno\.", header[1], re.I):
        return ""
    if next(numbered_rows(page), None):
        return ""
    title = re.search(rf"^{year}\s+([^\n|]{{2,80}}?)\s+Roster\s*$", page, re.M | re.I)
    if not title:
        return ""
    team = title[1].strip()
    if "japan" in page[:1200].lower():
        return f'{team} {year} 選手名鑑 背番号 投手'
    return f'"{team}" {year} "uniform number" roster'
