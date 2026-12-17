"""Check historical numbered lists against source text before model approval."""
import re
import unicodedata

from .heuristics import optional


def normalized(text):
    return "".join(c for c in unicodedata.normalize("NFKD", text.casefold())
                   if not unicodedata.combining(c))


def requested_year(question):
    match = re.search(r"\bas of\s+(?:[a-z]+\s+)?((?:19|20)\d{2})\b", question, re.I)
    return match[1] if match else ""


MONTHS = {m: i for i, m in enumerate(
    "january february march april may june july august september october november december".split(), 1)}


def requested_month(question):
    """Month number from 'as of July 2023', or 0 when only a year is given."""
    match = re.search(r"\bas of\s+([a-z]+)\s+(?:19|20)\d{2}\b", question, re.I)
    return MONTHS.get(match[1].casefold(), 0) if match else 0


SNAPSHOT = re.compile(r"^https?://web\.archive\.org/web/((?:19|20)\d{2})(\d{2})(\d{2})\d*[a-z_]*/", re.I)


def snapshot_date(url):
    """ISO date of an Internet Archive replay URL, else an empty string."""
    match = SNAPSHOT.match(url)
    return "-".join(match.groups()) if match else ""


def snapshot_scope(url):
    date = snapshot_date(url)
    return f"Archived snapshot {date} roster" if date else ""


def snapshot_matches(scope, year, month=0, tolerance=2):
    """True when an 'Archived snapshot YYYY-MM-DD' line lies near the requested period."""
    found = re.search(r"Archived snapshot (\d{4})-(\d{2})-\d{2}", scope)
    if not found or not year:
        return False
    if not month:
        return found[1] == year
    return abs((int(found[1]) - int(year)) * 12 + int(found[2]) - month) <= tolerance


def roster_like(url, title=""):
    from urllib.parse import unquote, urlsplit

    path = unquote(urlsplit(url).path).lower()
    return bool(re.search(r"roster|rst_|squad|kader|player[-_ ]?list|players/active|uniform|背番号|選手", path)
                or re.search(r"\b(?:roster|squad|player list)\b", title, re.I))


async def lookup_snapshot(url, year, month=0, http=None):
    """Closest Internet Archive capture of url to the requested period, or ''."""
    import httpx

    if not year or snapshot_date(url):
        return ""
    stamp = f"{year}{month or 6:02d}15"
    api = "https://archive.org/wayback/available"
    try:
        if http is None:
            async with httpx.AsyncClient(timeout=12, trust_env=False) as client:
                reply = await client.get(api, params={"url": url, "timestamp": stamp})
        else:
            reply = await http.get(api, params={"url": url, "timestamp": stamp})
        reply.raise_for_status()
        closest = reply.json().get("archived_snapshots", {}).get("closest") or {}
    except (httpx.HTTPError, ValueError):
        return ""
    found = closest.get("url", "")
    if not closest.get("available") or not snapshot_date(found.replace("http://", "https://", 1)):
        return ""
    return found.replace("http://", "https://", 1)


@optional("")
def adjacent_subject(question):
    found = re.search(r"\bnumber\s+(?:immediately\s+)?before and after\s+(.+?)['’]s number\b",
                      question, re.I)
    return found[1] if found else ""


DATE_LINE = re.compile(
    r"^(?:[A-Za-z]+day,?\s+)?[A-Za-z]{3,9}\.?\s+\d{1,2},?\s+(?:19|20)\d{2}$")


def scope_lines(page):
    lines = [s.strip()[:240] for s in page.splitlines()
             if len(s.strip()) <= 240
             and not re.search(r"\bselect\s+(?:a\s+)?season\b|\bstatistics\s*\(through", s, re.I)
             and re.search(
                 r"\b(?:season|roster|squad|kader|as of|update|player list)\b", s, re.I)
             and re.search(r"\b(?:19|20)\d{2}\b", s)]
    # A bare date such as "Wednesday, July 15, 2026" in the page header dates the list.
    head = [s.strip() for s in page.splitlines()[:15] if DATE_LINE.match(s.strip())]
    return (head + lines)[:12]


NUMBER_HEADERS = {"no", "no.", "#", "number", "jersey", "uniform number", "uniform no.", "背番号", "番号"}
NAME_HEADERS = {"name", "player", "player name", "選手", "選手名", "名前"}
ROLE_HEADERS = {"pos", "pos.", "position", "role", "ポジション"}


def table_header(page):
    """First pipe-delimited header row that names a number and a name column."""
    for line in page.splitlines():
        cells = [c.strip().casefold() for c in line.split("|")]
        if len(cells) > 2 and set(cells) & NUMBER_HEADERS and set(cells) & NAME_HEADERS:
            return line
    return ""


def table_rows(text):
    layout = None
    for line in text.splitlines():
        cells = [c.strip() for c in line.split("|")]
        folded = [c.casefold() for c in cells]
        if len(cells) > 2 and set(folded) & NUMBER_HEADERS and set(folded) & NAME_HEADERS:
            layout = (next(i for i, c in enumerate(folded) if c in NUMBER_HEADERS),
                      next(i for i, c in enumerate(folded) if c in NAME_HEADERS),
                      next((i for i, c in enumerate(folded) if c in ROLE_HEADERS), None))
            continue
        if layout is None:
            continue
        if len(cells) < 2:
            layout = None
            continue
        number, name, role = layout
        if max(number, name) >= len(cells):
            continue
        found = re.fullmatch(r"#?\s*(\d{1,3})", cells[number])
        if found and cells[name]:
            yield (int(found[1]), normalized(cells[role]) if role is not None and role < len(cells) else "",
                   set(re.findall(r"[^\W\d_]+", normalized(cells[name]))))


def numbered_rows(text):
    # Number / role / name on consecutive lines, or a pipe-delimited row.
    token = r"[^\W\d_][^\n|]{0,80}"
    row = rf"^\s*(\d{{1,3}})[ \t]*(?:\n|\|)[ \t]*({token})[ \t]*(?:\n|\|)[ \t]*({token})"
    for m in re.finditer(row, text, re.M):
        yield int(m[1]), normalized(m[2].strip()), set(re.findall(r"[^\W\d_]+", normalized(m[3])))
    # NPB style: "18 Pitcher" followed by the name on the next line.
    inline = rf"^[ \t]*(\d{{1,3}})[ \t]+([^\W\d_][^\n|,]{{0,30}})[ \t]*\n[ \t]*({token})[ \t]*$"
    for m in re.finditer(inline, text, re.M):
        yield int(m[1]), normalized(m[2].strip()), set(re.findall(r"[^\W\d_]+", normalized(m[3])))
    yield from table_rows(text)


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
        context = [line for s in group for line in s.get("period_context", [])]
        archived = [line for line in context if line.startswith("Archived snapshot")]
        if archived:
            # The capture date is authoritative; page text may mention later seasons.
            if year and not any(snapshot_matches(line, year, requested_month(question)) for line in archived):
                continue
        else:
            scopes = scope_lines(text) + context
            years = set(re.findall(r"\b(?:19|20)\d{2}\b", " ".join(scopes)))
            if year and years != {year}:
                continue
        rows = [r for s in group
                for r in numbered_rows((s.get("header", "") + "\n" if s.get("header") else "") + s["text"])]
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

    if year and snapshot_date(url).startswith(year):
        return True
    path = unquote(urlsplit(url).path).lower()
    return bool(year and re.search(r"(?:^|[/_-])" + year + r"(?:[/_.-]|$)", path)
                and re.search(r"(?:^|/)(?:rosters?|squads?|kader|lineups?)(?:/|\.|$)", path))


def historical_order(order, candidates, seeds, question):
    if not adjacent_subject(question):
        return order
    year = requested_year(question)
    archive = next((i for i in order if archive_priority(candidates[i]["url"], year)), None)
    preferred = [i for i in order if candidates[i]["url"] in seeds]
    if archive is not None:
        preferred.append(archive)
    if year:
        # A live roster can lead directly to a historical capture.
        roster = next((i for i in order if i not in preferred
                       and roster_like(candidates[i]["url"], candidates[i].get("title", ""))), None)
        if roster is not None:
            preferred.append(roster)
    return list(dict.fromkeys(preferred + order))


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


def adjacent_surnames(question, evidence):
    """Derive a draft only from unambiguous surname-first numbered lists."""
    subject = adjacent_subject(question)
    if not subject or not re.search(r"\b(?:last names|surnames) only\b", question, re.I):
        return None
    target = sorted(normalized(subject).split())
    candidates = {}
    pattern = re.compile(
        r"^(\d{1,3})(?:[ \t]+|\n)([^\W\d_]+)\n([^,\n|]+),[ \t]*([^,\n|]+)$", re.M
    )
    for source in evidence:
        rows = {}
        for match in pattern.finditer(source["text"]):
            number, role, surname, given = match.groups()
            if role.casefold() + "s" not in question.casefold().split():
                continue
            rows.setdefault(int(number), set()).add((role.casefold(), surname.strip(), given.strip()))
        for number, owners in rows.items():
            if len(owners) != 1:
                continue
            role, surname, given = next(iter(owners))
            if sorted(normalized(surname + " " + given).split()) != target:
                continue
            neighbors = [rows.get(n, set()) for n in (number - 1, number + 1)]
            if any(len(group) != 1 for group in neighbors):
                continue
            pair = [next(iter(group)) for group in neighbors]
            if any(row[0] != role for row in pair):
                continue
            answer = ", ".join(row[1] for row in pair)
            if not check_rows(question, answer, [source]):
                candidates[answer] = source["id"]
    return next(iter(candidates.items())) if len(candidates) == 1 else None
