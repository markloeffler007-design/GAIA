"""One character coordinate system for source reads and search results."""

import calendar
import re
from datetime import date
from urllib.parse import parse_qs, unquote, urlsplit

import httpx
import regex
from bs4 import BeautifulSoup
from fastmcp.exceptions import ToolError

from webagent.gaia import cached_reader, read_text as fetch_text
from webagent.research import fact_chars, passage
from webagent.rowcheck import MONTHS, lookup_snapshot, snapshot_date
from webagent.server import RESEARCH_UA

from .calculation import matches, operands


MONTH_NAMES = MONTHS | dict(januar=1, februar=2, märz=3, mai=5, juni=6, juli=7,
                            oktober=10, dezember=12)


def end_date(value):
    value = value.strip()
    if re.fullmatch(r"\d{4}-\d\d-\d\d", value):
        return date.fromisoformat(value).isoformat()
    match = re.fullmatch(r"(?:(\w+)\s+)?(\d{4})", value.casefold())
    if not match or (match[1] and match[1] not in MONTH_NAMES):
        raise ValueError("Expected YYYY-MM-DD, month YYYY or YYYY")
    year, month = int(match[2]), MONTH_NAMES.get(match[1], 12)
    return date(year, month, calendar.monthrange(year, month)[1]).isoformat()


def cutoff(question):
    match = re.search(
        r"\b(?:as of|at the end of|stand(?: am)?|zum(?: ende(?: des jahres)?)?)"
        r"[:\s]+((?:(?:" + "|".join(MONTH_NAMES) + r")\s+)?\d{4}(?:-\d\d-\d\d)?)\b",
        question, re.I,
    ) or re.search(r"\b(?:latest (\d{4}) version|(?:in|im jahr|ende) (\d{4}))\b", question, re.I)
    return end_date(match[1] or match[2]) if match else ""


def render(html, tables_only=False):
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.select("script,style,svg,.mw-editsection,.navbox,sup.reference"):
        tag.decompose()
    for table in reversed(soup.select("table")):
        rows = []
        for tr in table.select("tr"):
            cells = tr.find_all(["td", "th"], recursive=False)
            if cells:
                rows.append(
                    [" ".join(c.stripped_strings).replace("|", "&#124;") for c in cells]
                )
        if not rows:
            table.decompose()
            continue
        width = max(map(len, rows))
        if len(rows[0]) < width or not table.select_one("tr th"):
            rows.insert(0, [f"Column {i + 1}" for i in range(width)])
        rows.insert(1, ["---"] * width)
        table.string = "\n".join(
            "| " + " | ".join(row + [""] * (width - len(row))) + " |" for row in rows
        )
    for h in soup.select("h1,h2,h3,h4,h5,h6"):
        h.string = "#" * int(h.name[1]) + " " + h.get_text(" ", strip=True)
    if tables_only:
        return "\n".join(
            t.get_text(strip=True) for t in soup.select("h1,h2,h3,h4,h5,h6,table")
        )
    for br in soup.select("p,li,h1,h2,h3,h4,h5,h6,br,table"):
        br.insert_before("\n")
        br.insert_after("\n")
    return "\n".join(
        " ".join(line.split())
        for line in soup.get_text(" ").splitlines()
        if line.strip()
    )


@cached_reader
async def read_text(url, entry):
    u = urlsplit(url)
    host = u.hostname or ""
    captured = snapshot_date(url)
    if captured:
        entry.update(snapshot_date=end_date(captured), source_kind="archive")
    if not re.fullmatch(r"[a-z-]{2,20}\.wikipedia\.org", host):
        if entry["tables_only"]:
            from webagent.server import fetch_page

            if entry["as_of"] and not captured:
                day = entry["as_of"]
                snapshot = await lookup_snapshot(url, day[:4], int(day[5:7]))
                if not snapshot or not snapshot_date(snapshot) or snapshot_date(snapshot) > day:
                    raise ToolError("No matching historical table")
                entry.update(permalink=snapshot, url=snapshot)
                return await read_text(snapshot, entry)

            html = await fetch_page(url, detailed=True)
            if isinstance(html, bytes):
                raise ToolError("tables_only requires HTML")
            return render(html, True)
        return await fetch_text(url, entry)

    query = parse_qs(u.query)
    title = (
        unquote(u.path[6:])
        if u.path.startswith("/wiki/")
        else query.get("title", [""])[0]
    )
    old = query.get("oldid", [""])[0]
    day = entry["as_of"]
    async with httpx.AsyncClient(
        timeout=15, headers={"User-Agent": RESEARCH_UA}
    ) as http:

        async def api(**params):
            r = await http.get(
                f"https://{host}/w/api.php",
                params={"format": "json", "formatversion": 2, **params},
            )
            body = r.raise_for_status().json()
            if "error" in body:
                raise ToolError(str(body["error"].get("info")))
            return body

        if old or day:
            if old:
                params = {"revids": int(old)}
            else:
                params = dict(
                    titles=title,
                    redirects=1,
                    rvlimit=1,
                    rvdir="older",
                    rvstart=date.fromisoformat(day).isoformat() + "T23:59:59Z",
                )
            result = await api(
                action="query", prop="revisions", rvprop="ids|timestamp", rvslots="main", **params
            )
            pages = result.get("query", {}).get("pages") or [{}]
            revisions = sorted(
                (r for r in pages[0].get("revisions", [])
                 if not day or end_date(r["timestamp"][:10]) <= day),
                key=lambda r: r["timestamp"], reverse=True,
            )
            if not revisions:
                if day and title and not old:
                    snapshot = await lookup_snapshot(url, day[:4], int(day[5:7]), http=http)
                    if snapshot and snapshot_date(snapshot) and snapshot_date(snapshot) <= day:
                        entry.update(permalink=snapshot, url=snapshot)
                        return await read_text(snapshot, entry)
                raise ToolError("No matching historical revision")
            old = revisions[0]["revid"]
            entry.update(
                revision_id=old,
                revision_timestamp=revisions[0]["timestamp"],
                source_kind="revision",
                revision=old,
                timestamp=revisions[0]["timestamp"],
                permalink=f"https://{host}/w/index.php?oldid={old}",
            )
            if day and "revids" not in params:
                entry["as_of_verified"] = day
        params = {"oldid": old} if old else {"page": title, "redirects": 1}
        parsed = (await api(action="parse", prop="text" if entry.pop("revision_only", False) else "text|sections", **params))["parse"]
        entry["sections"] = [s["line"] for s in parsed.get("sections", [])][:50]
        return render(parsed["text"], entry["tables_only"])


def loose_hits(text, find, start, end, budget):
    """A literal phrase of several words that never occurs: the lines sharing most of its words.

    Models often search for a description ("list of athletes per country") instead of page text.
    Only lines with at least half of the phrase's content words (two or more) qualify.
    """
    from .spans import terms

    def stems(words):
        return {w[:5] for w in words if len(w) > 3 and not w.isdigit()}

    want = stems(terms(find))
    if len(want) < 3:
        return []
    need = max(2, (len(want) + 1) // 2)
    scored = []
    pos = start
    for line in text[start:end].split("\n"):
        score = len(want & stems(terms(line)))
        if score >= need:
            scored.append((score, pos, line))
        pos += len(line) + 1
    hits, used = [], 0
    for score, pos, line in sorted(scored, key=lambda x: (-x[0], x[1]))[:5]:
        a, b = max(start, pos - 120), min(end, pos + max(len(line), 300))
        room = budget - used
        if room <= 0:
            break
        b = min(b, a + room)
        hits.append(dict(offset=pos, end=pos + len(line), context_offset=a, text=text[a:b], score=score))
        used += b - a + 1
    return sorted(hits, key=lambda h: h["offset"])


OUTLINE_LIMIT = 40


def outline(text, limit=OUTLINE_LIMIT):
    """Bounded directory of a long document: headings and table heads with absolute offsets.

    Lets the agent jump to a later section (e.g. a participant list after a medal table)
    instead of reading on blindly. Only structure is listed, never the section text.
    """
    out = []
    pos = 0
    previous = ""
    for line in text.split("\n"):
        stripped = line.strip()
        h = re.match(r"#{1,6} (.+?)\s*$", stripped)
        if h:
            out.append(dict(kind="heading", offset=pos, heading=h[1][:120]))
        elif stripped.startswith("|") and not previous.startswith("|") and stripped.count("|") >= 3:
            cols = [c.strip() for c in stripped.strip("|").split("|")]
            out.append(dict(kind="table", offset=pos, columns=" | ".join(cols)[:160]))
        previous = stripped
        pos += len(line) + 1
        if len(out) >= limit:
            break
    return out


def window(text, offset, section, find, focus, expression, max_chars=None):
    budget = fact_chars(max_chars)
    start, end = 0, len(text)
    if section:
        h = re.search(
            r"^(#{1,6} )?" + re.escape(section.strip()) + r"[ \t]*$", text, re.I | re.M
        )
        if not h:
            # Accept a heading that contains the requested words, e.g. a suffix.
            h = re.search(
                r"^(#{1,6} )[^\n]*" + re.escape(section.strip()) + r"[^\n]*$",
                text, re.I | re.M,
            )
        if not h:
            # A guessed heading must not discard the page. Read it without the section.
            result = window(text, offset, "", find, focus, expression, max_chars)
            result["section_missing"] = section
            result["headings"] = re.findall(r"^#{1,6} (.+?)[ \t]*$", text, re.M)[:40]
            return result
        start = h.start()
        level = len(h[1] or "#######") - 1
        following = re.compile(r"^#{1," + str(level) + r"} ", re.M).search(
            text, h.end()
        )
        if following:
            end = following.start()
    offset = min(end, max(start, offset))
    if find:
        # Regex is model input. Bound both pattern size and matching time.
        if len(find) > 250:
            raise ToolError("Search pattern too long")
        pattern = find[3:] if find.startswith("re:") else regex.escape(find)
        hits = []
        try:
            for m in regex.compile(pattern, regex.I | regex.M).finditer(
                text, offset, end, timeout=0.25
            ):
                if m.start() == m.end():
                    raise ToolError("Empty match")
                if len(hits) == 5 or sum(len(h["text"]) + 1 for h in hits) >= budget:

                    break
                a, b = max(start, m.start() - 175), min(end, m.start() + 250)
                room = budget - sum(len(h["text"]) + 1 for h in hits)
                a = max(a, m.start() - max(0, (room - len(m.group())) // 2))
                b = min(b, a + room)
                hits.append(
                    dict(
                        offset=m.start(), end=m.end(), context_offset=a, text=text[a:b]
                    )
                )
            else:
                m = None
        except (regex.error, TimeoutError) as exc:
            raise ToolError(f"Invalid or expensive pattern: {exc}") from exc
        if not hits and not find.startswith("re:"):
            hits = loose_hits(text, find, offset, end, budget)
            if hits:
                return dict(text="\n".join(h["text"] for h in hits), hits=hits, offset=offset,
                            next_offset=None, loose=True)
        return dict(
            text="\n".join(h["text"] for h in hits),
            hits=hits,
            offset=offset,
            next_offset=m.start() if m else None,
        )
    if not offset and not section and "studio albums" in focus.lower():
        heading = re.search(r"^#+ Studio albums$", text, re.I | re.M)
        if heading:
            return window(text, offset, "Studio albums", find, focus, expression, budget)
    if not offset and not section:
        h = (
            re.search(
                r"^#* *" + re.escape(focus.strip()) + r"[ \t]*$", text, re.M | re.I
            )
            if focus
            else None
        )
        if h:
            offset = h.start()
        elif len(text) > budget:
            anchor = (
                next(matches(text, operands(expression[:250])), None)
                if expression
                else None
            )
            if anchor:
                offset = max(0, anchor[1].start() - 300)
            elif focus:
                return dict(text=passage(text, "", focus, budget), offset=0,
                            next_offset=budget)
    stop = min(offset + budget, end)
    return dict(
        text=text[offset:stop], offset=offset, next_offset=stop if stop < end else None
    )
