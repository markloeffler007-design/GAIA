"""Evidence spans: sentences, entries, tables, relevant windows and quote checks.

Everything here works on the text that a tool actually returned. A span carries
its absolute position in that text, so a citation can be checked in code.
"""

import re
import unicodedata
from dataclasses import dataclass

from .headers import clean_headers

STOP = set(
    """a an and are as at be been by did do does for from had has have how in is it its
    of on or that the their there this to was were what when where which who whom whose
    why with would you your give provide only just please answer name first last
    surname using use version english latest same""".split()
)
METADATA = re.compile(
    r"[{}]|\bproperty get\b|\bAnonymous User\b|\"[\w:-]+\"\s*:|\bshowtoc\b"
    r"|^\s*(?:by|author|authors|contributors?|edited by|posted by|written by)\s*[:\-]",
    re.I,
)
NUMBER_WORDS = {
    w: i
    for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen "
        "fourteen fifteen sixteen seventeen eighteen nineteen".split()
    )
} | {
    w: 10 * i
    for i, w in enumerate(
        "twenty thirty forty fifty sixty seventy eighty ninety".split(), 2
    )
}


def norm(text):
    """Case, accent and whitespace folding for comparisons, positions not kept."""
    text = unicodedata.normalize("NFKD", str(text).casefold())
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[\u2018\u2019\u201a\u201b`´]", "'", text)
    text = re.sub(r"[\u201c\u201d\u201e\u00ab\u00bb]", '"', text)
    text = re.sub(r"[\u2010-\u2015]", "-", text)
    return " ".join(text.split())


def tokens(text):
    return re.findall(r"\d+(?:\.\d+)?|[^\W\d_]+", norm(text))


def terms(text):
    """Content words of a question, with a crude plural fold."""
    out = set()
    for t in tokens(text):
        if t in STOP or (len(t) < 3 and not t.isdigit()):
            continue
        out.add(t)
        if len(t) > 4 and t.endswith("s") and not t.endswith("ss"):
            out.add(t[:-1])
    return out


def spoken_numbers(text):
    """Rewrite spelled-out English numbers ("one hundred thirty two") as digits.

    "and" joins only after hundred or thousand, so "thirty two and five" stays two numbers.
    """
    scale = {"hundred": 100, "thousand": 1000}
    words = list(re.finditer(r"[A-Za-z]+", text))
    out = []
    last = 0
    i = 0
    while i < len(words):
        w = words[i][0].lower()
        if w not in NUMBER_WORDS:
            i += 1
            continue
        total = current = 0
        prev = None
        j = i
        end = words[i].end()
        while j < len(words):
            word = words[j][0].lower()
            gap = text[end:words[j].start()] if j > i else ""
            if j > i and not re.fullmatch(r"[\s-]*", gap):
                break
            if word == "and" and prev in scale and j + 1 < len(words) \
                    and words[j + 1][0].lower() in NUMBER_WORDS:
                end = words[j].end()
                j += 1
                continue
            if word in NUMBER_WORDS:
                value = NUMBER_WORDS[word]
                if prev is not None and prev not in scale and (
                    value >= 10 or NUMBER_WORDS.get(prev, 0) < 20
                ):
                    break
                current += value
            elif word in scale and prev is not None:
                if word == "hundred":
                    current = max(1, current) * 100
                else:
                    total += max(1, current) * 1000
                    current = 0
            else:
                break
            prev = word
            end = words[j].end()
            j += 1
        out.append(text[last:words[i].start()])
        out.append(str(total + current))
        last = end
        i = j
    out.append(text[last:])
    return "".join(out)


@dataclass
class Unit:
    start: int
    end: int
    text: str
    kind: str  # "sentence", "row", "header", "heading", "marker"
    table: int = -1  # index of the table for rows and headers


# Abbreviations that never end a sentence before a capitalized word.
TITLES = {"dr", "mr", "mrs", "ms", "prof", "rev", "gen", "col", "capt", "lt", "sgt", "hon", "no", "nos",
          "vol", "pp", "fig", "figs", "ca", "cf", "approx", "e.g", "i.e", "vs"}
# Place prefixes (Saint, Mount, Fort). After a capitalized word, St. is a street and may end a sentence.
PLACES = {"st", "ste", "sts", "mt", "ft"}


def abbreviation_before(line, end):
    """True if the period at line[end-1] closes an abbreviation, not a sentence."""
    if line[end - 1:end] != ".":
        return False
    m = re.search(r"([\w.]+)\.$", line[:end])
    if not m:
        return False
    word = m[1]
    if len(word) == 1 and word.isupper():
        return True  # initial: J. R. Tolkien
    low = word.lower()
    if low in TITLES:
        return True
    if low in PLACES:
        before = line[:m.start()].rstrip().split()
        # "in St. Petersburg" is a place; "Baker St. The" ends a sentence.
        street = before and before[-1][:1].isupper() and not before[-1].endswith((",", ";", ":", "("))
        return not street
    return False


SEPARATOR = re.compile(r"\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?")


def units(text):
    """Split rendered text into sentences, table rows, headings and page markers."""
    out = []
    table = -1
    previous_row = False
    pos = 0
    lines = text.split("\n")
    for n, line in enumerate(lines):
        start, end = pos, pos + len(line)
        pos = end + 1
        stripped = line.strip()
        if not stripped:
            previous_row = False
            continue
        bounded = stripped.startswith("|") and stripped.endswith("|")
        # Some renderers drop the outer bars ("1 | | Name | 75"); such lines count as rows
        # only inside a table that started with a bounded line or a separator, or as a header
        # right above a separator line.
        above_separator = n + 1 < len(lines) and bool(SEPARATOR.fullmatch(lines[n + 1].strip()))
        if stripped.count("|") >= 2 and (bounded or stripped.startswith("|") or previous_row or above_separator) \
                and (stripped.count("|") >= 3 or above_separator or SEPARATOR.fullmatch(stripped)):
            if SEPARATOR.fullmatch(stripped):
                previous_row = True
                continue
            if not previous_row:
                table += 1
                out.append(Unit(start, end, line, "header", table))
            else:
                out.append(Unit(start, end, line, "row", table))
            previous_row = True
            continue
        previous_row = False
        if re.match(r"#{1,6} ", stripped):
            out.append(Unit(start, end, line, "heading"))
            continue
        marker = re.match(r"\[PDF page \d+\]", stripped)
        if marker:
            out.append(Unit(start, start + marker.end(), marker[0], "marker"))
            start += marker.end()
            line = line[marker.end():]
        # Sentence boundaries: end punctuation followed by space and a capital or quote.
        cut = 0
        bounds = [
            (m.start() + len(m[0].rstrip()), m.end())
            for m in re.finditer(r"(?<=[.!?])[\"')\]]?\s+(?=[\"'(\[]?[A-Z0-9À-Þ])", line)
            if not abbreviation_before(line, m.start())
        ]
        for stop, resume in bounds + [(len(line), len(line))]:
            seg = line[cut:stop]
            lead = len(seg) - len(seg.lstrip())
            seg = seg.strip()
            if seg:
                s = start + cut + lead
                out.append(Unit(s, s + len(seg), seg, "sentence"))
            cut = resume
    return out


def cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


GENERIC_HEADER = re.compile(r"^(?:column\s*\d+|col\s*\d+|)$", re.I)


def _is_label_row(row):
    """A header-like row: three or more filled cells, none of them a number."""
    filled = [c for c in row if c.strip()]
    return len(filled) >= 3 and not any(re.fullmatch(r"[+-]?[\d.,%]+", c.strip()) for c in filled)


def _align(row, header):
    """Rows rendered without outer bars may carry extra empty cells (rank, picture) up front.
    Drop exactly that many leading empty cells so values stay under their headers."""
    extra = len(row) - len(header)
    if extra <= 0:
        return row
    out, dropped = [], 0
    for i, c in enumerate(row):
        if dropped < extra and not c.strip() and i < extra + 2:
            dropped += 1
            continue
        out.append(c)
    return out if dropped == extra else row


def tables(text):
    """Markdown tables as dicts with header, rows and the absolute row positions.

    Generic headers ("Column 1 … Column N") give way to the first label row below them;
    title rows (one filled cell) and repeated header rows are skipped; empty cells stay.
    """
    found = {}
    for u in units(text):
        if u.kind == "header":
            raw = cells(u.text)
            # Header labels are cleaned (duplicate labels, sort icons, entities); the raw
            # labels and all data cells stay as read, so positions and quotes are unchanged.
            found[u.table] = {"header": clean_headers(raw), "raw_header": raw, "rows": [], "positions": [],
                              "start": u.start, "heading": ""}
        elif u.kind == "row" and u.table in found:
            t = found[u.table]
            row = cells(u.text)
            if all(GENERIC_HEADER.match(h.strip()) for h in t["header"]):
                if _is_label_row(row):
                    t["header"], t["raw_header"], t["rows"], t["positions"] = clean_headers(row), row, [], []
                continue
            if row == t["raw_header"] or row == t["header"] or (len(t["header"]) >= 3 and sum(1 for c in row if c.strip()) <= 1):
                continue
            row = _align(row, t["header"])
            key = tuple(row)
            # Overlapping reads repeat rows. Keep the first copy only.
            if key in {tuple(r) for r in t["rows"]}:
                continue
            t["rows"].append(row)
            t["positions"].append(u.start)
    heading = ""
    marks = [(m.start(), m[1]) for m in re.finditer(r"^#{1,6} (.+)$", text, re.M)]
    out = []
    for t in found.values():
        heading = ""
        for pos, title in marks:
            if pos < t["start"]:
                heading = title.strip()
        t["heading"] = heading
        out.append(t)
    return out


def entries(text):
    """Blocks between headings. A block is one entry of a log, list or article."""
    marks = [m.start() for m in re.finditer(r"^#{1,6} ", text, re.M)]
    bounds = [0] + marks + [len(text)]
    out = []
    for a, b in zip(bounds, bounds[1:]):
        if b > a and text[a:b].strip():
            out.append((a, b))
    return out or [(0, len(text))]


def is_metadata(segment):
    """Page metadata, navigation and bylines are no evidence for a role in prose."""
    s = segment.strip()
    if METADATA.search(s):
        return True
    letters = sum(c.isalpha() for c in s)
    return len(s) > 40 and letters / len(s) < 0.45


BOILERPLATE = re.compile(
    r"\b(?:licen[cs]ed?|licen[cs]e|cc[ -]by|creative commons|all rights reserved|copyright)\b"
    r"|^\s*(?:navigation|breadcrumbs?|home\s*>|skip to|authors?|contributors?|edited by|posted by|"
    r"written by|last updated|retrieved)\b|(?:\S\s*>\s*){2,}",
    re.I,
)


def boilerplate(segment):
    """Metadata, licence lines, navigation and author fields: never prose evidence for a role."""
    return is_metadata(segment) or bool(BOILERPLATE.search(segment.strip()))


def body_units(text):
    """Sentences of the running text, with absolute positions; metadata and navigation left out."""
    return [u for u in units(text) if u.kind == "sentence" and not boilerplate(u.text)]


def locate(quote, text):
    """Absolute position of a quote in text, tolerant of case, accents, spaces and '...'.

    Returns -1 when the quote is not in the text. Each elided part must occur in order.
    """
    # Evidence windows carry position markers ("[@1520] ..."); a model that copies one quotes
    # the window, not the source. A marker inside a quote is a jump, like "...".
    quote = re.sub(r"\s*\[@\d+\]\s*", " … ", quote)
    at = _locate(quote, text, False)
    if at < 0:
        # JSON tool outputs: a quote may drop or change quotes, brackets and colons.
        at = _locate(quote, text, True)
    return at


def _locate(quote, text, loose):
    q = norm(quote).strip(" .\"'")
    if loose:
        q = " ".join(re.sub(r"[^\w.…]+", " ", q).split())
    if len(q) < 3:
        return -1
    folded, index = _folded(text, loose)
    parts = [p.strip(" .\"'") for p in re.split(r"\.\.\.|…|\[…\]", q) if p.strip(" .\"'")]
    pos = 0
    first = -1
    for p in parts:
        at = folded.find(p, pos)
        if at < 0:
            return -1
        if first < 0:
            first = at
        pos = at + len(p)
    return index[first] if first >= 0 else -1


def _folded(text, loose=False):
    """Folded text with a map back to the original positions (loose: punctuation as space)."""
    out = []
    index = []
    space = False
    for i, ch in enumerate(text):
        piece = norm(ch) if not ch.isspace() else " "
        if loose and piece and not re.fullmatch(r"[\w.…]+", piece):
            piece = " "
            if not space and out:
                out.append(" ")
                index.append(i)
                space = True
            continue
        if piece == " " or piece == "":
            if ch.isspace() and not space and out:
                out.append(" ")
                index.append(i)
                space = True
            continue
        space = False
        for c in piece:
            out.append(c)
            index.append(i)
    return "".join(out), index


def unit_at(text, pos):
    for u in units(text):
        if u.start <= pos < max(u.end, u.start + 1):
            return u
    return None


def windows(text, wanted, budget, keep=()):
    """Relevant, overlapping sentence windows with positions, best first.

    wanted: weighted terms {term: weight}. keep: positions that must stay visible.
    Table rows bring their header. Each window shows the unit before and after.
    """
    if len(text) <= budget:
        return text
    us = units(text)
    if not us:
        return text[:budget]
    headers = {u.table: u for u in us if u.kind == "header"}

    def score(u):
        found = terms(u.text)
        value = sum(w for t, w in wanted.items() if t in found)
        if u.kind in ("sentence", "row") and is_metadata(u.text):
            value *= 0.2
        return value

    ranked = sorted(range(len(us)), key=lambda i: (-score(us[i]), i))
    forced = [i for i, u in enumerate(us) if any(u.start <= p < u.end + 1 for p in keep)]
    chosen = list(dict.fromkeys(forced + [i for i in ranked if score(us[i]) > 0]))
    if not chosen:
        chosen = [0]
    spans = []
    shown = set()
    used = 0
    for i in chosen:
        lo, hi = max(0, i - 1), min(len(us) - 1, i + 1)
        group = list(range(lo, hi + 1))
        u = us[i]
        if u.kind == "row" and u.table in headers:
            group = [us.index(headers[u.table])] + [g for g in group if us[g].kind != "header"]
        # Skip what an earlier window already shows, also repeated copies of a passage.
        group = [
            g for g in group
            if not any(a <= us[g].start < b for a, b, _ in spans)
            and (us[g].kind == "header" or norm(us[g].text) not in shown)
        ]
        if not group:
            continue
        piece = "\n".join(us[g].text.strip() for g in group)
        cost = len(piece) + 12
        if used + cost > budget:
            if spans:
                continue
            piece = u.text.strip()[: budget - 12]
            cost = len(piece) + 12
        spans.append((us[group[0]].start, us[group[-1]].end, piece))
        shown.update(norm(us[g].text) for g in group)
        used += cost
        if used >= budget - 40:
            break
    return "\n[…]\n".join(f"[@{a}] {piece}" for a, _, piece in spans)
