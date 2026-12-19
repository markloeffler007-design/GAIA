"""Table header normalization shared by computation and verification.

Rendered web tables often carry markup text in their header cells: the same label twice
(a full and a short variant of one label), sort icons ("caret-up caret-down"), arrows,
entities, footnote marks and invisible characters. A header like
"caret-up caret-down AB caret-up caret-down AB" names the column "AB".

Only header cells are normalized. Data cells, row order and column positions stay as they
were read, so a selected value can always be quoted from the original text.
"""

import html
import re

# Words that sort widgets and icon fonts leave in header text. Only whole tokens.
SORT_TOKEN = re.compile(
    r"(?<![\w-])(?:(?:caret|chevron|arrow|triangle|sort|fa-sort|icon-sort|glyphicon)"
    r"(?:[-_ ](?:up|down|asc|desc|ascending|descending|both|alt|amount|numeric|default))+|"
    r"sortable|unsorted|sort|toggle sort|click to sort|sort by)(?![\w-])",
    re.I,
)
ARROWS = re.compile(r"[▲▼△▽↑↓⇅⇵⬆⬇▴▾▸◂▵▿⯅⯆]")
INVISIBLE = re.compile(r"[\u200b-\u200f\u2060\ufeff\u00ad]")
FOOTNOTE = re.compile(r"\[(?:\d{1,3}|[a-z]|note \d+|citation needed)\]", re.I)
TAG = re.compile(r"</?[a-z][^>]{0,80}>", re.I)


def _collapse_repeats(words):
    """'PLAYER PLAYER' -> 'PLAYER'; 'Home Runs Home Runs' -> 'Home Runs'.

    Only an exact repetition of the whole label (two or more copies) is collapsed. A label
    that merely contains a repeated word ('Runs Batted In') is left alone.
    """
    n = len(words)
    for k in range(1, n // 2 + 1):
        if n % k == 0 and [w.casefold() for w in words] == [w.casefold() for w in words[:k]] * (n // k):
            return words[:k]
    return words


def clean_header(text):
    """The label of one header cell, without markup residue. Never empty if the cell had a label."""
    raw = str(text)
    value = html.unescape(raw.replace("&#124;", "|"))
    value = TAG.sub(" ", value)
    value = INVISIBLE.sub("", value)
    value = ARROWS.sub(" ", value)
    value = SORT_TOKEN.sub(" ", value)
    value = FOOTNOTE.sub(" ", value)
    words = value.split()
    words = _collapse_repeats(words)
    out = " ".join(words).strip()
    return out if out else " ".join(raw.split())


def clean_headers(header):
    return [clean_header(h) for h in header]


# Statistic names and their abbreviations. Abbreviations are compared as whole labels,
# so BB never matches IBB and R never matches RBI.
METRICS = {
    "walks": ["bb", "walks", "bases on balls", "base on balls"],
    "intentional walks": ["ibb", "intentional walks", "intentional bases on balls", "intentional base on balls"],
    "at bats": ["ab", "at bats", "at-bats", "at bat"],
    "plate appearances": ["pa", "plate appearances"],
    "hits": ["h", "hits"],
    "home runs": ["hr", "home runs", "homers"],
    "runs batted in": ["rbi", "runs batted in"],
    "runs": ["r", "runs"],
    "strikeouts": ["so", "k", "strikeouts"],
    "stolen bases": ["sb", "stolen bases"],
    "caught stealing": ["cs", "caught stealing"],
    "doubles": ["2b", "doubles"],
    "triples": ["3b", "triples"],
    "batting average": ["avg", "ba", "batting average"],
    "games": ["g", "gp", "games", "games played"],
    "games started": ["gs", "games started"],
    "goals": ["g", "gls", "goals"],
    "assists": ["a", "ast", "assists"],
    "rebounds": ["reb", "trb", "rebounds"],
    "points": ["pts", "p", "points"],
    "wins": ["w", "wins"],
    "losses": ["l", "losses"],
    "athletes": ["athletes", "competitors", "number of athletes", "no. of athletes"],
    "saves": ["sv", "saves"],
    "innings": ["ip", "innings pitched", "innings"],
    "earned run average": ["era", "earned run average"],
    "minutes": ["min", "mp", "minutes", "minutes played"],
}
# Words that make a header a different statistic than the plain metric name
# ("intentional walks", "walks per nine", "walk rate", "team walks").
QUALIFIERS = {"intentional", "per", "rate", "pct", "percent", "percentage", "allowed", "against", "opp",
              "opponent", "opponents", "career", "avg", "average", "team", "league", "lg", "rank", "rk",
              "%", "/9", "plus", "adjusted", "adj", "expected", "x"}
NEUTRAL = {"total", "number", "of", "no", "no.", "num", "#", "count", "the"}


def header_key(text):
    """Comparison form of a header: cleaned, case and punctuation folded."""
    from .spans import norm

    return norm(clean_header(text)).strip(" .:")


def aliases(name):
    """All labels that name the requested statistic. The most specific metric wins:
    'intentional walks' never borrows the aliases of 'walks'."""
    from .spans import norm

    wanted = norm(name).strip()
    if wanted in METRICS:
        return list(dict.fromkeys(METRICS[wanted] + [wanted]))
    for key in sorted(METRICS, key=len, reverse=True):
        if re.search(r"(?<!\w)" + re.escape(key) + r"(?!\w)", wanted) and not (set(wanted.split()) - set(key.split())) & QUALIFIERS:
            return list(dict.fromkeys(METRICS[key] + [wanted]))
    for key, values in METRICS.items():
        if wanted in values:
            return list(dict.fromkeys(values + [key]))
    return [wanted]


def _words(text):
    return [w for w in re.split(r"[\s/()\-]+", text) if w]


def column(header, name):
    """Index of the column that names the requested statistic, or None.

    Exact labels first (cleaned headers against all aliases), then a spelled-out header that
    contains the metric without a qualifier that changes its meaning.
    """
    from .spans import norm

    wanted = norm(name).strip()
    names = aliases(name)
    folded = [header_key(h) for h in header]
    for alias in names:
        if alias in folded:
            return folded.index(alias)
    if len(wanted) <= 3:
        return None
    for i, h in enumerate(folded):
        extra = set(_words(h)) - set(_words(wanted)) - NEUTRAL
        if wanted in h and not extra & QUALIFIERS:
            return i
    return None


def distinct_columns(header):
    """Pairs of columns whose cleaned labels are identical (ambiguous selection)."""
    keys = [header_key(h) for h in header]
    return [(i, j) for i in range(len(keys)) for j in range(i + 1, len(keys)) if keys[i] and keys[i] == keys[j]]
