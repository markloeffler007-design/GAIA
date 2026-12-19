"""Misattributed quotes: a verifier quote that exists, but in another opened fact.

Small models often copy a correct quote and attach the wrong evidence ID. Rejecting such an
answer throws away a proof that is already on the table. This module searches the quote in the
other facts that were actually opened for this task and decides, in code, whether the ID can be
corrected:

* exact match first, then the conservative fold of spans.locate (case, accents, whitespace,
  quote marks, elisions); a quote shorter than two words or 12 characters is never moved,
* the moved quote must keep its meaning in the new place: the found sentence or row has no
  negation that the quote lacks, it still contains the answer if the quote did, and it names
  the role stem the condition asks about if the quote did,
* several places are accepted only if they say the same (identical sentence or row); a place
  already used by a supported code check is preferred,
* a place in an opened but uncited fact is never accepted silently: the fact must be cited and
  the whole answer is checked again (MISATTRIBUTED_QUOTE with required IDs).

Nothing is invented: a quote that occurs in no opened fact stays unsupported.
"""

import re

from .spans import locate, norm, tokens, unit_at

NEGATION = re.compile(r"\b(?:not|never|no longer|neither|nor|isn't|wasn't|weren't|aren't|without|denied|"
                      r"declined|withdrawn|failed)\b", re.I)
CODE = "MISATTRIBUTED_QUOTE"


def _searchable(facts):
    return [f for f in facts if f.get("source") != "web_search" and f.get("text", "").strip()]


def _stem(condition):
    m = re.search(r"'([^']{3,40})'", condition or "")
    return norm(m[1]) if m else ""


def _context_ok(quote, unit, answer, stem):
    """Person, action and wording of the quote survive in the new place."""
    q, u = norm(quote), norm(unit)
    if NEGATION.search(u) and not NEGATION.search(q):
        # "X was not the nominator" must never prove "X nominated".
        rest = u.replace(q, " ")
        if NEGATION.search(rest):
            return False
    if answer and tokens(answer) and all(t in tokens(q) for t in tokens(answer)):
        if not all(t in tokens(u) for t in tokens(answer)):
            return False
    if stem and stem in q and stem not in u:
        return False
    return True


def find_quote(quote, facts):
    """Every (fact, position, unit text) where the quote occurs, in fact order."""
    q = " ".join(str(quote).split()).strip().strip('"\u201c\u201d')
    if len(q) < 12 or len(tokens(q)) < 2:
        return []
    out = []
    for f in facts:
        text = f["text"]
        pos = text.find(q)
        if pos < 0:
            pos = locate(q, text)
        if pos >= 0:
            unit = unit_at(text, pos)
            out.append((f, pos, unit.text if unit else text[pos:pos + len(q)]))
    return out


def relocate(quote, claimed_id, cited, opened=(), answer="", condition="", anchors=()):
    """Where the quote really is.

    Returns None (nowhere else), or a dict with status 'moved' (cited fact, ID corrected),
    'uncited' (only in opened facts that are not cited; their IDs in required) or
    'ambiguous' (several places that say different things), plus the candidates.
    """
    cited_ids = {f["id"] for f in cited}
    pool = _searchable(cited) + [f for f in _searchable(opened) if f["id"] not in cited_ids]
    pool = [f for f in pool if f["id"] != claimed_id]
    hits = find_quote(quote, pool)
    stem = _stem(condition)
    good = [(f, pos, unit) for f, pos, unit in hits if _context_ok(quote, unit, answer, stem)]
    if not good:
        return None
    candidates = [dict(fact_id=f["id"], position=pos, cited=f["id"] in cited_ids) for f, pos, _ in good]
    inside = [h for h in good if h[0]["id"] in cited_ids]
    chosen = inside or good
    if len({norm(unit) for _, _, unit in chosen}) > 1:
        return dict(status="ambiguous", candidates=candidates)
    preferred = [h for h in chosen if h[0]["id"] in set(anchors)]
    f, pos, unit = (preferred or chosen)[0]
    if inside:
        return dict(status="moved", fact_id=f["id"], position=pos, unit=unit[:240], candidates=candidates,
                    from_id=claimed_id)
    return dict(status="uncited", required=sorted({h[0]["id"] for h in chosen})[:1], fact_id=f["id"],
                position=pos, unit=unit[:240], candidates=candidates, from_id=claimed_id)
