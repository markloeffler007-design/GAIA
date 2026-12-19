"""Planner contracts, action identity and evidence checks."""

import json
import re
from urllib.parse import parse_qsl, urlencode, urlsplit

from webagent.processing import format_answer
from webagent.research import canonical
from webagent.rowcheck import (
    adjacent_subject,
    check_rows,
    normalized,
    numbered_rows,
    snapshot_date,
)

from .checks import phrase_in
from .errors import PlannerFormatError
from .fetching import normalize_url
from .pages import cutoff


def action_key(tool, args):
    args = dict(args)
    if tool == "web_search":
        # Punctuation that search engines ignore does not make a new search ("leader's?" == "leader s").
        query = re.sub(r"[^\w\s\":.\-]+", " ", str(args["query"])).strip(" ?.")
        args["query"] = " ".join(query.split()).casefold()
    if tool == "open_source":
        u = urlsplit(canonical(normalize_url(args["url"])))
        args["url"] = u._replace(
            query=urlencode(sorted(parse_qsl(u.query, keep_blank_values=True)))
        ).geturl()
        for k in (
            "focus",
            "expression",
            "offset",
            "section",
            "find",
            "tables_only",
            "as_of",
        ):
            if not args.get(k) or k in ("focus", "expression"):
                args.pop(k, None)
    return tool, json.dumps(args, sort_keys=True, ensure_ascii=False)


def answer_format(q, raw):
    value = format_answer(q, raw.strip())
    if re.search(
        r"\b(?:how many|only (?:a |the )?(?:number|integer)|(?:number|integer|digits) only)\b",
        q,
        re.I,
    ):
        if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", value):
            # Lossless: thousands separators in groups of three. '5,6' stays a format error.
            value = value.replace(",", "")
        if not re.fullmatch(r"[+-]?\d+(?:\.\d+)?", value):
            raise PlannerFormatError("Return a bare number")
    if adjacent_subject(q) and "last names" in q.lower():
        names = [name.strip() for name in value.split(",")]
        if len(names) != 2 or not all(
            re.fullmatch(r"[A-Za-zÀ-ÖØ-öø-ÿĀ-ž'’-]+", n) for n in names
        ):
            raise PlannerFormatError("Return exactly two Roman surnames: Before, After")
        return ", ".join(names)
    return value


def validate_answer(question, raw, ids, facts):
    answer = answer_format(question, raw)
    cited = [f for f in facts if f["id"] in ids]
    if (
        not answer
        or not ids
        or len(cited) != len(set(ids))
        or any(
            f["source"] == "web_search" or not f.get("text", "").strip() for f in cited
        )
    ):
        raise PlannerFormatError(
            "Cite nonempty opened evidence by ID. Search hits are not evidence."
        )
    # Revision timestamps establish the cutoff, not a count in the article.
    def evidence_text(f):
        stamp = f.get("revision_timestamp") or f.get("snapshot_date")
        return f["text"].removesuffix(f"\nSource date: {stamp}") if stamp else f["text"]

    raw = "\n".join(evidence_text(f) for f in cited)
    text = normalized(raw)
    if not re.search(r"\w", answer):
        raise PlannerFormatError("Missing answer value")
    if phrase_in(answer, raw):
        # Exact value equality, documented abbreviations in place, spelled-out numbers.
        return answer
    for word in re.findall(r"\d+(?:\.\d+)?|[^\W\d_]+", normalized(answer)):
        if (
            len(word) == 1
            and word.isalpha()
            and any(f["source"] == "reverse_text" for f in cited)
        ):
            if word in text:
                continue
        pattern = r"(?<!\w)" + re.escape(word) + r"(?!\w)"
        if word[0].isdigit():
            pattern = r"(?<!\d\.)" + pattern + r"(?!\.\d)"
        if not re.search(pattern, text):
            raise PlannerFormatError(
                f"Answer token {word!r} absent from cited evidence"
            )
    return answer


def validate_plan(d, tools, q, facts):
    reserved = set(tools) | set(type(d).model_fields)
    reserved.update(
        {
            "query",
            "url",
            "offset",
            "find",
            "section",
            "tables_only",
            "focus",
            "name",
            "expression",
        }
    )
    for line in d.plan + d.missing:
        if not line.strip() or all(
            t in reserved for t in re.findall(r"\w+", line.casefold())
        ):
            raise PlannerFormatError(
                f"Describe a factual subgoal in free text, not {line!r}"
            )
    if d.tool:
        if d.answer:
            raise PlannerFormatError("When tool is set, answer must be empty")
        if not isinstance(json.loads(d.arguments_json), dict):
            raise PlannerFormatError("arguments_json must encode one object")
    else:
        validate_answer(q, d.answer, d.citations, facts)


def evidence_day(fact):
    stamp = fact.get("revision_timestamp") or fact.get("timestamp") or fact.get("snapshot_date")
    return (stamp or snapshot_date(fact.get("url") or fact.get("arguments", {}).get("url", "")))[:10]


def require_date(question, cited):
    day = cutoff(question)
    if day and not any("0001-01-01" <= evidence_day(f) <= day for f in cited):
        raise ValueError("Stand der Quelle nicht belegt")


def roster_check(q, answer, facts):
    if not adjacent_subject(q):
        return
    sources = []
    day = cutoff(q)
    for f in facts:
        if f["source"] not in {"open_source", "wiki_revision", "table_find"}:
            continue
        url = f.get("url") or f["arguments"]["url"]
        period = evidence_day(f) or (f.get("as_of_verified") if f.get("profiles") else "")
        if day and not (period and period <= day):
            continue
        if "pitcher" in q.casefold():
            rows = list(numbered_rows(f["text"]))
            if f.get("profiles"):
                names = re.findall(r"^\d+ Pitcher\n([^,\n]+),", f["text"], re.M)
                if len(names) != 3 or answer != ", ".join([names[0], names[2]]):
                    continue
            subject = set(normalized(adjacent_subject(q)).split())
            centers = {
                n
                for n, role, owner in rows
                if subject <= owner and role in {"pitcher", "p", "投手"}
            }
            if len(centers) != 1:
                continue
            center = centers.pop()
            if any(
                not any(
                    n == wanted
                    and role in {"pitcher", "p", "投手"}
                    and normalized(name) in owner
                    for n, role, owner in rows
                )
                for wanted, name in zip((center - 1, center + 1), answer.split(", "))
            ):
                continue
        sources.append(
            dict(
                url=url,
                text=f["text"],
                period_context=[day[:4] + " roster"] if day else [],
            )
        )
    reason = check_rows(q, answer, sources)
    if reason:
        raise PlannerFormatError(reason)
