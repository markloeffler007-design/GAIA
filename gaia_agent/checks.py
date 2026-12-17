"""Condition checks in code. A model approval never replaces a failed check.

Each check returns a status per condition: supported (with fact ID, position and
the original span), open (evidence missing) or contradicted (evidence points
elsewhere). Open checks name the smallest missing fact as the next step.
"""

import re
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from typing import Literal

from pydantic import Field

from webagent.agent import Schema

from .spans import entries, is_metadata, locate, norm, spoken_numbers, terms, tokens, units
from .tables import code_for, defunct_rows, leader, rank, scope_terms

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

    def as_dict(self):
        return {k: v for k, v in asdict(self).items() if v not in ("", None)}


def primary(facts):
    return [f for f in facts if f.get("source") != "web_search" and f.get("text", "").strip()]


def same_number(a, b):
    try:
        return Decimal(a) == Decimal(b)
    except (InvalidOperation, ValueError):
        return False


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
    for item in answer_items(question, answer, p):
        found = None
        metadata_only = None
        for f in texts:
            for u in units(f["text"]):
                if phrase_in(item, u.text):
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
    for m in re.finditer(r"\b" + re.escape(stem) + r"\w*(" + CONNECT + r")([A-Z][\w.'’-]+(?:\s+[A-Z][\w.'’-]+){0,2})", text):
        if len(m[1]) <= 40:
            names.append(m[2])
    return names


def topic_in(block, topic):
    have = terms(block)
    return not topic or any(t in have or t + "s" in have for t in topic)


def check_agent(p, answer, cited):
    stem, topic = p["verb"], p["topic"]
    condition = f"answer is who {stem}ed the item, in the same entry as the topic"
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
    if seen_other:
        f, pos, line = seen_other
        hint = []
        for g in primary(cited):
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


def check_role_noun(p, answer, cited):
    names = role_terms(p["role"])
    pattern = re.compile(r"\b(?:" + "|".join(re.escape(n) for n in names) + r")s?\b", re.I)
    condition = f"a body sentence links the answer to the role '{p['role']}'"
    in_metadata = None
    in_body = None
    for f in primary(cited):
        for u in units(f["text"]):
            if not phrase_in(answer, u.text):
                continue
            if is_metadata(u.text):
                in_metadata = in_metadata or (f, u)
                continue
            role = pattern.search(u.text)
            if role:
                a = norm(u.text).find(tokens(answer)[-1])
                if a < 0 or abs(a - role.start()) <= 90:
                    return Check(condition, "supported", f["id"], u.start, u.text[:240])
            in_body = in_body or (f, u)
    hint = []
    for f in primary(cited):
        for u in units(f["text"]):
            if pattern.search(u.text) and not is_metadata(u.text):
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


def intermediates(facts, role):
    """Names linked to a role as 'Name as Role' or 'Role ... played by Name'."""
    found = []
    r = re.escape(role.strip())
    for f in primary(facts):
        text = f["text"]
        for m in re.finditer(r"([A-ZÀ-Þ][\w'’.-]+(?:\s+[A-ZÀ-Þ][\w'’.-]+){0,3})\s+(?:as|plays|played|portrays|portrayed)\s+[^\n|]{0,40}?\b" + r + r"\b", text):
            found.append(m[1])
        for m in re.finditer(r"\b" + r + r"\b[^\n|]{0,40}?\b(?:played|portrayed|voiced) by\s+([A-ZÀ-Þ][\w'’.-]+(?:\s+[A-ZÀ-Þ][\w'’.-]+){0,3})", text):
            found.append(m[1])
    return list(dict.fromkeys(found))


def check_chain(p, answer, cited, facts):
    condition = f"answer is the role in {p['target']}, reached through the {p['intermediate']}"
    people = intermediates(facts, p["role"])
    for person in people:
        if set(tokens(answer)) <= set(tokens(person)):
            return Check(condition, "contradicted", reason=f"'{answer}' is the {p['intermediate']} ({person}), the intermediate step",
                         next_step=f"find the role that {person} played in {p['target']}")
    target = norm(p["target"]).strip(" .")
    for f in primary(cited):
        head = norm(" ".join(str(f.get(k, "")) for k in ("url",)) + " " + f["text"][:300])
        for u in units(f["text"]):
            line = norm(u.text)
            if target not in line or not phrase_in(answer, u.text):
                continue
            about = any(set(tokens(x)[-1:]) <= set(tokens(head)) for x in people) or \
                any(phrase_in(x, u.text) for x in people)
            if about or not people:
                return Check(condition, "supported" if people else "open", f["id"], u.start, u.text[:240],
                             "" if people else f"the {p['intermediate']} who played {p['role']} is not established",
                             "" if people else f"find the {p['intermediate']} who played {p['role']} in {p['source']}")
    who = people[0] if people else f"the {p['intermediate']}"
    return Check(condition, "open", reason=f"no cited line links the answer to {p['target']}",
                 next_step=f"open the filmography of {who} and read the role in {p['target']}")


def check_leader(p, answer, cited, facts):
    condition = f"row with the {p['extreme']} {p['metric']} for {p['member']} in {p['scope']}; {p['target']} from that row"
    scope = scope_terms(p["scope"]) + [t for t in terms(p["member"]) if not t.isdigit()][:1]
    found = leader(primary(cited), p["metric"], p["target"], p["extreme"], scope)
    if "reason" in found:
        hint = leader(primary(facts), p["metric"], p["target"], p["extreme"], scope)
        step = (f"fact {hint['fact_id']} has the table: cite it" if "fact_id" in hint else
                f"open a {p['member']} {p['scope']} statistics table with columns for {p['metric']} and {p['target']} "
                "(use tables_only)")
        return Check(condition, "open", reason=found["reason"], next_step=step)
    if found["ties"] > 1:
        return Check(condition, "open", found["fact_id"], reason=f"{found['ties']} rows tie on {found['metric_column']}",
                     next_step="find the tie rule or a more specific table")
    row = found["rows"][0]
    quote = "| " + " | ".join(row) + " |"
    if same_number(answer.replace(",", ""), found["value"].replace(",", "")) or norm(answer) == norm(found["value"]):
        return Check(condition, "supported", found["fact_id"], None, quote)
    return Check(condition, "contradicted", found["fact_id"], None, quote,
                 f"leading row by {found['metric_column']} gives {found['target_column']}={found['value']}",
                 f"answer {found['value']} from that row")


def check_rank(p, answer, cited, facts):
    condition = f"{p['extreme']} {p['metric']} in {p['scope']}" + (", ties alphabetical" if p["tie"] else "")
    found = rank(primary(cited) or primary(facts), p["metric"], p["extreme"], p["tie"], p["entity"])
    if "reason" in found:
        return Check(condition, "open", reason=found["reason"],
                     next_step=f"open the list of {p['metric']} per {p['entity']} for {p['scope']}")
    name = found["name"]
    if found.get("incomplete"):
        return Check(condition, "open", found["fact_id"], found["position"], name,
                     "the list continues beyond the part that was read",
                     f"read the next part (next_offset) of fact {found['incomplete'][0]}")
    if p["code"]:
        code = code_for(primary(cited) or primary(facts), name)
        if norm(answer) == norm(name):
            return Check(condition, "contradicted", found["fact_id"], found["position"], name,
                         f"'{name}' is the selected {p['entity']}, but the {p['code']} is requested",
                         f"find the {p['code']} of {name}")
        if not code:
            return Check(condition, "open", found["fact_id"], found["position"], name,
                         f"selected {name}; its {p['code']} is not in the evidence",
                         f"find the {p['code']} of {name}")
        status = "supported" if norm(answer) == norm(code["code"]) else "contradicted"
        return Check(condition, status, code["fact_id"], code["position"], f"{name} ({code['code']})",
                     "" if status == "supported" else f"selected {name} ({found['value']}), code {code['code']}",
                     "" if status == "supported" else f"answer {code['code']}")
    status = "supported" if norm(answer) == norm(name) else "contradicted"
    return Check(condition, status, found["fact_id"], found["position"], name,
                 "" if status == "supported" else f"the selected entry is {name} ({found['value']})")


def check_defunct(p, answer, cited, facts):
    condition = f"row in {p['period']} whose {p['attribute']} was a state that no longer exists"
    hits, checked = defunct_rows(primary(cited), p["attribute"], p["period"])
    if not checked:
        return Check(condition, "open", reason="no cited table gives years and " + p["attribute"],
                     next_step=f"open the table of recipients with year and {p['attribute']}")
    if not hits:
        return Check(condition, "open", reason=f"none of {checked} rows names a known defunct state",
                     next_step=f"check which {p['attribute']} values in the period are former states")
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
    out = re.findall(r"[+-]?\d+(?:\.\d+)?", run.get("stdout", ""))
    if out and same_number(answer, out[-1]):
        return Check(condition, "supported", run["id"], None, run.get("stdout", "")[-120:])
    return Check(condition, "contradicted", run["id"], None, run.get("stdout", "")[-120:],
                 "the answer differs from the final printed number")


def code_checks(question, p, answer, cited, facts, name=""):
    out = []
    if "agent" in p:
        out.append(check_agent(p["agent"], answer, cited))
    if "role_noun" in p:
        out.append(check_role_noun(p["role_noun"], answer, cited))
    if "chain" in p:
        out.append(check_chain(p["chain"], answer, cited, facts))
    if "leader" in p:
        out.append(check_leader(p["leader"], answer, cited, facts))
    if "rank" in p:
        out.append(check_rank(p["rank"], answer, cited, facts))
    if "defunct" in p:
        out.append(check_defunct(p["defunct"], answer, cited, facts))
    if "list" in p:
        out.append(check_list(p["list"], question, answer))
    if name.lower().endswith(".py"):
        out.append(check_program(answer, cited))
    structured = any(c.status == "supported" and c.fact_id for c in out if c.quote.startswith("|"))
    if not structured and "list" not in p:
        out += answer_link(question, answer, cited, p)
    return out


def derive(question, p, facts):
    """Answers that code can select from opened evidence, with their citations."""
    pf = primary(facts)
    if "leader" in p:
        lp = p["leader"]
        scope = scope_terms(lp["scope"]) + [t for t in terms(lp["member"]) if not t.isdigit()][:1]
        found = leader(pf, lp["metric"], lp["target"], lp["extreme"], scope)
        if found.get("value") and found["ties"] == 1:
            return dict(answer=found["value"], citations=[found["fact_id"]], method="table_leader",
                        detail={k: found[k] for k in ("metric_column", "target_column", "metric_value")})
    if "rank" in p:
        rp = p["rank"]
        found = rank(pf, rp["metric"], rp["extreme"], rp["tie"], rp["entity"])
        if "name" in found and not found.get("incomplete"):
            if rp["code"]:
                code = code_for(pf, found["name"])
                if code:
                    return dict(answer=code["code"], citations=sorted({found["fact_id"], code["fact_id"]}),
                                method="rank_code", detail={"selected": found["name"], "ties": found["ties"]})
                return None
            return dict(answer=found["name"], citations=[found["fact_id"]], method="rank",
                        detail={"ties": found["ties"]})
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
            out = re.findall(r"[+-]?\d+(?:\.\d+)?", f.get("stdout", ""))
            if out and re.search(r"\bnumeric|number|output\b", question, re.I):
                return dict(answer=out[-1], citations=[f["id"]], method="python_run")
    return None


def validate_quotes(conditions, cited):
    """Model claims are checked against the text that was actually opened."""
    by_id = {f["id"]: f for f in primary(cited)}
    out = []
    for c in conditions:
        if c.status != "supported":
            out.append(Check(c.condition, c.status, c.fact_id or None, quote=c.quote[:200], source="model",
                             reason="verifier marked it " + c.status, next_step=c.condition))
            continue
        f = by_id.get(c.fact_id)
        if not f:
            out.append(Check(c.condition, "open", c.fact_id, quote=c.quote[:200], source="model",
                             reason=f"fact {c.fact_id} is not cited opened evidence",
                             next_step=c.condition))
            continue
        pos = locate(c.quote, f["text"])
        if pos < 0:
            out.append(Check(c.condition, "open", c.fact_id, quote=c.quote[:200], source="model",
                             reason=f"quote not found in fact {c.fact_id}", next_step=c.condition))
        else:
            out.append(Check(c.condition, "supported", c.fact_id, pos, c.quote[:200], source="model"))
    return out


def adjudicate(verdict, checks, frame_conditions, cited, doubt):
    """Accept only with model approval, no failed code check and no open model claim."""
    model = validate_quotes(getattr(verdict, "conditions", []) or [], cited)
    problems = [c for c in checks if c.status != "supported"]
    problems += [c for c in model if c.status != "supported"]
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
