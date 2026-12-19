"""Question frame: what is asked, about whom, under which conditions.

The deterministic part recognizes sentence structures, never task IDs, names or
expected answers. Only multi-step questions without a recognized structure may
cost one extra model call (see core.graph).
"""

import re

from pydantic import Field

from webagent.agent import Schema

from .spans import STOP, norm, terms


class QuestionFrame(Schema):
    target: str = Field(default="", max_length=160)
    entity: str = Field(default="", max_length=200)
    role: str = Field(default="", max_length=120)
    period: str = Field(default="", max_length=80)
    conditions: list[str] = Field(default_factory=list, max_length=8)
    steps: list[str] = Field(default_factory=list, max_length=6)
    selection: str = Field(default="", max_length=160)
    output_format: str = Field(default="", max_length=160)

    @classmethod
    def model_json_schema(cls, *args, **kwargs):
        schema = super().model_json_schema(*args, **kwargs)
        schema["required"] = list(cls.model_fields)
        return schema


# Words that describe the record, not the topic of an entry.
GENERIC = set(
    """article articles featured only english wikipedia promoted page pages entry entries
    list version latest year month november october december january february march april
    may june july august september nominated nominate nomination nominator written wrote
    edited created""".split()
)
EXTREMES = {
    "most": "max", "highest": "max", "largest": "max", "greatest": "max", "best": "max",
    "least": "min", "fewest": "min", "lowest": "min", "smallest": "min",
}
PERSON_SUFFIX = re.compile(r"(?:ian|ist|er|or|ant|ent|ee|man|woman|smith|wright|nurse|doctor|vet|chef|cook|judge|poet|monk|priest|pilot|clerk)$")
NOT_PERSON = {"number", "order", "letter", "chapter", "paper", "center", "corner", "border",
              "river", "tower", "water", "quarter", "winner", "number", "color", "colour",
              "error", "factor", "sector", "vector", "motor", "monitor", "mirror", "floor",
              "door", "author"}


def period_of(q):
    """Return (low, high) inclusive years from century and before/after phrases."""
    low, high = None, None
    century = re.search(r"\b(\d{1,2})(?:st|nd|rd|th) century\b", q, re.I)
    if century:
        c = int(century[1])
        low, high = (c - 1) * 100 + 1, c * 100
    between = re.search(r"\bbetween (\d{4}) and (\d{4})\b", q, re.I)
    if between:
        low, high = int(between[1]), int(between[2])
    after = re.search(r"\b(?:after|since|later than) (\d{4})\b", q, re.I)
    if after:
        low = max(low or 0, int(after[1]) + (0 if re.search(r"since", after[0], re.I) else 1))
    before = re.search(r"\b(?:before|prior to|earlier than) (\d{4})\b", q, re.I)
    if before:
        high = min(high or 9999, int(before[1]) - 1)
    if low is None and high is None:
        return None
    return (low or 0, high or 9999)


def input_list(q):
    """An explicit list of items in the question (the allowed input set)."""
    best = []
    for m in re.finditer(r"(?:^|[:\n])\s*([^:\n?]{10,}?)(?=[\n]|$)", q):
        items = [x.strip(" .;\"'") for x in re.split(r",\s*(?:and\s+)?|\s+and\s+(?=[^,]+$)", m[1])]
        items = [x for x in items if x]
        if len(items) >= 5 and all(0 < len(x.split()) <= 4 and len(x) <= 40 for x in items):
            if len(items) > len(best):
                best = items
    return best


SHEETS = (".xlsx", ".xlsm", ".csv", ".tsv")
EXCLUDE = re.compile(r"\b(?:not including|not counting|excluding|except(?: for)?|other than|apart from|without)\s+"
                     r"(?:the\s+|any\s+)?([\w -]{2,40}?)\s*(?=[).,;:?]|$)", re.I)


def aggregate(text, name=""):
    """A total over a sheet attachment, with the excluded category if one is named."""
    if not name.lower().endswith(SHEETS):
        return None
    if not re.search(r"\b(?:total|sum|combined|overall|altogether|in all|aggregate)\b", text, re.I):
        return None
    if re.search(r"\bhow many\b|\bnumber of (?!sales|dollars|euros)|\bcount\b", text, re.I):
        return None  # counting rows is not a sum of values
    if re.search(r"\bcells?\s+\$?[A-Z]{1,3}\$?\d{1,7}\b", text):
        return None  # an explicitly requested cell is read, not recomputed
    excluded = EXCLUDE.search(text)
    return {"exclude": excluded[1].strip() if excluded else "",
            "only": bool(re.search(r"\bonly\b", text, re.I)),
            "decimals": 2 if re.search(r"\btwo decimal|\b2 decimal|\bcents?\b", text, re.I) else None}


def patterns(q, name=""):
    """Structural patterns with their parameters. Empty for plain questions."""
    found = {}
    text = " ".join(q.split())
    total = aggregate(text, name)
    if total:
        found["aggregate"] = total
    reply = re.search(r"\b(?:say|says|said|respond\w*|reply|replies|replied|answer\w*)\s+(?:in (?:response|reply|answer)\s+)?"
                      r"to\s+(?:the\s+)?(?:question\s+|line\s+|remark\s+)?[\"\u201c]([^\"\u201d]{3,120}?)[\"\u201d]",
                      text, re.I)
    if reply:
        video = re.search(r"(?:[?&]v=|youtu\.be/|/shorts/|/embed/)([\w-]{11})", text)
        found["reply"] = {"line": reply[1].strip(" ?!."), "video": video[1] if video else ""}
    where = re.match(r"\s*where\s+(?:was|were|is|are|had|has|have)\s+.+\b(\w{4,}ed)\b[^?]*\?", text, re.I)
    if where:
        word = where[1].lower()
        found["place"] = {"verb": word, "stem": word[:max(4, len(word) - 3)]}
    who = re.match(r"\s*who\s+(\w+?)(?:ed|d)\s+(?:the\s+)?(.+?)\?", text, re.I)
    if who and len(who[1]) >= 3:
        obj = who[2]
        about = re.search(r"\babout (?:an? |the )?([\w -]+?)(?=\s+(?:that|which|who|in|from|on|of|promoted|published)\b|$)", obj, re.I)
        topic = terms(about[1]) if about else terms(obj) - GENERIC
        topic = {t for t in topic if not t.isdigit()} - GENERIC
        found["agent"] = {"verb": who[1].lower(), "topic": sorted(topic)}
    noun = re.search(
        r"\b(?:surname|last name|family name|first name|given name|full name|name)\s+of\s+the\s+"
        r"([a-z][a-z -]{2,60}?)\s+(?:who|that|mentioned|named|listed|described|cited|in|from|featured|quoted)\b",
        text, re.I,
    )
    if noun:
        head = noun[1].split()[-1].lower()
        words = noun[1].split()
        if (PERSON_SUFFIX.search(head) and head not in NOT_PERSON and len(words) <= 3
                and words[0].lower() not in {"only", "first", "last", "same", "other"}):
            found["role_noun"] = {"role": noun[1].lower(), "head": head}
    chain = re.search(
        r"\b(?:who|what|which (?:character|role|part))\s+did\s+the\s+(actor|actress|performer|person|voice actor|singer|presenter)\s+"
        r"who\s+(played|portrayed|voiced|starred as)\s+(.+?)\s+in\s+(.+?)\s+(?:play|portray|voice|star as)\s+in\s+(.+?)(?:\?|\.(?:\s|$))",
        text, re.I,
    )
    if chain:
        found["chain"] = {"intermediate": chain[1].lower(), "role": chain[3], "source": chain[4],
                          "target": chain[5]}
    leader = re.search(
        r"\bhow many\s+(.+?)\s+did\s+the\s+(.+?)\s+with\s+the\s+(most|fewest|least|highest|lowest)\s+"
        r"(.+?)\s+in\s+(?:the\s+)?(.+?)\s+have\b",
        text, re.I,
    )
    if leader:
        # Compared entities: a member of a team ("the Comet", "the player") is an individual;
        # "the team", "the club", "the nation" compare aggregated rows.
        unit = "team" if re.search(r"\b(?:team|teams|club|clubs|franchise|nation|country|squad)\b",
                                   leader[2], re.I) else "individual"
        found["leader"] = {"target": leader[1], "member": leader[2], "extreme": EXTREMES[leader[3].lower()],
                           "metric": leader[4], "scope": leader[5], "unit": unit}
    rank = re.search(
        r"\b(?:what|which)\s+(\w+)\s+had\s+the\s+(most|fewest|least|highest|lowest|largest|smallest)\s+"
        r"(?:number of\s+)?(.+?)\s+(?:at|in|during)\s+(?:the\s+)?(.+?)[?.]",
        text, re.I,
    )
    if rank and not leader:
        tie = ""
        if re.search(r"\btie\b", text, re.I) and re.search(r"alphabetical", text, re.I):
            tie = "alphabetical"
        code = re.search(r"\b(IOC|ISO|FIFA|country|airport|IATA|ICAO)\s+(?:country\s+)?code\b", text, re.I)
        found["rank"] = {"entity": rank[1].lower(), "extreme": EXTREMES[rank[2].lower()], "metric": rank[3],
                         "scope": rank[4], "tie": tie, "code": code[0] if code else ""}
    status = re.search(
        r"\bwhose\s+(nationality|country|citizenship|country of origin)\b[^?]*?\b"
        r"(no longer exists|does not exist anymore|defunct|dissolved|ceased to exist|former country)",
        text, re.I,
    )
    if status:
        subject = re.search(r"\b(?:only|the|which|a)\s+((?:[A-Z][\w'’.-]*\s+){1,5}?)(?:recipient|winner|laureate|champion|"
                            r"medalist|awardee|prize ?winner)s?\b", text)
        found["defunct"] = {"attribute": status[1].lower(), "period": period_of(text),
                            "only": bool(re.search(r"\bonly\b", text, re.I)),
                            "subject": subject[1].strip() if subject else ""}
    award = re.search(r"\b(?:under\s+)?(?:what|which)\s+(?:([A-Z][\w&-]*)\s+)?(award|grant|contract)\s+number\b", text)
    if award:
        person = re.search(r"\b(?:performed|done|conducted|carried out|work)\s+(?:of\s+|by\s+)"
                           r"((?:[A-Z]\.\s*){0,3}[A-Z][\w'’-]+(?:\s+[A-Z][\w'’-]+)?)", text)
        found["award"] = {"funder": award[1] or "", "kind": award[2].lower(),
                          "person": person[1] if person else ""}
    if re.search(r"\b(?:find|open|locate|read)\s+(?:this|that|the)\s+(?:paper|article|study|publication|preprint)\b"
                 r"|\blinked (?:at|in|from)\b", text, re.I):
        found["follow"] = {"kind": "publication"}
    if re.search(r"\bingredients\b", text, re.I) and re.search(r"\b(?:list|comma[- ]separated)\b", text, re.I):
        found["ingredients"] = {
            "alphabetical": bool(re.search(r"alphabeti", text, re.I)),
            "simplify": bool(re.search(r"\b(?:just|only) the (?:base |basic )?(?:names?|ingredient names?)\b|"
                                       r"without (?:adjectives|descriptions|attributes)", text, re.I))}
    items = input_list(q)
    if items and re.search(r"\b(?:list|which|only|just|alphabeti[sz]e|categor)", text, re.I):
        category = re.search(r"\b(?:list|lists) of (?:just |only )?(?:the )?([a-z]+)|"
                             r"\b(?:just|only) the ([a-z]+)\b", text, re.I)
        exclude = re.search(r"\b(?:no|not any|never|without|except|excluding|exclude)\s+"
                            r"((?:botanical|culinary|[a-z]+)\s+)?([a-z]+s)\b(?=[^.?!]*\b(?:list|end up|on|in)\b)",
                            text, re.I)
        found["list"] = {"items": items,
                         "alphabetical": bool(re.search(r"alphabeti", text, re.I)),
                         "category": ((category[1] or category[2]) if category else "").lower(),
                         "exclude": " ".join(" ".join(x for x in (exclude.groups() if exclude else ()) if x).split()).lower(),
                         "botanical": bool(re.search(r"\bbotan", text, re.I))}
    return found


def frame_question(q, name=""):
    """Deterministic frame. Fields stay empty when the sentence gives no clear value."""
    p = patterns(q, name)
    text = " ".join(q.split())
    f = {"conditions": [], "steps": []}
    fmt = re.search(r"\b(?:give|provide|express|return|answer with|use)\b[^.?!]*[.?!]?", text, re.I)
    if fmt:
        f["output_format"] = fmt[0][:160]
    years = period_of(text)
    if years:
        f["period"] = f"{years[0]}-{years[1]}"
    elif re.search(r"\b(1[5-9]\d\d|20\d\d)\b", text):
        f["period"] = re.search(r"\b(1[5-9]\d\d|20\d\d)\b", text)[0]
    if "agent" in p:
        a = p["agent"]
        f.update(target="person who " + a["verb"] + "ed it", role=a["verb"] + "ed")
        f["conditions"] += [f"the answer is the agent of '{a['verb']}' in the same entry",
                            "that entry concerns " + (", ".join(a["topic"]) or "the described item")]
    if "role_noun" in p:
        r = p["role_noun"]
        f.update(role=r["role"], target="person described as " + r["role"])
        f["conditions"].append(f"a body-text sentence links the person to the role '{r['role']}'")
    if "chain" in p:
        c = p["chain"]
        f.update(entity=c["intermediate"] + " who played " + c["role"], target="role in " + c["target"])
        f["steps"] += [f"find the {c['intermediate']} who played {c['role']} in {c['source']}",
                       f"find the role that this {c['intermediate']} played in {c['target']}"]
        f["conditions"] += [f"the answer is a role in {c['target']}, not the {c['intermediate']}"]
    if "leader" in p:
        lead = p["leader"]
        f.update(target=lead["target"], entity=lead["member"],
                 selection=f"{lead['extreme']} {lead['metric']}")
        f["steps"] += [f"filter {lead['member']} rows for {lead['scope']}",
                       f"select the row with the {lead['extreme']} {lead['metric']}",
                       f"read {lead['target']} in that same row"]
    if "rank" in p:
        r = p["rank"]
        f.update(entity=r["entity"], selection=f"{r['extreme']} {r['metric']}"
                 + (f"; ties by {r['tie']} order" if r["tie"] else ""))
        f["steps"] += [f"list {r['metric']} per {r['entity']} for {r['scope']}",
                       f"apply {r['extreme']}" + (" and the tie rule" if r["tie"] else "")]
        if r["code"]:
            f["target"] = r["code"]
            f["steps"].append(f"look up the {r['code']} of the selected {r['entity']}")
    if "defunct" in p:
        d = p["defunct"]
        f.update(target="recipient", selection="only row whose " + d["attribute"] + " is a defunct state")
        f["conditions"] += ["the row lies in the requested period",
                            f"the {d['attribute']} was a state at that time that no longer exists"]
    if "place" in p:
        f.update(target="place where it was " + p["place"]["verb"])
        f["conditions"].append(f"the place stands in the sentence that says where it was {p['place']['verb']}")
    if "list" in p:
        f["conditions"].append("every item comes from the given list and is decided separately")
    if "aggregate" in p:
        a = p["aggregate"]
        f.update(target="complete total over the selected columns",
                 selection="include every matching column" + (f"; exclude {a['exclude']}" if a["exclude"] else ""))
        f["steps"] += ["classify every column header against the question's category",
                       "sum every data row of the included columns; skip total rows"]
        f["conditions"].append("the total covers every data row of every included column")
    return QuestionFrame(**{k: v[:8] if isinstance(v, list) else v for k, v in f.items()}), p


def multi_step(q, mode):
    """Questions with nested relations and no recognized structure."""
    if mode == "direct":
        return False
    text = norm(q)
    nested = len(re.findall(r"\b(?:who|whose|which|that)\b", text)) + len(
        re.findall(r"\bof the\b", text)
    )
    return nested >= 2 and len(text) < 600


def overlap(a, b):
    """Share of content words of a that occur in b."""
    ta = {t for t in terms(a) if t not in STOP}
    return len(ta & terms(b)) / len(ta) if ta else 0.0
