"""Spoken or written enumerations of items, with measures separated from attributes.

"two cups of finely chopped red onions" -> "finely chopped red onions": the
quantity and unit go, the words that describe the item stay.
"""

import re

from .spans import norm, units

NUMBER = (r"(?:a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|a few|several|some|half|"
          r"a half|a quarter|\d+(?:[.,/]\d+)?(?:\s+\d/\d)?|\d+\s*-\s*\d+)")
UNIT = (r"(?:cups?|tablespoons?|tbsps?|tbs|teaspoons?|tsps?|pinch(?:es)?|dash(?:es)?|grams?|g|kilograms?|kgs?|"
        r"ounces?|oz|pounds?|lbs?|millilit(?:er|re)s?|ml|lit(?:er|re)s?|l|quarts?|pints?|sticks?|cloves?|cans?|"
        r"packages?|packets?|slices?|pieces?|handfuls?|sprigs?|bunch(?:es)?|drops?|splash(?:es)?|knobs?|jars?|"
        r"bottles?|heads?|stalks?|sheets?)")
MEASURE = re.compile(
    r"^(?:about|around|roughly|approximately|just|another|an extra)?\s*" + NUMBER
    + r"(?:\s+and\s+(?:a\s+)?(?:half|quarter))?\s+"
    + r"(?:(?:(?:heaping|heaped|level|large|small|medium|generous|scant)\s+)?" + UNIT + r"\s+(?:of\s+)?|of\s+)?",
    re.I,
)
TRAILING = re.compile(r"\s*(?:,?\s*to taste|,?\s*for garnish|,?\s*as needed|\(optional\)|,?\s*optional)\s*$", re.I)
LEAD = re.compile(r"^(?:the|your|some|a little|a bit of|plenty of|lots of)\s+", re.I)
VERBS = (r"combine|combined|add|adding|stir in|stir|mix in|mix|whisk in|whisk|fold in|fold|sprinkle(?: in| with)?|"
         r"pour in|toss(?: it)? with|you(?:'ll| will)? need|need|use|includes?|ingredients are|top (?:it )?with|"
         r"season with|blend|beat in|throw in|put in")
ENUM = re.compile(r"\b(?:" + VERBS + r")\b(?:\s+(?:together|up))?\s*:?\s*(.+)$", re.I)
STOP_AT = re.compile(r"\s+(?:in|into|to|over|on|until|then|and then|for|with a|while|before|after|together|"
                     r"so that|at)\s+(?:a|an|the|it|them|medium|low|high|low|\d)\b.*$", re.I)


def strip_measure(phrase):
    """Remove a leading quantity and unit and trailing serving notes; keep attributes."""
    text = " ".join(phrase.split()).strip(" .;:")
    text = TRAILING.sub("", text)
    text = MEASURE.sub("", text, count=1).strip()
    text = LEAD.sub("", text).strip()
    return text


def spoken_items(text):
    """Items named in enumerations after verbs such as combine, add or stir in."""
    out = []
    for u in units(text):
        for m in ENUM.finditer(u.text):
            body = STOP_AT.sub("", m[1]).strip(" .")
            parts = re.split(r",\s*(?:and\s+|or\s+)?|\s+and\s+|\s+or\s+", body)
            for part in parts:
                item = strip_measure(part)
                words = item.split()
                if not item or len(words) > 6 or re.search(r"\b\w+ing\b(?<!\bpudding)|\bit\b|\bthem\b", item, re.I) \
                        and not re.search(r"\b(?:icing|frosting|stuffing|dressing|pudding|seasoning|filling)\b", item, re.I):
                    continue
                out.append(item)
    seen, unique = set(), []
    for item in out:
        if norm(item) not in seen:
            seen.add(norm(item))
            unique.append(item)
    return unique


def full_form(item, spoken):
    """The spoken phrase that ends with item and has more words (a dropped attribute)."""
    key = norm(item)
    longer = [s for s in spoken if norm(s) != key and norm(s).endswith(" " + key)]
    return min(longer, key=len) if len(longer) == 1 else None
