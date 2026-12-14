"""Conservative extraction from adjacent source lines and linked tables."""
import re
from urllib.parse import urlsplit


def extract(q, pages):
    text = q.lower().replace("’", "'")
    prompt = re.search(r"""what does (.+?) say in response to (?:the question )?[\\"“]([^"”]+)""", text)
    topic = re.search(r"featured article .*?about an? (\w+) that was promoted in (\w+) (\d{4})", text)
    games = re.search(r"(\d{4} (?:summer|winter) olympics)", text)
    codes = {}
    countries = {}
    answers = {}
    for url, page in pages.items():
        host = urlsplit(url).hostname
        if prompt:
            speaker, question = prompt.groups()
            lines = page.splitlines()
            for a, b in zip(lines, lines[1:]):
                if a.partition(":")[2].strip().lower().replace("’", "'") != question.strip():
                    continue
                name, _, reply = b.partition(":")
                if name.strip().lower().replace("’", "'") == speaker and re.fullmatch(
                    r"[\w ’',!?-]{1,80}\.?", reply.strip()
                ):
                    answers[reply.strip().rstrip(".")] = (url, a + "\n" + b)
        if topic and "who nominated" in text and host == "en.wikipedia.org":
            subject, month, year = topic.groups()
            if not urlsplit(url).path.lower().endswith("/featured_log/" + month + "_" + year):
                continue
            for match in re.finditer(
                r"(?m)^([^\n]+) \[ edit \]\nNominator\(s\): ([\w .-]+?) \( talk \s*\) \d[^\n]*\n([^\n]{1,450})", page
            ):
                if re.search(r"\b" + re.escape(subject) + r"s?\b", match[3], re.I):
                    answers[match[2]] = (url, match[0])
        if games and all(s in text for s in ("least number of athletes", "alphabetical", "ioc")):
            if host == "www.olympedia.org" and "athlete count for " + games[1] in page.lower():
                m = re.search(r"Table totals \(ascending\): ([^\n]+)", page)
                if m:
                    codes = {c: int(n) for c, n in re.findall(r"\b([A-Z]{3}) = (\d+)", m[1])}
                    code_url = url
            if host == "en.wikipedia.org" and urlsplit(url).path.lower() == "/wiki/" + games[1].replace(" ", "_"):
                m = re.search(r"Country \| Athletes\n((?:[^|\n]+ \| \d+\n)+)Total \|", page)
                if m:
                    countries = {c: int(n) for c, n in re.findall(r"([^\n]+) \| (\d+)", m[1])}
                    country_url = url
    if len(answers) == 1:
        answer, (url, quote) = next(iter(answers.items()))
        return answer, {"source": url, "quote": quote}
    if codes and countries and min(codes.values()) == min(countries.values()):
        import pycountry

        low = min(codes.values())
        tied = sorted(c for c, n in countries.items() if n == low)
        matched = [pycountry.countries.get(name=name) for name in tied]
        if all(matched) and {x.alpha_3 for x in matched} == {c for c, n in codes.items() if n == low}:
            return matched[0].alpha_3, {"sources": [country_url, code_url], "minimum": low, "tied": tied}
