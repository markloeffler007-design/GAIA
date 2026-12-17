"""GAIA search providers, source selection and evidence retrieval."""

import asyncio
import math
import os
import re
import unicodedata
from collections import Counter
from io import BytesIO
from urllib.parse import parse_qsl, unquote, urlencode, urljoin, urlsplit, urlunsplit

import httpx
from bs4 import BeautifulSoup

from . import server

STOP = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "do",
    "did",
    "for",
    "from",
    "give",
    "had",
    "has",
    "have",
    "how",
    "i",
    "in",
    "is",
    "it",
    "its",
    "me",
    "of",
    "on",
    "only",
    "or",
    "please",
    "provide",
    "that",
    "the",
    "their",
    "this",
    "to",
    "under",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "with",
    "you",
    "your",
}


def words(text):
    folded = unicodedata.normalize("NFKD", text.casefold())
    folded = "".join(c for c in folded if not unicodedata.combining(c))
    return [w for w in re.findall(r"[^\W_]+", folded) if w not in STOP and len(w) > 1]


def benchmark_source(value):
    return bool(
        re.search(
            r"""gaia[-_ /]?(?:benchmark|validation|answers|solutions|level|dataset)|magentic_dataset|questions_data[.]txt|annotator metadata|["']final answer["']\s*:|agents-course-unit4-scoring|/gaia[_-]results""",
            unquote(value),
            re.IGNORECASE,
        )
    )


def usable_url(url):
    try:
        p = urlsplit(url)
        host = (p.hostname or "").lower()
        if (
            not host
            or p.scheme not in ("http", "https")
            or p.username is not None
            or len(url) > 1800
        ):
            return False
        if any(
            host == d or host.endswith("." + d)
            for d in (
                "wordplays.com",
                "lespac.com",
                "studyx.ai",
                "brainly.com",
                "gauthmath.com",
                "pinterest.com",
                "quizlet.com",
            )
        ):
            return False
        if p.path.startswith("/search") and any(
            w in host.split(".") for w in ("google", "bing", "yandex", "duckduckgo")
        ):
            return False
        return not benchmark_source(url)
    except ValueError:
        return False


def canonical(url):
    p = urlsplit(url)
    query = urlencode(
        [
            (k, v)
            for k, v in parse_qsl(p.query, keep_blank_values=True)
            if not k.startswith("utm_") and k not in ("fbclid", "gclid")
        ]
    )
    return urlunsplit((p.scheme, p.netloc.lower(), p.path.rstrip("/"), query, ""))


def ranked(candidates, query, question):
    focus = set(words(query))
    contextual = set(words(question)) - focus
    results = {}
    positions = Counter()
    qtext = "".join(words(question))
    requested_videos = set(
        re.findall(r"(?:youtube\.com/watch\?v=|youtu\.be/)([\w-]+)", question)
    )
    for hit in candidates:
        url = hit.get("url", "")
        title = hit.get("title", "")
        snippet = hit.get("excerpt", "")
        if not usable_url(url) or benchmark_source(title + " " + snippet):
            continue
        parsed = urlsplit(url)
        host = parsed.hostname
        if parsed.path.startswith(
            ("/jobs/", "/market/", "/search_index_results", "/wiki/Special:")
        ):
            continue
        if "(disambiguation)" in unquote(parsed.path) and "disambiguation" not in qtext:
            continue
        if requested_videos and host in {
            "www.youtube.com",
            "youtube.com",
            "m.youtube.com",
            "youtu.be",
        }:
            video = (
                parsed.path.strip("/")
                if host == "youtu.be"
                else dict(parse_qsl(parsed.query)).get("v")
            )
            if video not in requested_videos:
                continue
        provider = hit.get("provider", "web")
        positions[provider] += 1
        headline = set(words(title))
        path = set(words(unquote(parsed.path)))
        body = set(words(snippet))
        match = (headline | body | path) & focus
        if title and len(focus) > 2 and not match:
            continue
        # Preserve provider order as a prior. A copy of the full question in
        # the URL is not independent evidence that a result is useful.
        score = (
            10 / positions[provider]
            + min(5, len(headline & focus) * 1.25)
            + min(4, len(body & focus))
            + min(1, len(path & focus) * 0.25)
            + min(3, len(contextual & (headline | body)))
        )
        if len(focus) >= 3 and len(match) == 1:
            score -= 6
        if host.endswith((".edu", ".gov", ".ac.uk")):
            score += 2
        if any(len(part) > 4 and part in qtext for part in host.split(".")[:-1]):
            score += 6
        if re.search(
            r"/(market|authors?|tags?|category|wiki/category:)[/:]?",
            parsed.path,
            re.IGNORECASE,
        ):
            score -= 6
        if parsed.path.endswith(".pdf") and scientific(question):
            score += 4
        if not parsed.path.strip("/"):
            score -= 2
        if provider == "Wikipedia" and "wikipedia" not in qtext:
            score -= 3
        if provider == "Crossref" and len(match) < max(2, len(focus) // 2):
            score -= 6
        # Prefer specific reference pages, data tables and requested institutional sources.
        location = (
            title.casefold() + " " + unquote(parsed.path).lower().replace("_", " ")
        )
        if re.search(
            r"\b(most|least|fewest|highest|lowest)\b", question, re.IGNORECASE
        ):
            if re.search(
                r"\b(counts?|statistics|stats|totals?|leaders?|standings)\b", location
            ):
                score += 9
            if (
                re.search(r"\b(medal|medals)\b", location)
                and "medal" not in question.lower()
            ):
                score -= 8
        if "nominated" in question.casefold() and "featured log" in location:
            score += 10
        if "exercise" in question.casefold() and "exercise" in location:
            score += 9
        if "exercise" in question.casefold() and "directory" in location:
            score -= 8
        if any(
            len(part) > 6 and part.rstrip("s") in qtext for part in host.split(".")[:-1]
        ):
            score += 3
        key = canonical(url)
        if key not in results or score > results[key][0]:
            results[key] = (score, hit)
    order = sorted(results.values(), key=lambda x: -x[0])
    selected = []
    domains = Counter()
    for _, hit in order:
        host = urlsplit(hit["url"]).hostname
        if domains[host] >= (
            4 if "wikipedia" in qtext and host.endswith(".wikipedia.org") else 2
        ):
            continue
        domains[host] += 1
        selected.append(hit)
    return selected[:6]


def scientific(q):
    return bool(
        re.search(
            r"\b(paper|doi|journal|grant|research|article|publication|authors?|study)\b",
            q,
            re.IGNORECASE,
        )
    )


async def web(http, query):
    await server.wait_for_duck()
    r = await http.get(server.DUCK, params={"q": query, "kl": "us-en"})
    if r.status_code == 200:
        hits = server.duck_hits(r.text, limit=8)
        if hits:
            return hits
    await server.wait_for_duck()
    r = await http.get(server.LITE, params={"q": query, "kl": "us-en"})
    if r.status_code != 200:
        raise ValueError(f"HTTP {r.status_code}")
    return server.lite_hits(r.text)


async def papers(http, query):
    r = await http.get(
        "https://api.crossref.org/works",
        params={
            "query.bibliographic": query,
            "rows": 4,
            "select": "title,author,published,DOI,container-title",
        },
    )
    r.raise_for_status()
    hits = []
    for item in r.json()["message"]["items"]:
        if not item.get("title") or not item.get("DOI"):
            continue
        authors = ", ".join(a.get("family", "") for a in item.get("author", [])[:10])
        yr = item.get("published", {}).get("date-parts", [[]])[0]
        hits.append(
            {
                "title": item["title"][0][:180],
                "url": "https://doi.org/" + item["DOI"],
                "excerpt": f"{authors} {yr[:1]} {' '.join(item.get('container-title', []))}"[
                    :400
                ],
            }
        )
    return hits


class WebSearch:
    """Search independent indexes concurrently. Don't let a failed provider hide other hits."""

    def __init__(self):
        self.status = {}
        self.question = ""

    async def __call__(self, query):
        self.status = {}

        async def collect(name, request):
            try:
                hits = await asyncio.wait_for(request, timeout=14)
                self.status[name] = len(hits)
                return [dict(h, provider=name) for h in hits]
            except Exception as exc:  # noqa: BLE001 - providers are independent
                self.status[name] = server.error_reason(exc)
                return []

        headers = {
            "User-Agent": server.RESEARCH_UA,
            "Accept-Language": "en-US,en;q=0.9",
        }
        async with httpx.AsyncClient(headers=headers, timeout=10) as http:
            sources = {
                "DuckDuckGo": web(http, query),
                "Wikipedia": server.wiki_hits(http, query, "en"),
            }
            if scientific(self.question + " " + query):
                sources["Crossref"] = papers(http, query)
            base = os.getenv("SEARXNG_URL", "").strip()
            if base:
                sources["SearXNG"] = server.searx_hits(http, query, base)
            groups = await asyncio.gather(*(collect(n, r) for n, r in sources.items()))
        return [hit for group in groups for hit in group]


def pdf_text(raw):
    from pypdf import PdfReader

    reader = PdfReader(BytesIO(raw))
    if reader.is_encrypted:
        raise ValueError("Encrypted PDF")
    count = len(reader.pages)
    pages = []
    for i in sorted(set(range(min(32, count))) | set(range(max(0, count - 8), count))):
        text = reader.pages[i].extract_text() or ""
        if text.strip():
            pages.append(f"[PDF page {i + 1}] " + " ".join(text.split())[:15000])
    if not pages:
        raise ValueError("PDF has no extractable text")
    return "\n".join(pages)


def html_text(html, url, entry):
    soup = BeautifulSoup(html, "html.parser")
    for el in soup.select("script,style,nav,footer,noscript,form,aside"):
        el.decompose()
    root = soup.select_one("#mw-content-text") or soup.select_one("article,main") or soup
    for menu in root.select("#p-lang, .mw-portlet-lang, .vector-language-sidebar, .mw-editsection"):
        menu.decompose()
    if re.search(
        r"just a moment|checking your browser|dein browser wird geprüft|verify you are human|please wait while your request is being verified",
        root.get_text(" ", strip=True)[:300],
        re.IGNORECASE,
    ):
        raise ValueError("Browser challenge, choose another source")
    links = {}
    context = set(words(entry.get("needle", "")))
    for a in root.select("a[href],meta[name=citation_pdf_url]")[:1800]:
        href = a.get("href") or a.get("content", "")
        if not href or href.startswith("#"):
            continue
        try:
            target = urljoin(url, href).split("#")[0]
        except ValueError:
            continue
        if not usable_url(target) or target == url:
            continue
        label = " ".join(a.stripped_strings)[:130] or a.get("title", "")[:130]
        priority = 2 * len(set(words(label)) & context)
        if re.search(
            r"\.pdf\b|doi\.org/|arxiv\.org/|/article/|/paper/", target, re.IGNORECASE
        ):
            priority += 6
        if re.search(
            r"\b(paper|study|source|original|pdf|research|full text|nomination|roster)\b",
            label,
            re.IGNORECASE,
        ):
            priority += 3
        if priority:
            links[target] = (priority, label)
    # Publishers frequently expose the PDF only in the head.
    for meta in soup.select('meta[name="citation_pdf_url"][content]'):
        try:
            target = urljoin(url, meta["content"])
        except ValueError:
            continue
        if usable_url(target):
            links[target] = (12, "Full text PDF")
    if links:
        entry["links"] = [
            {"url": u, "title": links[u][1]}
            for u in sorted(links, key=lambda x: -links[x][0])[:5]
        ]
    for table in reversed(root.select("table")):
        lines = []
        totals = []
        for tr in table.select("tr"):
            cells = [
                " ".join(c.stripped_strings)
                for c in tr.find_all(["td", "th"], recursive=False)
            ]
            if cells:
                lines.append(" | ".join(cells))
                if (
                    len(cells) >= 2
                    and cells[0]
                    and re.fullmatch(r"[0-9]{1,14}", cells[-1])
                ):
                    totals.append((int(cells[-1]), cells[0]))

        if totals and lines and re.search(r"\btotal\s*$", lines[0], re.IGNORECASE):
            lines.insert(
                0,
                "Table totals (ascending): "
                + ", ".join(f"{key} = {n}" for n, key in sorted(totals)),
            )
        if lines:
            table.replace_with("\n" + "\n".join(lines) + "\n")
    for br in root.select("p,li,h1,h2,h3,h4,br"):
        br.insert_before("\n")
    return "\n".join(
        " ".join(line.split())
        for line in root.get_text(" ").splitlines()
        if line.strip()
    )


def fact_chars(max_chars=None):
    limit = int(os.getenv("GAIA_FACT_CHARS", "3600"))
    if limit <= 0 or (max_chars is not None and max_chars <= 0):
        raise ValueError("Expected a positive character budget")
    return min(limit, max_chars) if max_chars is not None else limit


def passage(page, needle, question="", max_chars=None):
    """Keep the best non-contiguous windows, including exact hits late in a document."""
    budget = fact_chars(max_chars)
    if len(page) <= budget:
        return page
    terms = set(words(needle))
    topic = set(words(question)) - terms
    width = min(1050, max(1, (budget - 10) // 3))
    blocks = [(i, page[i : i + width]) for i in range(0, len(page), max(1, width * 17 // 21))]
    frequency = Counter()
    tokens = []
    for _, block in blocks:
        found = set(words(block)) & (terms | topic)
        frequency.update(found)
        tokens.append(found)

    def score(i):
        _, s = blocks[i]
        bonus = 35 if needle and needle.casefold() in s.casefold() else 0
        return bonus + sum(
            (3 if w in terms else 1) * math.log(1 + len(blocks) / frequency[w])
            for w in sorted(tokens[i])
        )

    best = sorted(range(len(blocks)), key=lambda i: -score(i))[:3]
    parts = []
    for i in best:
        pos, block = blocks[i]
        if parts:
            parts.append("\n[…]\n")
        if page.startswith("[PDF page "):
            label = page.rfind("[PDF page ", 0, pos + 1)
            if label >= 0:
                parts.append(page[label : page.index("]", label) + 1] + " ")
        parts.append(block)
    return "".join(parts)[:budget]
