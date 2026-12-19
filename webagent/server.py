"""Lokale MCP-Werkzeuge für Websuche und Berechnungen."""

import asyncio
import ipaddress
import os
import re
import socket
import threading
import time
from copy import deepcopy
from urllib.parse import parse_qs, quote, urljoin, urlsplit

import httpx
from bs4 import BeautifulSoup, ParserRejectedMarkup
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from .calculator import evaluate, search_terms
from . import __version__
from .heuristics import enabled
from .sources import CHANGELOG, MODELS, NOTES, model_question

mcp = FastMCP("Lokale Werkzeuge")
DUCK = "https://html.duckduckgo.com/html/"
WIKI = "https://de.wikipedia.org/w/api.php"
LITE = "https://lite.duckduckgo.com/lite/"
WIKI_EN = "https://en.wikipedia.org/w/api.php"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept-Language": "de-DE,de;q=0.9,en;q=0.5",
}
RESEARCH_UA = f"GAIAWebagent/{__version__} (https://github.com/markloeffler007-design/GAIA)"
MAX_BYTES = 1_000_000
_cache = {}
_cache_lock = threading.Lock()
_duck_lock = threading.Lock()
_last_duck = float("-inf")


def clean(text: str, limit: int) -> str:
    return " ".join(text.split())[:limit]


def clean_excerpt(text: str) -> str:
    # Footnote numbers from the page would collide with the agent's source IDs.
    return clean(re.sub(r"\[\d{1,4}\]", "", text), 480)


def destination(href: str) -> str | None:
    try:
        url = urljoin(DUCK, href)
        parts = urlsplit(url)
        if parts.hostname in {"duckduckgo.com", "html.duckduckgo.com"}:
            url = parse_qs(parts.query).get("uddg", [""])[0]
            parts = urlsplit(url)
        if (
            parts.scheme in {"http", "https"}
            and parts.hostname
            and parts.username is None
            and len(url) <= 2048
            and not any(c.isspace() for c in url)
        ):
            return url
    except ValueError:
        pass
    return None


def duck_hits(document: str, limit=4) -> list[dict]:
    hits = []
    for row in BeautifulSoup(document, "html.parser").select(".result"):
        if "result--ad" in row.get("class", []):
            continue
        link = row.select_one("a.result__a[href]")
        snippet = row.select_one(".result__snippet")
        if not link or not snippet:
            continue
        url = destination(link["href"])
        excerpt = clean_excerpt(snippet.get_text(" "))
        if url and excerpt:
            hits.append(
                {
                    "title": clean(link.get_text(" "), 140),
                    "url": url,
                    "excerpt": excerpt,
                }
            )
        if len(hits) == limit:
            break
    return hits


def lite_hits(document):
    hits = []
    link = None
    for node in BeautifulSoup(document, "html.parser").select(
        "a.result-link[href], .result-snippet"
    ):
        if node.name == "a":
            link = node
        elif link:
            url = destination(link["href"])
            excerpt = clean_excerpt(node.get_text(" "))
            if url and excerpt:
                hits.append(
                    {
                        "title": clean(link.get_text(" "), 140),
                        "url": url,
                        "excerpt": excerpt,
                    }
                )
            link = None
            if len(hits) == 4:
                break
    return hits


async def wait_for_duck():
    # Also coordinate concurrent ask_sync calls running on separate event loops.
    global _last_duck
    while True:
        with _duck_lock:
            now = time.monotonic()
            delay = _last_duck + 1 - now
            if delay <= 0:
                _last_duck = now
                return
        await asyncio.sleep(delay)


def search_region():
    return os.getenv("GAIA_SEARCH_REGION", "wt-wt")


def search_language(query):
    if search_region().startswith("de-") or re.search(
        r"\b(?:der|die|das|welche\w*|wie|für|ist|und|über|von)\b|[äöüß]", query, re.I
    ):
        return "de"
    if re.search(r"[\u3040-\u30ff]", query):
        return "ja"
    if re.search(r"[\u4e00-\u9fff]", query) and sum(c.isascii() for c in query) < len(query) / 2:
        return "zh"
    return "en"


async def duck_search(http, query, url, parser):
    await wait_for_duck()
    response = await http.post(url, data={"q": query, "kl": search_region()})
    if response.status_code != 200:
        raise ValueError(f"HTTP {response.status_code}")
    return parser(response.text)


def json_hits(rows):
    hits = []
    for row in rows:
        href = row.get("href") or row.get("url")
        if not href or not urlsplit(href).hostname:
            continue
        url = destination(href)
        text = row.get("body") or row.get("content") or ""
        excerpt = clean_excerpt(BeautifulSoup(text, "html.parser").get_text(" "))
        if url and excerpt:
            hits.append(
                {
                    "title": clean(row.get("title") or "", 140),
                    "url": url,
                    "excerpt": excerpt,
                }
            )
        if len(hits) == 4:
            break
    return hits


async def ddgs_hits(query):
    from ddgs import DDGS

    def request():
        return list(
            DDGS().text(query, region=search_region(), max_results=4)
        )

    return json_hits(
        await asyncio.wait_for(asyncio.to_thread(request), SLOW_PROVIDERS["DDGS"])
    )


async def searx_hits(http, query, base):
    response = await http.get(
        base.rstrip("/") + "/search", params={"q": query, "format": "json"}
    )
    response.raise_for_status()
    return json_hits(response.json()["results"])


async def wiki_hits(http, query, language="de"):
    # Promotion logs live in the project namespace, outside normal article search.
    month = re.search(
        r"\b(January|February|March|April|May|June|July|August|September|October|November|December)"
        r"\s+([12][0-9]{3})\b", query, re.IGNORECASE,
    )
    archive = language == "en" and month and re.search(
        r"\bfeatured articles?\b", query, re.IGNORECASE
    ) and re.search(r"\b(?:nominat\w*|promot\w*|candidates?|featured log)\b", query, re.IGNORECASE)
    if archive:
        title = f"Wikipedia:Featured article candidates/Featured log/{month[1].title()} {month[2]}"
        search = {"titles": title}
    else:
        search = {"generator": "search", "gsrsearch": query, "gsrlimit": 4, "exlimit": 4}
    response = await http.get(
        f"https://{language}.wikipedia.org/w/api.php",
        headers={"User-Agent": RESEARCH_UA},
        params={
            "action": "query",
            "format": "json",
            **search,
            "prop": "extracts",
            "exintro": 1,
            "explaintext": 1,
            "exchars": 480,
        },
    )
    response.raise_for_status()
    payload = response.json()
    if "error" in payload:
        raise ValueError(payload["error"].get("code", "API-Fehler"))
    pages = payload.get("query", {}).get("pages", {})
    hits = []
    for entry in sorted(pages.values(), key=lambda page: page.get("index", 0))[:4]:
        title = entry["title"]
        excerpt = clean_excerpt(entry.get("extract", ""))
        if archive and entry.get("pageid") and "missing" not in entry:
            # This is a lead only. The agent still has to open the log for evidence.
            excerpt = excerpt or title
        if excerpt:
            hits.append(
                {
                    "title": clean(title, 140),
                    "url": f"https://{language}.wikipedia.org/wiki/"
                    + quote(title.replace(" ", "_")),
                    "excerpt": excerpt,
                    "language": language,
                }
            )
    return hits


async def public_address(url):
    if url.scheme not in {"http", "https"} or not url.host or url.userinfo:
        raise ValueError("Unzulässige URL")
    addresses = await asyncio.get_running_loop().getaddrinfo(
        url.raw_host.decode(),
        url.port or (443 if url.scheme == "https" else 80),
        type=socket.SOCK_STREAM,
    )
    if not addresses:
        raise ValueError("Keine Adresse")
    for *_, sockaddr in addresses:
        ip = ipaddress.ip_address(sockaddr[0])
        if (
            not ip.is_global
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_loopback
            or ip.is_link_local
            or (ip.version == 6 and ip.is_site_local)
        ):
            raise ValueError("Unzulässige Zieladresse")
    return addresses[0][4][0]


class HTTPFailure(ValueError):
    """A non-200 page response. The message stays 'HTTP <status>, MIME <type>' (logs, history);
    status and Retry-After are kept as attributes for the retry policy."""

    def __init__(self, message, status=None, retry_after=None):
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


def retry_after_seconds(value):
    """Seconds from a Retry-After header (delta seconds only; dates are ignored)."""
    value = (value or "").strip()
    return float(value) if re.fullmatch(r"\d{1,6}(?:\.\d+)?", value) else None


async def fetch_page(url, *, detailed=False):
    limit = 5000000 if detailed else MAX_BYTES

    def reject(reason, status=None, retry_after=None):
        if detailed:
            raise HTTPFailure(reason, status, retry_after) if status else ValueError(reason)
        return None

    target = httpx.URL(url)
    async with asyncio.timeout(8):
        for hop in range(4):
            address = await public_address(target)
            # Connect only to the checked IP. Preserve the hostname for TLS and Host.
            headers = {"Host": target.netloc.decode(), "Accept-Encoding": "identity"}
            if detailed:
                headers.update(
                    {"User-Agent": RESEARCH_UA, "Accept-Language": "en,en-US;q=0.8"}
                )
            async with (
                httpx.AsyncClient(
                    trust_env=False, headers=HEADERS, timeout=8
                ) as client,
                client.stream(
                    "GET",
                    target.copy_with(host=address),
                    headers=headers,
                    extensions={"sni_hostname": target.raw_host.decode()},
                    follow_redirects=False,
                ) as response,
            ):
                if response.has_redirect_location:
                    if hop == 3:
                        raise ValueError("Zu viele Weiterleitungen")
                    target = target.join(response.headers["location"])
                    continue
                mime = (
                    response.headers.get("content-type", "")
                    .split(";")[0]
                    .strip()
                    .lower()
                )
                if response.status_code != 200 or (
                    mime != "text/html" and not (detailed and mime == "application/pdf")
                ):
                    return reject(f"HTTP {response.status_code}, MIME {mime}", response.status_code,
                                  retry_after_seconds(response.headers.get("retry-after")))
                if (
                    response.headers.get("content-encoding", "identity").lower()
                    != "identity"
                ):
                    return reject("Unsupported content encoding")
                if int(response.headers.get("content-length", "0")) > limit:
                    return reject(f"HTML exceeds {limit} bytes")
                body = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(body) + len(chunk) > limit:
                        return reject(f"HTML exceeds {limit} bytes")
                    body.extend(chunk)
                if mime == "application/pdf":
                    return bytes(body)
                return body.decode(response.encoding or "utf-8", errors="replace")


def page_excerpt(html, query):
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.select("script, style, nav, footer"):
        tag.decompose()
    content = soup.select_one("main, article") or soup.body or soup
    text = " ".join(content.get_text(" ", strip=True).split())
    sentences = re.split(r"(?<=[.!?])\s+", text)
    terms = search_terms(query)
    scores = [len(terms & search_terms(sentence)) for sentence in sentences]
    if not any(scores):
        return None, None
    best = sorted(range(len(sentences)), key=scores.__getitem__, reverse=True)[:3]
    lang = soup.html.get("lang", "")[:2].lower() if soup.html else ""
    # Place the strongest match first so the excerpt limit cannot hide it.
    return clean_excerpt(" ".join(sentences[i] for i in best)), lang


async def enrich(hit, query):
    try:
        html = await fetch_page(hit["url"])
        if html:
            excerpt, language = page_excerpt(html, query)
            if excerpt:
                hit["excerpt"] = excerpt
                if language in {"de", "en"}:
                    hit["language"] = language
    except (
        httpx.HTTPError,
        httpx.InvalidURL,
        OSError,
        ValueError,
        LookupError,
        ParserRejectedMarkup,
    ):
        # Page enrichment is optional. Retain the original provider excerpt.
        return


async def official_page(http, url):
    response = await http.get(url, timeout=10)
    response.raise_for_status()
    page = BeautifulSoup(response.text, "html.parser")
    if url == NOTES:
        heading = next(
            (
                h
                for h in page.select("h1, h2, h3")
                if re.search(r"\b20\d{2}\b", h.get_text())
            ),
            None,
        )
        if heading is None:
            return None
        text = " ".join(
            [heading.get_text(strip=True)]
            + [
                tag.get_text(" ", strip=True)
                for tag in heading.find_all_next(["h1", "h2", "h3", "p"], limit=2)
            ]
        )
        title = "OpenAI – Modellveröffentlichungen, neueste Einträge zuerst"
    else:
        body = page.select_one("main") or page.select_one("article")
        if not body:
            return None
        text = body.get_text(" ", strip=True)
        if url == MODELS:
            text = text.split("Choose ")[0]
        title = "OpenAI – " + (
            "API-Modellübersicht" if url == MODELS else "API-Änderungsprotokoll"
        )
    text = clean_excerpt(text.replace("‑", "-"))
    if not re.search(r"\bGPT[- ]?\d", text, re.IGNORECASE):
        return None
    return {"title": title, "url": url, "excerpt": text}


async def official_hits(http, query):
    urls = [NOTES, MODELS] if "changelog" not in query.lower() else [CHANGELOG]
    pages = await asyncio.gather(
        *(official_page(http, url) for url in urls), return_exceptions=True
    )
    if isinstance(pages[0], Exception):
        raise pages[0]
    return [page for page in pages if isinstance(page, dict)]


def providers(http, query):
    preferred = None
    explicit = re.search(r"(?:(en|de|ja)\.)?wikipedia(?:\.org)?\b", query, re.I)
    if explicit:
        lang = (explicit[1] or "en").lower()
        terms = re.sub(r"(?:site:)?"+re.escape(explicit[0]), "", query, flags=re.I).strip()
        if terms:
            preferred = lang
            yield f"Wikipedia ({lang})", wiki_hits(http, terms, lang)
    if model_question(query) and "site:" not in query:
        yield "OpenAI-Dokumentation", official_hits(http, query)
    yield "DuckDuckGo", duck_search(http, query, DUCK, duck_hits)
    yield "Lite", duck_search(http, query, LITE, lite_hits)
    yield "DDGS", ddgs_hits(query)
    base = os.getenv("SEARXNG_URL", "").strip()
    if base:
        yield "SearXNG", searx_hits(http, query, base)
    for lang in dict.fromkeys((search_language(query), "en", "de")):
        if lang != preferred:
            yield f"Wikipedia ({lang})", wiki_hits(http, query, lang)


def error_reason(exc):
    if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
        return "Timeout"
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code}"
    if isinstance(exc, ValueError):
        return clean(str(exc), 100) or "ungültige Antwort"
    return type(exc).__name__


SEARCH_SECONDS = 15
PROVIDER_SECONDS = 4
# DDGS queries several engines in turn and needs more time than one HTML request.
SLOW_PROVIDERS = {"DDGS": 9}
# A provider that blocks bots (HTTP 202/403/429) or times out is skipped for a while,
# so later searches spend their deadline on working sources.
_cooldown = {}


def cooldown_seconds():
    try:
        return max(0.0, float(os.getenv("GAIA_PROVIDER_COOLDOWN", "300")))
    except ValueError:
        return 300.0


def blocking_failure(reason):
    return reason == "Timeout" or reason in {"HTTP 202", "HTTP 403", "HTTP 429"}


def cooling(name):
    with _cache_lock:
        until = _cooldown.get(name, 0.0)
    return until > time.monotonic()


def cool(name, reason):
    if blocking_failure(reason) and cooldown_seconds():
        with _cache_lock:
            _cooldown[name] = time.monotonic() + cooldown_seconds()


@mcp.tool
async def web_search(query: str) -> dict:
    """Schlüssellose Websuche mit bis zu sechs Quellen und Auszügen."""
    from .research import canonical
    query = " ".join(query.split())
    if not 1 <= len(query) <= 250:
        raise ToolError("Bitte einen Suchbegriff mit 1 bis 250 Zeichen verwenden.")
    language = search_language(query)
    cache_key = (query, search_region(), language, enabled())
    now = time.monotonic()
    with _cache_lock:
        for key in [key for key, (expires, _) in _cache.items() if expires <= now]:
            del _cache[key]
        if cache_key in _cache:
            return deepcopy(_cache[cache_key][1])

    tried = []
    errors = {}
    headers = dict(HEADERS)
    if language != "de":
        headers["Accept-Language"] = language
    merged, used, enrichable = {}, [], []
    # One shared deadline also limits optional excerpt enrichment. Keep partial hits.
    try:
        async with asyncio.timeout(SEARCH_SECONDS), httpx.AsyncClient(
            headers=headers, timeout=PROVIDER_SECONDS
        ) as http:
            # Retry a clean, empty result once. Never replay a failed provider round.
            for attempt in range(2):
                if attempt:
                    await asyncio.sleep(0.5)
                # Start all providers at once. Their timeouts then overlap instead of
                # adding up, so slow or blocked engines cannot use up the whole deadline.
                running = {}
                for name, request in providers(http, query):
                    if cooling(name) or name in running:
                        request.close()
                        if cooling(name):
                            errors.setdefault(name, "pausiert nach Sperre oder Timeout")
                        continue
                    running[name] = asyncio.ensure_future(asyncio.wait_for(
                        request, SLOW_PROVIDERS.get(name, PROVIDER_SECONDS)
                    ))
                try:
                    # Consume in priority order. Later providers only supplement.
                    for name, task in running.items():
                        tried.append(name)
                        try:
                            hits = await task
                            if not hits:
                                raise ValueError("keine Treffer")
                        except ImportError as exc:
                            if name == "DDGS":
                                tried.pop()
                            else:
                                errors[name] = error_reason(exc)
                            continue
                        except Exception as exc:  # noqa: BLE001 - isolate optional provider failures
                            errors[name] = error_reason(exc)
                            cool(name, errors[name])
                            if merged:
                                break
                            continue
                        errors.pop(name, None)
                        supplement = bool(merged)
                        for hit in hits:
                            key = canonical(hit["url"])
                            if key in merged:
                                continue
                            merged[key] = hit
                            if name not in used:
                                used.append(name)
                            if name != "OpenAI-Dokumentation":
                                enrichable.append(hit)
                            if len(merged) == 6:
                                break
                        if supplement or len(merged) >= 3:
                            break
                finally:
                    pending = [t for t in running.values() if not t.done()]
                    for task in pending:
                        task.cancel()
                    await asyncio.gather(*running.values(), return_exceptions=True)
                if merged or not errors or any(v != "keine Treffer" for v in errors.values()):
                    break
            if merged:
                await asyncio.gather(*(enrich(hit, query) for hit in enrichable[:3]))
    except TimeoutError:
        errors["Search"] = "Timeout"
    if merged:
        result = {"provider": used, "hits": list(merged.values()), "tried": tried, "errors": errors}
        if not any(re.search(r"pausiert|timeout|exception|HTTP (?:202|429|5\d\d)", str(v), re.I)
                   for v in errors.values()):
            # Results from a partial provider round (others paused or failing) are not cached,
            # so a later repeat of the query can reach the recovered providers.
            with _cache_lock:
                _cache[cache_key] = (time.monotonic() + 600, deepcopy(result))
        return result
    raise ToolError("; ".join(f"{name}: {reason}" for name, reason in errors.items()))


@mcp.tool
def calculate(expression: str) -> dict:
    """Berechne eine Dezimalformel mit +, -, *, / und Klammern, ohne Tausendertrennzeichen."""
    try:
        return {"result": evaluate(expression)}
    except ValueError as exc:
        raise ToolError(str(exc)) from None
