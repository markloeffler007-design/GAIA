"""Curated fact sources. Search gives locators; only a fetched passage is evidence."""
import http.client
import ipaddress
import json
import os
import re
import socket
import ssl
from html.parser import HTMLParser
from urllib.parse import quote, urlencode, urljoin, urlsplit, unquote
from urllib.error import HTTPError
from urllib.request import Request, build_opener

from .model import NoRedirect

FORBIDDEN = re.compile(r"(?:gaia.{0,70}(?:benchmark|dataset|leaderboard|submission|answers?|solutions?|validation)"
                       r"|(?:benchmark|leaderboard|submission|solutions?).{0,55}gaia"
                       r"|annotator[ _-]metadata|metadata\.(?:jsonl|parquet)"
                       r"|\btask_id\b.{0,180}\b(?:final.answer|model_answer)\b)", re.I | re.S)
BLOCKED_HOSTS = ("huggingface.co", "hf.co", "github.com", "github.io", "githubusercontent.com",
                 "gitlab.com", "kaggle.com", "arxiv.org", "paperswithcode.com")
LIMIT = 8 * 1024 * 1024
USER_AGENT = "GAIA-FactReader/1.0 (https://github.com/markloeffler007-design/GAIA)"


def allowed(url, domains):
    parts = urlsplit(url)
    host = (parts.hostname or "").lower().rstrip(".")
    def matches(suffix):
        return host == suffix or host.endswith("." + suffix)
    if (parts.scheme != "https" or not host or parts.port not in (443, None) or parts.username
            or parts.password or FORBIDDEN.search(unquote(url)) or any(matches(d) for d in BLOCKED_HOSTS)
            or not any(matches(d) for d in domains) or any(c.isspace() for c in url)):
        raise ValueError("Quelle außerhalb der zugelassenen Fachdomains oder Benchmark-Material")
    return host


class VisibleText(HTMLParser):
    VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link",
            "meta", "param", "source", "track", "wbr"}

    def __init__(self):
        super().__init__()
        self.stack = []
        self.parts = []
        self.body = []
        self.main = []

    def handle_starttag(self, tag, attrs):
        if tag in self.VOID:
            return
        _, hidden, main, navigation = self.stack[-1] if self.stack else (None, False, False, False)
        role = dict(attrs).get("role")
        self.stack.append((tag, hidden or tag in {"script", "style", "noscript", "svg"},
                           main or tag in {"main", "article"} or role == "main",
                           navigation or tag in {"nav", "aside", "footer"} or role == "navigation"))

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                return

    def handle_data(self, data):
        _, hidden, main, navigation = self.stack[-1] if self.stack else (None, False, False, False)
        if hidden:
            return
        self.parts.append(data)
        if not navigation:
            self.body.append(data)
            if main:
                self.main.append(data)


def search_json(endpoint, params, timeout, headers=None):
    req = Request(endpoint + "?" + urlencode(params),
                  headers={"User-Agent": USER_AGENT, "Accept": "application/json", **(headers or {})})
    with build_opener(NoRedirect()).open(req, timeout=timeout) as response:
        payload = json.loads(response.read(2_000_000))
    if not isinstance(payload, dict) or "error" in payload:
        raise ValueError("Suchdienst meldet einen API-Fehler")
    return payload


def wikipedia_results(query, host, timeout):
    def strip_site(match):
        domain = match[1].casefold()
        if domain not in {host, "wikipedia.org"}:
            raise ValueError(f"Wikipedia-Suche durchsucht nur {host}. Entferne den site:-Filter.")
        return ""

    query = re.sub(r"(?<!\S)site:([a-z0-9.-]+)(?=\s|$)", strip_site, query, flags=re.I).strip()
    if not query:
        raise ValueError("Suchbegriffe für Wikipedia fehlen")
    payload = search_json(f"https://{host}/w/api.php", {
        "action": "query", "list": "search", "srsearch": query, "srnamespace": 0,
        "srlimit": 20, "srprop": "snippet", "format": "json",
    }, timeout)
    items = []
    for hit in payload.get("query", {}).get("search", []):
        title = hit.get("title", "")
        if title:
            path = quote(title.replace(" ", "_"), safe="")
            items.append({"title": title, "url": f"https://{host}/wiki/{path}",
                          "description": hit.get("snippet", "")})
    return items


def search(query, config, timeout):
    if not isinstance(query, str) or not 2 <= len(query.strip()) <= 300 or FORBIDDEN.search(query):
        raise ValueError("Sachbezogene Suchbegriffe erforderlich")
    provider = config.search_provider
    if not config.search_configured():
        raise ValueError(f"Websuche für Anbieter {provider} nicht eingerichtet")
    if provider == "wikipedia":
        items = wikipedia_results(query, config.wikipedia_host, timeout)
    elif provider == "searxng":
        endpoint = config.searxng_url.rstrip("/") + "/search"
        try:
            payload = search_json(endpoint, {"q": query, "format": "json"}, timeout)
        except HTTPError as exc:
            if exc.code == 403:
                raise ValueError("SearXNG HTTP 403: JSON-Suchformat und Zugriff der Instanz prüfen") from exc
            raise
        items = payload.get("results", [])
    else:
        payload = search_json("https://api.search.brave.com/res/v1/web/search",
                              {"q": query + ' -"GAIA benchmark" -"GAIA leaderboard"', "count": 20},
                              timeout, {"X-Subscription-Token": os.environ[config.search_key_env]})
        items = payload.get("web", {}).get("results", [])
    results = []
    seen = set()
    for item in items:
        url = item.get("url") or ""
        try:
            allowed(url, config.source_domains)
        except ValueError:
            continue
        title = item.get("title") or ""
        snippet = item.get("description") or item.get("content") or ""
        if url not in seen and not FORBIDDEN.search(title + " " + snippet):
            seen.add(url)
            results.append({"url": url, "title": title[:240]})
        if len(results) == 8:
            break
    if not results:
        raise ValueError("Keine zulässige Quelle; präzisiere die Suche mit Fachbegriffen")
    return {"provider": provider, "results": results}


def retrieve(url, domains, timeout):
    for _ in range(5):
        host = allowed(url, domains)
        addresses = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
        ips = [item[4][0] for item in addresses]
        if not ips or not all(ipaddress.ip_address(ip).is_global for ip in ips):
            raise ValueError("Quelle hat keine öffentliche IP-Adresse")
        # Connect to the checked address, retain the original TLS name and Host.
        conn = http.client.HTTPSConnection(host, timeout=timeout)
        raw = socket.create_connection((ips[0], 443), timeout=timeout)
        try:
            conn.sock = ssl.create_default_context().wrap_socket(raw, server_hostname=host)
            parts = urlsplit(url)
            target = parts.path or "/"
            if parts.query:
                target += "?" + parts.query
            target = quote(target, safe="/%?=&!()*+-._~@:,$;'")
            conn.request("GET", target, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"})
            reply = conn.getresponse()
            if reply.status in {301, 302, 303, 307, 308}:
                dest = reply.getheader("Location")
                if not dest:
                    raise ValueError("Weiterleitung ohne Ziel")
                url = urljoin(url, dest)
                continue
            if reply.status != 200:
                raise ValueError(f"Seitenabruf HTTP {reply.status}")
            content = reply.read(LIMIT + 1)
            if len(content) > LIMIT:
                raise ValueError("Webseite zu groß")
            return url, reply.headers.get_content_type(), reply.headers.get_content_charset() or "utf-8", content
        finally:
            conn.close()
            raw.close()
    raise ValueError("Zu viele Weiterleitungen")


def passage(url, payload, kind, encoding, page, offset, needle, scan_reader=None):
    method = "text"
    is_pdf = kind == "application/pdf" or payload.startswith(b"%PDF-")
    if is_pdf:
        from .media import pdf_text
        try:
            text = pdf_text(payload, page)["text"]
        except ValueError as exc:
            if "ohne Textschicht" not in str(exc) or scan_reader is None:
                raise
            text = scan_reader(payload, page)["text"]
            method = "tesseract"
    elif kind in {"text/html", "application/xhtml+xml", "text/plain"}:
        text = payload.decode(encoding, errors="replace")
        if kind != "text/plain":
            parser = VisibleText()
            parser.feed(text)
            full_text = " ".join(" ".join(parser.parts).split())
            if FORBIDDEN.search(full_text):
                raise ValueError("Ausgeschlossenes Benchmark-Material auf der Seite")
            text = " ".join(parser.main)
            if text.strip():
                method = "html-main"
            else:
                text = " ".join(parser.body)
                method = "html-body"
        text = " ".join(text.split())
    else:
        raise ValueError(f"Nicht lesbarer Web-Medientyp {kind}")
    if FORBIDDEN.search(text):
        raise ValueError("Ausgeschlossenes Benchmark-Material auf der Seite")
    if type(offset) is not int or not 0 <= offset < len(text):
        raise ValueError("Text leer oder Startposition außerhalb der Quelle")
    if not isinstance(needle, str):
        raise ValueError("needle muss ein Text sein")
    match_offset = None
    if needle:
        match = re.compile(re.escape(needle), re.I).search(text, offset)
        if not match:
            raise ValueError("Suchbegriff ab dieser Position nicht in der Quelle gefunden")
        match_offset = match.start()
        offset = max(offset, match_offset - 300)
    end = min(offset + 4000, len(text))
    return {"url": url, "page": page if is_pdf else None, "method": method,
            "offset": offset, "text": text[offset:end], "length": len(text),
            "next_offset": end if end < len(text) else None, "match_offset": match_offset}
