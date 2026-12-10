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
from urllib.request import Request, build_opener

from .model import NoRedirect

FORBIDDEN = re.compile(r"(?:gaia.{0,70}(?:benchmark|dataset|leaderboard|submission|answers?|solutions?|validation)"
                       r"|(?:benchmark|leaderboard|submission|solutions?).{0,55}gaia"
                       r"|annotator[ _-]metadata|metadata\.(?:jsonl|parquet)"
                       r"|\btask_id\b.{0,180}\b(?:final.answer|model_answer)\b)", re.I | re.S)
BLOCKED_HOSTS = ("huggingface.co", "hf.co", "github.com", "github.io", "githubusercontent.com",
                 "gitlab.com", "kaggle.com", "arxiv.org", "paperswithcode.com")
LIMIT = 8 * 1024 * 1024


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
    def __init__(self):
        super().__init__()
        self.hidden = 0
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "noscript", "svg"}:
            self.hidden += 1

    def handle_endtag(self, tag):
        if tag in {"script", "style", "noscript", "svg"}:
            self.hidden = max(0, self.hidden - 1)

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def search(query, config, timeout):
    if not isinstance(query, str) or not 2 <= len(query) <= 300 or FORBIDDEN.search(query):
        raise ValueError("Sachbezogene Suchbegriffe erforderlich")
    key = os.getenv(config.search_key_env)
    if not key:
        raise ValueError("Brave-Suchschlüssel fehlt")
    endpoint = "https://api.search.brave.com/res/v1/web/search?"
    req = Request(endpoint + urlencode({"q": query + ' -"GAIA benchmark" -"GAIA leaderboard"', "count": 20}),
                  headers={"X-Subscription-Token": key, "Accept": "application/json"})
    with build_opener(NoRedirect()).open(req, timeout=timeout) as response:
        payload = json.loads(response.read(2_000_000))
    results = []
    for item in payload.get("web", {}).get("results", []):
        url = item.get("url", "")
        try:
            allowed(url, config.source_domains)
        except ValueError:
            continue
        if not FORBIDDEN.search(item.get("title", "") + " " + item.get("description", "")):
            results.append({"url": url, "title": item.get("title", "")[:240]})
    if not results:
        raise ValueError("Keine zulässige Quelle; präzisiere die Suche mit site: und Fachbegriffen")
    return {"results": results[:8]}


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
            conn.request("GET", target, headers={"User-Agent": "GAIA-FactReader/1.0", "Accept-Encoding": "identity"})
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
            text = " ".join(parser.parts)
        text = " ".join(text.split())
    else:
        raise ValueError(f"Nicht lesbarer Web-Medientyp {kind}")
    if FORBIDDEN.search(text):
        raise ValueError("Ausgeschlossenes Benchmark-Material auf der Seite")
    if needle:
        start = text.casefold().find(needle.casefold())
        if start < 0:
            raise ValueError("Suchbegriff in dieser Seite nicht gefunden")
        offset = max(0, start - 300)
    if type(offset) is not int or not 0 <= offset < len(text):
        raise ValueError("Text leer oder Startposition außerhalb der Quelle")
    return {"url": url, "page": page if is_pdf else None, "method": method,
            "offset": offset, "text": text[offset:offset+4000], "length": len(text)}
