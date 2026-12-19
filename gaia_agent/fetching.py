"""Robust page reads for open_source: URL normalization, a status-specific retry policy,
per-domain statistics, a negative cache of failed URLs and an alternative extraction for
empty pages.

Policy per failure (no request is ever disguised to get around a refusal):

* HTTP 400/422: no retry. The request was refused as malformed: check URL and arguments.
* HTTP 401/403/451: no retry. Access is restricted: use another public source. A host that
  refuses two different paths is skipped for the rest of the run (no further requests).
* HTTP 404/410: no retry. Search for the current URL.
* HTTP 429/202: one retry after Retry-After (at most RETRY_AFTER_CAP seconds), else give up.
* HTTP 500-504: up to two retries with exponential backoff.
* Timeout: one retry.
* Empty content: the other extraction mode (tables only <-> full text) is tried once.

A URL that failed with a final error is not requested again during the run (FAILED_TTL);
the caller gets the earlier error with its advice instead.
"""

import asyncio
import re
import time
from collections import Counter, defaultdict
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx

from .errors import ToolError

TRACKING = re.compile(r"^(?:utm_\w+|fbclid|gclid|dclid|msclkid|mc_cid|mc_eid|ref_src|_hsenc|_hsmi|igshid)$", re.I)
RETRY_AFTER_CAP = 8.0
SERVER_RETRIES = 2
BACKOFF = 0.5
FAILED_TTL = 1800.0
HOST_FORBIDDEN_LIMIT = 2

ADVICE = {
    "bad_request": "the server refused the request as malformed; check the URL and the arguments "
                   "(encoding, query string) or search for the page's canonical URL",
    "forbidden": "access to this source is restricted; do not retry it, open another public source "
                 "with the same information (another site, an encyclopedia article, an archived copy)",
    "not_found": "the page does not exist at this URL; search for its current URL",
    "rate_limited": "the server asks to slow down; use another source now and come back later",
    "server": "the server failed repeatedly; use another source",
    "timeout": "the source did not answer in time; use another source",
    "connection": "the host cannot be reached; use another source",
    "empty": "the page has no readable text in either extraction mode; use another source",
    "unsupported": "the response is not an HTML page or PDF; open another source",
}


def normalize_url(url):
    """One spelling per page: lower-case scheme and host, no default port, no fragment, no
    tracking parameters, sorted query, desktop Wikipedia host. Path case is kept."""
    try:
        u = urlsplit(str(url).strip())
    except ValueError:
        return str(url)
    if not u.scheme or not u.netloc:
        return str(url).strip()
    host = (u.hostname or "").lower()
    host = re.sub(r"^([a-z-]{2,20})\.m\.(wikipedia|wiktionary|wikisource|wikiquote)\.org$", r"\1.\2.org", host)
    port = u.port
    netloc = host + (f":{port}" if port and not ((u.scheme == "https" and port == 443)
                                                 or (u.scheme == "http" and port == 80)) else "")
    query = urlencode(sorted((k, v) for k, v in parse_qsl(u.query, keep_blank_values=True) if not TRACKING.match(k)))
    path = u.path or "/"
    return urlunsplit((u.scheme.lower(), netloc, path, query, ""))


def host_of(url):
    return (urlsplit(str(url)).hostname or "").lower()


def failure_of(exc):
    """(kind, status, retry_after) for a read failure; kind None when unknown."""
    status = getattr(exc, "status", None)
    retry = getattr(exc, "retry_after", None)
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        try:
            retry = float(exc.response.headers.get("retry-after", ""))
        except ValueError:
            retry = None
    text = str(exc)
    if status is None:
        m = re.search(r"\bHTTP[ :]+(\d{3})\b", text)
        status = int(m[1]) if m else None
    if status in (400, 405, 406, 409, 413, 414, 415, 422):
        return "bad_request", status, retry
    if status in (401, 403, 451):
        return "forbidden", status, retry
    if status in (404, 410):
        return "not_found", status, retry
    if status in (202, 429):
        return "rate_limited", status, retry
    if status is not None and 500 <= status <= 599:
        return "server", status, retry
    if status == 200:
        return "unsupported", status, retry
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException)) or \
            re.search(r"\btime(?:d)?\s?out\b", text, re.I):
        return "timeout", status, retry
    if isinstance(exc, (httpx.ConnectError, OSError)) or re.search(
            r"getaddrinfo|Name or service not known|Connection (?:refused|reset)|ConnectError|nodename", text):
        return "connection", status, retry
    if re.search(r"\b(?:empty|no text)\b", text, re.I):
        return "empty", status, retry
    return None, status, retry


class DomainStats:
    """Per-host success and failure counts, failed URLs and restricted hosts of this process."""

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.hosts = defaultdict(Counter)
        self.failed = {}  # normalized URL -> (kind, status, message, time)
        self.forbidden_paths = defaultdict(set)

    def reset(self):
        self.__init__(self.clock)

    def ok(self, url):
        self.hosts[host_of(url)]["ok"] += 1

    def fail(self, url, kind, status, message):
        host = host_of(url)
        self.hosts[host][kind or "other"] += 1
        if status:
            self.hosts[host][f"http_{status}"] += 1
        if kind in ("bad_request", "forbidden", "not_found", "unsupported", "empty", "rate_limited", "server",
                    "timeout", "connection"):
            self.failed[normalize_url(url)] = (kind, status, message, self.clock())
        if kind == "forbidden":
            self.forbidden_paths[host].add(urlsplit(normalize_url(url)).path)

    def earlier_failure(self, url):
        hit = self.failed.get(normalize_url(url))
        if hit and self.clock() - hit[3] < FAILED_TTL:
            return hit
        return None

    def restricted(self, url):
        """A host that refused access for several different paths in this run."""
        return len(self.forbidden_paths.get(host_of(url), ())) >= HOST_FORBIDDEN_LIMIT

    def summary(self):
        return {h: dict(c) for h, c in sorted(self.hosts.items())}


STATS = DomainStats()


def advice(kind):
    return ADVICE.get(kind, "use another source")


async def read_with_policy(read, url, entry, sleep=asyncio.sleep, stats=None):
    """Call read(url, entry) under the retry policy. Returns (text, entry as filled by read).

    An empty page is read once more in the other extraction mode (tables only <-> full text);
    the returned entry then has extraction='alternative'. Raises ToolError with status and advice.
    """
    stats = stats or STATS
    host = host_of(url) or "source"
    earlier = stats.earlier_failure(url)
    if earlier:
        kind, status, message, _ = earlier
        raise ToolError(f"BLOCKED earlier failure in this run ({message[:120]}); {advice(kind)}")
    if stats.restricted(url):
        raise ToolError(f"source paused: {host} refused access for several pages (HTTP 403); "
                        f"{advice('forbidden')}")
    attempt, server_retries, waited, switched = 0, 0, False, False
    mode = dict(entry)
    while True:
        attempt += 1
        current = dict(mode)
        try:
            text = await read(url, current)
            if text and str(text).strip():
                stats.ok(url)
                if attempt > 1:
                    current["attempts"] = attempt
                return text, current
            raise ValueError("Empty page text")
        except ToolError as exc:
            # Tool-level refusals (no matching historical table etc.) are not server failures.
            if "HTTP" not in str(exc) and "Timeout" not in str(exc):
                raise
            kind, status, retry = failure_of(exc)
        except Exception as exc:  # noqa: BLE001 - classified below, unknown errors re-raised
            kind, status, retry = failure_of(exc)
            if kind is None:
                raise
        if kind == "server" and server_retries < SERVER_RETRIES:
            await sleep(BACKOFF * 2 ** server_retries)
            server_retries += 1
            continue
        if kind == "timeout" and attempt == 1:
            continue
        if kind == "empty" and not switched and "tables_only" in mode and not mode.get("as_of"):
            # Another extraction of the same page: table view for script-heavy pages, full text
            # for pages without tables.
            switched = True
            mode = dict(mode, tables_only=not mode["tables_only"], extraction="alternative")
            continue
        if kind == "rate_limited" and not waited and (retry is None or retry <= RETRY_AFTER_CAP):
            waited = True
            await sleep(retry if retry is not None else 1.0)
            continue
        label = f"HTTP {status}" if status else kind
        message = f"Timeout reading {host}" if kind == "timeout" else f"{label} from {host}"
        stats.fail(url, kind, status, message)
        raise ToolError(f"{message} after {attempt} attempt(s): {advice(kind)}")
