"""Optional local history of technical source reliability (SQLite).

Only technical facts are kept: host, URL path (never query strings or fragments), the kind of
failure, HTTP status, time, duration, the last successful use and a bounded pause. No page
content, no search queries, no answers. A 404/410 concerns one path; timeouts, connection
errors, rate limits and server errors pause the host for a limited, growing time. Nothing is
blocked for good: every entry expires. Empty `find` hits and calls blocked inside the agent are
not server failures and are never recorded.

Switch off with GAIA_SOURCE_HISTORY=off (or 0); set a file path to isolate a run.
"""

import os
import re
import sqlite3
import time
from pathlib import Path
from urllib.parse import urlsplit

DEFAULT_PATH = ".gaia-cache/source_history.sqlite"
# Base pause per failure kind in seconds; doubles with each consecutive failure up to MAX_PAUSE.
HOST_PAUSE = {"timeout": 120, "connection": 120, "server": 300, "rate_limited": 300}
PATH_TTL = {"not_found": 7 * 86400, "forbidden": 6 * 3600}
MAX_PAUSE = 3600
INTERNAL = re.compile(r"already attempted|BLOCKED|No usable evidence|Invalid source|Empty match|"
                      r"Search pattern too long|Invalid or expensive pattern|source paused|File scope|"
                      r"Invalid call|tables_only requires HTML|No matching historical", re.I)


def url_parts(url):
    """(host, path) without query string, fragment, credentials or port."""
    u = urlsplit(str(url))
    host = (u.hostname or "").lower()
    path = re.sub(r"/+$", "", u.path or "") or "/"
    return host, path


def classify(exc):
    """Failure kind of a source read, or None for internal blocks and empty results."""
    text = str(exc)
    name = type(exc).__name__
    if INTERNAL.search(text) or name == "DuplicateActionError":
        return None, None
    status = re.search(r"\b(?:HTTP|status(?: code)?)[ :']*(\d{3})\b", text, re.I)
    code = int(status[1]) if status else None
    if code in (404, 410):
        return "not_found", code
    if code in (401, 403, 451):
        return "forbidden", code
    if code in (202, 429):
        return "rate_limited", code
    if code is not None and 500 <= code < 600:
        return "server", code
    if name in ("TimeoutError", "ReadTimeout", "ConnectTimeout") or re.search(r"\btime(?:d)?\s?out\b", text, re.I):
        return "timeout", code
    if re.search(r"ConnectError|getaddrinfo|Name or service not known|Connection (?:refused|reset)|"
                 r"nodename nor servname|RemoteProtocolError", name + " " + text):
        return "connection", code
    return None, code


class SourceHistory:
    def __init__(self, path=DEFAULT_PATH, clock=time.time):
        self.path = Path(path)
        self.clock = clock
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.execute("CREATE TABLE IF NOT EXISTS pauses (scope TEXT PRIMARY KEY, level TEXT, kind TEXT, "
                       "status INTEGER, until REAL, failures INTEGER)")
            db.execute("CREATE TABLE IF NOT EXISTS hosts (host TEXT PRIMARY KEY, last_ok REAL, "
                       "last_duration_ms INTEGER, successes INTEGER, failures INTEGER)")
            db.execute("CREATE TABLE IF NOT EXISTS events (host TEXT, path TEXT, kind TEXT, status INTEGER, "
                       "at REAL, duration_ms INTEGER)")

    def _db(self):
        return sqlite3.connect(self.path, timeout=5)

    def blocked(self, url):
        """The active pause for this URL (exact path first, then host), or None."""
        host, path = url_parts(url)
        now = self.clock()
        with self._db() as db:
            for scope in (host + path, host):
                row = db.execute("SELECT level, kind, status, until, failures FROM pauses WHERE scope=?",
                                 (scope,)).fetchone()
                if row and row[3] > now:
                    return dict(level=row[0], kind=row[1], status=row[2], until=row[3], failures=row[4],
                                seconds=round(row[3] - now))
        return None

    def success(self, url, duration_ms=0):
        host, path = url_parts(url)
        now = self.clock()
        with self._db() as db:
            db.execute("DELETE FROM pauses WHERE scope IN (?, ?)", (host, host + path))
            db.execute("INSERT INTO hosts VALUES (?, ?, ?, 1, 0) ON CONFLICT(host) DO UPDATE SET "
                       "last_ok=excluded.last_ok, last_duration_ms=excluded.last_duration_ms, "
                       "successes=successes+1", (host, now, int(duration_ms)))
            db.execute("INSERT INTO events VALUES (?, ?, 'ok', NULL, ?, ?)", (host, path, now, int(duration_ms)))
            self._trim(db)

    def failure(self, url, exc, duration_ms=0):
        """Record a technical failure. Returns the kind, or None when nothing was recorded."""
        kind, status = classify(exc)
        if not kind:
            return None
        host, path = url_parts(url)
        now = self.clock()
        with self._db() as db:
            if kind in PATH_TTL:
                scope, level, until, failures = host + path, "path", now + PATH_TTL[kind], 1
            else:
                row = db.execute("SELECT failures, until FROM pauses WHERE scope=?", (host,)).fetchone()
                # Consecutive failures of a host lengthen its pause; an expired old pause starts over.
                failures = (row[0] + 1) if row and now - row[1] < MAX_PAUSE else 1
                scope, level = host, "host"
                until = now + min(MAX_PAUSE, HOST_PAUSE[kind] * 2 ** (failures - 1))
            db.execute("INSERT OR REPLACE INTO pauses VALUES (?, ?, ?, ?, ?, ?)",
                       (scope, level, kind, status, until, failures))
            db.execute("INSERT INTO hosts VALUES (?, NULL, NULL, 0, 1) ON CONFLICT(host) DO UPDATE SET "
                       "failures=failures+1", (host,))
            db.execute("INSERT INTO events VALUES (?, ?, ?, ?, ?, ?)", (host, path, kind, status, now, int(duration_ms)))
            self._trim(db)
        return kind

    def host(self, host):
        with self._db() as db:
            row = db.execute("SELECT last_ok, last_duration_ms, successes, failures FROM hosts WHERE host=?",
                             (host,)).fetchone()
        return dict(zip(("last_ok", "last_duration_ms", "successes", "failures"), row)) if row else None

    def summary(self):
        now = self.clock()
        with self._db() as db:
            active = db.execute("SELECT COUNT(*) FROM pauses WHERE until > ?", (now,)).fetchone()[0]
            hosts = db.execute("SELECT COUNT(*) FROM hosts").fetchone()[0]
        return dict(path=str(self.path), active_pauses=active, hosts=hosts)

    @staticmethod
    def _trim(db):
        db.execute("DELETE FROM events WHERE rowid IN (SELECT rowid FROM events ORDER BY rowid DESC "
                   "LIMIT -1 OFFSET 5000)")


def history(clock=time.time):
    """The configured history, or None when switched off."""
    setting = os.getenv("GAIA_SOURCE_HISTORY", "").strip()
    if setting.lower() in ("0", "off", "false", "no"):
        return None
    try:
        return SourceHistory(setting or DEFAULT_PATH, clock)
    except (OSError, sqlite3.Error):
        return None
