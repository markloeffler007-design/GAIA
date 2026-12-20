"""Local MCP registry. Media, chess and document adapters adapted from GAIA_MCP_Tools."""

import base64
import math
import os
import re
import shutil
import statistics
import zipfile
from datetime import date
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit

import httpx
from fastmcp import FastMCP
from fastmcp.tools import ToolResult

from webagent.rowcheck import NUMBER_HEADERS, normalized, snapshot_date

from webagent.research import fact_chars, usable_url
from webagent.server import calculate, web_search

from .errors import ToolError
from .fetching import normalize_url, read_with_policy
from .headers import clean_headers
from .pages import cutoff, end_date, outline, read_text, window

app = FastMCP("GAIA")
app.tool(calculate)
app.tool(web_search)


def local(name):
    root = Path(os.getenv("GAIA_DATA", "gaia-files")).resolve()
    p = (root / name).resolve(strict=True)
    if not p.is_relative_to(root) or not p.is_file() or p.stat().st_size > 25_000_000:
        raise ValueError("Invalid input file")
    if zipfile.is_zipfile(p):
        with zipfile.ZipFile(p) as z:
            if (
                len(z.infolist()) > 1000
                or sum(i.file_size for i in z.infolist()) > 64_000_000
            ):
                raise ValueError("Archive limit")
    return p


@app.tool()
def reverse_text(text: str) -> dict:
    """Reverse a string character by character, without executing its contents."""
    if not text or len(text) > 2000:
        raise ValueError("Expected 1 to 2000 characters")
    return {"text": text[::-1]}


@app.tool()
async def open_source(
    url: str,
    offset: int = 0,
    focus: str = "",
    expression: str = "",
    find: str = "",
    section: str = "",
    tables_only: bool = False,
    as_of: str = "",
    max_chars: int | None = None,
) -> dict:
    """Read by absolute character offset. find is literal or re:pattern. as_of uses YYYY-MM-DD."""
    if offset < 0 or not usable_url(url):
        raise ToolError("Invalid source")
    entry = dict(tables_only=tables_only, as_of=end_date(as_of) if as_of else cutoff(focus))
    try:
        # Normalized URL, status-specific retries, failed-URL cache and domain statistics.
        text, filled = await read_with_policy(read_text, normalize_url(url), entry)
        entry.update(filled)
    except ToolError:
        raise
    except (TimeoutError, httpx.TimeoutException) as exc:
        raise ToolError(f"Timeout reading {urlsplit(url).hostname or 'source'}") from exc
    except Exception as exc:
        if str(exc).strip():
            raise
        # An empty message still names the exception type and the source host.
        raise ToolError(f"{type(exc).__name__} reading {urlsplit(url).hostname or 'source'}") from exc
    # Table offsets must address contiguous rows. A focused prose excerpt can skip the middle.
    result = window(text, offset, section, find, "" if entry["tables_only"] else focus, expression, max_chars)
    if not find and (result.get("next_offset") is not None or offset):
        # Long page: list its sections so that a later relevant part can be read directly.
        result["outline"] = outline(text)
    # Calculate counts only inside a bounded, explicitly labelled studio table.
    years = re.search(r"between (\d{4}) and (\d{4})", focus, re.I)
    if years and not find and "studio albums" in focus.lower():
        title = re.search(r"^(#+) Studio albums$", text, re.M | re.I)
        if title:
            stop = re.compile(r"^#{1," + str(len(title[1])) + r"} ", re.M).search(
                text, title.end()
            )
            album_rows = re.findall(
                r"^\| (\d{4}) \| ([^|]+)\|",
                text[title.end() : stop.start() if stop else None],
                re.M,
            )
            if album_rows:
                selected = [
                    (year, album.strip())
                    for year, album in album_rows
                    if years[1] <= year <= years[2]
                ]
                result["calculation"] = {
                    "period": years.groups(),
                    "rows": selected,
                    "count": len(selected),
                }
    return {"url": url, "length": len(text), **entry, **result}


def wiki_url(title, language):
    if not re.fullmatch(r"[a-z-]{2,20}", language) or not title.strip() or "|" in title:
        raise ValueError("Invalid Wikipedia title or language")
    url = f"https://{language}.wikipedia.org/wiki/" + quote(title.strip().replace(" ", "_"))
    if not usable_url(url):
        raise ValueError("Invalid source")
    return url


@app.tool()
async def wiki_revision(title: str, date: str, language: str = "en", offset: int = 0) -> dict:
    """Read the latest Wikipedia revision on or before a date, month or year."""
    if offset < 0:
        raise ValueError("Invalid offset")
    url = wiki_url(title, language)
    entry = dict(tables_only=False, as_of=end_date(date), revision_only=True)
    text = await read_text(url, entry)
    entry.pop("revision_only", None)
    return {"url": entry.get("permalink", url), "length": len(text), **entry,
            **window(text, offset, "", "", "", "")}


def matching_rows(text, needle, key_column):
    """Use the pipe tables from pages.render. Never cross a table boundary."""
    target = normalized(needle.strip())
    for block in re.split(r"(?m)(?=^\| .+\n\| --- )", text):
        lines = [line[2:-2].split(" | ") for line in block.splitlines()
                 if line.startswith("| ") and line.endswith(" |")]
        if len(lines) < 3 or lines[1][0] != "---":
            continue
        header = clean_headers(lines[0])
        keys = {normalized(key_column)} if key_column else NUMBER_HEADERS
        key = next((h for h in header if normalized(h) in keys), None)
        rows = [dict(zip(header, row)) for row in lines[2:]]
        matches = {i for i, row in enumerate(rows)
                   if any(target in normalized(cell) for cell in row.values())}

        def number(row):
            value = row.get(key, "").lstrip("#").strip()
            return int(value) if re.fullmatch(r"[+-]?\d{1,15}", value) else None

        neighbors = {n + delta for i in matches if (n := number(rows[i])) is not None
                     for delta in (-1, 1)}
        for i, row in enumerate(rows):
            if i in matches or number(row) in neighbors:
                yield row


async def table_result(source, needle, key_column, date, offset):
    if offset < 0 or not needle.strip():
        raise ValueError("Expected a needle and nonnegative offset")
    url = source if "://" in source else wiki_url(source, "en")
    if not usable_url(url):
        raise ValueError("Invalid source")
    entry = dict(tables_only=True, as_of=end_date(date) if date else "", url=url)
    text = await read_text(url, entry)
    stamp = entry.get("revision_timestamp") or snapshot_date(url) or entry.get("snapshot_date")
    if date and not (stamp and stamp[:10] <= entry["as_of"]):
        raise ToolError("No matching historical table")
    rows = list(matching_rows(text, needle, key_column))
    stamp_length = len(f"\nSource date: {stamp}") if stamp else 0
    selected = []
    for row in rows[offset : offset + 30]:
        if len(table_text([*selected, row])) + stamp_length > fact_chars():
            if not selected:
                raise ToolError("A complete row exceeds GAIA_FACT_CHARS")
            break
        selected.append(row)
    stop = offset + len(selected)
    entry["next_offset"] = stop if stop < len(rows) else None
    return selected, entry


async def table_find(source: str, needle: str, key_column: str = "", date: str = "",
                     offset: int = 0) -> list[dict]:
    rows, _ = await table_result(source, needle, key_column, date, offset)
    return rows


@app.tool(name="table_find")
async def table_tool(source: str, needle: str, key_column: str = "", date: str = "",
                     offset: int = 0) -> ToolResult:
    """Find table rows by text and exact numeric neighbors in a URL or Wikipedia title."""
    rows, entry = await table_result(source, needle, key_column, date, offset)
    return ToolResult(content=rows, structured_content={"result": rows},
                      meta={"fastmcp": {"wrap_result": True}, "source": entry})


def table_text(rows):
    lines = []
    previous = None
    for row in rows:
        if list(row) != previous:
            previous = list(row)
            lines.append("| " + " | ".join(row) + " |")
        lines.append("| " + " | ".join(row.values()) + " |")
    return "\n".join(lines)


def clip(v, a, b):
    return min(b, max(a, v))


def select(rows, needle, offset, limit):
    if offset < 0:
        raise ValueError("negative offset")
    n = clip(limit, 1, 30)

    def words(text):
        # Captions drop punctuation and split sentences across segments.
        return re.findall(r"\w+", text.casefold().replace("\u2019", "").replace("'", ""))

    key = " ".join(words(needle))
    if not key:
        hits = list(rows)
    else:
        hits = []
        for i, r in enumerate(rows):
            # Join with the next segment so a phrase split across captions is found once.
            here = " ".join(words(r["text"]))
            joined = " ".join(words(" ".join(x["text"] for x in rows[i : i + 2])))
            if key in here or (key in joined and key not in " ".join(words(rows[i + 1]["text"]))):
                hits.append(r)
        if not hits and len(key.split()) >= 3:
            wanted = set(key.split())
            scored = [
                (len(wanted & set(words(" ".join(x["text"] for x in rows[i : i + 2])))) / len(wanted), i)
                for i in range(len(rows))
            ]
            best = max((score for score, _ in scored), default=0)
            if best >= 0.6:
                hits = [rows[i] for score, i in scored if score == best]
        if hits and all("start" in r for r in rows):
            # The reply to a quoted line follows it. Keep the next segments as context.
            position = {id(r): i for i, r in enumerate(rows)}
            hits = [
                dict(r, following=" ".join(x["text"] for x in rows[position[id(r)] + 1 : position[id(r)] + 4]))
                for r in hits
            ]
    return {
        "total": len(hits),
        "next_offset": offset + n if len(hits) > offset + n else None,
        "hits": hits[offset : offset + n],
    }


def video_id(s):
    if re.fullmatch(r"[\w-]{11}", s, re.ASCII):
        return s
    u = urlsplit(s)
    host = u.hostname
    if host in ("youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"):
        v = (
            parse_qs(u.query).get("v", [""])[0]
            if u.path == "/watch"
            else (
                u.path.split("/")[2]
                if u.path.startswith(("/embed/", "/shorts/", "/live/"))
                else ""
            )
        )
    elif host == "youtu.be":
        v = u.path.strip("/")
    else:
        v = ""
    if not re.fullmatch(r"[\w-]{11}", v, re.ASCII):
        raise ValueError("Invalid YouTube ID")
    return v


@lru_cache(12)
def captions(vid, languages):
    from youtube_transcript_api import TranscriptsDisabled, YouTubeTranscriptApi

    try:
        tracks = list(YouTubeTranscriptApi().list(vid))
    except TranscriptsDisabled:
        return None
    for lang in languages:
        for t in sorted(tracks, key=lambda x: x.is_generated):
            if t.language_code.split("-")[0] == lang:
                return (
                    t.language_code,
                    t.is_generated,
                    [
                        {
                            "start": s.start,
                            "end": round(s.start + s.duration, 3),
                            "text": s.text,
                            "url": f"https://youtu.be/{vid}?t={int(s.start)}",
                        }
                        for s in t.fetch()
                    ],
                )
    raise ValueError(f"Available languages: {[t.language_code for t in tracks]}")


@app.tool()
def youtube_transcript(
    video: str,
    languages: str = "en,de",
    needle: str = "",
    offset: int = 0,
    start: float = 0,
    end: float = 1e9,
) -> dict:
    """YouTube captions with timestamps. Language order first, then manual before automatic. Search per segment."""
    result = captions(
        video_id(video),
        tuple(x.strip().lower().split("-")[0] for x in languages.split(",")),
    )
    if result is None:
        return {"available": False, "reason": "transcripts_disabled", "hits": []}
    lang, auto, rows = result
    return dict(
        video=video_id(video),
        language=lang,
        automatic=auto,
        # Without a needle the hits are consecutive segments of the transcript, not search hits.
        consecutive=not needle.strip(),
        **select(
            [r for r in rows if r["start"] < end and r["end"] > start],
            needle,
            offset,
            25,
        ),
    )


def decode_audio(raw):
    import subprocess

    import numpy as np
    from imageio_ffmpeg import get_ffmpeg_exe

    data = subprocess.run(
        [
            get_ffmpeg_exe(),
            "-nostdin",
            "-v",
            "error",
            "-protocol_whitelist",
            "pipe",
            "-i",
            "pipe:0",
            "-t",
            "1801",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "pipe:1",
        ],
        input=raw,
        capture_output=True,
        timeout=60,
        check=True,
    ).stdout
    if not data or len(data) > 1800 * 16000 * 4:
        raise ValueError("Invalid audio or longer than 30 minutes")
    return np.frombuffer(data, dtype="<f4").copy()


@lru_cache(4)
def speech(path, mtime):
    try:
        model = whisper()
    except Exception as exc:  # noqa: BLE001 - report the missing model, not a stack
        raise ToolError(
            "missing_model: local speech model unavailable (install faster-whisper and cache "
            f"WHISPER_MODEL weights): {type(exc).__name__}"
        ) from exc
    try:
        audio = decode_audio(path.read_bytes())
    except Exception as exc:  # noqa: BLE001
        raise ToolError(f"broken_file: audio could not be decoded ({type(exc).__name__})") from exc
    segments, info = model.transcribe(audio, vad_filter=True, beam_size=5)
    return info.language, [
        {"start": s.start, "end": s.end, "text": s.text} for s in segments
    ]


@app.tool()
def transcribe_file(name: str, needle: str = "", offset: int = 0) -> dict:
    """Local audio/video transcript. Start without needle; read more with next_offset."""
    from .spans import spoken_numbers

    p = local(name)
    lang, rows = speech(p, p.stat().st_mtime_ns)
    if not rows or not any(r["text"].strip() for r in rows):
        raise ToolError("empty_transcript: no speech was recognized")
    result = select(rows, needle, offset, 25)
    if needle and not result["hits"]:
        # A phrase filter that matches nothing falls back to the plain transcript once.
        result = select(rows, "", offset, 25)
        result["fallback"] = f"no segment matched {needle[:60]!r}; unfiltered transcript"
    joined = " ".join(r["text"].strip() for r in result["hits"])
    result["transcript"] = joined
    digits = spoken_numbers(joined)
    if digits != joined:
        result["transcript_digits"] = digits
    result["segments"] = len(rows)
    return dict(language=lang, **result)


@app.tool()
def video_frame(name: str, seconds: float) -> dict:
    """Read one local video frame near the requested second for a vision model."""
    import subprocess

    data = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-protocol_whitelist",
            "pipe",
            "-i",
            "pipe:0",
            "-ss",
            str(max(0, seconds)),
            "-frames:v",
            "1",
            "-vf",
            "scale=1440:1080:force_original_aspect_ratio=decrease",
            "-f",
            "image2pipe",
            "-c:v",
            "mjpeg",
            "-",
        ],
        input=local(name).read_bytes(),
        capture_output=True,
        timeout=30,
        check=True,
    ).stdout
    if not data:
        raise ValueError("No frame")
    return {"jpeg": base64.b64encode(data).decode()}


@app.tool()
def board_fen(
    ranks: list[str], turn: str, orientation: str, castling: str, ep: str
) -> dict:
    """Convert 8 visual rows top-down, left-right, dots for empty, uppercase white. orientation=white/black at bottom. turn=w/b. Supply castling and en passant explicitly, '-' if excluded."""
    import chess

    def square_row(row):
        # Accept FEN digits, spaces, dashes and underscores as empty squares.
        row = re.sub(r"[1-8]", lambda m: "." * int(m[0]), row.strip("/"))
        return re.sub(r"[ _\-]", ".", row)

    ranks = [square_row(r) for r in ranks]
    if len(ranks) == 1 and ranks[0].count("/") == 7:
        ranks = [square_row(r) for r in ranks[0].split("/")]
    if len(ranks) != 8 or any(
        not re.fullmatch(r"[prnbqkPRNBQK.]{8}", s) for s in ranks
    ):
        raise ValueError("Need 8 rows of 8 squares")
    if orientation not in ("white", "black"):
        raise ValueError("Specify orientation")
    rows = ranks if orientation == "white" else [s[::-1] for s in ranks[::-1]]
    placement = "/".join(re.sub(r"\.+", lambda m: str(len(m[0])), s) for s in rows)
    b = chess.Board(f"{placement} {turn} {castling} {ep} 0 1")
    return {
        "valid": b.is_valid(),
        "status": int(b.status()),
        "fen": b.fen(en_passant="fen") if b.is_valid() else None,
        "board": str(b),
    }


@app.tool()
def chess_best_move(fen: str, nodes: int = 250000, lines: int = 2) -> dict:
    """Standard chess only. Rank moves, SAN and UCI, scores from side to move. Repeat with more nodes if close."""
    import chess
    import chess.engine

    b = chess.Board(fen)
    if not b.is_valid():
        raise ValueError(f"Invalid position {b.status()}")
    if b.is_game_over():
        return {"result": b.result(), "moves": []}
    exe = os.getenv("STOCKFISH_PATH") or shutil.which("stockfish")
    if not exe:
        raise ValueError("Set STOCKFISH_PATH")
    moves = []
    with chess.engine.SimpleEngine.popen_uci(exe, timeout=60) as eng:
        eng.configure({"Threads": 1, "Hash": 64})
        info = eng.analyse(
            b,
            chess.engine.Limit(nodes=clip(nodes, 1000, 5000000)),
            multipv=clip(lines, 1, 5),
        )
        for line in info:
            pv = line["pv"]
            score = line["score"].pov(b.turn)
            moves.append(
                {
                    "san": b.san(pv[0]),
                    "uci": pv[0].uci(),
                    "cp": score.score(),
                    "mate": score.mate(),
                    "depth": line.get("depth"),
                    "pv": b.variation_san(pv[:8]),
                }
            )
        return {"engine": eng.id["name"], "moves": moves}


def blocks(text, page):
    return [
        {"page": page, "offset": i, "text": text[i : i + 900]}
        for i in range(0, len(text), 800)
    ]


def pdf_rows(stream):
    from pypdf import PdfReader

    return [
        r
        for i, page in enumerate(PdfReader(stream).pages, 1)
        for r in blocks(page.extract_text() or "", i)
    ]


@app.tool()
def pdf_find(name: str, needle: str = "", offset: int = 0) -> dict:
    """Local PDF text with 1-based page. Scans require external OCR."""
    return select(pdf_rows(str(local(name))), needle, offset, 5)


@app.tool()
def sheet_read(
    name: str, sheet: str = "", cells: str = "A1:J20", formulas: bool = False
) -> dict:
    """List XLSX sheets when sheet is empty, otherwise read an explicit range with cell addresses."""
    import openpyxl
    from openpyxl.utils import get_column_letter, range_boundaries

    book = openpyxl.load_workbook(
        local(name), read_only=True, data_only=not formulas, keep_links=False
    )
    try:
        if not sheet:
            return {"sheets": book.sheetnames}
        a, b, c, d = range_boundaries(cells)
        if not (
            1 <= a <= c <= 16384
            and 1 <= b <= d <= 1048576
            and (c - a + 1) * (d - b + 1) <= 400
        ):
            raise ValueError("Use 1 to 400 cells")
        rows = book[sheet].iter_rows(
            min_row=b, max_row=d, min_col=a, max_col=c, values_only=True
        )
        return {
            "sheet": sheet,
            "cells": {
                f"{get_column_letter(j)}{i}": str(v)[:300]
                for i, row in enumerate(rows, b)
                for j, v in enumerate(row, a)
                if v is not None
            },
        }
    finally:
        book.close()


SHEET_ROWS = 100_000      # rows visited per sheet, empty ones included
SHEET_CELLS = 2_000_000   # cells visited per sheet, empty ones included
TOTAL_LABEL = re.compile(r"\b(?:total|totals|sum|subtotal|sub-total|grand total|gesamt|summe)\b", re.I)


def _stream(ws, limit):
    """Stream every stored row; the declared dimension is only reported, never trusted."""
    grid, rows, cells, reason = {}, 0, 0, ""
    ws.reset_dimensions()
    for i, row in enumerate(ws.iter_rows(values_only=True), 1):
        rows += 1
        cells += len(row)
        if rows > SHEET_ROWS or cells > SHEET_CELLS:
            reason = f"stopped after {rows - 1} rows and {cells} visited cells"
            break
        for j, v in enumerate(row, 1):
            if v is not None and str(v).strip() != "":
                grid[(i, j)] = v
        if len(grid) > limit:
            reason = f"more than {limit} filled cells"
            break
    return grid, rows, cells, reason


def sheet_grid(name, sheet="", limit=20000):
    """All filled cells of one sheet with an explicit completeness record.

    Read-only workbooks report the <dimension> element of the file. It can be
    missing or wrong (A1:A1), so rows are streamed until the data ends, within
    fixed row, cell and filled-cell bounds. Formulas without a cached value are
    listed, never read as empty.
    """
    from openpyxl.utils import get_column_letter

    path = local(name)
    meta = dict(declared="", uncached={}, rows_visited=0, cells_visited=0)
    if path.suffix.lower() in (".csv", ".tsv"):
        import csv

        text = path.read_text(encoding="utf-8-sig", errors="replace")
        rows = list(csv.reader(text.splitlines(), delimiter="\t" if path.suffix.lower() == ".tsv" else ","))
        if len(rows) > SHEET_ROWS:
            raise ValueError("CSV larger than the row limit")
        grid = {(i, j): v for i, row in enumerate(rows, 1) for j, v in enumerate(row, 1) if v.strip()}
        if len(grid) > limit:
            raise ValueError("Sheet larger than the cell limit")
        meta.update(rows_visited=len(rows), cells_visited=sum(map(len, rows)))
        return dict(title=path.stem, sheets=[path.stem], grid=grid, complete=True, reason="",
                    letter=get_column_letter, **meta)
    import openpyxl

    book = openpyxl.load_workbook(path, read_only=True, data_only=True, keep_links=False)
    try:
        if sheet and sheet not in book.sheetnames:
            raise ValueError(f"Unknown sheet {sheet!r}; sheets: " + ", ".join(book.sheetnames))
        ws = book[sheet] if sheet else book[book.sheetnames[0]]
        title, names = ws.title, list(book.sheetnames)
        try:
            meta["declared"] = ws.calculate_dimension()
        except ValueError:
            meta["declared"] = "missing"
        grid, rows, cells, reason = _stream(ws, limit)
    finally:
        book.close()
    formulas = openpyxl.load_workbook(path, read_only=True, data_only=False, keep_links=False)
    try:
        raw, _, _, _ = _stream(formulas[title], limit * 2)
    finally:
        formulas.close()
    meta["uncached"] = {k: str(v)[:80] for k, v in raw.items()
                        if k not in grid and isinstance(v, str) and v.startswith("=")}
    meta.update(rows_visited=rows, cells_visited=cells)
    return dict(title=title, sheets=names, grid=grid, complete=not reason, reason=reason,
                letter=get_column_letter, **meta)


def used_range(grid, letter):
    if not grid:
        return ""
    rows = [i for i, _ in grid]
    cols = [j for _, j in grid]
    return f"{letter(min(cols))}{min(rows)}:{letter(max(cols))}{max(rows)}"


def sheet_layout(grid):
    """Header row, label column and data rows of a simple list-shaped sheet.

    The header is the first row with at least two text cells that is followed by
    a row with a number. Rows labelled total/sum and header columns named total
    are aggregates of other cells and are reported separately.
    """
    rows = sorted({i for i, _ in grid})
    texts = {}
    for (i, _), v in grid.items():
        if isinstance(v, str) and as_decimal(v) is None:
            texts.setdefault(i, []).append(v)
    last_number = max((i for (i, _), v in grid.items() if as_decimal(v) is not None), default=0)
    header_row = next((i for i in rows if len(texts.get(i, [])) >= 2 and last_number > i), None)
    if header_row is None:
        raise ValueError("No header row with at least two names above numeric rows")
    header = {j: str(v).strip() for (i, j), v in grid.items() if i == header_row}
    data = [i for i in rows if i > header_row]
    def texty(j):
        values = [grid[(i, j)] for i in data if (i, j) in grid]
        return values and sum(as_decimal(v) is None for v in values) * 2 > len(values)

    # The label column holds names, not numbers; it need not be the first column.
    label = next((j for j in sorted(header) if texty(j)), min(header))
    totals = [i for i in data if any(TOTAL_LABEL.search(v) for v in texts.get(i, []))]
    return header_row, header, label, [i for i in data if i not in totals], totals


def as_decimal(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float, Decimal)):
        return Decimal(str(v))
    text = re.sub(r"[\s$€£,]", "", str(v))
    return Decimal(text) if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", text) else None


def sheet_profile(name, sheet=""):
    read = sheet_grid(name, sheet)
    grid, letter = read["grid"], read["letter"]
    base = dict(sheet=read["title"], sheets=read["sheets"], declared_range=read["declared"],
                used_range=used_range(grid, letter), rows_visited=read["rows_visited"],
                complete=read["complete"], **({"incomplete_reason": read["reason"]} if read["reason"] else {}),
                uncached_formulas=sorted(f"{letter(j)}{i}" for i, j in read["uncached"])[:20])
    header_row, header, label, data, totals = sheet_layout(grid)
    columns = []
    for j, h in sorted(header.items()):
        values = [grid.get((i, j)) for i in data]
        numbers = [as_decimal(v) for v in values if v is not None]
        numeric = [n for n in numbers if n is not None]
        columns.append(dict(column=letter(j), name=h, numeric=bool(numeric) and len(numeric) == len(numbers),
                            filled=len(numbers), missing=len(data) - len(numbers),
                            **({"aggregate": True} if TOTAL_LABEL.search(h) else {}),
                            **({"sum": str(sum(numeric))} if numeric and len(numeric) == len(numbers) else {})))
    names = [d["name"].casefold() for d in columns]
    duplicate = sorted({c["name"] for c in columns if names.count(c["name"].casefold()) > 1})
    return dict(base, header_row=header_row, label_column=letter(label),
                data_rows=[data[0], data[-1]] if data else [], row_count=len(data),
                total_rows=totals, duplicate_headers=duplicate, columns=columns)


@app.tool()
def sheet_total(name: str, sheet: str = "", columns: list[str] | None = None,
                exclude: list[str] | None = None) -> dict:
    """Sum whole XLSX/CSV columns by header name with exact decimals and a proof of
    every range, skipped total row and excluded column. Total rows are skipped."""
    read = sheet_grid(name, sheet)
    if not read["complete"]:
        raise ValueError("Sheet read incomplete: " + read["reason"] + ". No total without all rows.")
    grid, letter = read["grid"], read["letter"]
    header_row, header, label, data, totals = sheet_layout(grid)
    by_name = {}
    for j, h in header.items():
        by_name.setdefault(h.casefold(), []).append(j)
    unknown = [c for c in (columns or []) + (exclude or []) if c.casefold() not in by_name]
    if unknown:
        raise ValueError("Unknown column " + ", ".join(unknown) + "; headers: " + ", ".join(header.values()))
    aggregate = {j for j, h in header.items() if TOTAL_LABEL.search(h)}
    if columns:
        chosen = [j for c in columns for j in by_name[c.casefold()]]
    else:
        skip = {j for c in exclude or [] for j in by_name[c.casefold()]} | {label} | aggregate
        chosen = [j for j in sorted(header) if j not in skip]
    chosen = list(dict.fromkeys(chosen))
    if not chosen:
        raise ValueError("No columns left to sum")
    pending = sorted(f"{letter(j)}{i}" for i, j in read["uncached"] if j in chosen and i in data)
    if pending:
        raise ValueError("Formulas without cached values in " + ", ".join(pending[:10])
                         + ". Recalculate the workbook before totalling.")
    parts = []
    total = Decimal(0)
    summands = 0
    for j in chosen:
        values = [(i, as_decimal(grid[(i, j)])) for i in data if (i, j) in grid]
        bad = [f"{letter(j)}{i}" for i, v in values if v is None]
        if bad:
            raise ValueError(f"Column {header[j]} has non-numeric cells: " + ", ".join(bad[:5]))
        subtotal = sum((v for _, v in values), Decimal(0))
        total += subtotal
        summands += len(values)
        parts.append(dict(column=letter(j), name=header[j], summands=len(values),
                          missing=len(data) - len(values),
                          missing_cells=[f"{letter(j)}{i}" for i in data if (i, j) not in grid][:10],
                          cells=f"{letter(j)}{data[0]}:{letter(j)}{data[-1]}" if data else "",
                          subtotal=str(subtotal)))
    excluded = [dict(column=letter(j), name=header[j], **({"aggregate": True} if j in aggregate else {}))
                for j in sorted(header) if j not in chosen]
    return dict(sheet=read["title"], sheets=read["sheets"], declared_range=read["declared"],
                used_range=used_range(grid, letter), header_row=header_row,
                data_rows=[data[0], data[-1]] if data else [], rows=len(data),
                label_column=letter(label), selection=dict(columns=columns or [], exclude=exclude or []),
                columns=parts, excluded=[e["name"] for e in excluded], excluded_columns=excluded,
                skipped_total_rows=totals, summands=summands, complete=True,
                total=str(total), total_2dp=str(total.quantize(Decimal("0.01"))))


@lru_cache(1)
def whisper():
    from faster_whisper import WhisperModel

    return WhisperModel(
        os.getenv("WHISPER_MODEL", "base.en"),
        device="cpu",
        compute_type="int8",
        local_files_only=True,
    )


@app.tool()
def date_difference(start: str, end: str) -> dict:
    """Signed days between two ISO dates."""
    return {"days": (date.fromisoformat(end) - date.fromisoformat(start)).days}


@app.tool()
def age_at_date(birth: str, on: str) -> dict:
    """Completed years on an ISO date."""
    b, d = map(date.fromisoformat, (birth, on))
    if d < b:
        raise ValueError("Negative age")
    return {"years": d.year - b.year - ((d.month, d.day) < (b.month, b.day))}


@app.tool()
def unit_convert(value: float, source: str, target: str) -> dict:
    """Convert lengths (m, km, mi, ft) or masses (g, kg, lb)."""
    for units in (
        {"m": 1, "km": 1000, "mi": 1609.344, "ft": 0.3048},
        {"g": 1, "kg": 1000, "lb": 453.59237},
    ):
        if source in units and target in units:
            return {
                "value": str(
                    Decimal(str(value))
                    * Decimal(str(units[source]))
                    / Decimal(str(units[target]))
                ),
                "unit": target,
            }
    raise ValueError("Incompatible units")


@app.tool(name="statistics")
def describe(values: list[float]) -> dict:
    """Compute mean, median and sum."""
    return {
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "total": math.fsum(values),
    }


@app.tool()
def geo_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> dict:
    """Great-circle distance in kilometers, decimal degrees."""
    a, b, c, d = map(math.radians, (lat1, lon1, lat2, lon2))
    h = (
        math.sin((a - c) / 2) ** 2
        + math.cos(a) * math.cos(c) * math.sin((b - d) / 2) ** 2
    )
    return {"km": 12742 * math.asin(min(1, math.sqrt(h)))}


@app.tool()
def table_query(name: str, column: str, value: str, offset: int = 0) -> dict:
    """Filter a UTF-8 CSV by exact column value. Return matching row numbers."""
    import csv

    if offset < 0:
        raise ValueError("negative offset")
    with local(name).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if column not in (reader.fieldnames or []):
            raise ValueError("Unknown column")
        hits = []
        for i, row in enumerate(reader, 2):
            if row[column] == value:
                if offset:
                    offset -= 1
                else:
                    hits.append({"row": i, "text": str(row)[:1200]})
                if len(hits) == 20:
                    break
        return {"hits": hits}


@app.tool()
def symbolic_math(a: int, b: int, c: int) -> dict:
    """Solve a*x + b = c exactly over rationals."""
    from fractions import Fraction

    if not a:
        return {"solutions": "all" if b == c else "none"}
    return {"x": str(Fraction(c - b, a))}


if __name__ == "__main__":
    app.run(transport="stdio")
