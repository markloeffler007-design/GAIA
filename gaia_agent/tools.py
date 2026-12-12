import csv
import io
import inspect
import re
from typing import get_args
from urllib.parse import urlsplit

from . import media, web
from .calc import calculate
from .table import aggregate_rows, csv_reader, csv_rows, matching_rows, rank


WIKIPEDIA_PAGE = re.compile(
    r"\bwikipedia\s+(?:page|article)\s+(?:for|on|about|titled|called)\s+(?:the\s+)?[\"“]?",
    re.I,
)
TOOL_HELP = {
    "pdf": "PDF text. Page numbers start at 1. Use OCR on the same page for scans.",
    "table": 'Inspect a sheet or filter rows by exact column values with where. '
             'Data offsets start at 0. For CSV/TSV omit sheet or use "CSV".',
    "rank_sums": "Filter by equality, sum by group, then sort descending. Accepts decimal commas.",
    "aggregate": 'Apply where filters to the full table. Use operation="count" for matching rows or '
                 'operation="sum" with the numeric column.',
    "image": "Image dimensions, common colors or RGB at a pixel.",
    "vision": "Ask a visual question in English.",
    "audio": "Transcribe audio with timestamps. The start position is in seconds.",
}


def requested_wikipedia_url(question, results):
    """Recognize a named article only among the search provider's allowed hits."""
    match = WIKIPEDIA_PAGE.search(question)
    if not match:
        return None
    tail = question[match.end():]
    candidates = []
    for hit in results:
        host = urlsplit(hit["url"]).hostname or ""
        title = hit["title"]
        if title and host.endswith(".wikipedia.org") and re.match(
                r"(?:the\s+)?" + re.escape(title) + r'(?=$|[.?!,;:”"]|\s+(?:when|while|for|to|using)\b)', tail, re.I):
            candidates.append((len(title), hit["url"]))
    return max(candidates)[1] if candidates else None


class TableColumnsError(ValueError):
    pass


class Toolbox:
    """No open(path), arbitrary code, shell, URL entry point or dataset handle."""
    def __init__(self, task, config, caps, remaining):
        self.task = task
        self.config = config
        self.caps = caps
        self.remaining = remaining
        self.urls = set()
        self.search_results = {}
        self.pages = {}
        self.methods = {"python": calculate}
        if caps.get("web_search") and config.source_domains:
            self.methods.update(search=self.search, open_source=self.open_source)
        suffix = task.suffix
        if task.data is None:
            return
        if suffix in (".csv", ".tsv") or (suffix == ".xlsx" and caps.get("table_xlsx")):
            self.methods.update(table=self.table, rank_sums=self.rank_sums, aggregate=self.aggregate)
        if suffix in (".txt", ".md", ".json", ".jsonl", ".xml", ".csv", ".tsv", ".html"):
            self.methods["text"] = self.text
        if suffix == ".pdf" and caps.get("pdf"):
            self.methods["pdf"] = self.pdf
        if suffix in (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff") or (
                suffix == ".pdf" and caps.get("pdf")):
            for name in ("image", "ocr", "vision"):
                if caps.get(name):
                    self.methods[name] = getattr(self, name)
        if suffix in (".mp3", ".wav", ".m4a", ".ogg", ".flac", ".mp4") and caps.get("audio"):
            self.methods["audio"] = self.audio

    @property
    def attachment_tools(self):
        return self.methods.keys() - {"python", "search", "open_source"}

    def catalog(self):
        return {name: (str(inspect.signature(method)) + " " + TOOL_HELP.get(name, "")).rstrip()
                for name, method in self.methods.items()}

    def delimited_columns(self):
        if self.task.data is not None and self.task.suffix in {".csv", ".tsv"}:
            try:
                return next(csv_reader(self.task.data), [])
            except (csv.Error, UnicodeError):
                pass
        return []

    def call(self, name, args):
        self.validate(name, args)
        return self.methods[name](**args)

    def validate(self, name, args):
        if name not in self.methods or not isinstance(args, dict):
            raise ValueError("Werkzeug nicht verfügbar oder ungültige Argumente")
        if name == "search" and set(args) != {"query"}:
            raise ValueError('Call search with only {"query": "topic keywords"}. The page argument belongs to open_source.')
        signature = inspect.signature(self.methods[name])
        signature.bind(**args)
        for key, value in args.items():
            annotation = signature.parameters[key].annotation
            if annotation is not inspect.Parameter.empty and type(value) not in (get_args(annotation) or (annotation,)):
                raise ValueError(f"{name}.{key} erwartet {annotation}")

    def _web_timeout(self):
        remaining = self.remaining()
        return 15 if remaining is None else min(15, remaining)

    def search(self, query: str):
        if not isinstance(query, str):
            raise ValueError("search expects a text query")
        query = query.strip()
        if query in self.search_results:
            return {**self.search_results[query], "cached": True}
        tokens = lambda s: re.findall(r"\w+", s.casefold())
        words, question = tokens(query), tokens(self.task.question)
        if len(question) >= 8 and " ".join(question) in " ".join(words):
            raise ValueError("Nur sachbezogene Suchbegriffe verwenden, nicht die vollständige Aufgabenstellung")
        out = web.search(query, self.config, self._web_timeout())
        self.urls.update(item["url"] for item in out["results"])
        self.search_results[query] = out
        return out

    def source_key(self, args):
        bound = inspect.signature(self.open_source).bind(**args)
        bound.apply_defaults()
        return tuple(bound.arguments.values())

    def open_source(self, url: str, needle: str = "", offset: int = 0, page: int = 1):
        if url not in self.urls:
            raise ValueError("URL muss aus einer zugelassenen Suche stammen")
        if page < 1 or offset < 0:
            raise ValueError("open_source erwartet eine positive Seite und einen nichtnegativen Offset")
        if url not in self.pages:
            self.pages[url] = web.retrieve(url, self.config.source_domains, self._web_timeout())
        dest, kind, encoding, data = self.pages[url]
        def scan_reader(payload, page_number):
            return media.ocr(payload, ".pdf", page_number, self.config, self.remaining())
        if (kind == "application/pdf" or data.startswith(b"%PDF-")) and not self.caps.get("pdf"):
            raise ValueError("Für Web-PDFs fehlt PyMuPDF (pip install '.[documents]')")
        fallback = scan_reader if self.caps.get("ocr") and self.caps.get("pdf") else None
        return web.passage(dest, data, kind, encoding, page, offset, needle, fallback)

    def text(self, start_line: int = 1, lines: int = 40):
        text = self.task.data.decode("utf-8-sig").splitlines()
        if not 1 <= start_line <= len(text) or not 1 <= lines <= 200:
            raise ValueError(f"Zeilenbereich ungültig (Datei: {len(text)} Zeilen)")
        return {"start_line": start_line, "end_line": min(len(text), start_line+lines-1),
                "text": "\n".join(text[start_line-1:start_line-1+lines])[:8000]}

    def _rows(self, sheet):
        if self.task.suffix != ".xlsx":
            if sheet not in ("", "CSV"):
                raise ValueError('Einziges CSV-Blatt: CSV. Lass sheet weg oder setze sheet="CSV".')
            return "CSV", ["CSV"], csv_rows(self.task.data)
        import openpyxl
        from zipfile import ZipFile
        with ZipFile(io.BytesIO(self.task.data)) as z:
            if sum(i.file_size for i in z.infolist()) > 128*1024*1024:
                raise ValueError("Arbeitsmappe entpackt zu groß")
        wb = openpyxl.load_workbook(io.BytesIO(self.task.data), read_only=True, data_only=True, keep_links=False)
        try:
            ws = wb[sheet or wb.sheetnames[0]]
            rows = []
            for row in ws.values:
                if len(rows) >= 100000 or len(row) > 512:
                    raise ValueError("Blatt überschreitet das Zellbereichslimit")
                rows.append(list(row))
            return ws.title, wb.sheetnames, rows
        finally:
            wb.close()

    def table(self, sheet: str = "", start: int = 0, limit: int = 20, columns: list | None = None,
              where: dict | None = None):
        if columns is not None and not all(isinstance(column, str) for column in columns):
            raise ValueError("table.columns muss eine Liste von Spaltennamen sein")
        title, sheets, rows = self._rows(sheet)
        if not rows and start == 0:
            return {"sheet": title, "sheets": sheets, "columns": [], "rows": [], "row_count": 0}
        if not 1 <= limit <= 100:
            raise ValueError("Leere Tabelle oder ungültiger Zeilenbereich")
        header, *body = rows
        selected = columns or header
        missing = [column for column in selected if column not in header]
        if missing:
            raise TableColumnsError(f"Unbekannte Spalten: {repr(missing)[:500]}. "
                                    f"Verfügbare Spalten: {repr(header)[:1000]}")
        idx = [header.index(c) for c in selected]
        if where:
            body = list(matching_rows(header, body, where))
        if not 0 <= start <= len(body):
            raise ValueError("Zeilenoffset außerhalb der Tabelle")
        result = {"sheet": title, "sheets": sheets, "columns": selected, "available_columns": header,
                  "data_offset": start, "row_count": len(body),
                  "rows": [[str(row[i]) if row[i] is not None else "" for i in idx]
                           for row in body[start:start+limit]]}
        if where:
            result["where"] = where
        return result

    def rank_sums(self, group: str, value: str, where: dict, count: int, sheet: str = ""):
        if not all(isinstance(key, str) and type(item) in (str, int, float) for key, item in where.items()):
            raise ValueError("rank_sums.where muss Spaltennamen auf Text oder Zahlen abbilden")
        title, _, rows = self._rows(sheet)
        return {"sheet": title, **rank(rows, group, value, where, count)}

    def aggregate(self, operation: str, where: dict, column: str | None = None, sheet: str = ""):
        title, _, rows = self._rows(sheet)
        if not rows:
            raise ValueError("Tabelle enthält keine Kopfzeile")
        return {"sheet": title, "operation": operation, "where": where, "column": column,
                **aggregate_rows(rows, operation, where, column)}

    def pdf(self, page: int = 1, offset: int = 0):
        result = media.pdf_text(self.task.data, page)
        text = result["text"]
        if not 0 <= offset < len(text):
            raise ValueError("Textposition außerhalb der Seite")
        return {**result, "offset": offset, "text": text[offset:offset+6000]}

    def ocr(self, page: int = 1):
        return media.ocr(self.task.data, self.task.suffix, page, self.config, self.remaining())

    def vision(self, question: str, page: int = 1):
        return media.visual_question(self.task.data, self.task.suffix, page, question, self.config)

    def image(self, page: int = 1, xy: list | None = None):
        if xy is not None and (len(xy) != 2 or any(type(coord) is not int for coord in xy)):
            raise ValueError("image.xy erwartet zwei ganze Pixelkoordinaten [x, y]")
        return media.image_info(self.task.data, self.task.suffix, page, xy)

    def audio(self, start: int | float = 0):
        return media.transcribe(self.task.data, self.config, start)
