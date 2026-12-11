import inspect
import re
import io
from urllib.parse import urlsplit

from . import media, web
from .calc import calculate
from .table import csv_rows, rank


WIKIPEDIA_PAGE = re.compile(
    r"\bwikipedia\s+(?:page|article)\s+(?:for|on|about|titled|called)\s+(?:the\s+)?[\"“]?",
    re.I,
)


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
        if caps["web_search"] and config.source_domains:
            self.methods.update(search=self.search, open_source=self.open_source)
        suffix = task.suffix
        if task.data is None:
            return
        if suffix in (".csv", ".tsv") or (suffix == ".xlsx" and caps["table_xlsx"]):
            self.methods.update(table=self.table, rank_sums=self.rank_sums)
        if suffix in (".txt", ".md", ".json", ".jsonl", ".xml", ".csv", ".tsv", ".html"):
            self.methods["text"] = self.text
        if suffix == ".pdf" and caps["pdf"]:
            self.methods["pdf"] = self.pdf
        if suffix in (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff") or (
                suffix == ".pdf" and caps["pdf"]):
            for name in ("image", "ocr", "vision"):
                if caps[name]:
                    self.methods[name] = getattr(self, name)
        if suffix in (".mp3", ".wav", ".m4a", ".ogg", ".flac", ".mp4") and caps["audio"]:
            self.methods["audio"] = self.audio

    def catalog(self):
        return {k: str(inspect.signature(f)) for k, f in self.methods.items()}

    def call(self, name, args):
        if name not in self.methods or not isinstance(args, dict):
            raise ValueError("Werkzeug nicht verfügbar oder ungültige Argumente")
        if name == "search" and set(args) != {"query"}:
            raise ValueError('Call search with only {"query": "topic keywords"}. The page argument belongs to open_source.')
        return self.methods[name](**args)

    def _web_timeout(self):
        remaining = self.remaining()
        return 15 if remaining is None else min(15, remaining)

    def search(self, query):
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

    def open_source(self, url, needle="", offset=0, page=1):
        if url not in self.urls:
            raise ValueError("URL muss aus einer zugelassenen Suche stammen")
        if url not in self.pages:
            self.pages[url] = web.retrieve(url, self.config.source_domains, self._web_timeout())
        dest, kind, encoding, data = self.pages[url]
        def scan_reader(payload, page_number):
            return media.ocr(payload, ".pdf", page_number, self.config, self.remaining())
        fallback = scan_reader if self.caps["ocr"] and self.caps["pdf"] else None
        return web.passage(dest, data, kind, encoding, page, offset, needle, fallback)

    def text(self, start_line=1, lines=40):
        text = self.task.data.decode("utf-8-sig").splitlines()
        if not 1 <= start_line <= len(text) or not 1 <= lines <= 200:
            raise ValueError(f"Zeilenbereich ungültig (Datei: {len(text)} Zeilen)")
        return {"start_line": start_line, "end_line": min(len(text), start_line+lines-1),
                "text": "\n".join(text[start_line-1:start_line-1+lines])[:8000]}

    def _rows(self, sheet):
        if self.task.suffix != ".xlsx":
            if sheet not in ("", "CSV"):
                raise ValueError("Einziges CSV-Blatt: CSV")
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

    def table(self, sheet="", start=0, limit=20, columns=None):
        title, sheets, rows = self._rows(sheet)
        if not rows and start == 0:
            return {"sheet": title, "sheets": sheets, "columns": [], "rows": [], "row_count": 0}
        if not 0 <= start <= len(rows)-1 or not 1 <= limit <= 100:
            raise ValueError("Leere Tabelle oder ungültiger Zeilenbereich")
        header, *body = rows
        selected = columns or header
        idx = [header.index(c) for c in selected]
        return {"sheet": title, "sheets": sheets, "columns": selected, "data_offset": start,
                "row_count": len(body), "rows": [[str(row[i]) if row[i] is not None else "" for i in idx]
                                                 for row in body[start:start+limit]]}

    def rank_sums(self, group, value, where, count, sheet=""):
        title, _, rows = self._rows(sheet)
        return {"sheet": title, **rank(rows, group, value, where, count)}

    def pdf(self, page=1, offset=0):
        result = media.pdf_text(self.task.data, page)
        text = result["text"]
        if not 0 <= offset < len(text):
            raise ValueError("Textposition außerhalb der Seite")
        return {**result, "offset": offset, "text": text[offset:offset+6000]}

    def ocr(self, page=1):
        return media.ocr(self.task.data, self.task.suffix, page, self.config, self.remaining())

    def vision(self, question, page=1):
        return media.visual_question(self.task.data, self.task.suffix, page, question, self.config)

    def image(self, page=1, xy=None):
        return media.image_info(self.task.data, self.task.suffix, page, xy)

    def audio(self, start=0):
        return media.transcribe(self.task.data, self.config, start)
