# Änderungen

## 2.2.0 – nach Lauf 11 (19.12.2026)

Grundlage: Lauf 11 auf a7fcb97 (qwen3:4b + qwen2.5vl:3b, 20 Aufgaben, 17 Freigaben, 3 leer, 17:41 min). Alle Änderungen sind generisch; keine Aufgaben-IDs, keine Referenzantworten, keine gelockerten Prüfungen.

### Behoben
- **Tabellenköpfe** (`gaia_agent/headers.py`): Sortiersymbole (`caret-up`, Pfeile), doppelte Beschriftungen (`PLAYER PLAYER`, `BB BB`), HTML-Reste, Fußnoten und unsichtbare Zeichen werden bereinigt. Originalkopf bleibt als `raw_header`, Spaltenpositionen bleiben erhalten. Ein gemeinsamer Spaltenabgleich für Ableitung und Prüfung; spezifischste Metrik gewinnt (BB ≠ IBB, AB ≠ PA). SVG-Symbole werden beim Rendern entfernt.
- **Falsch zugeordnete Zitate** (`gaia_agent/quotes.py`, `checks.validate_quotes`, `adjudicate`): Steht ein Zitat nicht im zitierten, aber eindeutig in einem anderen geöffneten Beleg (exakt oder vorsichtig normalisiert, Verneinung, Antwort und Bedingung im Kontext geprüft), wird die Beleg-ID korrigiert (`repair_quote`) und vollständig neu geprüft. Mehrdeutige oder nicht zitierte Fundstellen bleiben offen (`MISATTRIBUTED_QUOTE`) und gehen in die bestehende Zitierreparatur.
- **Video ohne Datei**: Vor der Bildanalyse prüft `resources.ensure_video` die Datei (ffprobe + Dekodierprobe); fehlt sie, endet die Aufgabe ohne Modellaufruf mit `MISSING_RESOURCE`. Downloads nur mit `GAIA_VIDEO_DOWNLOAD=1`, geprüft und atomar abgelegt.

### Neu
- `doctor --dataset DATEI [--strict] [--no-probe]`: vollständige Ressourcenprüfung (Ollama, Modelle je Rolle, Bildtest, Anhänge, Videos, FFmpeg/FFprobe/Tesseract/Stockfish, Pakete, Download-Einstellung, Schreibrechte) mit Fehlerklassen.
- `test-tools --llm [--model M] [--web]`: Werkzeugauswahl, Argumente und Ergebnisverarbeitung mit dem lokalen Modell über denselben Planer-Prompt wie im Lauf; offline zusätzlich Schemaprüfung und Ablehnung ungültiger Argumente.
- Argumentprüfung gegen das MCP-Schema vor jedem Werkzeugaufruf (`toolcheck.check_arguments`): unbekannte, fehlende oder falsch typisierte Argumente werden abgelehnt (`MODEL_ARGUMENT_ERROR`), verlustfreie Typkorrekturen protokolliert.
- `open_source`-Fehlerstrategie (`fetching.py`): URL-Normalisierung, 5xx mit begrenztem Backoff, Timeout einmal wiederholt, 429 mit `Retry-After` (höchstens 8 s), leere Seite → anderer Extraktionsmodus, 401/403/404/422 mit Hinweis auf die passende Alternative, Sperre bereits gescheiterter URLs im Lauf, Hostpause nach zwei gesperrten Pfaden, Fehlerstatistik je Domain.
- Fehlerspeicher (`failures.py`): Abgelehnte Antworten mit Ursache, Belegfingerabdruck und Reparaturen; identische Wiederholung ohne neue Belege wird ohne Prüfaufruf abgewiesen und zählt als Stillstand, nicht als weitere Ablehnung; ursachenabhängige Strategie (Quelle, Parser, Logik, fehlende Information, Format, Wiederholung) im Feedback an den Planer.
- Strukturierte Aufgabenbedingungen im Frame: `answer_type`, `relation`, `excluded_roles`, `required_evidence`; Ausschlussrolle (z. B. Förderer statt Nominierender) wird per Code als `WRONG_ROLE` abgelehnt. Eindeutiger Akteur in Belegen wird per Code abgeleitet (`agent_entry`).
- 16 Fehlerklassen (`failures.CLASSES`), Diagnose je Aufgabe (`diagnostics` in results.jsonl), `report` mit Antwortquote, technischen Fehlern, Werkzeugerfolg, Domains, Phasenzeiten, Reparaturen, Modellkonfiguration und Git-Commit; mit `--gold` zusätzlich richtige und falsche Antworten.
- Kontextkürzung schützt Belege, auf die Arbeitsauftrag, Teilfakten oder vorherige Zitate verweisen.
- `scripts/recheck_run.py` prüft aufgezeichnete Modellurteile mit dem aktuellen Code nach.

### Tests
- 59 neue Tests in `tests/test_run11_requirements.py` mit synthetischen Tabellen, Personen, Quellen und Formulierungen; insgesamt 575 Tests.
