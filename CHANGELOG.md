# Änderungen

## 2.2.2 – nach Lauf 14 (20.12.2026)

Grundlage: Lauf 14 auf afa51d5 (qwen3:4b + qwen2.5vl:3b, 20 Aufgaben, 18 Freigaben, 2 leer). Nur die drei gefundenen Fehler sind korrigiert; keine Modell-, Prompt-, Kontext- oder Limitänderung, keine Aufgaben-IDs oder Referenzantworten im Code.

### Behoben
- **Videobilder** (`resources.download_video`): Der Download wählt wieder dasselbe Format wie der Bildpfad der Läufe, in denen die Videozählung funktioniert hat (`webagent.specialists.video_file`): `bestvideo[height<=720]/best[height<=720]/bestvideo/best`. Seit 2.2.0 stand `best[ext=mp4]` vorne; das ist bei YouTube meist der kombinierte 360p-Strom, auf dessen Bildern das Vision-Modell die Arten nicht mehr sicher unterscheidet. Andere Formate als mp4 werden wie bisher verlustfrei nach `<id>.mp4` umgepackt. **Eine bereits gespeicherte `<id>.mp4` wird weiterverwendet und muss einmal gelöscht werden.**
- **Videospitze** (`core.video_answer`): Zitiert das Prüfmodell mehrere Beobachtungen mit dem Höchstwert, entscheidet eine bestätigte Spitze mit geprüften Nachbarsekunden. Bisher zählte nur die erste zitierte; war die unbestätigt, blieb die Antwort leer, obwohl spätere zitierte Spitzen bestätigt waren. Ohne bestätigte Spitze bleibt es beim Entwurf.
- **Fenstermarken in Zitaten** (`spans.locate`): Belegfenster tragen Positionsmarken (`[@1520] …`). Kopiert das Modell eine Marke ins Zitat, wird sie wie `…` behandelt statt als Quelltext gesucht.
- **Wiederholte Bedingung mit unauffindbarem Zitat** (`checks.validate_quotes`, `adjudicate`): Ist eine Bedingung schon durch ein im Beleg gefundenes Zitat (Code oder Modell) bewiesen, blockiert eine zusätzliche Modellangabe derselben Bedingung mit nicht auffindbarem Zitat nicht mehr. Offene oder widersprochene Angaben des Modells blockieren weiter; ohne bewiesene Bedingung blockiert auch das unauffindbare Zitat weiter.
- **Rollenkette** (`checks.check_chain`): Ist die Antwort Teil einer bestätigten Namensform der Mittelsperson (Kurzform/Spitzname mit gleichem Nachnamen), ist sie die Person und nicht die Rolle: Widerspruch mit Arbeitsauftrag „Rolle dieser Person in der Zielserie suchen“. Bisher wurde so eine Antwort freigegeben.

### Tests
- `tests/test_run14_regressions.py` (synthetische Daten). Offline nachgespielt mit den Ereignissen von Lauf 14: Videourteil jetzt freigegeben, Ortsurteil jetzt freigegeben, Rollenkette jetzt Widerspruch.

## 2.2.1 – nach Lauf 12 (19.12.2026)

Grundlage: Lauf 12 auf 3e28cc0 (qwen3:4b + qwen2.5vl:3b, 20 Aufgaben, 16 Freigaben, 4 leer, 1368 s) im Vergleich mit Lauf 11 (17 Freigaben). Gezielter Fehlerkorrektur-Stand: keine Modell-, Prompt-, Kontext- oder Limitänderung, keine Aufgaben-IDs oder Referenzantworten im Code.

### Behoben
- **Kurze Zahlen als Beleg** (`checks.validate_quotes`, `adjudicate`, `check_count`, `counting.checked_count`): Ein Zitat aus einer bloßen Zahl („0“, „3“) ist zu kurz für die Textsuche (`spans.locate` bleibt unverändert). Es gilt nur, wenn es der deterministische Wert des zitierten Belegs selbst ist: letzte Ausgabezeile eines erfolgreichen, reproduzierbaren Programmlaufs oder eine geprüfte Zeilenzählung (Zeitraum der Frage, Jahre im Zeitraum, `count` = Zeilenzahl), bei Zahlenantworten zusätzlich gleich der Antwort. Die strukturierte Zählung des Werkzeugs (`period`/`rows`/`count`) wird wie eine Zählung gelesener Zeilen behandelt und per Code gegen die Antwort geprüft. `settled` in `adjudicate` braucht eine Code-Bestätigung desselben Belegs.
- **Zahlen aus Gliederung, Datum, Seitenzahl** (`checks.answer_link`): Bei Zähl- und Rechenfragen belegen Gliederungsnummern („3 Death“), Tageszahlen eines Datums, Seitenzahlen und bloße Zahlenfragmente die Antwort nicht mehr.
- **Programmausgabe** (`checks.program_output`, `check_program`, `derive`): Endergebnis ist die Zahl der letzten Ausgabezeile; frühere Debug-Zahlen zählen nicht.
- **Verlangter Namensteil** (`checks.requested_name`, `core.check_answer`): Nach der Prüfung der vollständigen Identität wird bei „first name“/„last name“/„surname“ nur der verlangte Teil ausgegeben (Titel entfernt, Bindestrich und Unicode bleiben; Listen, Partikelnamen und „full name“ unverändert). Ereignis `answer_format`.
- **Video-Download** (`resources.download_video`): vollständige, bereinigte Fehlermeldung (ohne Farbcodes, signierte URL-Parameter, Objektadressen), Ursache `timeout`/`dns`/`http_…`/`connection`/`access`/`invalid_file`; nur Timeout, Verbindungsabbruch und HTTP 5xx werden genau einmal wiederholt (yt-dlp-Einstellungen unverändert). Jeder Versuch schreibt in einen eigenen Temp-Ordner; eine gültige Datei wird nicht überschrieben.
- **Ersatzquellen** (`core.relevant_leads`): Enthält eine Frage Namen oder Jahre, muss ein Treffer ein Inhaltswort der Frage oder einen Namen/ein Jahr der Suchanfrage nennen; reine Volltext-Treffer (Glossar, allgemeine Sportseite, fremde Listen) werden nicht geöffnet, sondern neu gesucht.
- **Pausierte Quellen** (`core.plan`): Gesperrte Pfade/Hosts (Quellenhistorie, gescheiterte URLs, Hostsperre des Laufs) werden schon bei der Auswahl ersetzt statt mit `SourcePaused` einen Schritt zu verbrauchen.
- **Abschnittssprünge** (`core.section_order`): Nach zwei Abschnitten einer Seite ohne Tabelle mit den gefragten Spalten folgt kein weiterer Abschnitt nur wegen einer passenden Überschrift; Tabellenköpfe mit den Spalten bleiben erlaubt.
- **Wiederholungen** (`core.verify`, `stale_rejection`): Die zweite unveränderte Wiederholung derselben Antwort auf denselben Belegen beendet die Schleife; ohne neue Belege seit der letzten inhaltlichen Ablehnung entfällt der abschließende Compose-Aufruf (`compose_skipped`).

### Unverändert geprüft
- Tabellenparser (`tables.py`, `headers.py`): Die MLB-Tabelle aus Lauf 11 offline nachgespielt: BB/AB erkannt, Spielerzeile mit dem höchsten BB, AB aus derselben Zeile; keine Änderung nötig.
- JSON-Fehler der Planung wurde bereits abgefangen (`typed_call`); keine Änderung.

### Tests
- 60 neue Tests in `tests/test_run12_regressions.py` (synthetische Daten); `scripts/recheck_run.py` spielt jetzt auch Aufgaben ohne Frame-Muster (Zählung, Programmausgabe) nach. Ein Test in `test_run6_regressions.py` erwartete den Volltext-Top-Treffer ohne Themenbezug als Lead; er erwartet jetzt eine neue Suche.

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
