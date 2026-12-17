# Projektstand

Der bisherige Webagent bleibt verfügbar. Die neue CLI gaia_agent ergänzt ihn. Architektur, Sicherheit und Variablen stehen in ARCHITECTURE.md, Werkzeuge in TOOLS.md, Ausführung in README.md und BENCHMARK.md.

Erledigt sind die Bestandsaufnahme, die Integration der ZIP-Adapter, ein zustandsbasierter Planungs- und Prüfzyklus, die CLI sowie ein lokaler Runner mit Wiederaufnahme und getrennter Auswertung. Dateien im Paket sind core.py für LangGraph, memory.py für Belegauswahl und Abhängigkeiten, tools.py für MCP, benchmark.py für Läufe und __main__.py für die Bedienung. webagent/agent.py erfasst Tokenzahlen aufgabenspezifisch.

## Auswertung des ersten Live-Laufs (17.12.2026)

20 Level-1-Aufgaben mit qwen3:8b, davon eine verifiziert. Ursachen und Korrekturen:

- Websuche: Wikipedia lieferte HTTP 403 (Browser-Kennung, seit 3869427 behoben), DuckDuckGo HTTP 202 und Timeouts. Gesperrte Anbieter werden jetzt pausiert, `ddgs` ist als Ausweichsuche installiert.
- Planer-Schleifen: Wiederholte Aufrufe mit vorhandenem Ergebnis führen zur Antwort aus diesem Fakt statt zu `no_progress`. Werkzeug plus Antwort im selben Schritt wird aufgelöst statt abgelehnt. Planzeilen mit Werkzeugnamen werden entfernt.
- `open_source` mit erratenem Abschnitt liest die Seite ohne Abschnitt und nennt die vorhandenen Überschriften. Der Hinweis auf „Studio albums“ erscheint nur noch bei Albumfragen.
- Tabellen oder Code in der Frage sind zitierbare Belege (`question`). `calculate` meldet bei Buchstaben, dass direkt geantwortet werden soll.
- `board_fen` akzeptiert Leerzeichen und Ziffern für leere Felder. Fehlt ein Video, geht die Aufgabe mit Untertiteln und Websuche weiter. Untertitelsuche ignoriert Satzzeichen, findet über Segmentgrenzen und liefert die folgenden Segmente mit.

- Zählfragen mit Zeitraum („how many … between 2000 and 2009“) zählt jetzt der Code (`gaia_agent/counting.py`) in der Tabelle, deren Überschrift zur Frage passt. Das Modell liefert nur noch Lesebefehle. Wiederholte Abrufe einer Seite lesen automatisch den nächsten Teil, eine vom Beleg nicht gedeckte Antwort bricht die Aufgabe nicht mehr ab.

- Schachfragen mit Bildanhang nutzen jetzt den Brett-Spezialisten (Bildmodell liest das Brett, Matt-Suche oder Stockfish wählt den Zug). Scheitert das Lesen, plant der Agent wie bisher weiter. `doctor` meldet zusätzlich yt_dlp, imageio_ffmpeg, PIL und ob `GAIA_VIDEO_DOWNLOAD=1` gesetzt ist.

- Lauf course5b: alle 5 ohne Fehler, aber zwei falsch. Vogelvideo „10“ (richtig 3): Das Bildmodell zählte ganze Pinguinfamilien auf und las Vorschaubilder am Videoende. Aufzählungen (mehr als drei Arten einer Familie) und Sprünge um mehr als eine Art gegenüber allen Nachbarbildern werden jetzt verworfen, Akzente vereinheitlicht. Dinosaurier „ATS“: Der Prüfer schrieb „not about a dinosaur“ und gab trotzdem frei. Zustimmende Urteile mit solchen Einwänden gelten jetzt als Ablehnung, und Prüfer sowie Antwortschritt müssen jede Bedingung der Frage prüfen.

## Prüfung vom 17.12.2026

Unter Python 3.12.16 bestanden 278 Tests, ausgehend von 245. Der synthetische Test in `tests/test_historical_roster.py` führt Suche, Revisionsabruf, Tabellenfilter und Prüfung über FastMCP und LangGraph aus. Simulierte Modell- und HTTP-Antworten belegen die Auswahl der älteren Revision und die Ablehnung eines unbelegten Stands. `doctor` meldete 20 Werkzeuge und keinen erreichbaren Ollama-Dienst. `test-tools` prüfte Rechner und Datumsdifferenz. Ein Live-Lauf mit Qwen und die Prüfung unter Windows stehen aus.

## Früherer Prüfstand

Geprüft unter Linux mit Python 3.12.14, vier CPU-Kernen und 32 GiB Speicher. 232 Tests bestanden. pip check erfolgreich. FastMCP erkannte 18 Werkzeuge. test-tools prüfte Rechner und Datumsdifferenz. Der synthetische Lauf smoke01 löste zwei Rechenaufgaben und übersprang beide bei resume. Keine GAIA-Wertung. Ollama meldete keine Modelle und HTTP 404 für die Sprachfrage. Stockfish fehlte. Kein Live-Test mit Whisper, YouTube, Vision, Webrecherche oder GAIA-Kursdaten. Windows nicht ausgeführt.

## Prioritäten für die Fortsetzung

1. Mit einem vorhandenen Modell `python -m gaia_agent doctor` und `python -m gaia_agent ask "What is the capital of Iceland?" --trace` ausführen. Modellrouting, Kontextüberlauf und Quellenbezüge an öffentlichen Fragen prüfen. Bei hoher Belegung die Ereignisse `context_overflow` und bei tatsächlicher Kürzung `context_trim` kontrollieren.
2. Einen autorisierten, nach Split getrennten Datensatz und versionspassenden offiziellen Scorer anbinden. Vorher nur lokalen Exact Match berichten. Neue Kursläufe versuchen den Abruf fehlender Anhänge. Der Abruf wurde mit simulierten Antworten getestet, die Cloud erhielt HTTP 403 von der Kurs-API. Fingerprints, Quantisierung, CSV-Export, Verification Gain/Loss, Recovery Rate und kontrollierte V0–V9-Ablationen fehlen.
3. Belege in atomare Fakten mit Widerspruchsstatus überführen. Aktuell gibt es begrenzte Textausschnitte und lexikalische Auswahl. Hybridranking und paralleles Laden sind im alten Recherchepfad. Dynamische Budgeterweiterung, unabhängige Alternativlösung und vollständige rollenbasierte Modellverfügbarkeit fehlen.
4. OCR und Vision mit lokalen Modellen testen, Stockfish installieren und Schachvarianten gegenprüfen. Audio benötigt bereits gecachte Gewichte. Erweiterte Videoanalyse und vollständig isolierte Codeausführung fehlen. Vor Einsatz mit nicht vertrauenswürdigen Dateien harte Prozessgrenzen und zusätzliche Sicherheitstests ergänzen.
5. Tests mit `python -m pytest -q` und den synthetischen Beispielen wiederholen. Keine geheimen Daten in Logs oder Versionskontrolle übernehmen.
