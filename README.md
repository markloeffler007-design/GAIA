# GAIA-Agent

Python-Projekt für GAIA 2023 Validation. Ein lokaler CSV-Beispielpfad läuft ab Python 3.11 mit der Standardbibliothek. Für freie Fragen steuert ein konfigurierbares Chatmodell die Werkzeuge. Der Runner bewertet Agent und Direktmodell auf denselben Aufgaben.

## In einer Minute ausprobieren

Nach dem Klonen im Repository-Verzeichnis ausführen. Die JSON-Ausgabe enthält nur das Antwortfeld. Der Protokollpfad erscheint auf stderr.

```bash
python -m gaia_agent ask \
  'Welche zwei Städte hatten im Jahr 2023 den höchsten Gesamtumsatz? Gib sie absteigend nach Umsatz als kommagetrennte Liste aus.' \
  --attachment examples/umsatz.csv
python -m unittest discover -v
```

Der lokale Beispielpfad erkennt die angegebene Frageform mit variablem Jahr. Er filtert die CSV-Zeilen, summiert je Stadt mit Decimal und sortiert absteigend. Bei gleichen Summen entscheidet der Stadtname alphabetisch. Die Testdaten unterscheiden Zeilenreihenfolge, größte Einzelbuchung und größte Jahressumme. Tests ändern außerdem das Bezugsjahr und einen Buchungsbetrag. Freie Formulierungen gehen in den allgemeinen Agenten.

## Installation und Konfiguration

### Windows PowerShell

Im Repository-Verzeichnis ausführen. Die folgenden Befehle verwenden den Python-Interpreter der virtuellen Umgebung direkt.

```powershell
if (!(Test-Path .\.venv\Scripts\python.exe)) { python -m venv .venv }
.\.venv\Scripts\python.exe -m pip install '.[dataset,documents]'
if (!(Test-Path .\config.toml)) { Copy-Item .\config.example.toml .\config.toml }
```

Der synthetische Score lässt sich sofort ohne Schlüssel abrufen. Für jeden Lauf ein neues Ausgabeverzeichnis wählen.

```powershell
.\.venv\Scripts\python.exe -m tests.test_runner --out runs/demo-01
(Get-Content -Raw -Encoding UTF8 .\runs\demo-01\report.json | ConvertFrom-Json).agent.scores.all
```

Für die echte GAIA-Validierung nach Einrichtung der unten beschriebenen Zugänge:

```powershell
.\.venv\Scripts\python.exe -m gaia_agent --config config.toml validate --level 1 --limit 3 --out runs/gaia-01
```

Wer die Umgebung für die aktuelle PowerShell-Sitzung aktivieren möchte, verwendet `.\.venv\Scripts\Activate.ps1`. Danach genügt `python` als Befehlsname.

### Linux und macOS

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install '.[dataset,documents]'
cp config.example.toml config.toml
```

### Modellzugang

Setze `model` auf den tatsächlich verfügbaren Modellnamen. `key_env` nennt die Umgebungsvariable für die Bearer-Authentifizierung. Das Beispiel liest `OPENAI_API_KEY`. Für einen schlüssellosen lokalen Server setze `key_env = ""`.

| `model_api` | `endpoint` als Beispiel | Route und Ausgabelimit | Modellantwort |
| --- | --- | --- | --- |
| `"openai"` | `http://127.0.0.1:8000/v1` | `/v1/chat/completions`, `output_tokens` über `token_parameter` als `max_completion_tokens` oder `max_tokens` | `choices[0].message.content` enthält für den Agenten das im Prompt verlangte Aktions-JSON. Das Direktmodell liefert Klartext. |
| `"ollama"` | `http://127.0.0.1:11434` | `/api/chat`, `output_tokens` als `options.num_predict` | `message.content` enthält JSON nach dem Schema des Agenten oder ein Objekt mit `answer` für das Direktmodell. |

Für natives Ollama steuert `ollama_think = true` bzw. `false` den Thinking-Modus, sofern das Modell ihn unterstützt. Ohne diese Einstellung gilt der Modellstandard. Bestehende TOML-Dateien ohne `model_api` wählen wie bisher natives Ollama, wenn `ollama_think` gesetzt ist. In allen anderen bestehenden Dateien gilt OpenAI. Eine explizite API-Auswahl hat Vorrang. Mit `model_api = "openai"` wird `ollama_think` ignoriert.

Mit konfiguriertem Modell gehen beide Fragen über den allgemeinen Agentenpfad:

```bash
python -m gaia_agent --config config.toml ask 'Berechne (35 + 17) * 4. Gib ausschließlich die Zahl aus.'
python -m gaia_agent --config config.toml ask \
  'Welche zwei Städte führen 2023 nach aufsummiertem Umsatz? Gib beide Namen kommagetrennt aus.' \
  --attachment examples/umsatz.csv
```

### Websuche

Standardmäßig nutzt der Agent die öffentliche MediaWiki-Suche der englischen Wikipedia. Dafür brauchst du keinen API-Schlüssel. In einer vorhandenen Konfiguration kannst du `search_provider = "wikipedia"` setzen. Mit `wikipedia_language = "de"` wechselst du zur deutschsprachigen Wikipedia. Der Agent liest die gefundenen Artikel selbst und protokolliert die verwendeten Passagen. Für diesen Modus muss die Wikipedia-Domain in `source_domains` erlaubt sein. [MediaWiki-Suche](https://www.mediawiki.org/wiki/API:Search)

Für eine breitere, schlüssellose Websuche kannst du eine eigene SearXNG-Instanz verwenden. Setze `search_provider = "searxng"` und `searxng_url = "http://127.0.0.1:8080"` auf die Basisadresse deiner laufenden Instanz. Aktiviere in deren `settings.yml` unter `search.formats` den Eintrag `json`. SearXNG fragt seine konfigurierten Suchmaschinen über das Internet ab. Die SearXNG-Software selbst erhebt keine Gebühr pro Anfrage. [SearXNG-Installation](https://docs.searxng.org/admin/installation-docker.html) · [SearXNG-Such-API](https://docs.searxng.org/dev/search_api.html)

Optional bleibt Brave mit `search_provider = "brave"` und `BRAVE_API_KEY` verfügbar. Für einen Offline-Lauf setzt du `search_provider = "none"` und verwendest einen lokalen Datensatz-Snapshot. Die Fachdomains lassen sich vor einem Lauf in `source_domains` festlegen. Das Manifest protokolliert den Suchanbieter und ob Webwerkzeuge konfiguriert sind.

Text, CSV und Python-Arithmetik sind eingebaut. PDF, Bilder und XLSX verwenden das Extra `documents`. OCR benötigt zusätzlich die ausführbare Datei `tesseract` mit dem konfigurierten Sprachpaket. Für deutsche OCR z. B. `ocr_language = "deu+eng"` und beide Sprachpakete installieren.

Für semantische Bildfragen `pip install '.[vision]'` ausführen und `vision_dir` auf lokale BLIP-VQA-Gewichte samt Processor setzen. Für Sprache `pip install '.[audio]'` ausführen und `whisper_dir` auf ein lokales CTranslate2-Whisper-Modell setzen. Beide Werkzeuge laden ihre Gewichte aus dem konfigurierten Verzeichnis. Im `ask`-Protokoll und im Validierungsmanifest stehen unter `capabilities.unavailable` die bei der Startprüfung festgestellten fehlenden Module, Programme, Sprachpakete und Einstellungen. Remote-Zugang und tatsächliches Laden der optionalen Gewichte werden beim ersten Aufruf geprüft.

## Die drei CLI-Befehle

1. **Einzelfrage** mit optionalem `--attachment DATEI`. `--log` wählt einen neuen Protokollpfad. Ohne diese Option entsteht eine neue Datei unter `runs/`. Exitcode 0 bezeichnet eine beantwortete Frage, 1 eine ungelöste Frage, 2 einen Fehler beim Starten oder Schreiben.

   ```bash
   python -m gaia_agent --config config.toml ask 'Calculate (35 + 17) * 4.'
   ```

2. **Validierung** über den freigeschalteten Hugging-Face-Account mit leseberechtigtem `HF_TOKEN` bzw. bestehender Hub-Anmeldung. Der Download ist auf den offiziellen Validierungssplit beschränkt. Der Runner löst die Revision vor dem Download zum Commit auf. Mit `--revision COMMIT` lässt sie sich festsetzen.

   ```bash
   python -m gaia_agent --config config.toml validate --level 1 --limit 3 --out runs/gaia-01
   ```

   Für einen autorisierten lokalen Snapshot denselben Befehl um `--snapshot /pfad/zum/GAIA` ergänzen. Erwartet wird `2023/validation/metadata.jsonl` oder `metadata.parquet` unter diesem Wurzelverzeichnis. `file_path` ist relativ zur Repository-Wurzel, das ältere `file_name` relativ zum Split. `--id ID` und `--level N` sind wiederholbar. Ohne ID-Liste gilt die Reihenfolge der Metadaten. Das Limit greift nach der Auswahl. Jeder Lauf erhält ein neues Zielverzeichnis. [Offizielle Datensatzkarte](https://huggingface.co/datasets/gaia-benchmark/GAIA/blob/main/README.md)

3. **JSONL-Export** in eine neue Datei. Der Export vergleicht die tatsächlichen IDs mit dem Auswahlmanifest, prüft Duplikate, fehlende und zusätzliche IDs und schreibt in Auswahlreihenfolge. Jede Zeile enthält genau `task_id` und `model_answer`. Für den Direktlauf `--mode direct` ergänzen.

   ```bash
   python -m gaia_agent export --run runs/gaia-01 --out runs/gaia-01/submission.jsonl
   ```

Ein vollständiger synthetischer Vergleichslauf mit lokalem HTTP-Testserver lässt sich ohne Schlüssel reproduzieren.

```bash
python -m tests.test_runner --out runs/synthetic-01
python -m gaia_agent export --run runs/synthetic-01 --out runs/synthetic-01/submission.jsonl
```

## Was der Agent prüft

Der tatsächlich geladene [Agentenprompt](gaia_agent/agent_prompt.txt) verlangt eine kurze Beschreibung von Ziel, vorliegenden Angaben und nächstem Informationsbedarf. Der Solver erhält die Frage, die Endung und die Bytes des zugehörigen Anhangs. Der Elternprozess verwaltet IDs, Auswahl und Referenzen. Annotator-Metadaten werden verworfen. Modell und Werkzeuge bekommen weder Datensatzpfade noch Zugriff auf andere Anhänge. Der Rechner interpretiert begrenzte numerische Python-Ausdrücke ohne Dateizugriff. Ein Test vertauscht die Referenz einer lösbaren Aufgabe und prüft sowohl die übertragenen Nachrichten als auch die resultierende Bewertung.

Werkzeugergebnisse sind als Quellenmaterial gekennzeichnet. Die Laufzeit begrenzt die verfügbaren Operationen. Die Recherche beginnt beim Anhang. Der Webabruf akzeptiert ausschließlich Treffer der Sachsuche auf freigegebenen Domains und prüft auch Weiterleitungen. Benchmark-Repositories und erkennbare Antwortsammlungen werden herausgefiltert. Für verwendete Webbelege prüft der Solver eine wörtliche Passage im abgerufenen Inhalt. Die Filter beruhen auf Domains und Erkennungsregeln, die fachliche Relevanz beurteilt das Modell.

PDF-Belege enthalten die Seitennummer, Tabellenbelege Blatt und Spalten, Audiobelege Zeitmarken. Eine PDF-Seite ohne Textschicht löst bei verfügbarem Tesseract OCR aus. Das Bildwerkzeug liefert auch ohne VQA-Modell Abmessungen, Farbverteilung und Pixelwerte. Das Modell prüft Bezugsjahr, Entität, Einheit, Rundung, Reihenfolge, Trennzeichen und Sprache. Die Laufzeit prüft Belegverweise, Listenformat, numerische Rechenbelege und bei Städteranglisten die Reihenfolge. Inhaltliche Fehler bleiben über die lokalen Spuren überprüfbar.

Bei Tabellen kann `table` mit `where` nach exakten Spaltenwerten filtern. `aggregate` zählt mit `operation="count"` alle passenden Datenzeilen oder summiert mit `operation="sum"` die angegebene `column`. Beide Operationen lesen alle passenden Zeilen unabhängig von der Größe einer vorherigen Vorschau. Die Spur enthält Filter, Ergebnis und die Beleg-ID.

Bei CSV und TSV erhält das Modell die tatsächlichen Spaltennamen bereits im ersten Aufruf. Bei eindeutig erkannten Abfragen nach einer einzelnen Stadt in einem Jahr oder nach der Anzahl ihrer Buchungen bindet GAIA den Werkzeugaufruf an die aus der Frage gelesenen Filter. Eine Abfrage nach der einzigen Zeile verlangt genau einen Treffer.

## Auswertung und Protokolle

Der Direktlauf verwendet denselben konfigurierten Endpunkt und Modellnamen. Er macht pro lesbarer Aufgabe einen einzelnen Modellaufruf ohne Werkzeuge. Textanhänge werden roh übergeben. Bei Binärformaten erhält der reine Text-Direktaufruf nur den Dateityp. Bei einem fehlenden Pflichtanhang zählen beide Arme die Aufgabe als ungelöst. [Direktprompt](gaia_agent/baseline_prompt.txt)

| Datei im Laufverzeichnis | Inhalt |
| --- | --- |
| `manifest.json` | Modell und Einstellungen, Startzeit, Revision, Metadaten-Hash, ausgewählte IDs, verfügbare Werkzeuge |
| `agent.jsonl`, `direct.jsonl` | Frage, Antwort oder leeres Feld, Status, Fehlergrund, Bewertung, Anhang-Hash, Zeit und Verbrauch je Aufgabe |
| `agent-trace.jsonl`, `direct-trace.jsonl` | Frage, geordnete Ereignisse und endgültiges Bewertungsergebnis je Aufgabe |
| `report.json` | Korrekt/gesamt, unbeantwortete Aufgaben, Fehlerklassen je Stufe und insgesamt, Laufzeit und Tokenverbrauch |

Im Agentenprotokoll stehen Schritt, vorgeschlagene Aktion, Werkzeuge, Quellenpassagen, vorläufige Antworten und Prüfergebnisse. Soweit das Modell sie liefert, stehen bei `decision` auch `decision_summary` und `revision_summary`. Nach einem abgelehnten Schritt zeigt `after_rejection_of_step` den Bezug zur Fehlermeldung. Das `ask`-Protokoll enthält ebenfalls die Frage. Der Direktlauf protokolliert seinen Antwortkandidaten. Der Einreichungsexport enthält weiterhin nur `task_id` und `model_answer`.

Für strukturierte Agenten- und Direktantworten über natives Ollama verwendet der Client standardmäßig `ollama_repeat_penalty = 1.1`. Das senkt die Neigung zu wiederholten Tokens. Der Parameter steht im Manifest und lässt sich in der TOML setzen.

Für von Ollama separat gelieferten Denktext kannst du bei einem lokalen nativen Endpunkt `trace_ollama_thinking = true` setzen. Der Text erscheint dann als `ollama_thinking` in der lokalen Spur, sofern der Server ihn zurückgibt. Standardmäßig ist diese Aufzeichnung deaktiviert. Fragen, Modelltexte und Quellenauszüge gehören nur in lokale Auswertungsdateien.

Die Bewertung folgt dem offiziellen GAIA-Scorer. Tests prüfen Zahlen, Reihenfolge und Länge von Listen, unterschiedliche Satzzeichenregeln für Listen und Einzeltexte sowie Großschreibung und Leerraum. Nur beantwortete Aufgaben können einen Punkt erhalten. Timeouts, Budgetabbrüche und Werkzeugfehler bleiben im Nenner. Bei falschen Antworten sind `facts_suspected` und `calculation_suspected` Diagnosehypothesen. Die Spur erlaubt die manuelle Prüfung. [Referenzimplementierung](https://huggingface.co/spaces/gaia-benchmark/leaderboard/blob/b28021f2f91627cdfcac37ff0b2f0d46f7cf4ad7/scorer.py)

Mit `seconds = 0` in der TOML-Konfiguration laufen Agent und Direktmodell ohne Aufgabenzeitlimit. Modellanfragen haben dann ebenfalls keine clientseitige Zeitgrenze. Webabrufe behalten ihre eigene Netzwerkfrist. Positive Sekundenwerte begrenzen wie bisher die Laufzeit.

Schritt-, Zeit- und Tokengrenzen gelten je Aufgabe und Vergleichsarm. Wenn genau der letzte reguläre Agentenschritt eine erfolgreiche Berechnung liefert, folgt eine einzelne Abschlussrunde ohne Werkzeuge. Für diese Runde gelten dieselben Zeit- und Tokenlimits. Der Elternprozess kann einen hängenden Worker beenden. Vor einem Modellaufruf reserviert der Client Eingabebudget anhand der UTF-8-Länge samt Nachrichtenaufschlag sowie das volle Ausgabelimit. Gemeldete Token ersetzen die Reservierung. Fehlende Tokenangaben erscheinen als `calls_without_usage`. In bestehenden Konfigurationen werden die früheren Dollar- und Tarifwerte beim Laden ignoriert.

## Den Score ablesen

Für einen schnellen Funktionstest ohne Zugangsdaten:

```bash
python -m tests.test_runner --out runs/score-demo
python -m json.tool runs/score-demo/report.json
```

Der lokale Testserver gibt festgelegte Modellantworten zurück. Im synthetischen Test ergibt sich für den Agenten 3/4 und für den Direktaufruf 1/4. Die Aufgabe mit fehlendem Anhang zählt bei beiden mit. Für eine GAIA-Messung mit einem echten Modell den oben dokumentierten Befehl `validate` verwenden. Zum Auswerten aller Validierungsaufgaben `--level` und `--limit` weglassen. Der offizielle verdeckte Testsplit hat private Referenzantworten. Eine lokale Messung mit Referenzen verwendet daher den Validierungssplit.

In `report.json` unter `agent → scores → all` stehen `correct` und `total`. Die Trefferquote in Prozent beträgt `100 × correct / total`. Die Schlüssel `1`, `2` und `3` enthalten die jeweiligen ausgewählten Schwierigkeitsstufen. Unter `direct → scores` steht der Vergleichswert des Direktaufrufs. Einen wiederholten Lauf in einem neuen Ausgabeverzeichnis starten.
