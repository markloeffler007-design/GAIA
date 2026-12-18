# Reproduktion

PowerShell im Projektordner nach Installation laut README. Jede Kennung ist einmalig. Ergebnisse liegen in runs unter der jeweiligen Kennung.

~~~powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m gaia_agent benchmark --dataset examples/smoke.json --split synthetic --level 1 --run-id demo
& $py -m gaia_agent resume --run-id demo
& $py -m gaia_agent diagnose --run-id demo
& $py -m gaia_agent evaluate --run-id demo --gold examples/smoke-gold.json
& $py -m gaia_agent benchmark --dataset examples/smoke.json --split synthetic --run-id demo2 --mode planned
& $py -m gaia_agent compare --runs demo demo2
& $py -m gaia_agent benchmark --start 0 --limit 5 --run-id course5
& $py -m gaia_agent benchmark --task-id TASK_ID --run-id single
& $py -m gaia_agent benchmark --dataset gaia-files/questions.json --split validation --level 1 --limit 5 --run-id level1
& $py -m gaia_agent benchmark --dataset gaia-files/questions.json --split validation --jobs 1 --run-id full
& $py -m gaia_agent resume --run-id full
& $py -m gaia_agent evaluate --run-id full --gold ..\private\answers.json
~~~

Ohne dataset kommt die Aufgabenliste von der Kurs-API. TASK_ID ersetzen. Für lokale Daten ein JSON-Array mit task_id, Question oder question, optional Level und file_name verwenden. Anhänge unter GAIA_DATA bereitlegen. Level-Filter benötigen Metadaten. Nach der Filterung gelten nullbasierter start, exklusives end und limit. jobs erlaubt 1 bis 8 parallele Aufgaben. Für einen kontrollierten Vergleich bei 1 bleiben. Referenzen außerhalb des Datenordners halten. Einen unabhängigen Split vorab abtrennen und erst nach Festlegung der Parameter auswerten.

config.json hält erlaubte Aufgabenfelder, Split, Python, Modelle und Modus fest. events.jsonl enthält die Traces, results.jsonl alle Versuche. resume wiederholt nur fehlgeschlagene oder unterbrochene Aufgaben mit identischen Modellnamen. metrics.json und summary.md beziehen Laufzeiten auf den letzten Versuch, Zähler auf alle Versuche. Nur evaluate mit gold liest das separate JSON-Objekt aus ID und Referenz. Die lokale Wertung vergleicht getrimmte Zeichenketten exakt. Fehler zählen als falsch. Pass@1 nutzt den ersten Versuch. Ohne Gold werden keine Scores berechnet. Nach resume erneut auswerten. compare zeigt gespeicherte Metriken nebeneinander. Keine offizielle GAIA-Wertung, keine automatische Einreichung.

## Suche vor dem Lauf prüfen

`python -m gaia_agent test-tools` prüft lokal den Rechner und die Datumsdifferenz.
`python -m gaia_agent test-tools --web` sucht zusätzlich über MCP nach „Berlin Germany“.
Bei Erfolg zeigt der Befehl Anbieter, Trefferzahl und mögliche Fehler einzelner Anbieter.
Ohne nutzbare Treffer endet er mit einem Fehlercode. Der Test benötigt kein Ollama.
Eine erfolgreiche Suche belegt die Erreichbarkeit zum Testzeitpunkt. Für weitere Suchanfragen kann das Ergebnis abweichen.

Jede Suchanfrage hat insgesamt 15 Sekunden für Anbieter und ergänzende Seitenauszüge.
Alle Anbieter starten gleichzeitig, damit sich ihre Zeitlimits nicht addieren. Je Anbieter stehen maximal vier Sekunden zur Verfügung. Nur wenn alle verfügbaren Anbieter
ohne Fehler leere Listen liefern, folgt innerhalb des Zeitlimits ein zweiter Durchgang.
DDGS (Paket `ddgs`, jetzt in requirements.txt) fragt mehrere Suchmaschinen ab und erhält neun Sekunden.
Antwortet ein Anbieter mit HTTP 202, 403, 429 oder Timeout, wird er für 300 Sekunden übersprungen.
Die Fehlermeldung nennt ihn dann als „pausiert“. `$env:GAIA_PROVIDER_COOLDOWN = "0"` schaltet die Pause ab.

## Kursanhänge und Diagnose

Für Datensatz-Downloads sind Weiterleitungen nur per HTTPS auf huggingface.co und Subdomains von hf.co oder huggingface.co erlaubt. Das Token erhält weiterhin nur huggingface.co.

Fehlt ein erforderlicher Anhang, protokolliert der Runner `attachment_error` und geht ohne Modellaufruf oder Websuche zur nächsten Aufgabe über. Nach der Korrektur lässt sich der Lauf mit `resume` fortsetzen.

Neue Aufrufe ohne `--dataset` speichern `course_files=true`. Der Runner verwendet zuerst Dateien aus dem dedizierten Ordner GAIA_DATA (Standard gaia-files). Fehlende Anhänge lädt er über die öffentliche Kurs-API ohne Weiterleitungen. Er akzeptiert nur unterstützte Dateitypen bis 25 MB. Lokale Datensätze sowie alte Läufe ohne course_files bleiben beim lokalen Dateizugriff.

Bei HTTP 404 der Kurs-API versucht der Runner mit vorhandenem `HF_TOKEN` oder einer Anmeldung über `hf auth login`, den gleichnamigen Anhang aus dem [GAIA-Datensatz](https://huggingface.co/datasets/gaia-benchmark/GAIA) zu laden. Dafür ist Leseberechtigung für den Datensatz erforderlich. Nur huggingface.co erhält das Token. Für Downloads sind HTTPS-Weiterleitungen auf ausgewählte Hugging-Face-Hosts erlaubt. Alternativ die Datei aus einer autorisierten Quelle unter dem angezeigten Originalnamen in GAIA_DATA ablegen. Mit `resume` lassen sich fehlgeschlagene Aufgaben erneut ausführen.

Für visuelle Artenzählungen eine erlaubte MP4 unter `GAIA_DATA/VIDEO_ID.mp4` bereitlegen. In `gaia_agent` ist der automatische Videoabruf standardmäßig ausgeschaltet. Einstellungen und Grenzen der Stichprobe stehen in [TOOLS.md](TOOLS.md).

`python -m gaia_agent diagnose --run-id demo` liest vorhandene Ergebnisse und Ereignisse ohne Modellaufrufe und ohne Antworten auszugeben. Die Anzeige enthält nur den letzten Versuch je Aufgabe. Bei älteren Protokollen prüft sie abgelehnte Rechenausdrücke erneut mit dem lokalen Parser. Fehlende Ereignisse lassen sich nicht rekonstruieren. Neue Läufe melden Start und Ende jeder Aufgabe auf stderr. Das Ende wegen Schrittlimit oder Stillstand ist als stop-Ereignis erkennbar. Ein fehlgeschlagener Werkzeugaufruf kann durch Neuplanung korrigiert werden.

## Vergleich nach Lauf 4

Jeder Vergleich bekommt eine neue Run-ID, denn `resume` überspringt frühere `ok`-Aufgaben und mischt alte Erfolge mit neuen Versuchen. Modelle (`qwen3:8b` für Text, `qwen2.5vl:3b` für Vision), Aufgaben-IDs, Anhänge, Modus und Budgets bleiben gleich.

```powershell
python -m gaia_agent benchmark --start 0 --limit 20 --run-id lauf5
python -m gaia_agent report --run-id lauf5 --baseline lauf4
python -m gaia_agent report --run-id lauf5 --baseline lauf4 --gold referenzen.json
```

`report` schreibt `report.json` mit Status, Antwort, Antwortänderung gegenüber der Ausgangsversion, Entwurf, Zeit, Modellaufrufen, Tokens, Werkzeugfehlern und Wiederholungen je Aufgabe. Mit einer autorisierten Referenzdatei zählt es richtige Freigaben, falsche Freigaben, abgelehnte richtige Entwürfe, leere Antworten und den Anteil korrekter Antworten an allen Freigaben, per lokalem Exact Match. Das ist keine offizielle Accuracy. Ohne Referenz bleibt die Bewertung `unknown`. Referenzdateien gehören nicht ins Repository.

## Vergleich nach Lauf 5

Neue Run-ID, gleiche 20 Aufgaben, Anhänge, Modelle, Modus und Budgets. `config.json` enthält jetzt `metadata`: Commit, ob der Arbeitsstand verändert war, Modell-Digests aus Ollama, `num_ctx`, `num_predict` und die gesetzten Lauf-Variablen. `report` übernimmt diese Angaben und stellt je Aufgabe Status, Zeit, Modellaufrufe und Tokens neben die Werte der Ausgangs-Run-ID.

```powershell
git pull
python -m pytest -q
python -m gaia_agent doctor
python -m gaia_agent benchmark --start 0 --limit 20 --run-id lauf6
python -m gaia_agent report --run-id lauf6 --baseline lauf5
```

## Vergleich nach Lauf 8

Dieselben 20 Aufgaben als lokale Liste ohne Lösungen. Ein bloßes `--limit 20` garantiert keine identische Stichprobe. Die Liste lässt sich aus einem vorhandenen Lauf rekonstruieren (`config.json` oder Start-Ereignisse); die Datei bleibt außerhalb von Git und wird nie überschrieben. Bei `--dataset` müssen alle Anhänge vorher in GAIA_DATA liegen.

```powershell
git pull
python -m pytest -q
python -m gaia_agent doctor
python -m gaia_agent test-tools
python -m gaia_agent test-tools --web
python -m gaia_agent export-tasks --run-id lauf8 --out .\gaia20.json
```

Je Vergleichsgruppe alle sechs Textrollen explizit setzen und eine neue Run-ID verwenden, zuerst `qwen3:4b`, danach derselbe Stand mit `qwen3:8b`:

```powershell
$textModel = "qwen3:4b"
$env:MODEL = $textModel
$env:PLAN_MODEL = $textModel
$env:REASONING_MODEL = $textModel
$env:REVIEW_MODEL = $textModel
$env:RESEARCH_MODEL = $textModel
$env:EXTRACTION_MODEL = $textModel
$env:ANALYZER_MODEL = $textModel
$env:VISION_MODEL = "qwen2.5vl:3b"
$run = "vergleich-" + $textModel.Replace(":", "-") + "-" + (Get-Date -Format "yyyyMMdd-HHmmss")
python -m gaia_agent doctor
python -m gaia_agent benchmark --dataset .\gaia20.json --mode auto --jobs 1 --run-id $run
python -m gaia_agent diagnose --run-id $run
python -m gaia_agent evaluate --run-id $run
python -m gaia_agent report --run-id $run --baseline lauf8
```

`--baseline` nur mit einer tatsächlich vorhandenen Run-ID. Mit einer autorisierten lokalen Referenzdatei zusätzlich `evaluate` und `report` mit `--gold`. `diagnose` zeigt je Aufgabe jetzt auch Modellaufrufe, Token, Modellfehler nach Art (`model_errors`, jede Ursache einmal) und die letzten Strategiewechsel mit Grund.

## Vergleich nach Lauf 7

```powershell
git pull
python -m pytest -q
python -m gaia_agent benchmark --start 0 --limit 20 --run-id lauf8
python -m gaia_agent report --run-id lauf8 --baseline lauf7
```

## Vergleich nach Lauf 6

```powershell
git pull
python -m pytest -q
python -m gaia_agent benchmark --start 0 --limit 20 --run-id lauf7
python -m gaia_agent report --run-id lauf7 --baseline lauf6
```

Planer-, Prüfer- und Modelländerungen getrennt vergleichen: zuerst dieser Lauf mit unveränderten Modellen, Modellwechsel nur in einem eigenen Lauf. Die adaptive Videoauswertung (`GAIA_VIDEO_ADAPTIVE=1`) ebenfalls nur in einem eigenen Lauf gegen denselben Stand testen.
