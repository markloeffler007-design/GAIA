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

## Vergleich nach Lauf 11

Lauf 11 (a7fcb97) ist die Ausgangsbasis. Unter `runs\` den Ordner von Lauf 11 als `lauf11` ablegen (results.jsonl und events.jsonl reichen; `report` ergänzt die Diagnosen alter Läufe aus den Ereignissen). Zuerst Ressourcen prüfen: Ein fehlendes Video ist ein Infrastrukturfehler, kein Modellfehler.

```powershell
cd C:\GAIA
git pull
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m gaia_agent doctor
python -m gaia_agent doctor --dataset .\gaia20.json --strict
python -m gaia_agent test-tools
python -m pytest -q
python -m gaia_agent test-tools --web

$textModel = "qwen3:4b"
foreach ($role in "MODEL","PLAN_MODEL","REASONING_MODEL","REVIEW_MODEL","RESEARCH_MODEL","EXTRACTION_MODEL","ANALYZER_MODEL") {
  Set-Item -Path "Env:$role" -Value $textModel }
$env:VISION_MODEL = "qwen2.5vl:3b"
python -m gaia_agent test-tools --llm --model qwen3:4b

# Video nur bei eigener Entscheidung laden lassen (yt-dlp, höchstens 720p/150 MB), sonst MP4 unter gaia-files ablegen
$env:GAIA_VIDEO_DOWNLOAD = "1"
python -m gaia_agent doctor --dataset .\gaia20.json --strict

python -m gaia_agent benchmark --dataset .\gaia20.json --mode auto --jobs 1 --run-id lauf12
python -m gaia_agent report --run-id lauf12 --baseline lauf11
python -m gaia_agent diagnose --run-id lauf12
# nur mit autorisierter lokaler Referenzdatei: richtige und falsche Antworten getrennt
python -m gaia_agent report --run-id lauf12 --baseline lauf11 --gold ..\private\gaia20-gold.json
python scripts\recheck_run.py runs\lauf12\events.jsonl runs\lauf12\results.jsonl
```

`report` zeigt jetzt Antwortquote (`answer_rate`), unbeantwortete Aufgaben, technische Fehler (`technical_failures`: fehlende Ressourcen, Infrastruktur, Quellenzugriff, Timeout) getrennt von inhaltlichen Fehlerklassen (`failure_classes`), Werkzeugerfolg je Werkzeug, Fehler je Domain, Zeit je Phase und Modellschema, Reparaturen sowie Modellkonfiguration und Git-Commit. Richtige und falsche Antworten (`correct`, `wrong_answers`) nur mit `--gold`. Die 16 Fehlerklassen stehen in `gaia_agent/failures.py`.

## Vergleich nach Lauf 14

Lauf 14 (afa51d5) ist die Vergleichsbasis. Der Ordner `lauf14` liegt unter `runs\`. Modelle und Limits bleiben unverändert. Das in Lauf 14 geladene Video hat die niedrige Auflösung und wird sonst wiederverwendet: vorher einmal löschen (Ordner aus `GAIA_DATA`, Standard `gaia-files`).

```powershell
cd C:\GAIA
git pull
.\.venv\Scripts\Activate.ps1
python -m pytest -q
Remove-Item .\gaia-files\*.mp4 -ErrorAction SilentlyContinue   # Videos werden in 720p neu geladen
$env:GAIA_VIDEO_DOWNLOAD = "1"
python -m gaia_agent doctor --dataset .\gaia20.json --strict
python -m gaia_agent benchmark --dataset .\gaia20.json --mode auto --jobs 1 --run-id lauf15
python -m gaia_agent report --run-id lauf15 --baseline lauf14
python -m gaia_agent diagnose --run-id lauf15
```

## Vergleich nach Lauf 12

Lauf 12 (3e28cc0) ist die Vergleichsbasis, Lauf 11 die Regressionskontrolle. Unter `runs\` die Ordner `lauf12` und `lauf11` ablegen. Modelle und Limits bleiben unverändert.

```powershell
cd C:\GAIA
git pull
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
python -m gaia_agent doctor --dataset .\gaia20.json --strict
python -m gaia_agent test-tools
python -m gaia_agent test-tools --web
python -m gaia_agent test-tools --llm --model qwen3:4b
$env:GAIA_VIDEO_DOWNLOAD = "1"   # nur bei eigener Entscheidung
python -m gaia_agent benchmark --dataset .\gaia20.json --mode auto --jobs 1 --run-id lauf13
python -m gaia_agent report --run-id lauf13 --baseline lauf12
python -m gaia_agent report --run-id lauf13 --baseline lauf11
python -m gaia_agent diagnose --run-id lauf13
python scripts\recheck_run.py runs\lauf13\events.jsonl runs\lauf13\results.jsonl
```

Bei einem Videofehler steht die Ursache im Ereignis `video_error`/`video_unavailable` (`cause`, `attempts`). `answer_format` zeigt, wann aus einer geprüften vollen Identität nur der verlangte Namensteil ausgegeben wurde; `compose_skipped`, wann ohne neue Belege kein weiterer Antwortentwurf angefordert wurde.

## Vergleich nach Lauf 10

Erst alter und neuer Code mit denselben 20 Aufgaben, Dateien, Werkzeugdaten, Budgets und Modellen, dann Live-Recherche getrennt. Jede Gruppe bekommt eine neue Run-ID; Lauf 10 bleibt der historische Vergleich. `LAUF10` durch den Ordnernamen des Laufs 10 unter `runs\` ersetzen. Die Quellenhistorie ist für den A/B-Vergleich aus, damit beide Seiten denselben Zustand haben.

```powershell
cd C:\GAIA
git pull
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m gaia_agent doctor
python -m gaia_agent test-tools
python -m pytest -q
python -m gaia_agent test-tools --web
if (-not (Test-Path .\gaia20.json)) { python -m gaia_agent export-tasks --run-id LAUF10 --out .\gaia20.json }
git worktree add ..\GAIA-606bed3 606bed3f06a31a200a71672f4dc0718c07918dfa

$textModel = "qwen3:4b"
foreach ($role in "MODEL","PLAN_MODEL","REASONING_MODEL","REVIEW_MODEL","RESEARCH_MODEL","EXTRACTION_MODEL","ANALYZER_MODEL") {
  Set-Item -Path "Env:$role" -Value $textModel }
$env:VISION_MODEL = "qwen2.5vl:3b"
$env:GAIA_SOURCE_HISTORY = "off"
Remove-Item Env:GAIA_PLANNED_STEPS, Env:GAIA_DIRECT_STEPS, Env:GAIA_DEEP_STEPS -ErrorAction SilentlyContinue

# 1) alter Code (606bed3), live, alle Werkzeugergebnisse aufzeichnen
python scripts\tool_tape.py --mode record --tape gaia-tapes\l11.jsonl --repo ..\GAIA-606bed3 -- benchmark --dataset .\gaia20.json --mode auto --jobs 1 --run-id l11-alt-4b
# 2) neuer Code auf denselben Werkzeugdaten; neue Aufrufe gehen live und werden ergänzt
python scripts\tool_tape.py --mode replay-record --tape gaia-tapes\l11.jsonl -- benchmark --dataset .\gaia20.json --mode auto --jobs 1 --run-id l11-neu-4b
python -m gaia_agent report --run-id l11-neu-4b --baseline l11-alt-4b
python -m gaia_agent report --run-id l11-neu-4b --baseline LAUF10
python -m gaia_agent diagnose --run-id l11-neu-4b

# 3) Live-Recherche getrennt, mit eigener Quellenhistorie
$env:GAIA_SOURCE_HISTORY = ".gaia-cache\history-l11-live.sqlite"
python -m gaia_agent benchmark --dataset .\gaia20.json --mode auto --jobs 1 --run-id l11-live-4b
python -m gaia_agent report --run-id l11-live-4b --baseline LAUF10

# 4) optional gemischt: 8b für Planung, Recherche, Analyse, Schlussfolgerung und Prüfung, 4b für Extraktion
foreach ($role in "MODEL","PLAN_MODEL","REASONING_MODEL","REVIEW_MODEL","RESEARCH_MODEL","ANALYZER_MODEL") {
  Set-Item -Path "Env:$role" -Value "qwen3:8b" }
$env:EXTRACTION_MODEL = "qwen3:4b"
$env:GAIA_SOURCE_HISTORY = "off"
python -m gaia_agent doctor
python scripts\tool_tape.py --mode replay-record --tape gaia-tapes\l11.jsonl -- benchmark --dataset .\gaia20.json --mode auto --jobs 1 --run-id l11-mix
python -m gaia_agent report --run-id l11-mix --baseline l11-neu-4b
```

`report` trennt Freigaben (`released`), leere Antworten, späte Freigaben (`late_accepts`), Zeit gesamt und in offenen Aufgaben (`open_seconds`), Modellaufrufe, Token und Werkzeugaufrufe; `diagnose` zählt Ausgabelimits (`output_limit`) getrennt von Kontextüberläufen und Serverfehlern und listet Reparaturen (`repairs`). Fehlfreigaben und einen lokalen Exact-Match nur mit autorisierter Referenzdatei (`--gold`). Das Werkzeugband zeigt am Ende Treffer, Fehlzugriffe und Live-Aufrufe; viele Live-Aufrufe im Schritt 2 bedeuten, dass der neue Code andere Quellen geöffnet hat. Die Standardkonfiguration erst nach nachgewiesenem Vorteil ändern.

`python scripts\recheck_run.py runs\LAUF10\events.jsonl runs\LAUF10\results.jsonl` prüft die aufgezeichneten Belege eines Laufs mit dem aktuellen Code (nur Status, keine Antworten). Mit `$env:PYTHONPATH = "..\GAIA-606bed3"` läuft dieselbe Prüfung mit dem alten Stand.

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
