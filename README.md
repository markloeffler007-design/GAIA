---
title: GAIA Webagent
sdk: static
app_file: index.html
---

# GAIA mit lokalem Ollama
## Neuer Einstieg über gaia_agent

Im Projektordner unter Windows mit Python 3.12 und PowerShell ausführen.

~~~powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -e ".[gaia,captions]" -r requirements-test.txt
& $py -m pip check
New-Item -ItemType Directory -Force gaia-files
. .\examples\small.ps1
& $py -m gaia_agent doctor
& $py -m gaia_agent models
& $py -m gaia_agent tools
& $py -m gaia_agent test-tools
& $py -m gaia_agent ask "17*23"
& $py -m pytest -q tests/test_autonomous.py
& $py -m pytest -q
~~~

Für freie Fragen Ollama lokal starten (bei fehlendem Dienst in einem separaten Terminal mit `ollama serve`). Mit `ollama list` ein bereits installiertes Modell auswählen. Das kleine Profil erwartet qwen3:4b. Downloads nur bei eigener Entscheidung. Für das größere Profil in einer frischen Shell `. .\examples\large.ps1` verwenden. Eingaben für --file liegen unter gaia-files.

~~~powershell
& $py -m gaia_agent ask "What is the capital of Iceland?" --mode planned --trace
& $py -m gaia_agent ask "Summarize this document" --file example.pdf
& $py -m pytest -q tests/test_autonomous.py::test_recovery
~~~

### Ressourcen und Werkzeuge prüfen (seit Lauf 11)

~~~powershell
& $py -m gaia_agent doctor --dataset .\gaia20.json            # vollständige Ressourcenprüfung
& $py -m gaia_agent doctor --dataset .\gaia20.json --strict   # Exitcode 1 bei fehlenden Ressourcen
& $py -m gaia_agent doctor --dataset .\gaia20.json --no-probe # ohne Testbild an das Bildmodell
& $py -m gaia_agent test-tools                                 # Werkzeuge und Argumentprüfung offline
& $py -m gaia_agent test-tools --llm                           # Werkzeugauswahl mit dem lokalen Modell
& $py -m gaia_agent test-tools --llm --model qwen3:4b
& $py -m gaia_agent test-tools --llm --web                     # zusätzlich Such- und Seitenaufrufe live
~~~

`doctor --dataset` prüft Ollama (Erreichbarkeit, installierte Modelle je Rolle, Bildfähigkeit und einen echten Bildtest), lokale Anhänge, Videos (ffprobe und Dekodierprobe), FFmpeg/FFprobe, Tesseract, Stockfish, Python-Pakete, Download-Einstellungen und Schreibrechte. Jede Meldung trägt eine Fehlerklasse: `MISSING_RESOURCE` (Datei, Modell, Paket fehlt), `INFRASTRUCTURE_ERROR` (Dienst nicht erreichbar, Ordner nicht beschreibbar) oder `MODEL_REASONING_ERROR` (Bildmodell antwortet falsch). Mit `$env:GAIA_VIDEO_DOWNLOAD = "1"` lädt der Agent erlaubte Videos (yt-dlp, höchstens 720p und 150 MB) nach `GAIA_DATA`, prüft sie und verwendet nur vollständig dekodierbare Dateien. Ein Timeout, ein Verbindungsabbruch oder HTTP 5xx wird genau einmal wiederholt; Zugriffssperren, DNS-Fehler und defekte Dateien nicht. Die Fehlermeldung nennt die Ursache (`cause`) vollständig, ohne Farbcodes und signierte URL-Parameter. Ohne diese Einstellung wird kein Video geladen.

`test-tools --llm` beendet sich mit Exitcode 2, wenn Ollama oder das Modell fehlt (Infrastruktur), und mit 1, wenn das Modell ein Werkzeug falsch wählt oder falsche Argumente liefert (Modellfehler). Die Fehlerklasse steht je Fall in der Ausgabe.

[Architektur und Variablen](ARCHITECTURE.md) · [Werkzeuge](TOOLS.md) · [Benchmark](BENCHMARK.md) · [Stand und Grenzen](PROJECT_STATUS.md)

Die folgenden Abschnitte beschreiben den bisherigen Webagenten mit eigenem Modellrouting und eigenen Downloadregeln.


Der Wettbewerb läuft auf deinem Rechner. Der öffentliche statische Space zeigt den Quellcode zur Überprüfung. Der normale Webagent bleibt verfügbar, siehe Webagent.md.

## Windows mit PowerShell

ZIP in einen neuen Ordner entpacken und im Ordner mit pyproject.toml starten. Ollama muss lokal laufen.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install ".[gaia]"
ollama pull qwen3:4b
ollama pull qwen3:14b
ollama pull embeddinggemma
ollama pull qwen2.5vl:3b
.\.venv\Scripts\python.exe -m webagent.gaia run --limit 1
.\.venv\Scripts\python.exe -m webagent.gaia run
~~~

Bereits vorhandene Modelle kannst du weiterverwenden. Vor dem Start lassen sich MODEL und VISION_MODEL über PowerShell setzen, etwa mit $env:MODEL = "qwen3:8b". Beim ersten MP3 lädt faster-whisper das Modell base.en herunter. WHISPER_MODEL überschreibt die Auswahl. Text und Bilder verarbeitet Ollama lokal. Suchanfragen gehen an externe Dienste.

## Version 2.0 – hybride Recherche

Für Textfragen verwendet der GAIA-Befehl standardmäßig LangGraph.
Anhangs- und YouTube-Aufgaben behalten die bisherige Verarbeitung, einschließlich
der CPU-Option für Bilder. Die Verarbeitung einer öffentlichen Frage mit
`python -m webagent.workflow` funktioniert auch ohne Kurszugang.

~~~powershell
python scripts/check_embeddings.py
python -m webagent.workflow "What is the capital of Iceland?" --steps 6 --trace
python -m webagent.gaia run --engine hybrid --limit 20 --steps 10 --out gaia-runs-200
python -m webagent.gaia run --engine legacy --limit 20 --steps 10 --out gaia-runs-legacy
~~~

Verwende getrennte Ausgabeordner oder `--redo`. Gespeicherte Antworten
werden sonst auch nach einem Wechsel der Engine übersprungen.
Die Option `--evidence-from` für spezielle Extraktionsregeln gilt nur
im bisherigen Ablauf. Hybrid wertet neue Quellen aus.

| Variable | Standard | Verwendung |
|---|---|---|
| PLAN_MODEL | qwen3:14b | Teilfragen, Suchvarianten und Antwort |
| MODEL | qwen3:4b | Sortierung der Treffer und bisherige Textaufgaben |
| REVIEW_MODEL | Wert von PLAN_MODEL | Prüfung in einem separaten Aufruf |
| EMBED_MODEL | embeddinggemma | Semantische Ähnlichkeit |

Für reinen 4B-Betrieb `$env:PLAN_MODEL = "qwen3:4b"` und
`$env:REVIEW_MODEL = "qwen3:4b"` setzen. Bei fehlendem Embedding-Modell
läuft die Suche mit BM25 weiter. Der Trace enthält dann `embedding_error`.
Die anderen konfigurierten Modelle müssen lokal vorhanden sein.

Der Planer entscheidet über den Recherchebedarf. Bei Webfragen zählen Suchen und
Seitenabrufe gegen `--steps`. Je Runde werden bis zu 32 Treffer durch BM25
und Kosinusähnlichkeit sortiert. Die Ranglisten werden mit reziproken Rängen
kombiniert. Das Sprachmodell sortiert bis zu sechs Treffer erneut. Bis zu zwei
Dokumente werden pro Runde gelesen. Bei langen Seiten werden 20 lexikalisch
relevante Abschnitte und 12 über das Dokument verteilte Stichproben berücksichtigt.
Daher können einzelne Abschnitte fehlen. Aus bis zu acht Belegen entsteht
ein Entwurf. Die Anwendung prüft die Belegnummern. Ein separater Modellaufruf
prüft die Zuordnung und kann eine neue Planung auslösen. Auch geprüfte Antworten
können falsch sein.

SQLite speichert bis zu 20.000 Vektoren nach Modell-Digest und Texthash unter
`.gaia-cache/vectors.sqlite` neben dem Ausgabeordner. Der Cache vermeidet
wiederholte Einbettungen. Das Ranking bezieht sich jeweils auf die aktuelle
Recherche. Suchbegriffe gehen an externe Dienste. Verwende nur öffentliche
Fragen. Die lokale runs.json enthält Belegtexte und URLs.

## Prüfen und wiederholen

gaia-runs/runs.json enthält Aufgaben, Werkzeugaufrufe und Antworten. Nach einem Abbruch denselben Befehl wiederholen. Er überspringt erfolgreiche Aufgaben auch bei Modellwechsel. Für einen neuen Durchlauf --redo oder --out zweiter-lauf verwenden. Eine einzelne Aufgabe lässt sich mit run --task ID --redo --steps 15 wiederholen. Bei Fehlern gibt der Prozess Exitcode 1 zurück. Export und Einreichung verlangen zu jeder aktuellen Frage eine Antwort.

Das Modell liest Python als Text, Tabellen als Zellwerte und Bilder direkt. Für Schach und Video stehen spezialisierte Verfahren zur Verfügung. Bei YouTube-Fragen kann der Agent öffentliche Textquellen suchen. Lange Anhänge über 12500 Zeichen werden abgewiesen. Die Formatprüfung erkennt keine inhaltlichen Fehler. Ergebnisse vor der Einreichung prüfen.

## Hugging Face

Einen öffentlichen statischen Space erstellen. Die entpackten Projektdateien direkt ins Hauptverzeichnis hochladen, einschließlich webagent/, README.md und index.html. Lokale Umgebung, Ergebnisse und Zugangsdaten weglassen. Der Space dokumentiert den Code, die Inferenz läuft lokal.

Ersetze NAME und SPACE durch deinen Hugging-Face-Namen und Space-Namen. Export schreibt gaia-runs/submission.json zur Kontrolle. Nur submit übermittelt Antworten, Benutzername und Code-Link und aktualisiert das Leaderboard. Es erzeugt die Nutzdaten erneut aus runs.json und speichert die Serverantwort in score.json.

~~~powershell
.\.venv\Scripts\python.exe -m webagent.gaia export --user NAME --space NAME/SPACE
.\.venv\Scripts\python.exe -m webagent.gaia submit --user NAME --space NAME/SPACE
~~~

[Kurs und API](https://huggingface.co/learn/agents-course/unit4/hands-on)

## 1.2.2 – Anhänge

Lokale Dateien unter gaia-files/ mit Originalnamen haben Vorrang. Bei HTTP 404 der Kurs-API versucht der Agent mit HF_TOKEN oder dem über hf auth login gespeicherten Token die jeweilige Datei unter https://huggingface.co/datasets/gaia-benchmark/GAIA/tree/main/2023/validation zu laden. Zuerst dort die Zugangsbedingungen prüfen und akzeptieren. Ein Lesetoken mit Zugriff auf diesen Datensatz genügt. Keine Zugangs- oder Aufgabendateien veröffentlichen. Ohne --redo werden Fehler und skip erneut versucht, andere Antworten bleiben erhalten.

## 1.2.3 – Audio und Antwortprüfung

Nach git pull im Projektordner mit der virtuellen Umgebung aktualisieren.

~~~powershell
.\.venv\Scripts\python.exe -m pip install ".[gaia]"
.\.venv\Scripts\python.exe -m webagent.gaia run
~~~

MP3-Dateien dekodiert FFmpeg über imageio-ffmpeg lokal als Mono mit 16 kHz. Whisper erhält die Samples direkt. Bei abgebrochener Modellantwort gibt es einen verkürzten zweiten Versuch. Der Agent prüft außerdem einige Formatvorgaben und vergleicht bei passenden Kommutativitätsaufgaben die Tabellenzellen paarweise. Bereits vorhandene Antworten werden nur mit --redo ersetzt. Mit --out gaia-runs-123 lässt sich ein unabhängiger Vergleichslauf starten.

## 1.2.4 – Quellen und Tabellen

Neue Protokolle enthalten die installierte Paketversion. Die Suche filtert erkennbare GAIA-Lösungsseiten und Referenzdaten. Der Filter ist heuristisch. Für einfache Umsatzberichte mit einer Zeile pro Standort und bekannten Speise- und Getränkespalten summiert Python die Speisen mit Decimal. Die Summen pro Spalte stehen im Trace. Bei unbekannten Spalten übernimmt weiterhin das Modell.

## 1.2.5 – Webrecherche im GAIA-Modus

Aktualisiere den bestehenden Klon in PowerShell. Ein neuer Ausgabeordner hält den Vergleichslauf getrennt von älteren Daten.

~~~powershell
Set-Location C:\GAIA
git pull --ff-only
.\.venv\Scripts\python.exe -m pip install ".[gaia]"
.\.venv\Scripts\python.exe -m webagent.gaia run --limit 20 --out gaia-runs-125
~~~

Bei einer Unterbrechung denselben Befehl wiederholen. Mit --redo werden auch beantwortete Aufgaben im gewählten Ordner neu bearbeitet.

Die GAIA-Suche sendet Suchbegriffe parallel an DuckDuckGo und die englische Wikipedia. Bei wissenschaftlichen Themen wird zusätzlich Crossref angefragt. Wer SEARXNG_URL setzt, bezieht auch diese Instanz ein. Die Auswahl gewichtet Rang, Relevanz, in der Frage genannte Quellen und die Vielfalt der Anbieter. Bei Wiederholungen kann das lokale Modell bis zu zweimal eine neue Folgefrage formulieren. Die eigentliche Modellversion bleibt unverändert.

Unter gaia-runs-125/runs.json zeigt trace für jeden Schritt die Suchanfrage, bei providers die Trefferzahl oder Fehler pro Dienst, bei links ausgewählte Folgelinks und bei review die geprüfte Textstelle mit URL. Das Modell bewertet die inhaltliche Zuordnung. Python prüft, ob die zitierte Passage tatsächlich im gelesenen Text steht. Das schließt Interpretationsfehler nicht aus. Eine unbelegte Webantwort kann als Fehler enden. Falls eine Antwort fehlt, bleibt der Export gesperrt.

Für PDFs mit Textschicht liest der Agent bis zu 5 MB und berücksichtigt die ersten 32 und letzten 8 Seiten. Für Scans gibt es keine OCR. Wikipedia kann bei einem Abruffehler über die API der jeweiligen Sprache gelesen werden. Sie liefert den aktuellen Stand. Bei historischen Fragen ist die passende Fassung gesondert zu prüfen. Zusätzliche Modellaufrufe und Suchanfragen können die Laufzeit erhöhen.

## 1.2.6 – Recherche in mehreren Schritten

Jede Aufgabe beginnt mit einem leeren Faktenspeicher. Für Webfragen hält der Agent die gesuchte Rolle, relevante Zeiträume und mögliche Zwischenschritte fest. Er speichert Auszüge mit Quelle, darunter Tabellenzeilen, Nominierungen und Förderangaben. Diese Auszüge bleiben auch dann verfügbar, wenn die letzten Werkzeugaufrufe ältere Einträge aus dem Modellkontext verdrängen. Beim Prüfen einer Antwort durchsucht er die bereits geladenen Texte nochmals gezielt nach dem vorgeschlagenen Wert.

Für ausgewählte Fragetypen gelten zusätzliche Prüfungen. Bei einer eindeutig benannten Tabelle mit Jahreszahlen zählt Python die passenden Zeilen. Bei einem Vergleich einfacher Ganzzahlspalten berücksichtigt es Gleichstände. Bei klar erkennbaren Besetzungslisten kann eine Folgesuche den Namen der Person mit dem zweiten Werk verbinden. Fehlende Wikipedia-Tabellen werden nach Möglichkeit über die API für die vollständige Seite nachgeladen.

Die Prüfung gleicht das Zitat mit dem gelesenen Dokument ab und prüft je nach Frage Zahlen, Namen, Rollen und Jahresgrenzen. Bei einem fehlenden Beleg kann eine weitere Suche folgen. Bei zehn Schritten versucht der Agent nach sechs Aktionen eine erste Antwort, sofern bereits Quellen vorliegen und keine Aktion ansteht. Pro Aufgabe sind höchstens zwei Antwortprüfungen, zwei Neuplanungen und zwei automatische Quellenwechsel bei Wiederholungen vorgesehen. Zusätzliche Modellaufrufe zählen separat vom Aktionslimit.

In runs.json enthält trace je nach Schritt plan, facts, calculation, follow_up, candidate_context und review. Unter review.reason steht der Ablehnungsgrund. Ein fehlender Beleg kann auch einen sachlich richtigen Vorschlag blockieren. Mehrdeutige Tabellen, unvollständige Quellen und veränderte Webseiten bleiben Fehlerquellen. Die Belege werden lokal gespeichert. Veröffentliche den Laufordner nicht.

~~~powershell
Set-Location C:\GAIA
git pull --ff-only
.\.venv\Scripts\python.exe -m pip install ".[gaia]"
.\.venv\Scripts\python.exe -m webagent.gaia run --limit 20 --out gaia-runs-126
~~~

Bei Unterbrechung denselben Befehl erneut verwenden. Der separate Ausgabeordner erhält die Ergebnisse von 1.2.5.

## 1.2.7 – Belegprüfung, Listen und Medien

~~~powershell
Set-Location C:\GAIA
git pull --ff-only
.\.venv\Scripts\python.exe -m pip install ".[gaia]"
.\.venv\Scripts\python.exe -m webagent.gaia run --limit 20 --out gaia-runs-127
~~~

Die Modellprüfung kann einen vorhandenen Beleg über evidence_id auswählen. Der Agent liest den Ausschnitt aus dem Faktenspeicher und gleicht ihn mit dem Originaltext ab. Wenn keine ID ausgewählt wird, bleibt die bisherige Zitatprüfung verfügbar. Für erkannte Fragetypen protokolliert review.required die Teilbedingungen und review.checks die Modellurteile. Ein aktueller ISO-Ländereintrag dient bei Fragen nach untergegangenen Staaten als Ausschlusskriterium. Historische Namensgleichheiten und unvollständige Quellen können Fehler verursachen.

Bei erkannten geschlossenen Listen darf das Modell nur Positionen der Eingabeliste wählen. Bei Audio-Rezepten prüft der Agent die Phrasen am Whisper-Transkript. Er ergänzt direkt vorangestellte Beschreibungen bei erkannten Mengenangaben. Unvollständige Transkripte oder ausgelassene Zutaten können weiterhin zu Fehlern führen.

### Video

Für unterstützte YouTube-Fragen liest der Agent zuerst gaia-files/VIDEO_ID.mp4. Mit $env:GAIA_VIDEO_DOWNLOAD = "1" lädt er sonst über yt-dlp eine temporäre Kopie. Nur für Videos nutzen, für die das erlaubt ist. Ohne Video setzt der Agent die Aufgabe mit Untertiteln und Websuche fort. Bei gesperrten Abrufen kann eine eigene lokale MP4 verwendet werden. Die Dialogprüfung gleicht die gesprochene Antwort mit der vorangehenden Frage im Transkript ab. Falls die Dialoganalyse scheitert, bleibt die Textrecherche verfügbar.

Die visuelle Artenzählung analysiert standardmäßig bis zu 24 Stichproben innerhalb der ersten fünf Minuten. Das Maximum der Bilder kann kurze Szenen übersehen. Für mehr Bilder vor dem Start z. B. $env:GAIA_VIDEO_FRAMES = "60" setzen. Obergrenze sind 300 Bilder. Die Auswertung nutzt VISION_MODEL und kann lange dauern.

### Schach

Falls die Felderkennung scheitert, liest das lokale Bildmodell das Brett bis zu viermal. In diesem Fall müssen zwei gültige Stellungen übereinstimmen. Ein unmittelbares Matt erkennt die Schachbibliothek. Für weitere Stellungen [Stockfish](https://stockfishchess.org/download/) herunterladen und entpacken. Falls die Engine nicht im PATH liegt, vor dem Start im selben Terminal den tatsächlichen Pfad setzen. Beispiel mit umbenannter EXE:

~~~powershell
$env:STOCKFISH_PATH = "C:\Tools\Stockfish\stockfish.exe"
Test-Path $env:STOCKFISH_PATH
~~~

Die Analyse verwendet vier Sekunden Suchzeit und nimmt keine Rochade- oder En-passant-Rechte an. Ein legaler Zug garantiert keinen Gewinn. Auch zwei übereinstimmende Bilderkennungen können dieselbe Figur falsch lesen.

### CPU für Bilder und Videos bei Vulkan-Abstürzen

Den normalen Ollama-Server auf Port 11434 für Text weiterlaufen lassen.
In einem eigenen PowerShell-Fenster im Projektordner starten und offen lassen.

```powershell
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\Start-VisionCPU.ps1
```

Im zweiten Fenster vor dem üblichen Lauf `$env:GAIA_VISION_CPU = "1"` setzen.
Bildanfragen gehen dann ausschließlich an 127.0.0.1 auf Port 11435 mit 4096 Kontexttokens.
Für den normalen Betrieb `Remove-Item Env:GAIA_VISION_CPU` ausführen und
den zweiten Server im ersten Fenster mit Strg+C beenden.

### Schachdiagramme ab 1.2.12

Nach dem Update mit `python -m pip install ".[gaia]"` die Bildbibliotheken installieren.
Der Agent sucht ein quadratisches 8×8-Raster, vergleicht jedes Feld mit
Figuren aus python-chess und fragt das Bildmodell nur zu unsicheren Feldern.
Eine regelkonforme Stellung aus diesem Verfahren wird direkt ausgewertet.
Bei fehlgeschlagener Erkennung folgen die bisherigen Ganzbildversuche.
Bei ungeeigneten Vorlagen prüft der Agent auch die Figurenumrisse. Die automatische Ausrichtung erkennt Schwarz unten, wenn beide Könige und jeweils mindestens zwei Bauern auf den entsprechend vertauschten Grund- und Bauernreihen stehen. Sonst wird Weiß unten angenommen. Für Schwarz unten vor dem Lauf
`$env:GAIA_BOARD_BOTTOM = "black"` setzen. Mit
`Remove-Item Env:GAIA_BOARD_BOTTOM` zurücksetzen.
Die Ausrichtung ist unabhängig von der Zugfarbe. Im Trace zeigt
`grid` die Vorlagentreffer, unsichere Felder und die rekonstruierte Stellung.
Perspektivische Aufnahmen und abweichende Figurenstile können zu Fehlern führen.

Für die lokale Diagnose speichert `$env:GAIA_SAVE_BOARD = "1"` das
Schachbild als PNG im gewählten Ausgabeordner (z. B. board-4.png).
Mit `Remove-Item Env:GAIA_SAVE_BOARD` wieder abschalten.
Bilder aus zugangsbeschränkten Datensätzen lokal halten und nicht ins Repo aufnehmen.

## 2.1.0 – Fragen mit Stichtag ("as of Juli 2023")

Aktuelle Seiten beschreiben die Gegenwart. Bei "Nummer vor und nach X, Stand Juli 2023" liefern
Wikipedia oder die NPB-Spielerliste von heute eine falsche, aber vollständig belegte Antwort, weil
sich Rückennummern ändern. Neu in 2.1.0:

- Datierung: Ein Datum im Seitenkopf (z. B. "Wednesday, July 15, 2026") gilt als Stand der Liste.
- Archiv: Zeigt eine Live-Seite Nummernzeilen aber einen anderen Stand, fragt der Agent die
  Availability-API des Internet Archive nach dem nächsten Abzug zum Stichtag und liest diesen.
  Das Aufnahmedatum der Archiv-URL gilt als maßgeblicher Stand. Er darf höchstens zwei Monate
  vom gefragten Monat abweichen.
- Zeilenformate: Neben "Nummer / Rolle / Name" erkennt die Prüfung NPB-Listen ("18 Pitcher" mit
  Name in der Folgezeile) und Tabellen mit Kopfzeile (No., Name, Pos). Die Kopfzeile wird mit dem
  Beleg gespeichert, damit auch spätere Textabschnitte lesbar bleiben.
- Ohne passenden Abzug bleibt die Antwort abgelehnt. Ein falscher Treffer von heute wird nie freigegeben.

Grenzen: Die Prüfung vergleicht lateinische Namen. Quellen nur mit Kanji reichen als Beleg nicht aus.
Das Internet Archive hat nicht für jede Seite einen Abzug zum Stichtag. Die Abfrage ist ein
externer Dienst und erhält die URL der gelesenen Seite. Tests: `python -m pytest -q tests/test_snapshot.py`.
