# Lokaler Webagent mit Rechner

Entpacke das ZIP in einen neuen Ordner. Öffne in deiner IDE diesen Ordner mit `main.py` und `pyproject.toml`. Agent, Prüfer und FastMCP laufen zusammen in einem Python-Prozess. Die Modellberechnung übernimmt die lokale Ollama-App über `127.0.0.1:11434`. Zur Websuche braucht der Agent Internetzugang. Alle eingebauten Quellen sind ohne Konto und API-Schlüssel nutzbar.

## Windows und PowerShell

Erstelle für den Webagenten eine eigene virtuelle Python-Umgebung. So bleiben die Paketversionen deiner anderen Projekte erhalten. Führe diese Befehle in PowerShell im entpackten Ordner aus, in dem `pyproject.toml` liegt.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\python.exe -m pip check
```

Wenn du Python 3.12 verwendest, ersetze im ersten Befehl `-3.14` durch `-3.12`. Die Befehle verwenden den Interpreter direkt aus `.venv`. Die Umgebung muss dafür nicht aktiviert werden.

Starte [Ollama](https://ollama.com/download/windows) und prüfe mit `ollama list`, ob `qwen3:4b` vorhanden ist. Falls es fehlt, lade es einmal mit `ollama pull qwen3:4b`. Dein bereits heruntergeladenes Modell kannst du weiterverwenden.

```powershell
.\.venv\Scripts\python.exe -m webagent --verbose "Wie viel Prozent der Fläche Deutschlands hat Bayern?"
```

Für eine interaktive Frage wähle in VS Code oder PyCharm den Interpreter `.venv\Scripts\python.exe` aus und starte `main.py`. Das Programm beendet sich nach einer Frage. Die Option `--verbose` zeigt den Suchplan, Suchbegriffe, Quellen, Rechenschritte und Prüfurteile im Terminal. Mit einer aktiven Umgebung genügt `python -m webagent`. Unter Linux und macOS heißt der Interpreter in der Umgebung `.venv/bin/python`.

## Websuche und Rechner kombinieren

Bei der Beispielfrage plant der Agent zunächst, welche Zahlen er braucht. Er kann die Fläche Bayerns und die Fläche Deutschlands nacheinander mit `web_search` recherchieren. Python nummeriert die gefundenen Zahlen mit `v1`, `v2` usw. Die Bezeichnung `[3]` verweist auf die dritte Quelle. Die Nummerierung hängt von den tatsächlichen Treffern ab.

Der Autor wählt die passenden Werte und ruft `calculate` auf. Für einen Prozentanteil lautet die Formel Teil geteilt durch Gesamtwert mal 100. In einer weiteren Rechnung kann der Autor ein Zwischenergebnis wie `r1` verwenden. Der Prüfer erhält die verwendeten Zahlen mit den Originalauszügen, die Rechnungen und den Entwurf. Nach einer Korrektur zeigt die freigegebene Antwort nur den noch benötigten Rechenweg.

Teste den Rechner auch direkt mit einer Frage, die keine Webdaten braucht.

```powershell
.\.venv\Scripts\python.exe -m webagent --verbose "Was ergibt 17 mal 23?"
```

Der lokale Rechner verarbeitet Dezimalzahlen, Klammern und die vier Grundrechenarten mit bis zu 28 signifikanten Stellen. Ausdrücke sind auf 250 Zeichen begrenzt. Verwende in Formeln keine Tausendertrennzeichen. Der Rechner führt keinen Python-Code aus. Prozentanteile werden mit `Teil / Ganzes * 100` berechnet. Für die Ergebnisanzeige rundet der Agent in der Regel auf bis zu sechs Nachkommastellen.

Webauszüge können sich im Bezugsjahr, der Einheit und der Schreibweise von Zahlen unterscheiden. Der Agent liest etwa `357.684` als deutsche Tausendergruppierung. Formuliere bei Bedarf ein Bezugsjahr und die gewünschte Einheit. Der Prüfer kann eine ungeeignete Quelle oder eine falsch zugeordnete Zahl übersehen. Prüfe bei wichtigen Ergebnissen die verlinkten Originaldaten.

## Aus eigenem Python-Code

```python
from webagent import ask_sync

antwort = ask_sync("Wie viel Prozent der Fläche Deutschlands hat Bayern?", verbose=True)
print(antwort)
```

Für das mitgelieferte `Webagent.ipynb` installiere bei Bedarf `ipykernel` mit `.\.venv\Scripts\python.exe -m pip install ipykernel`. Wähle im Notebook die Umgebung `.venv` als Kernel. Das Notebook verwendet die asynchrone Funktion.

```python
from webagent import ask

antwort = await ask("Wie viel Prozent der Fläche Deutschlands hat Bayern?", verbose=True)
print(antwort)
```

Die Funktionen liefern die freigegebene Antwort oder eine Absage mit Grund als Text. Technische Fehler werden als Exceptions weitergereicht. Die Kommandozeile verwendet die Exitcodes 0 für Freigabe, 1 für Ablehnung und 2 für Eingabe- oder Laufzeitfehler.

## Wie die Prüfung funktioniert

LangGraph steuert Suchplanung, Autor, Websuche, Rechner und Prüfer. Das Modell liefert die Nummern der verwendeten Quellen in einem separaten Feld. Wenn die Antwort keine Verweise im Text enthält, ergänzt der Agent sie aus diesem Feld. Unbekannte Nummern und fehlende Belege gehen zurück an den Autor. Der Prüfer erhält die angeführten Auszüge und bewertet Inhalt, Vollständigkeit, Beleglage und Sicherheit. Nur bei bestandener Prüfung mit hoher Sicherheit und ohne offene Kritik erscheint der Entwurf. Die Grenzen liegen bei drei Suchen, vier Rechenversuchen und drei Prüfrunden pro Frage. Beide Rollen verwenden standardmäßig dasselbe Modell. Mit den Umgebungsvariablen `MODEL` und `REVIEW_MODEL` lassen sich andere lokal installierte Modelle wählen.

Bei aktuellen OpenAI-Modellfragen liest der Agent die öffentlichen Modellhinweise und die API-Modellübersicht direkt ein. Bei unzureichenden Belegen kann er das Änderungsprotokoll nachladen. Bei allgemeinen Fragen dient die GPT-Reihe der API als Bezugspunkt. Der Prüfer muss den Modellnamen aus einer datierten Quelle übernehmen. Python prüft, ob der Name sowohl dort als auch im Entwurf vorkommt. Für ChatGPT oder einen bestimmten Tarif formuliere die Frage entsprechend. API-Veröffentlichung und Verfügbarkeit im eigenen Konto können zeitlich auseinanderliegen.

Für allgemeine Recherchen nutzt der Agent DuckDuckGo und bei Bedarf die deutsche Wikipedia. Die Anbieter erhalten den jeweiligen Suchbegriff, der Teile deiner Frage enthalten kann. Auszüge können Lücken enthalten und Webseiten können ihren Aufbau ändern. Die Diagnose zeigt, ob eine formale Quellenprüfung oder das Modell die Ausgabe zurückgehalten hat. Abgelehnte Entwürfe erscheinen auch im Diagnosemodus nicht.

## Tests

Im Projektordner mit ausgewählter Umgebung ausführen.

```powershell
python -m pip install -r requirements-test.txt
python -m pytest -q
```

Die Tests verwenden simulierte Antworten und prüfen unter anderem zwei Suchen mit aufeinander aufbauenden Rechnungen, Ablehnung ungültiger Formeln, erneute Suche, fehlende Quellen, Grenzen und den lokalen FastMCP-Aufruf. Für einen zusätzlichen Test mit laufendem Ollama und einem fiktiven Suchtreffer nutze `python -m tests.check_ollama`.
