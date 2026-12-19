# Projektstand

Der bisherige Webagent bleibt verfügbar. Die neue CLI gaia_agent ergänzt ihn. Architektur, Sicherheit und Variablen stehen in ARCHITECTURE.md, Werkzeuge in TOOLS.md, Ausführung in README.md und BENCHMARK.md.

Erledigt sind die Bestandsaufnahme, die Integration der ZIP-Adapter, ein zustandsbasierter Planungs- und Prüfzyklus, die CLI sowie ein lokaler Runner mit Wiederaufnahme und getrennter Auswertung. Dateien im Paket sind core.py für LangGraph, memory.py für Belegauswahl und Abhängigkeiten, tools.py für MCP, benchmark.py für Läufe und __main__.py für die Bedienung. webagent/agent.py erfasst Tokenzahlen aufgabenspezifisch.

## Auswertung von Lauf 12 (19.12.2026, qwen3:4b + qwen2.5vl:3b, Stand 3e28cc0)

20 Aufgaben, 16 Freigaben, 4 leer, 112 Modellaufrufe, 93 Werkzeugaufrufe, 13 Kontextkürzungen, 1368 s (Lauf 11: 17 Freigaben, 1061 s). Kein Score ohne Referenzdatei.

| Fall | Ursache laut Ereignissen | Korrektur (2.2.1) | Offline-Nachprüfung |
| --- | --- | --- | --- |
| Albenzählung | Werkzeug lieferte `period/rows/count`, Text ohne Tabelle; `answer_link` nahm „3 Death“ aus dem Inhaltsverzeichnis, Modellzitat „3“ zu kurz für `locate` | `checked_count` → `row_count`, `check_count`, strukturierte Zahlenzitate, Gliederungszahlen kein Beleg | `recheck_run`: Urteil jetzt freigegeben |
| Programmausgabe | `check_program` bestätigt, Modellzitat „0“ zu kurz | Zitat = letzte Ausgabezahl des Laufs | `recheck_run`: Urteil jetzt freigegeben |
| Vorname | Modell antwortete mit vollem Rollennamen, keine Formatstufe nach der Prüfung | `requested_name` nach bestandener Prüfung | `Wojciech Płaska` → `Wojciech` |
| Video | googlevideo.com Timeout, Meldung auf 160 Zeichen gekürzt | Ursache, bereinigte Meldung, eine Wiederholung bei Timeout | nur mit Netzwerk prüfbar |
| Spitzenwert | Volltext-Treffer ohne Bezug geöffnet, pausierte URL erneut gewählt, 6 Abschnittssprünge ohne Spalten | Themenbezug der Treffer, Pausen bei der Auswahl, Sprünge nach Informationsgewinn | nur die 3 bezugslosen Treffer fallen weg (beide Läufe) |

Alle übrigen nachgespielten Urteile und Code-Prüfungen beider Läufe sind unter altem und neuem Code gleich.

## Auswertung von Lauf 11 (19.12.2026, qwen3:4b + qwen2.5vl:3b, Stand a7fcb97)

20 Aufgaben, 17 Freigaben, 3 leere Antworten, 17:41 min, 93 Modellaufrufe, 81 Werkzeugaufrufe, 16 Kontextkürzungen. Kein offizieller Score: Ohne Referenzdatei ist nur die Antwortquote messbar, nicht die Richtigkeit. Grundlage sind `results.jsonl` und `events.jsonl` des Laufs (nur lokal, nicht im Repository).

| Offener Fall | Tatsächliche Ursache | Fehlerklasse | Geänderte Funktion | Nachprüfung mit den Ereignissen von Lauf 11 |
| --- | --- | --- | --- | --- |
| Video zählen | Lokales Video fehlte, Download aus | MISSING_RESOURCE | `resources.py` (`ensure_video`, `doctor --dataset`), `core` Videopfad | Abbruch ohne Modellaufruf mit Hinweis auf `doctor --dataset`; Download nur mit `GAIA_VIDEO_DOWNLOAD=1` |
| Nominierung | Prüfmodell zitierte Beleg 4, die Zitate stehen in Beleg 2 und 6 („quote not found“); vorher zweimal Förderer statt Nominierender, Wiederholung als dritte Ablehnung gezählt | CITATION_ERROR, REPEATED_ACTION | `quotes.py`, `checks.validate_quotes`/`adjudicate`, `check_excluded_role`, `agent_candidates`, `failures.py`, `core.verify` | Urteil mit zwei `repair_quote` (4 → 2) freigegeben; Code leitet die Person bereits nach Beleg 2 ab |
| Spitzenwert Tabelle | Kopf `PLAYER PLAYER … caret-up caret-down AB … BB BB` nicht erkannt; zwei Quellen 403/422 je dreimal; gleicher Arbeitsauftrag wiederholt | TABLE_PARSER_ERROR, SOURCE_ACCESS_ERROR | `headers.py`, `spans.tables`, `tables.leader` (`COLUMNS_NOT_FOUND`), `checks.check_leader`, `fetching.py` | Kopf bereinigt, `check_leader` bestätigt den Wert aus der Spielerzeile; 403/422 ohne Wiederholung mit Alternativhinweis |

Weitere Befunde: Aufgaben mit 185 s und 263 s Laufzeit wiederholten Planeraufrufe mit fast gleichem Inhalt (38 von 66 Planungen waren Strategiewechsel) und kürzten Kontext bis zu siebenmal. Kürzungen schonen jetzt die Belege, auf die Arbeitsauftrag, Teilfakten oder vorherige Zitate verweisen; Wiederholungen derselben Antwort mit denselben Belegen kosten keinen Prüfaufruf mehr.

Gegenprüfung der Freigaben: `scripts/recheck_run.py` mit altem (a7fcb97) und neuem Code auf Lauf 11 und sieben älteren lokalen Läufen. Alle Code-Prüfungen freigegebener Antworten haben unter beiden Ständen denselben Status; die nachgespielten Modellurteile sind identisch bis auf die Nominierungsfrage (jetzt freigegeben). Keine neue Fehlfreigabe gefunden.

Offen: Die Tabellenseite der Spitzenwertfrage ist paginiert (Seite 2 ungelesen); `leader` erkennt Seitennummerierung noch nicht als unvollständige Tabelle. Für Ortsfragen gibt es noch keine Code-Ableitung. Planer-Wiederholungen mit leicht geänderter Formulierung werden nur über `action_key` (normalisierte Suchanfrage, kanonische URL) erkannt.

## Prüfung vom 19.12.2026 (nach Lauf 11)

Python 3.13 in der Cloud-Umgebung. Vorher (a7fcb97): 516 Tests bestanden, `test-tools` bestanden, `doctor` ohne Ollama, `test-tools --web` durch die Netzwerkrichtlinie blockiert. Nachher: 575 Tests bestanden (59 neu in `test_run11_requirements.py`), `test-tools` bestanden (Schemas, drei gültige und drei ungültige Aufrufe), `test-tools --llm` meldet korrekt `INFRASTRUCTURE_ERROR` (kein Ollama), `doctor --dataset … --strict` meldet fehlende Ressourcen mit Fehlerklassen und Exitcode 1, `test-tools --web` weiter blockiert. Nicht gemessen: Lauf mit qwen3:4b, Live-Recherche, Windows. Befehle in BENCHMARK.md unter „Vergleich nach Lauf 11“.

## Auswertung von Lauf 10 (19.12.2026, qwen3:4b + qwen2.5vl:3b)

Lauf 10 laut Auftrag: 20 Aufgaben, 16 interne Freigaben, 4 leere Endantworten, 884 Ereignisse, 773.127 Token, 115 min 12 s Aufgabenzeit, davon 50 min 22 s in den vier offenen Aufgaben. Kein offizieller Score. Die Dateien `events(10).jsonl` und `results(10).jsonl` lagen für diese Auswertung nicht vor; Grundlage sind die Befunde des Auftrags und die aufgezeichneten Belege früherer Läufe (nur lokal). Die Funktionsnachtests beziehen sich auf 606bed3.

| Offener Fall | Ursprünglicher Fehler | Geänderte Funktion | Test | Ergebnis (offline) |
| --- | --- | --- | --- | --- |
| Rollenkette, zwei Serien | Richtige Rolle mit nur einem Beleg zitiert; der Prüfer verlangte beide, der Agent suchte weiter, der Abschluss-Prompt verbot den Wert | `checks.check_chain` (`MISSING_CITATION`, `required`, `relation`), `core.verify`/`citation_repair`, `remember_rejection`/`fresh_answer`/`forbidden_answers` | `test_run10_requirements.py`: Zitierreparatur ohne Abruf, fehlende Beziehung, Namensgleichheit, falsche Serie, Schauspielername, Wiederholungssperre, Budgetende | Unvollständige Zitierung wird ohne Websuche ergänzt und vollständig geprüft; Gegenfälle bleiben offen |
| Beruf über Umschreibung | Berufssatz im Beleg übersehen, Autorenkennung gewählt, Prüftext als Suchanfrage | `checks.role_candidates`, `check_role_noun`, `derive` (Rollensatz), `spans.boilerplate`/`body_units`, `core.internal_query`, `derive` vor Arbeitsaufträgen | Kandidat neben Autorenfeldern, Metadaten, Verneinung, zwei Personen, kein Name, Abbruch weiterer Abrufe, interne Suchanfrage | Mit den aufgezeichneten Belegen früherer Läufe leitet der Code jetzt die Person aus dem Berufssatz ab (vorher keine Ableitung) |
| Spitzenwert aus Teamtabelle | Teamsummenzeile als Spielerwert; nur die Zahlenformatprüfung stoppte | `frame.patterns` (`unit`), `tables.leader`/`identity`/`number`, `checks.check_leader` (`WRONG_ENTITY_TYPE`, `WRONG_AGGREGATION`), `validation.answer_format` | Teamtabelle mit und ohne Tausendertrennzeichen, Spieler A/B, Reihenfolge, Spaltenposition, Saisons, Summenzeilen, abgeschnittene Tabelle, einzelner Rang 1, Teamsummenfrage als Gegenfall, Budgetende mit zustimmenden Modellen | Teamtabelle scheitert auf jedem Pfad; die Spielertabelle aus früheren Läufen ergibt unverändert denselben Wert |
| Teilnehmerliste im späteren Abschnitt | Seite nur ab Offset 0 gelesen, Medaillentabelle mehrfach, laufende Nummern einer anderen Quelle | `pages.outline`, `tools.open_source` (`outline`), `core.section_order`/`section_score`, `tables.rank` (Jahr, laufende Nummern) | Medaillen vorn und Liste im vierten/fünften Abschnitt, Gleichstand mit abweichender Code-Reihenfolge, andere Jahre, nummerierte Liste ohne Zahlen, Teilfakt bis zur Codeabfrage | Gezielter Sprung zum Abschnitt, Gleichstand nach Ländernamen, danach Code |

Gemeinsame Steuerung (P1): Teilfakten im Graphzustand (`partial_facts`, nur Code bestätigt), Reparaturreihenfolge lokal → vorhandene Quellen → neue Recherche, reservierter letzter Schritt für eine Korrektur nach einer Ablehnung, abschaltbare SQLite-Quellenhistorie (`reliability.py`, Pfad statt Domain bei 404, begrenzte Host-Pausen, keine Query-Strings), kompaktes Planerschema ab dem ersten Aufruf (Standard, `GAIA_PLANNER_SCHEMA=full` für das alte), Ausgabelimit in `diagnose` getrennt gezählt, Videostichprobe mit protokollierten Fehlversuchen und Abdeckungsgrenze. Werkzeugdaten lassen sich mit `scripts/tool_tape.py` für einen A/B-Vergleich aufzeichnen und wiedergeben; `scripts/recheck_run.py` prüft aufgezeichnete Belege ohne Modell.

Gegenprüfung der Freigaben: Mit den aufgezeichneten Belegen von zehn lokalen Läufen ergeben alle Code-Prüfungen der freigegebenen Antworten (Nominierung, Dialog, Fördernummer, Excel-Summe, Rangfolge, Liste, Zutaten) unter altem und neuem Code dieselben Status. Einzige Änderung: Die Berufsfrage erhält jetzt eine Code-Ableitung aus dem Berufssatz.

## Prüfung vom 19.12.2026 (nach Lauf 10)

Python 3.13: Stand 606bed3 470 Tests bestanden. Neuer Stand 516 Tests bestanden, davon 46 neu (`test_run10_requirements.py`, `test_run10_controls.py`, `test_source_history.py`, `test_tool_tape.py`). Dieselben neuen Tests auf 606bed3: 27 fehlgeschlagen, 9 bestanden, Quellenhistorie nicht vorhanden. `doctor` meldet 21 Werkzeuge, kompaktes Schema und die Quellenhistorie; Ollama ist in der Cloud-Umgebung nicht erreichbar. `test-tools` bestanden, `test-tools --web` durch die Netzwerkrichtlinie blockiert. Nicht gemessen: Lauf mit qwen3:4b auf denselben 20 Aufgaben, Live-Recherche, gemischte 8b/4b-Konfiguration, Windows. Ob Ollama `maxLength`/`maxItems` im Schema bei der Ausgabe erzwingt, zeigt erst ein Live-Lauf (`diagnose` → `output_limit`). Befehle stehen in BENCHMARK.md unter „Vergleich nach Lauf 10“.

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

## Auswertung des Laufs auf 48f2811 (18.12.2026, qwen3:4b + qwen2.5vl:3b)

15 von 20 `ok`, darunter die Vogelzählung aus Videobildern, die Gemüseliste nach Pflanzenteilen, Dialog, Nominierung und Beruf. Fünf leere Antworten, alle mit Restbudget beendet (`no_progress` nach 4 bis 18 von 20 Schritten), weil der Planer gescheiterte oder blockierte Aufrufe wiederholte:

- Gescheiterte Suche mit kurzer Anfrage (Anbieter mit HTTP 202): Die Ersatzanfrage griff nur bei mehr als acht Wörtern. Jetzt gibt es eine Suchleiter aus Rahmenanfrage (aus dem erkannten Fragemuster), offener Teilfrage und Fragewörtern; eine Ersatzanfrage muss sich in mindestens zwei Wörtern unterscheiden. Ohne neue Belege läuft eine durch Ratenlimit gescheiterte Suche nach zwei Stillständen einmal nach kurzer Pause erneut.
- Schlechte Ersatzanfragen: Anweisungssätze („If there's a tie …“, „Give …“) gelangten in die Suchwörter. Sie bleiben jetzt draußen.
- Fragemuster ohne Arbeitsauftrag vor der ersten Antwort: Nach einem gescheiterten Schritt erzeugt die offene Code-Prüfung des Rahmens selbst den nächsten Auftrag. Tabellenfragen lesen eine bereits geöffnete Seite zum Zeitraum mit `tables_only`, Rang- und Preisträgerfragen suchen mit der Rahmenanfrage und öffnen den passendsten Treffer, Rollenketten übernehmen die ermittelte Person in die zweite Suche.
- Wörtliche Suche nach einer Beschreibung (`find` mit „List of athletes per country …“): Findet ein mehrwortiger Ausdruck nichts, liefert `open_source` die Zeilen, die mindestens die Hälfte seiner Inhaltswörter teilen. Die automatische Suche innerhalb einer Seite verwendet seltene Begriffe der Teilfrage statt des ganzen Satzes.
- Leere Fehlertexte bei Zeitüberschreitung nennen jetzt Ursache und Host; DNS-Fehler gelten als Verbindungsfehler.

Offline nachgeprüft: Die 15 freigegebenen Antworten ergeben dieselben Code-Prüfungen wie vorher. Für die fünf offenen Aufgaben erzeugen die Prüfungen jetzt konkrete Aufträge. Ob diese live zum Ziel führen, zeigt erst der nächste Lauf.

## Auswertung von Lauf 8 mit qwen3:4b (18.12.2026, Auftrag nach Lauf 8)

Zweiter Lauf 8 mit `qwen3:4b` statt `qwen3:8b`, ohne Vision-Aufrufe (Video fehlte lokal): 12 `ok`, 8 leere Antworten, zwei davon nach manueller Sicht falsch freigegeben, zwei gültige Entwürfe abgelehnt. Kein offizieller Score. Korrekturen (generisch, ohne Aufgaben-IDs, Eigennamen, Quell-URLs oder erwartete Antworten):

- Dialog im Transkript: `check_reply` liest gezielte Suchtreffer mit `following` und vollständige, zeitlich geordnete Transkripte (Antwort im nächsten gesprochenen Segment, Überlappung automatischer Untertitel erlaubt, höchstens 8 s Pause). Gefilterte Treffer gelten nicht als Nachbarn. Ein anderes Video, eine spätere fremde Antwort, eine große Lücke oder dieselbe Zeile mit verschiedenen Antworten bleiben offen. Der Beleg nennt Fakt, Zeitmarken und Originaltext. `youtube_transcript` meldet dafür `video` und `consecutive`.
- Sporttabellen: Tabellen ohne äußere Striche (auch Kopfzeile über einer Trennzeile), generische Köpfe „Column 1 … Column N“ mit Titelzeile und fachlichem Kopf darunter, wiederholte Köpfe, leere Rangspalten und Tabellen über Abschnittsgrenzen (Abschnitte einer Seite werden ohne Überlappung verbunden). Ein Maximum braucht eine vollständige Vergleichsmenge oder eine belegte Rangfolge; abgeschnittene Zeilen, ungelesene Fortsetzung oder Bruchstücke lassen die Prüfung offen. Summenzeilen und Zeilen anderer Saisons zählen nicht.
- Visuelle Zählung im Video: Fehlen verwertbare Bilder, endet die Aufgabe sofort mit leerer Antwort, Grund `video_unavailable` und Hinweis auf die fehlende Datei (bzw. `GAIA_VIDEO_DOWNLOAD=1`). Die Prüfung lehnt Textbelege für solche Fragen in jedem Pfad ab, auch nach Schrittlimit mit zustimmendem Modellprüfer. Tiere außerhalb der gefragten Gruppe (etwa Robben bei Vögeln) werden nicht gezählt.
- Listen mit fachlichem Ausschluss: Kategorie, Ausschluss und Format werden getrennt erkannt. Bei botanischer Vorgabe nennt das Modell je Element den verzehrten Pflanzenteil, der Code entscheidet daraus. Bei anderen Ausschlüssen braucht jede Entscheidung eine Eigenschaft, die nicht nur Name oder Kategorie wiederholt; sonst wird einzeln nachgefragt und bleibt notfalls offen. `check_list` verlangt diese Einzelentscheidungen und weist falsch aufgenommene oder ausgelassene Elemente auch bei richtiger Sortierung und Modellzustimmung zurück.
- Recherche nach Erkenntnisgewinn: Jeder weitere Abschnitt einer Seite erhält `gain` (neue Begriffe der Frage oder Teilfrage, weitere Zeilen einer passenden Tabelle). Nach zwei Abschnitten ohne Gewinn wechselt der Agent mit Begründung (`strategy`) zur Suche innerhalb der Seite, zum nächsten ungeöffneten Treffer oder zu einer neuen Anfrage. Fortschreitende Tabellen werden weiter gelesen. `findings` hält bestätigte Textstellen mit Fakt-ID und Quelle fest und übersteht Kontextkürzungen.
- Kleine Modelle und Fehler: Eine am Ausgabelimit abgeschnittene Planerausgabe wird nie ausgeführt; der eine Wiederholungsversuch fordert nur die nächste typisierte Aktion (höchstens zwei kurze Planpunkte, keine Quelltexte). Fehler tragen `error_kind` (Ausgabelimit, Kontext, JSON, Schema, lokales Modell, externer HTTP-Fehler, Timeout, Verbindung, leere Quelle, blockierte Wiederholung). Modellfehler werden einmal als `model_error` mit Rolle, Modell, Phase, Versuch und Dauer protokolliert; `planner_error` verweist mit `same_cause` darauf, `diagnose` zählt sie nicht doppelt. Leere Fehlertexte nennen Typ und Stelle. Wird ein wiederholt abgelehnter Entwurf geleert, bleibt die erste konkrete Ursache erhalten.
- `export-tasks --run-id X --out gaia20.json` rekonstruiert die Aufgabenliste eines Laufs (task_id, question, Level, file_name) ohne Antworten und überschreibt keine Datei.

Offline nachgeprüft (aufgezeichnete Belege, aktueller Code): Der Dialog-Entwurf ist belegt, die Sporttabelle ergibt den Wert aus der vollständigen Tabelle, beide Fehlfreigaben sind gesperrt, die übrigen zehn gestützten Ergebnisse unverändert. Nicht prüfbar hier: echte Modellantworten (kein Ollama), Live-Suche (Netz gesperrt), Videobilder, Windows.

Offen: Die Fehlermuster Nominierung, Beruf (Umschreibung wie „horse doctor“), zwei Serien, Aufbewahrungsort, Spielerregister und Wettbewerb profitieren nur von den allgemeinen Mechanismen (Seitenwechsel, Befundliste, Fehlerarten); eigene Regeln dafür gibt es nicht. Eine reservierte Korrekturrunde vor dem Schrittlimit ist nicht umgesetzt.

## Prüfung vom 18.12.2026 (Auftrag nach Lauf 8)

Unter Python 3.12.3 bestanden 463 Tests, davon 30 neue in `tests/test_run8_requirements.py` mit Positiv- und Gegenfällen je Muster.

## Auswertung von Lauf 8 (18.12.2026)

Basis `daa39c3`, gleiche 20 Aufgaben und Modelle: 15 `ok`, 5 leere Antworten, keine falsche Freigabe in der Offline-Nachprüfung. Die Lehrbuchaufgabe aus Lauf 7 ist jetzt gelöst, dafür blieb die Rollenkette leer. Alle fünf leeren Aufgaben hängen an Suche und Seitenabruf, keine an einer Prüfung:

- Zu strenger Trefferfilter: Die 30-%-Schwelle aus PR 9 verwarf passende Treffer mit fremdsprachigem oder knappem Titel (Rollenkette, Fundort). Treffer werden jetzt nach gemeinsamen Begriffen mit Frage und Suchanfrage sortiert statt gefiltert; nur Treffer ganz ohne gemeinsamen Begriff entfallen.
- Gestörte Suchanbieter: Waren die Hauptanbieter pausiert, kam nur Volltext-Rauschen zurück, und die Suche galt danach als erledigt. Solche Teilergebnisse werden nicht mehr zwischengespeichert, und dieselbe Suche darf einmal wiederholt werden, sobald andere Aufrufe neue Belege gebracht haben. Das gilt auch für komplett gescheiterte Suchen.
- Abrufe mit HTTP 403 oder 422: Jeder gescheiterte neue Seitenabruf zählte als Stillstand, sodass der Agent nach vier Fehlern aufgab, obwohl weitere Treffer offen waren. Solange ungeöffnete Treffer bleiben, zählt ein solcher Fehler nicht mehr als Stillstand; das Schrittlimit begrenzt weiter.
- Wiederholte automatische Seitenaufrufe wurden nicht mehr umgelenkt, sobald derselbe Aufruf schon einmal automatisch ersetzt worden war. Jetzt öffnet auch dann der nächste ungeöffnete Treffer.

Offen bleibt, dass manche Statistikseiten den Abruf ablehnen (HTTP 403/422). Die Suchauszüge enthalten zwar Zahlen, gelten aber bewusst nicht als Primärbeleg.

## Prüfung vom 18.12.2026 (nach Lauf 8)

Unter Python 3.12.3 bestanden 433 Tests, darunter Ablauftests für eine Suche, die beim ersten Mal nur Rauschen liefert, und für mehrere scheiternde Seiten vor dem passenden Treffer.

## Auswertung von Lauf 7 (18.12.2026)

Basis `404a65d`, gleiche 20 Aufgaben und Modelle: 15 `ok`, 5 leere Antworten, keine falsche Freigabe in der Offline-Nachprüfung. Die späte Freigabe nach Stopp (`late_accept`) bei der Rollenkette ist belegt: Code- und Modellprüfung zitieren die Besetzungszeile, die Kurzform des Vornamens ist über die Identitätsprüfung mit dem Darsteller aus der zweiten Quelle verbunden. Ursachen der leeren Antworten und Korrekturen:

- Wiederholte Aufrufe ohne Ergebnis: Der Planer wiederholte eine gescheiterte Suche oder eine Seite mit HTTP-Fehler, obwohl eine frühere Suche passende, nie geöffnete Treffer hatte (zwei Aufgaben ohne Primärbeleg). Ein blockierter Wiederholungsaufruf öffnet jetzt den nächsten passenden Treffer früherer Suchen, neueste Suche zuerst, Hosts mit bereits gescheiterten Abrufen zuletzt.
- Unpassende Treffer: Ein Suchanbieter lieferte Volltexttreffer ohne Bezug zur Anfrage, die nacheinander geöffnet wurden. Treffer müssen jetzt mindestens 30 % der Suchbegriffe in Titel, Auszug oder URL teilen; passt keiner, wird nur der oberste geöffnet.
- Statistikseite mit HTTP 422: Der Agent blieb danach bei Seiten ohne die gesuchten Spalten. Durch die Trefferreihenfolge nach gescheiterten Hosts kommt jetzt die Statistikseite eines anderen Anbieters aus derselben Suche an die Reihe.
- Ländercode: Die Code-Liste war geöffnet, aber nur als Ausschnitt ohne Kopfzeile. Ist die Seite selbst eine Code-Liste des verlangten Systems (Adresse oder Seitenanfang), gilt die erste Zelle der Zeile mit dem Namen als Code.

## Prüfung vom 18.12.2026 (nach Lauf 7)

Unter Python 3.12.3 bestanden 431 Tests, darunter ein Ablauftest, in dem der Planer eine erfolglose Suche wiederholt und der Agent trotzdem den passenden früheren Treffer öffnet, ohne den unpassenden zu öffnen.

## Auswertung von Lauf 6 (18.12.2026)

Basis `5bcec96`, gleiche 20 Aufgaben und Modelle: 12 `ok`, 8 leere Antworten (`partial`), 1.758 s. Neu freigegeben wurden fünf Aufgaben, die in Lauf 5 offen waren (Liste, Tabellensumme, Ort, historische Staatszugehörigkeit, Rolle im Zeilenkopf). Dafür gingen fünf Freigaben aus Lauf 5 verloren. Keine davon wurde falsch freigegeben, sie endeten leer. Ursachen und Korrekturen (generisch, ohne Aufgaben-IDs, Eigennamen oder erwartete Antworten):

- Videospitze: Eine Beobachtung galt nur als bestätigt, wenn kein Bild im weiten Fenster deutlich weniger Arten zeigte. Jetzt bestätigt ein Bild innerhalb von zwei Sekunden mit höchstens einer Art weniger die Spitze. Ohne nahe Bilder gilt die alte Regel, ausgeschlossene Einzelsprünge bleiben ausgeschlossen.
- Zitate aus JSON-Ergebnissen (etwa `involved: ["b", "e"]`) wurden nicht gefunden, weil Anführungszeichen und Klammern abwichen. `locate` sucht nach dem strengen Vergleich ein zweites Mal ohne Satzzeichen.
- Antwort auf eine zitierte Zeile: Neues Muster `reply` und eine Code-Prüfung, die die Antwort in den Worten direkt nach der zitierten Zeile des Transkripts sucht. Hat der Prüfer insgesamt zugestimmt, aber eine Bedingung „offen“ gelassen und dabei genau den Beleg mit der Antwort zitiert, blockiert das nicht mehr, sofern eine Code-Prüfung dieselbe Antwort belegt. Widersprüche blockieren weiter.
- Förderkennung: Danksagungen kürzen Autoren oft auf Initialen („Work by A.B.C.“). Die Prüfung akzeptiert jetzt die Initialen der genannten Person. Andere Initialen bleiben ein Widerspruch. Links wie „Full text PDF“ oder „ePub“ werden nicht mehr als Titel gesucht, PDF- und HTML-Fassung derselben DOI gelten als dieselbe Publikation, ePub-Links werden nicht geöffnet.
- Rangfolge mit Ländercode: Eine Sportartenliste („(6 events)“) wurde als Teilnehmerzahl gelesen. Listen der Form `ABC = 1, DEF = 1` werden jetzt als Einträge mit Code erkannt, Listen mit „number of X“ für ein anderes X zählen nicht, und ohne passenden Kontext gibt es keine Auswahl. Ist der Gewinner bereits ein Code, entfällt die Code-Suche, Gleichstände werden alphabetisch nach Code entschieden.
- Seitenschleife: Der Planer wiederholte dieselbe Seite, und jeder Wiederholung folgte der nächste Abschnitt, bis das Schrittlimit erreicht war. Nach vier Abschnitten einer Seite öffnet der Agent zuerst die übrigen Suchtreffer.
- Gescheiterte lange Suche: Ersatzsuchen nahmen bisher den Text der fehlenden Angabe („The exact URL or title …“). Jetzt wird aus der Frage eine kurze Suche mit Namen, Kennungen und nummerierten Abschnitten gebildet, auch wenn die erste Suche gar kein Ergebnis hatte.

Offline-Nachprüfung mit den Belegen der Läufe 4 bis 6 (nur lokal): Die fünf falschen Freigaben aus Lauf 4 bleiben widersprochen oder offen. Für Video, JSON-Zitat, Antwortzeile, Förderkennung und Ländercode bestehen die Kandidaten aus den protokollierten Belegen jetzt die Code-Prüfungen; die Freigabe hängt weiter auch vom Modellprüfer ab. Ob die Suchkorrekturen die zwei Aufgaben ohne Primärbeleg lösen, zeigt erst ein Live-Lauf.

## Prüfung vom 18.12.2026 (nach Lauf 6)

Unter Python 3.12.3 bestanden 427 Tests. Neu ist `tests/test_run6_regressions.py` mit synthetischen Daten für jede Korrektur, jeweils mit einem Fall, der weiterhin blockieren muss.

## Auswertung von Lauf 5 (17.12.2026)

Basis `e7b58fb`, 20 Aufgaben, `qwen3:8b` und `qwen2.5vl:3b`: 13 `ok`, 7 leere Antworten (`partial`), mindestens eine Freigabe fachlich falsch, zwei unklar. 225 Modellaufrufe (124 Text, 101 Vision), 492.752 Tokens, 1.653 s, davon 999 s in den sieben ungelösten Aufgaben. Die fünf falschen Freigaben aus Lauf 4 kamen nicht wieder.

Befunde und Korrekturen (generisch, ohne Aufgaben-IDs, Eigennamen oder erwartete Antworten):

- Excel (P0): Das Profil scheiterte, weil die Datei eine falsche Bereichsangabe hatte und nur Zelle A1 gelesen wurde. Danach gab der Prüfer eine einzelne Zelle als Gesamtsumme frei. Jetzt Datenstrom-Lesen mit festen Grenzen und Vollständigkeitsangabe, Spaltenentscheidung je Kopf, Summe durch Code mit Nachweis und eine Code-Prüfung, nach der eine Zelle keine Summe belegt. Mit den protokollierten Zellen und falscher Bereichsangabe nachgebaut, werden alle Datenzeilen und Speisenspalten vollständig erfasst.
- Rolle im Spaltenkopf, zwei Relationen über eine Kurzform des Namens, „St.“ als Satzende: siehe ARCHITECTURE.md, Abschnitt Arbeitsaufträge.
- Teilbelege: Rangfolge ohne Code, nie geöffnete Publikationslinks und Listen mit heutigen Ländernamen enden jetzt in einem konkreten Arbeitsauftrag statt in neuer allgemeiner Suche.
- Kleine Modelle: Die Liste mit 19 Elementen scheiterte an abgeschnittenem JSON ohne einen einzigen Werkzeugaufruf. Jetzt Gruppen zu sechs mit IDs. Bei der Zutatenliste fehlten gesprochene Beschreibungen. Das Video wurde mit Zitaten aus der Anweisung freigegeben; jetzt zählen nur echte Beobachtungs-IDs.

Offline-Nachprüfung mit den Belegen aus Lauf 5 (nur lokal): Der Kandidat aus der falschen Tabellenzeile wird widersprochen, der richtige Kandidat bleibt offen und nennt den zu öffnenden Artikel als nächste Aktion. Die Rolle in der zweiten Serie ist mit allen geöffneten Belegen belegt. Der Ortsname mit „St.“ steht in einem Satz. Die Zutatenliste würde mit den gesprochenen Beschreibungen ausgegeben. Bei Rangfolge, Publikation und historischer Staatszugehörigkeit fehlten im Lauf die nötigen Quellen; ob die neuen Arbeitsaufträge sie finden, zeigt erst ein Live-Lauf.

## Prüfung vom 17.12.2026 (nach Lauf 5)

Unter Python 3.12.3 bestanden 417 Tests (zuvor 356). Neu sind `tests/test_sheets.py`, `tests/test_relations.py`, `tests/test_work_orders.py` und `tests/test_model_boundary.py`, jeweils mit gültigem und widersprechendem Fall, stets zustimmendem Modellprüfer und vollem Pfad bis `results.jsonl` für die Tabellensumme. Simulierte Modellantworten belegen nur die Prüf- und Ablauflogik. `doctor` meldete 21 Werkzeuge und keinen erreichbaren Ollama-Dienst, `test-tools` bestand, `test-tools --web` war durch die Netzwerkrichtlinie der Cloud-Umgebung blockiert.

Offen: Live-Lauf 6 mit gleichen Modellen und neuer Run-ID, Wirkung der typisierten Werkzeugaufrufe mit echtem Ollama-Schema, Vergleich `GAIA_VIDEO_ADAPTIVE=1` gegen Standard, Spaltenentscheidung mit echtem Modell, Windows-Prüfung. Die Artennamen-Sonderregeln in `webagent/specialists.py` (Pinguin- und Gänsefilter) sind ältere Eigennamen-Regeln und sollten durch eine allgemeine Plausibilitätsprüfung ersetzt werden.

## Auswertung von Lauf 4 (17.12.2026)

20 Aufgaben mit `qwen3:8b` (Text) und `qwen2.5vl:3b` (Vision): 11 `ok`, 9 `partial`, davon 6 ohne Antworttext. Mindestens 5 der 11 Freigaben waren fachlich falsch. 233 Modellaufrufe, 572.336 gemeldete Tokens, 1.544 s Aufgabenzeit, davon 883 s für drei Aufgaben. Der exakte Commit des Laufs ist in den Protokollen nicht belegt; Referenz der Analyse ist `73b2189`.

Ursachen der falschen Freigaben und Korrekturen (generisch, ohne Aufgaben-IDs oder Eigennamen):

- Nominierung: Der Prüfer akzeptierte die Person, die einen Eintrag *beförderte*, als nominierende Person, aus einem Abschnitt ohne Bezug zum Thema. Jetzt muss die Rolle im selben Eintrag an die Antwort gebunden sein und der Eintrag das Thema betreffen.
- Beruf: Der Name stammte aus den Seitenmetadaten. Die entscheidende Berufsbezeichnung stand bei Zeichen 3.309 und fiel durch die Kürzung auf 1.350 Zeichen je Fakt weg. Jetzt verbindet ein Satz im Fließtext Person und Beruf (mit Synonymen), und die Belegfenster behalten späte Passagen.
- Zwei Serien: Ausgegeben wurde der Schauspieler (Zwischenschritt) statt seiner Rolle in der Zielserie. Jetzt widerspricht eine Antwort, die zum Namen des Zwischenschritts gehört.
- Sportstatistik: Die Zahl stammte aus dem Fließtext über einen anderen Spieler. Jetzt wählt Code die führende Zeile der passenden Saisontabelle und liest die Zielspalte derselben Zeile; ohne Tabelle bleibt die Bedingung offen.
- Historischer Staat: Gewählt wurde eine Zeile mit einem bestehenden Staat. Jetzt prüft Code Zeitraum und damaligen Status; bei genau einer Zeile wird die Antwort abgeleitet.

Weitere Korrekturen: abgelehnte Kandidaten mit Belegversion, `partial` mit leerem Antwortfeld und getrenntem Entwurf, Fragelisten als erlaubte Eingabemenge mit Entscheidung je Element, Werkzeugname im JSON-Feld (Audio), ungefiltertes Starttranskript, Excel-Profil und `sheet_total`, begrenzte Python-Ausführung, Verknüpfungstabellen, Rangfolgen mit Gleichstand und Code, „St.“ nur als Ortsname, Links mit Linktext, Bestätigung kurzer Spitzen im Video. Details in ARCHITECTURE.md und TOOLS.md.

Offline-Nachprüfung mit den Belegen aus Lauf 4 (nur lokal, nicht im Repository): Alle fünf falschen Freigaben werden jetzt im Code abgelehnt (`contradicted` bzw. `open`), eine davon wird stattdessen aus der Tabelle korrekt abgeleitet. Die übrigen Freigaben (Albenzählung, Rückwärtstext, Transkriptdialog, Register) behalten ihren Status. Die Verknüpfungstabelle der Kommutativitätsfrage liefert zwei Elemente statt aller fünf.

## Prüfung vom 17.12.2026 (nach Lauf 4)

Unter Python 3.12.3 bestanden 356 Tests (zuvor 306). Neu sind `tests/test_false_approvals.py` (fünf Muster mit positiver Gegenprobe, wörtlich vorkommender falscher Antwort, stets zustimmendem Modellprüfer, fehlendem zweitem Beleg und wiederholter Ablehnung) und `tests/test_tool_paths.py` (Belegfenster, Listen, Rangfolgen, Excel, Audio, Python, Video, Bericht). Simulierte Modellantworten belegen nur die Prüflogik, keine Verbesserung des Modells. `doctor` meldete 21 Werkzeuge und keinen erreichbaren Ollama-Dienst, `test-tools` bestand, `test-tools --web` war in der Cloud-Umgebung durch die Netzwerkrichtlinie blockiert.

Offen: Wiederholung der 20 Aufgaben mit neuer Run-ID und echter lokaler Inferenz, isolierter Vergleich der neuen Planer- und Prüferanweisungen gegen die alten, Test unbekannter Varianten mit echtem Modell, Whisper-Transkription (Ausschluss irrelevanter Rezeptteile hängt vom Modell ab), Videospitzen mit echten Bildern und Windows-Prüfung.

## Prüfung vom 17.12.2026 (vor Lauf 4)

Unter Python 3.12.16 bestanden 278 Tests, ausgehend von 245. Der synthetische Test in `tests/test_historical_roster.py` führt Suche, Revisionsabruf, Tabellenfilter und Prüfung über FastMCP und LangGraph aus. Simulierte Modell- und HTTP-Antworten belegen die Auswahl der älteren Revision und die Ablehnung eines unbelegten Stands. `doctor` meldete 20 Werkzeuge und keinen erreichbaren Ollama-Dienst. `test-tools` prüfte Rechner und Datumsdifferenz. Ein Live-Lauf mit Qwen und die Prüfung unter Windows stehen aus.

## Früherer Prüfstand

Geprüft unter Linux mit Python 3.12.14, vier CPU-Kernen und 32 GiB Speicher. 232 Tests bestanden. pip check erfolgreich. FastMCP erkannte 18 Werkzeuge. test-tools prüfte Rechner und Datumsdifferenz. Der synthetische Lauf smoke01 löste zwei Rechenaufgaben und übersprang beide bei resume. Keine GAIA-Wertung. Ollama meldete keine Modelle und HTTP 404 für die Sprachfrage. Stockfish fehlte. Kein Live-Test mit Whisper, YouTube, Vision, Webrecherche oder GAIA-Kursdaten. Windows nicht ausgeführt.

## Prioritäten für die Fortsetzung

1. Mit einem vorhandenen Modell `python -m gaia_agent doctor` und `python -m gaia_agent ask "What is the capital of Iceland?" --trace` ausführen. Modellrouting, Kontextüberlauf und Quellenbezüge an öffentlichen Fragen prüfen. Bei hoher Belegung die Ereignisse `context_overflow` und bei tatsächlicher Kürzung `context_trim` kontrollieren.
2. Einen autorisierten, nach Split getrennten Datensatz und versionspassenden offiziellen Scorer anbinden. Vorher nur lokalen Exact Match berichten. Neue Kursläufe versuchen den Abruf fehlender Anhänge. Der Abruf wurde mit simulierten Antworten getestet, die Cloud erhielt HTTP 403 von der Kurs-API. Fingerprints, Quantisierung, CSV-Export, Verification Gain/Loss, Recovery Rate und kontrollierte V0–V9-Ablationen fehlen.
3. Belege in atomare Fakten mit Widerspruchsstatus überführen. Aktuell gibt es begrenzte Textausschnitte und lexikalische Auswahl. Hybridranking und paralleles Laden sind im alten Recherchepfad. Dynamische Budgeterweiterung, unabhängige Alternativlösung und vollständige rollenbasierte Modellverfügbarkeit fehlen.
4. OCR und Vision mit lokalen Modellen testen, Stockfish installieren und Schachvarianten gegenprüfen. Audio benötigt bereits gecachte Gewichte. Erweiterte Videoanalyse und vollständig isolierte Codeausführung fehlen. Vor Einsatz mit nicht vertrauenswürdigen Dateien harte Prozessgrenzen und zusätzliche Sicherheitstests ergänzen.
5. Tests mit `python -m pytest -q` und den synthetischen Beispielen wiederholen. Keine geheimen Daten in Logs oder Versionskontrolle übernehmen.
