# MCP-Werkzeuge

Start mit `python -m gaia_agent.tools` über stdio. Der Graph verwendet FastMCP im selben Prozess. `python -m gaia_agent tools` zeigt die Eingabeschemas. Die Registrierung garantiert keine verfügbaren externen Dienste. Strukturierte Werkzeugereignisse mit Dauer und Fehlerklasse entstehen im Graphen. Direkte MCP-Aufrufe liefern werkzeugspezifische Daten.

| Namen | Funktion und Voraussetzungen |
|---|---|
| web_search | Bei weniger als drei Treffern einen weiteren Anbieter anfragen. Bis zu sechs eindeutige URLs, davon bis zu drei angereichert. `provider` ist eine Liste. `GAIA_SEARCH_REGION` hat den Standard `wt-wt`. |
| open_source | Öffentliche HTML- oder PDF-Quelle mit Zeichenoffset. `max_chars` begrenzt den Ausschnitt innerhalb von `GAIA_FACT_CHARS` (3600). Der Lesecache hält pro Leser bis zu 32 Einträge für 600 Sekunden, getrennt nach URL und Stand. Bei längeren Seiten enthält das Ergebnis `outline` (Überschriften und Tabellenköpfe mit Offsets). |
| wiki_revision | Wikipedia-Titel, Datum und optional Sprache (en) sowie Zeichenoffset. ISO-Datum, Monatsname mit Jahr oder Jahr allein. Monats- und Jahresangaben schließen den letzten Tag ein. Bei fehlender Revision wird ein passender Wayback-Stand versucht. |
| table_find | URL oder Wikipedia-Titel und Suchtext. Optional `key_column`, `date` und Zeilenoffset. Liefert bis zu 30 ganze Zeilen einschließlich exakter numerischer Nachbarn. Diakritika und Großschreibung werden beim Vergleich ignoriert. Quelle und Fortsetzung stehen in den MCP-Metadaten. |
| reverse_text | Kehrt die Reihenfolge der Zeichen lokal um, maximal 2000 Zeichen |
| calculate, symbolic_math | Dezimalformeln und lineare Gleichungen mit ganzzahligen Koeffizienten |
| date_difference, age_at_date | Differenz in Tagen und vollendete Lebensjahre aus ISO-Daten |
| statistics, unit_convert, geo_distance | Mittelwert, Median, Summe, ausgewählte Längen und Massen, Kugeldistanz |
| pdf_find, sheet_read, table_query | PDF-Text mit Seitenzahl, XLSX bis 400 Zellen, UTF-8-CSV mit exaktem Filter |
| youtube_transcript | Untertitel mit Zeitfenster und Sprachpriorität über youtube-transcript-api |
| transcribe_file, video_frame | Lokales faster-whisper mit vorhandenen Gewichten, FFmpeg für Einzelbilder. Nicht streambare Container können fehlschlagen. |
| board_fen, chess_best_move | Orientierung und FEN mit chess, Varianten über lokale Stockfish-UCI-Engine |

Aus dem ZIP stammen die Adapter für Untertitel, Dateien, Medien und Schach. Die parallele Webimplementierung wurde wegen des vorhandenen Quellenschutzes nicht übernommen. Lokale Dateien sind auf 25 MB und ZIP-Inhalte auf 1000 Einträge und 64 MB deklarierte Größe begrenzt. Keine freie Python-Ausführung ohne isolierte Sandbox. Scans benötigen eine noch fehlende OCR-Anbindung. Stockfish muss im PATH oder über STOCKFISH_PATH erreichbar sein.

## Anhänge und Tabellen (seit Lauf 4)

- Audio: Beim Start liest `transcribe_file` das ungefilterte Transkript. Findet ein späterer Suchbegriff nichts, liefert das Werkzeug einmal das ungefilterte Transkript (`fallback`). Weitere Segmente über `next_offset`. Fehler werden unterschieden: `missing_model`, `broken_file`, `empty_transcript`. Ausgeschriebene Zahlen stehen zusätzlich als Ziffern in `transcript_digits`.
- Steht im Werkzeugfeld ein JSON-Objekt, wird es nur bei genau einem angebotenen Werkzeugnamen und konfliktfreien Argumenten übernommen (`split_tool`), sonst folgt eine Korrekturrunde. Der Dateiname kommt immer aus der Aufgabe.
- Excel und CSV: Die `<dimension>`-Angabe einer XLSX-Datei wird nur gemeldet (`declared_range`), nicht übernommen, denn sie kann fehlen oder falsch sein (`A1:A1`). `sheet_grid` liest alle gespeicherten Zeilen im Datenstrom bis zum Datenende, begrenzt auf 100.000 besuchte Zeilen, 2 Mio. besuchte Zellen und 20.000 gefüllte Zellen. Wird eine Grenze erreicht, meldet das Profil `complete: false` mit Grund, und `sheet_total` verweigert die Summe. Es gibt keine stille Kürzung auf eine Zelle oder 200 Spalten. Formeln ohne gespeicherten Wert werden als `uncached_formulas` gemeldet und nie als leer gezählt. Die Kopfzeile ist die erste Zeile mit mindestens zwei Textzellen über Zahlenzeilen, die Beschriftungsspalte die erste Textspalte. Summenzeilen und Spalten namens Total gelten als Aggregate und werden nicht mitsummiert. `sheet_total` liefert einen prüfbaren Nachweis: Blatt, genutzter Bereich, Kopfzeile, Datenzeilen, Bereich, Summandenzahl, fehlende Zellen und Teilsumme je Spalte, ausgeschlossene Spalten, übersprungene Summenzeilen und die `Decimal`-Summe. Bei einer Summenfrage zu einem Tabellenanhang entscheidet ein kurzer Klassifikationsaufruf jede Zahlenspalte (einschließen, ausschließen, offen), dann summiert Code genau diese Spalten. Eine Summenantwort wird nur mit einem vollständigen Nachweis freigegeben, dessen Spalten der entschiedenen Auswahl entsprechen. Eine einzelne Zelle oder ein Teilbereich widerspricht. Eine ausdrücklich genannte Zelle („cell D14“) bleibt erlaubt. `calculate` lehnt Ausdrücke mit mehr als zwölf Zahlen ab.
- Gesprochene Aufzählungen: `phrases.py` trennt Menge und Einheit von den beschreibenden Wörtern („two cups of finely chopped red onions“ → „finely chopped red onions“). Fehlt einem Listeneintrag eine gesprochene Beschreibung, setzt Code die Originalform ein und sortiert neu, sofern die Aufgabe keine Vereinfachung verlangt. Das automatisch gelesene Transkript zählt als erledigter Aufruf und wird nicht erneut erzeugt.
- Python: `sandbox.py` prüft das Programm statisch (Modul-Allowlist, kein Datei-, Prozess-, Netz- oder Reflexionszugriff) und führt es dann zweimal isoliert aus (`-I -S`, leerer Temp-Ordner, minimale Umgebung, 10 s, Ausgabegrenze, unter Linux CPU- und Speichergrenzen, `time.sleep` ohne Wartezeit). Unterschiedliche Ausgaben gelten als nicht reproduzierbar. Ein Rechneraufruf mit einer Konstante belegt kein Programmverhalten.
- Verknüpfungstabellen in der Frage: `tables.commutativity` vergleicht jedes ungeordnete Paar in beiden Richtungen und gibt die Vereinigung der beteiligten Elemente aus.
- Ortsnamen: „St.“, „Mt.“ und „Ft.“ gelten nur direkt vor demselben Namen als „Saint“, „Mount“ und „Fort“. Zahlen gelten bei gleichem Wert als gleich (`47750` = `47750.00`). Es gibt keine unscharfe Zahlensuche.

## Videoanalyse in gaia_agent

Bei Fragen nach der Höchstzahl gleichzeitig sichtbarer Arten mit einem YouTube-Link verwendet der Agent das lokale Bildmodell `VISION_MODEL` (Standard `qwen2.5vl:3b`). Er liest zuerst `gaia-files/VIDEO_ID.mp4` oder die gleichnamige Datei im Ordner `GAIA_DATA`. Falls ein Download gestattet ist, erlaubt `$env:GAIA_VIDEO_DOWNLOAD = "1"` in PowerShell einen temporären Abruf per yt-dlp. Für die Verarbeitung werden die optionalen Medienabhängigkeiten aus `.[gaia]` benötigt.

FFmpeg extrahiert aus den ersten fünf Minuten ein Bild pro Sekunde. Das Modell prüft standardmäßig bis zu 24 verteilte Bilder. `GAIA_VIDEO_FRAMES` erlaubt 1 bis 300. Kurze Szenen können fehlen. Der Prüfer erhält die Bildanzahl, den beobachteten Höchstwert und die dort erkannten Arten. Er kann die Antwort bei ungenügender Abdeckung ablehnen. Bei deaktivierten Untertiteln wird das Transkriptwerkzeug für die restliche Aufgabe aus der Auswahl entfernt.

Jede bewertete Sekunde wird eine Beobachtung mit ID (`t12`), Sekunde, Arten, Anzahl, Bestätigung und Zahl der geprüften Nachbarsekunden. Der Prüfer muss die IDs nennen, auf die er sich stützt (`VideoVerdict`). Code gibt den Höchstwert nur frei, wenn eine zitierte, existierende Beobachtung ihn zeigt, bestätigt ist und ihre Nachbarsekunden geprüft wurden. Erfundene IDs, Zitate aus Anweisungen und unbelegte Maxima ergeben einen Entwurf. Vorverarbeitung (`prepare_ms`) und Modellzeit (`model_ms`) werden getrennt gemessen. Mit `GAIA_VIDEO_ADAPTIVE=1` erhält ein unauffälliges Bild nur einen Durchgang; Bilder, die das Maximum anheben könnten oder Familien aufzählen, erhalten alle `GAIA_VIDEO_VOTES` Durchgänge. Standard bleibt aus, bis ein Vergleichslauf gleiche Qualität zeigt.

Vor dem Verwerfen einer Spitze werden die Nachbarbilder (±2 s) zusätzlich geprüft (`review_peaks`). Eine Spitze zählt, wenn jede ihrer Arten auch in einem dieser Nachbarbilder erscheint. Aufzählungen ganzer Familien und Bilder in der Schlusssequenz, die das Maximum anheben würden, werden mit Grund (`enumeration`, `closing_zone`, `unconfirmed_spike`) getrennt von den Rohwerten protokolliert. Ein nicht bestätigter Stichprobenwert ist eine Untergrenze: Er steht als `draft`, das Antwortfeld bleibt leer.


## Quellenhistorie (seit Lauf 10)

`gaia_agent/reliability.py` speichert lokal in SQLite nur technische Angaben: Host, Pfad ohne Query und Fragment, Fehlerart, HTTP-Status, Zeit, Dauer, letzte erfolgreiche Nutzung und Pausenende. Keine Seiteninhalte, Suchanfragen oder Antworten. HTTP 404/410 pausiert nur den Pfad (7 Tage), 401/403 den Pfad für 6 Stunden. Timeouts, Verbindungsfehler, HTTP 202/429 und 5xx pausieren den Host 120 bis 300 Sekunden, bei Folgefehlern verdoppelt bis höchstens eine Stunde; ein Erfolg hebt die Pause auf. Leere `find`-Treffer und intern blockierte Aufrufe zählen nicht. Ein pausierter Abruf wird ohne Anfrage als `source_paused` gemeldet. Abschalten mit `GAIA_SOURCE_HISTORY=off`, für Vergleichsläufe eine eigene Datei je Lauf setzen. `doctor` zeigt Pfad, aktive Pausen und Hosts.

## Seitenabruf und Argumentprüfung (seit Lauf 11)

`open_source` normalisiert jede URL (Schema und Host klein, mobile Wikipedia → Desktop, Standardport, Fragment und Tracking-Parameter entfernt, Query sortiert) und liest über `fetching.read_with_policy`:

| Fehler | Reaktion |
| --- | --- |
| 500–504 | bis zu zwei Wiederholungen mit Backoff 0,5 s und 1 s |
| Timeout | eine Wiederholung |
| 429/202 | einmal warten, `Retry-After` höchstens 8 s, sonst 1 s |
| leerer Inhalt | einmal im anderen Extraktionsmodus lesen (Volltext ↔ nur Tabellen, `extraction=alternative`, nicht bei `as_of`) |
| 400/422 | keine Wiederholung, Hinweis: Argumente und URL prüfen |
| 401/403/451 | keine Wiederholung, Hinweis: frei zugängliche Alternativquelle suchen; nach zwei gesperrten Pfaden wird der Host im Lauf pausiert (Zugriffsbeschränkungen werden nicht umgangen) |
| 404/410 | Hinweis: neue URL recherchieren |

Eine im Lauf gescheiterte URL wird 30 Minuten lang nicht erneut abgerufen („BLOCKED earlier failure in this run“). Erfolge und Fehler je Domain stehen in `diagnostics.domains` der Ergebnisse. Die Fehlermeldung nennt Status, Host, Anzahl der Versuche und die empfohlene Alternative; der Graph wiederholt solche Meldungen nicht noch einmal.

Vor jedem Werkzeugaufruf prüft `toolcheck.check_arguments` die Argumente gegen das MCP-Schema. Unbekannte Namen (Tippfehler), fehlende Pflichtfelder und falsche Typen werden ohne Aufruf abgelehnt (`MODEL_ARGUMENT_ERROR`, Planer erhält die Meldung). Verlustfreie Umwandlungen („3“ → 3 bei Integer) werden als `argument_repair` protokolliert. `test-tools` prüft alle Schemas sowie gültige und ungültige Aufrufe offline, `test-tools --llm` die Auswahl und Argumente des lokalen Modells.

## Werkzeugdaten aufzeichnen und wiedergeben

`scripts/tool_tape.py` umhüllt `fastmcp.Client.call_tool` und startet `python -m gaia_agent` aus einem wählbaren Checkout. `record` speichert jedes Werkzeugergebnis (auch Fehler), `replay` liefert nur Aufgezeichnetes (sonst Fehler „not recorded“), `replay-record` ruft Fehlendes live auf und ergänzt es. Modellaufrufe und Videobilder werden nicht aufgezeichnet. Die Bänder enthalten Seitentexte und bleiben lokal (`gaia-tapes/` ist von Git ausgenommen).

## Videostichprobe: Abdeckung

Jeder fehlgeschlagene Bildmodell-Durchgang wird mit Sekunde, Versuch, Fehlertyp und Originalmeldung protokolliert (`frame_error`, `failed_samples`); es wird keine Ursache ergänzt. `video_coverage` nennt angeforderte, tatsächlich ausgewertete und nicht ausgewertete Sekunden. Liegt der ausgewertete Anteil des Rasters unter `GAIA_VIDEO_MIN_COVERAGE`, gilt das Maximum nur als Untergrenze (Entwurf, keine Antwort).
