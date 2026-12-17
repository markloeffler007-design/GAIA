# MCP-Werkzeuge

Start mit `python -m gaia_agent.tools` über stdio. Der Graph verwendet FastMCP im selben Prozess. `python -m gaia_agent tools` zeigt die Eingabeschemas. Die Registrierung garantiert keine verfügbaren externen Dienste. Strukturierte Werkzeugereignisse mit Dauer und Fehlerklasse entstehen im Graphen. Direkte MCP-Aufrufe liefern werkzeugspezifische Daten.

| Namen | Funktion und Voraussetzungen |
|---|---|
| web_search | Bei weniger als drei Treffern einen weiteren Anbieter anfragen. Bis zu sechs eindeutige URLs, davon bis zu drei angereichert. `provider` ist eine Liste. `GAIA_SEARCH_REGION` hat den Standard `wt-wt`. |
| open_source | Öffentliche HTML- oder PDF-Quelle mit Zeichenoffset. `max_chars` begrenzt den Ausschnitt innerhalb von `GAIA_FACT_CHARS` (3600). Der Lesecache hält pro Leser bis zu 32 Einträge für 600 Sekunden, getrennt nach URL und Stand. |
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

## Videoanalyse in gaia_agent

Bei Fragen nach der Höchstzahl gleichzeitig sichtbarer Arten mit einem YouTube-Link verwendet der Agent das lokale Bildmodell `VISION_MODEL` (Standard `qwen2.5vl:3b`). Er liest zuerst `gaia-files/VIDEO_ID.mp4` oder die gleichnamige Datei im Ordner `GAIA_DATA`. Falls ein Download gestattet ist, erlaubt `$env:GAIA_VIDEO_DOWNLOAD = "1"` in PowerShell einen temporären Abruf per yt-dlp. Für die Verarbeitung werden die optionalen Medienabhängigkeiten aus `.[gaia]` benötigt.

FFmpeg extrahiert aus den ersten fünf Minuten ein Bild pro Sekunde. Das Modell prüft standardmäßig bis zu 24 verteilte Bilder. `GAIA_VIDEO_FRAMES` erlaubt 1 bis 300. Kurze Szenen können fehlen. Der Prüfer erhält die Bildanzahl, den beobachteten Höchstwert und die dort erkannten Arten. Er kann die Antwort bei ungenügender Abdeckung ablehnen. Bei deaktivierten Untertiteln wird das Transkriptwerkzeug für die restliche Aufgabe aus der Auswahl entfernt.
