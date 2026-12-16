# Architektur

Die bestehende CLI webagent.gaia verwendet für Textfragen webagent.workflow mit LangGraph, BM25, optionalen Embeddings und Quellenprüfung. Für Anhänge und Medien gibt es einen getrennten Lösungsweg. Die alte runs.json enthält Antworten und Traces, aber keine unabhängige lokale Evaluation. Der alte MCP-Server bietet Websuche und Rechner. Es lagen keine früheren Benchmark-Logs im Checkout.

Der neue Einstieg gaia_agent verwendet denselben lokalen Modellclient, die vorhandenen Web- und Rechenfunktionen und den Antwortformatierer. Er hat einen eigenen Graphen. Ein arithmetischer Ausdruck geht direkt an den MCP-Rechner. Für andere Fragen bestimmt mode_for das Budget anhand von Länge, Anhang und Frageform. Die drei Modi unterscheiden sich derzeit im Schrittbudget.

1. plan erzeugt Teilaufgaben, offene Fakten und eine Aktion. memory.schedule prüft den Abhängigkeitsgraphen auf Zyklen. Die topologische Reihenfolge berät die nächste Planung. Die Ausführung erfolgt schrittweise.
2. act akzeptiert nur angebotene Werkzeuge und den konkreten Anhang. Der Supervisor merkt sich normalisierte Parameter, auch nach Fehlern. Erfolgreiche Ergebnisse erhalten eine ID. Der Kontext behält das neueste Ergebnis und vier lexikalisch passende Belege. Ein Ausschnitt ist auf 2400 Zeichen begrenzt.
3. ground übernimmt vollständige Antwortentwürfe aus calculate. Die Rechnung wird mit exakter Bruchrechnung gegengeprüft. Für zitierte Suchtreffer priorisiert calculation.py die Seiten mit den verwendeten Eingabewerten. Der Agent liest diese Seiten innerhalb des Schrittbudgets und übergibt die Ausschnitte zusammen mit dem Rechenergebnis an den Prüfer. Zahlenübereinstimmung hilft bei der Auswahl. Die Zuordnung zu Einheiten, Bezugsjahr und Fragestellung bleibt Aufgabe des Prüfers.
4. verify prüft Format und Verweise. Suchtreffer allein sind keine zitierfähigen Belege. Ein separater Modellaufruf prüft den Entwurf. Nach vier aufeinanderfolgenden Fehlschlägen oder Budgetende bricht der Graph ohne bestätigte Antwort ab.
5. Die Aufgabe besitzt einen eigenen Zustand. Der Benchmark schreibt Ereignisse und Ergebnisse nach der Aufgabe. Ein Neustart beginnt die unterbrochene Frage von vorn.

## Konfiguration

.env.example ist eine Referenz für Prozessvariablen. MODEL ist der Rückfallwert aller Textrollen. PLAN_MODEL plant, ANALYZER_MODEL kann die erste Entscheidung übernehmen, RESEARCH_MODEL folgt auf Websuche, EXTRACTION_MODEL auf Quellen und Dateitools, REASONING_MODEL verarbeitet sonstige Fakten, REVIEW_MODEL prüft. Bei Bildkontext übernimmt VISION_MODEL auch die Prüfung. EMBED_MODEL wird im bisherigen Hybridpfad verwendet. Die lokale API nutzt Port 11434. GAIA_DIRECT_STEPS, GAIA_PLANNED_STEPS und GAIA_DEEP_STEPS steuern die Budgets von 1 bis 100. GAIA_DATA begrenzt Dateien. GAIA_FILE_WEB=1 erlaubt externe Suche bei Anhängen und kann Inhalte an Dritte übertragen. SEARXNG_URL wählt einen eigenen Suchdienst. WHISPER_MODEL und STOCKFISH_PATH konfigurieren lokale Spezialwerkzeuge.

Nur öffentliche Fragen an Webtools übergeben. Inhalte und Trace-Dateien können sensible Daten enthalten. Keine Geheimnisse in Fragen, Dateien oder URLs einsetzen. MCP stdio nur für vertrauenswürdige Clients mit einem dedizierten Datenordner starten. Zeitlimits für asynchrone Aufrufe garantieren keinen Abbruch laufender nativer Threads.
