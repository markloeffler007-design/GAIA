"""Optional live test using local Ollama with a fictional search fixture."""

import asyncio
import os

from webagent.agent import REVIEWER, Verdict, build_graph, generate


async def fixture(query):
    assert query.strip()
    return [
        {
            "url": "https://example.org/stadt",
            "title": "Bürgermeisteramt Musterbrück",
            "excerpt": "Die Stadt Musterbrück hat am 3. Januar 2026 Lena Roth zur Bürgermeisterin gewählt.",
        }
    ]


async def main():
    graph = build_graph(fixture)
    math = await graph.ainvoke({"question": "Was ergibt 17 mal 23?"})
    assert "391" in math["result"], math
    print("Rechnung freigegeben.")
    web = await graph.ainvoke(
        {
            "question": "Finde mit der Websuche heraus, wer am 3. Januar 2026 in Musterbrück zur Bürgermeisterin gewählt wurde."
        }
    )
    assert "Lena Roth" in web["result"] and "https://example.org/stadt" in web["result"], web
    print("Testtreffer mit Quelle ausgegeben.")
    model = os.getenv("REVIEW_MODEL") or os.getenv("MODEL", "qwen3:4b")
    verdict = await generate(
        model,
        REVIEWER,
        {"frage": "Wie viel ist 2+2?", "entwurf": "2+2 ist 5.", "treffer": []},
        Verdict,
    )
    assert not verdict.correct
    print("Falsche Rechnung abgelehnt.")


if __name__ == "__main__":
    asyncio.run(main())
