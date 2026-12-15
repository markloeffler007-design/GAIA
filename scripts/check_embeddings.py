import asyncio, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webagent.hybrid import Ranker, bm25

examples = [
    ("Where can I borrow novels?", "A municipal library lends books to residents."),
    ("What prevents tooth decay?", "Fluoride helps protect enamel against cavities."),
    (
        "What generates electricity from moving air?",
        "Wind turbines convert kinetic energy into power.",
    ),
    ("Who cares for sick canines?", "A veterinarian treats injured dogs."),
    ("Where can aircraft land?", "The airport has two runways."),
    (
        "What tool measures temperature?",
        "A thermometer displays how hot or cold a room is.",
    ),
]


async def main():
    r = Ranker(Path(folder) / "test.sqlite", [])
    docs = [d for _, d in examples][::-1]
    for i, (q, _) in enumerate(examples):
        best = await r.rank(q, docs, 1)
        print(q, best[0] == 5 - i, max(bm25(q, docs)), r.trace[-1], flush=True)
        assert r.trace[-1]["mode"] == "bm25+cosine" and best[0] == 5 - i


with tempfile.TemporaryDirectory() as folder:
    asyncio.run(main())
