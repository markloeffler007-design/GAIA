"""BM25 and local dense retrieval. Cache vectors only, keyed by model digest."""

import hashlib
import math
import os
import sqlite3
from collections import Counter
from pathlib import Path

import httpx
import numpy as np

from .config import model_name
from .research import words


def bm25(query, docs):
    rows = [Counter(words(s)) for s in docs]
    avg = sum(sum(r.values()) for r in rows) / max(1, len(rows)) or 1
    freq = Counter(w for r in rows for w in r)
    terms = set(words(query))
    return [
        sum(
            math.log(1 + (len(rows) - freq[w] + 0.5) / (freq[w] + 0.5))
            * r[w]
            * 2.2
            / (r[w] + 1.2 * (0.25 + 0.75 * sum(r.values()) / avg))
            for w in terms
            if r[w]
        )
        for r in rows
    ]


def order(scores):
    return sorted(range(len(scores)), key=lambda i: -scores[i])


class Ranker:
    def __init__(self, path, trace):
        self.path = Path(path)
        self.trace = trace
        self.model = model_name("EMBED_MODEL")
        self.disabled = not self.model
        self.digest = None

    async def vectors(self, texts):
        if any(s in self.model.lower() for s in ("cloud", "/", "@")):
            raise ValueError("Only local embeddings")
        async with httpx.AsyncClient(
            base_url="http://127.0.0.1:11434/api/", trust_env=False, timeout=90
        ) as client:
            if not self.digest:
                models = (await client.get("tags")).raise_for_status().json()["models"]
                names = {self.model, self.model + ":latest"}
                self.digest = next(
                    (m["digest"] for m in models if m["name"] in names), None
                )
                if not self.digest:
                    raise ValueError("Embedding model missing")
            keys = [
                hashlib.sha256((self.digest + "\0" + s).encode()).hexdigest()
                for s in texts
            ]
            self.path.parent.mkdir(parents=True, exist_ok=True)
            db = sqlite3.connect(self.path)
            try:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS vectors (k TEXT PRIMARY KEY, v BLOB)"
                )
                cache = {
                    k: np.frombuffer(v, dtype="<f4")
                    for k, v in db.execute(
                        "SELECT k,v FROM vectors WHERE k IN ("
                        + ",".join("?" * len(keys))
                        + ")",
                        keys,
                    )
                }
                missing = {k: s for k, s in zip(keys, texts) if k not in cache}
                for start in range(0, len(missing), 8):
                    batch = list(missing)[start : start + 8]
                    resp = await client.post(
                        "embed",
                        json={
                            "model": self.model,
                            "input": [missing[k] for k in batch],
                        },
                    )
                    arr = np.asarray(
                        resp.raise_for_status().json()["embeddings"], dtype="<f4"
                    )
                    if (
                        arr.ndim != 2
                        or len(arr) != len(batch)
                        or not np.isfinite(arr).all()
                    ):
                        raise ValueError("Invalid embeddings")
                    for k, v in zip(batch, arr):
                        cache[k] = v
                        db.execute(
                            "INSERT OR REPLACE INTO vectors VALUES (?,?)",
                            (k, v.tobytes()),
                        )
                    db.commit()
                matrix = np.stack([cache[k] for k in keys])
                db.execute(
                    "DELETE FROM vectors WHERE rowid IN (SELECT rowid FROM vectors ORDER BY rowid DESC LIMIT -1 OFFSET 20000)"
                )
                db.commit()
            finally:
                db.close()
        return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-9)

    async def rank(self, query, docs, limit):
        if not docs:
            return []
        sparse = bm25(query, docs)
        result = order(sparse)
        mode = "bm25"
        if not self.disabled:
            try:
                matrix = await self.vectors(
                    ["task: search result | query: " + query]
                    + ["title: none | text: " + d for d in docs]
                )
                dense = matrix[1:] @ matrix[0]
                scores = np.zeros(len(docs))
                for rank, i in enumerate(order(dense)):
                    scores[i] += 1 / (10 + rank)
                for rank, i in enumerate(result):
                    if sparse[i] > 0:
                        scores[i] += 1 / (10 + rank)
                result = order(scores)
                mode = "bm25+cosine"
            except (
                httpx.HTTPError,
                OSError,
                sqlite3.Error,
                ValueError,
                KeyError,
                TypeError,
            ) as exc:
                self.disabled = True
                self.trace.append(
                    {"action": "embedding_error", "error": str(exc)[:180]}
                )
        self.trace.append({"action": "rank", "mode": mode, "candidates": len(docs)})
        return result[:limit]


def windows(page, query):
    chunks = [page[i : i + 1050] for i in range(0, len(page), 850)]
    if len(chunks) <= 32:
        return chunks
    # Keep lexical leaders and evenly spaced samples for synonym-only matches.
    indices = order(bm25(query, chunks))[:20]
    indices += [round(i * (len(chunks) - 1) / 11) for i in range(12)]
    return [chunks[i] for i in dict.fromkeys(indices)]
