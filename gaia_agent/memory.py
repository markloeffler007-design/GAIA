"""Dependencies use one-based indices within a single plan revision."""

import re
from graphlib import TopologicalSorter

from webagent.rowcheck import normalized


def schedule(plan, dependencies):
    nodes = {i: set() for i in range(1, len(plan) + 1)}
    for parent, child in dependencies:
        if parent not in nodes or child not in nodes:
            raise ValueError("Invalid dependency")
        nodes[child].add(parent)
    return list(TopologicalSorter(nodes).static_order())


def recall(facts, query, limit=5):
    """Keep the newest result, then fill the window using lexical overlap."""
    if len(facts) <= limit:
        return facts

    def terms(value):
        return set(re.findall(
            r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\U00020000-\U000323af]|\d+|"
            r"(?:(?![\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\U00020000-\U000323af])[^\W\d_]){3,}",
            normalized(value),
        ))

    keys = terms(query)

    def score(f):
        return len(keys & terms(f["text"])), f["id"]

    selected = sorted(facts[:-1], key=score, reverse=True)[: limit - 1]
    return sorted(selected, key=lambda f: f["id"]) + facts[-1:]
