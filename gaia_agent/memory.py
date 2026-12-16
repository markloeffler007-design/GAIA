"""Dependencies use one-based indices within a single plan revision."""

import re
from graphlib import TopologicalSorter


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
        return set(re.findall(r"\w{3,}", value.casefold()))

    keys = terms(query)

    def score(f):
        return len(keys & terms(f["text"])), f["id"]

    selected = sorted(facts[:-1], key=score, reverse=True)[: limit - 1]
    return sorted(selected, key=lambda f: f["id"]) + facts[-1:]
