"""Feste öffentliche Quellen für zeitabhängige Modellfragen."""

import re

from .heuristics import optional

NOTES = "https://help.openai.com/en/articles/9624314-model-release-notes"
MODELS = "https://developers.openai.com/api/docs/models"
CHANGELOG = "https://developers.openai.com/api/docs/changelog"


def current_question(text: str) -> bool:
    return bool(
        re.search(
            r"\b(aktuell\w*|neue?st\w*|derzeit\w*|heutig\w*|heute|latest|newest|current)\b",
            text,
            re.IGNORECASE,
        )
    )


@optional(False)
def model_question(text: str) -> bool:
    return (
        current_question(text)
        and bool(re.search(r"open[ -]?ai|\b(?:chat)?gpt\b", text, re.IGNORECASE))
        and bool(re.search(r"modell?|\bgpt\b|version", text, re.IGNORECASE))
    )
