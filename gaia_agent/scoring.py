"""Clean-room implementation of the GAIA scorer, upstream revision in README."""
import re
import string


def number(s):
    try:
        return float(s)
    except ValueError:
        return None


def compare_piece(answer, reference, punctuation):
    target = number(reference)
    if target is not None:
        parsed = number(answer.translate(str.maketrans("", "", "$%,")))
        return (float("inf") if parsed is None else parsed) == target
    remove = str.maketrans("", "", string.punctuation if punctuation else "")
    def normalize(s):
        return "".join(s.split()).lower().translate(remove)
    return normalize(answer) == normalize(reference)


def correct(answer, reference):
    answer = "None" if answer is None else answer
    if number(reference) is None and re.search("[,;]", reference):
        expected = re.split("[,;]", reference)
        given = re.split("[,;]", answer)
        return len(given) == len(expected) and all(
            compare_piece(a, b, False) for a, b in zip(given, expected)
        )
    return compare_piece(answer, reference, True)
