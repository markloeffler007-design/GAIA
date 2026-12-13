"""Local processing of attachments and structured questions."""

import re
import subprocess


def pcm(raw, executable):
    result = subprocess.run(
        [
            executable,
            "-nostdin",
            "-v",
            "error",
            "-protocol_whitelist",
            "pipe",
            "-f",
            "mp3",
            "-i",
            "pipe:0",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "pipe:1",
        ],
        input=raw,
        capture_output=True,
        timeout=90,
        check=False,
    )
    if result.returncode or not result.stdout:
        raise ValueError(
            "MP3-Dekodierung fehlgeschlagen: "
            + result.stderr.decode(errors="replace")[:200]
        )
    return result.stdout


def decode_mp3(raw):
    import numpy as np
    from imageio_ffmpeg import get_ffmpeg_exe

    return np.frombuffer(pcm(raw, get_ffmpeg_exe()), dtype="<f4").copy()


def table_counterexamples(question):
    q = question.lower()
    if not all(
        word in q
        for word in ("not commutative", "counter", "alphabetical", "elements", "subset")
    ):
        return None
    rows = [
        [x.strip() for x in line.strip().strip("|").split("|")]
        for line in question.splitlines()
        if line.strip().startswith("|")
    ]
    if len(rows) < 3:
        return None
    labels = rows[0][1:]
    if not labels or len(set(labels)) != len(labels) or len(rows) != len(labels) + 2:
        return None
    if any(len(row) != len(labels) + 1 for row in rows):
        return None
    cells = {row[0]: dict(zip(labels, row[1:], strict=True)) for row in rows[2:]}
    if set(cells) != set(labels) or any(
        x not in cells for row in cells.values() for x in row.values()
    ):
        return None
    bad = {a for a in labels for b in labels if cells[a][b] != cells[b][a]}
    return ", ".join(sorted(bad)) or None


def format_answer(question, value):
    q = question.lower()
    if "numeric output" in q or "numerical output" in q:
        numbers = re.findall(
            r"(?<![\w.])[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?!\w)", value
        )
        if len(numbers) != 1:
            raise ValueError("Return just one numeric output")
        return numbers[0]
    if "without abbreviations" in q and re.search(r"\b[A-Za-z]{1,4}\.", value):
        raise ValueError("Spell out all abbreviations in the full name")
    if "award number" in q and not re.search(r"\d", value):
        raise ValueError("Find the actual award identifier with digits")
    return value
