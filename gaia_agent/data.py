"""Trusted dataset side. Only Task is passed across the solver boundary."""
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Task:
    question: str
    suffix: str = ""
    data: bytes | None = None


@dataclass(frozen=True)
class Entry:
    task_id: str
    level: str
    question: str
    file_name: str
    file_path: str
    reference: str


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def snapshot(root, revision):
    if root:
        path = Path(root).resolve(strict=True)
        return path, revision or (path.name if path.parent.name == "snapshots" and re.fullmatch(r"[a-f0-9]{40}", path.name) else None)
    try:
        from huggingface_hub import HfApi, snapshot_download
    except ImportError as exc:
        raise ValueError("Für den Hub-Download das Extra dataset installieren: pip install '.[dataset]'") from exc
    repo = "gaia-benchmark/GAIA"
    sha = HfApi().dataset_info(repo, revision=revision or "main").sha
    if not re.fullmatch(r"[a-f0-9]{40}", sha or ""):
        raise ValueError("Ungültige Datensatzrevision")
    # local_dir materialises ordinary files, including large attachments.
    import os
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "gaia-agent" / sha
    path = snapshot_download(repo_id=repo, repo_type="dataset", revision=sha,
                             allow_patterns=["2023/validation/*"], local_dir=cache)
    return Path(path).resolve(), sha


def read_entries(root):
    folder = root / "2023" / "validation"
    meta = folder / "metadata.jsonl"
    if meta.is_file():
        with meta.open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
    else:
        meta = folder / "metadata.parquet"
        if not meta.is_file():
            raise ValueError("2023/validation/metadata.jsonl oder metadata.parquet fehlt")
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise ValueError("Für Parquet das Extra dataset installieren: pip install '.[dataset]'") from exc
        rows = pq.read_table(meta, columns=["task_id", "Level", "Question", "file_name",
                                            "file_path", "Final answer"]).to_pylist()
    entries = []
    seen = set()
    for row in rows:
        key = row["task_id"]
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError(f"Fehlende oder doppelte task_id: {key!r}")
        seen.add(key)
        ref = row.get("Final answer")
        if ref is None or not str(ref).strip() or str(ref).strip() == "?":
            raise ValueError(f"Keine Validierungsreferenz für {key}")
        entries.append(Entry(key, str(row["Level"]), row["Question"], row.get("file_name") or "",
                             row.get("file_path") or "", str(ref)))
    return entries, digest(meta)


def read_task(question, path, max_mb):
    if not question.strip():
        raise ValueError("Leere Frage")
    if path is None:
        return Task(question)
    if not path.is_file():
        raise FileNotFoundError("Zugeordneter Anhang fehlt")
    with path.open("rb") as f:
        data = f.read(max_mb * 1024 * 1024 + 1)
    if len(data) > max_mb * 1024 * 1024:
        raise ValueError("Anhang überschreitet das Größenlimit")
    return Task(question, path.suffix.lower(), data)


def task_for(root, entry, max_mb):
    folder = root / "2023" / "validation"
    if not entry.file_path and not entry.file_name:
        return Task(entry.question)
    name = Path(entry.file_name or Path(entry.file_path).name)
    if name.name != str(name) or name.name.startswith(".") or name.name.lower().startswith("metadata"):
        raise ValueError("Ungültiger Anhangname")
    path = root / entry.file_path if entry.file_path else folder / name
    # Snapshot checkouts materialise files. HF hub caches use content-addressed
    # symlinks under datasets--gaia-benchmark--GAIA/blobs.
    if Path(entry.file_path).is_absolute() or path != folder / name or folder.resolve() != folder:
        raise ValueError("Anhang außerhalb des freigegebenen Split-Pfads oder symbolischer Link")
    if path.is_symlink():
        blob = path.resolve(strict=True)
        cache = root.parent.parent
        in_hub_cache = (root.parent.name == "snapshots" and re.fullmatch(r"[a-f0-9]{40}", root.name)
                        and cache.name == "datasets--gaia-benchmark--GAIA"
                        and blob.parent == cache / "blobs" and re.fullmatch(r"[a-f0-9]{40,64}", blob.name))
        if not in_hub_cache or any(p.resolve() == blob for p in folder.glob("metadata*")):
            raise ValueError("Anhang verweist auf nicht freigegebene Daten")
    if path.exists() and path.stat().st_nlink > 1:
        raise ValueError("Verknüpfter Anhang nicht freigegeben")
    return read_task(entry.question, path, max_mb)
