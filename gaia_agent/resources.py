"""Resource checks before a run: models, files, videos, executables and write access.

`python -m gaia_agent doctor --dataset gaia20.json` lists every resource the tasks need and
says, per problem, whether infrastructure is missing (INFRASTRUCTURE_ERROR, MISSING_RESOURCE)
or not. A missing video or an unreachable vision model is never a model reasoning error.

Videos are downloaded only when GAIA_VIDEO_DOWNLOAD=1 is set explicitly, only for YouTube IDs
named in a task, at most 720p and 150 MB, and only kept after a decode check. Nothing is sent
to paid services.
"""

import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import zlib
from pathlib import Path

import httpx

OLLAMA = "http://127.0.0.1:11434"
VIDEO_ID = re.compile(r"(?:[?&]v=|youtu\.be/|/shorts/|/embed/|/live/)([\w-]{11})")
ATTACHMENT_TYPES = {".png", ".jpg", ".jpeg", ".txt", ".csv", ".py", ".json", ".md", ".pdf", ".xlsx", ".mp3",
                    ".wav", ".mp4", ".webm"}


class MissingResource(ValueError):
    """A file, model or program the task needs is not available (infrastructure, not the model)."""

    def __init__(self, message, resource="", fix="", cause="", attempts=0):
        super().__init__(message)
        self.resource = resource
        self.fix = fix
        self.cause = cause  # timeout, dns, http_<status>, connection, access, invalid_file, other
        self.attempts = attempts


def data_root():
    return Path(os.getenv("GAIA_DATA", "gaia-files")).resolve()


def download_enabled():
    """Only an explicit GAIA_VIDEO_DOWNLOAD=1 allows downloads."""
    return os.getenv("GAIA_VIDEO_DOWNLOAD", "").strip() == "1"


def problem(kind, resource, detail, fix="", blocking=True, tasks=()):
    return dict(kind=kind, resource=resource, detail=str(detail)[:300], fix=fix, blocking=blocking,
                tasks=sorted(set(tasks)))


# --- executables ---------------------------------------------------------------------------


def ffmpeg_path():
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        from imageio_ffmpeg import get_ffmpeg_exe

        return get_ffmpeg_exe()
    except (ImportError, RuntimeError, OSError):
        return ""


def _version(cmd):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        line = (out.stdout or out.stderr).strip().splitlines()
        return line[0][:120] if line else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def executables():
    """ffmpeg (system or imageio-ffmpeg), ffprobe, tesseract and stockfish with their versions."""
    ffmpeg = ffmpeg_path()
    out = {"ffmpeg": dict(path=ffmpeg, version=_version([ffmpeg, "-version"]) if ffmpeg else "",
                          source="system" if shutil.which("ffmpeg") else ("imageio-ffmpeg" if ffmpeg else ""))}
    for name, flag in (("ffprobe", "-version"), ("tesseract", "--version")):
        path = shutil.which(name) or ""
        out[name] = dict(path=path, version=_version([path, flag]) if path else "")
    stockfish = shutil.which(os.getenv("STOCKFISH_PATH", "stockfish")) or ""
    out["stockfish"] = dict(path=stockfish, version="")
    return out


# --- videos ------------------------------------------------------------------------------


def check_video(path):
    """Integrity of a local video: readable, has a video stream, a duration and decodable frames."""
    p = Path(path)
    if not p.is_file():
        return dict(ok=False, error="missing", path=str(p))
    if p.stat().st_size < 1024:
        return dict(ok=False, error="file too small", path=str(p), bytes=p.stat().st_size)
    info = dict(path=str(p), bytes=p.stat().st_size)
    probe = shutil.which("ffprobe")
    if probe:
        try:
            out = subprocess.run([probe, "-v", "error", "-print_format", "json", "-show_streams", "-show_format",
                                  str(p)], capture_output=True, text=True, timeout=30)
            data = json.loads(out.stdout or "{}")
            streams = [s.get("codec_type") for s in data.get("streams", [])]
            info.update(duration=float(data.get("format", {}).get("duration") or 0), streams=streams)
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            return dict(info, ok=False, error=f"ffprobe: {type(exc).__name__}")
    ffmpeg = ffmpeg_path()
    if not ffmpeg:
        return dict(info, ok=False, error="ffmpeg missing: the video cannot be decoded")
    try:
        # Decode the first seconds: a truncated or encrypted download fails here.
        out = subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-i", str(p), "-t", "3", "-f", "null", "-"],
                             capture_output=True, text=True, timeout=60)
        head = subprocess.run([ffmpeg, "-nostdin", "-hide_banner", "-i", str(p)], capture_output=True, text=True,
                              timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        return dict(info, ok=False, error=f"ffmpeg: {type(exc).__name__}")
    if "duration" not in info:
        m = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", head.stderr)
        info["duration"] = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else 0.0
        info["streams"] = ["video"] * bool(re.search(r"Stream #\S+.*Video:", head.stderr)) + \
            ["audio"] * bool(re.search(r"Stream #\S+.*Audio:", head.stderr))
    if out.returncode != 0:
        return dict(info, ok=False, error="decode failed: " + (out.stderr.strip().splitlines() or ["?"])[0][:160])
    if "video" not in info.get("streams", []):
        return dict(info, ok=False, error="no video stream")
    if not info.get("duration"):
        return dict(info, ok=False, error="no duration")
    return dict(info, ok=True)


def video_path(identifier):
    if not re.fullmatch(r"[\w-]{11}", identifier, re.ASCII):
        raise ValueError("Invalid video ID")
    root = data_root()
    path = root / (identifier + ".mp4")
    if path.is_symlink() or path.resolve().parent != root:
        raise ValueError("Invalid video path")
    return path


ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
SECRET_QUERY = re.compile(r"(https?://[^\s?'\"<>]+)\?[^\s'\"<>]*")
SECRET_PARAM = re.compile(r"\b(sig|signature|lsig|key|token|n|expire|ip|ei|pot|sparams)=[^&\s'\"]+", re.I)
OBJECT_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")
DOWNLOAD_ATTEMPTS = 2  # attempts of the whole download; yt-dlp adds its own single retry per request
TRANSIENT = {"timeout", "connection", "http_5xx"}


def clean_error(text, limit=600):
    """Error text for logs: no colour codes, no signed URL parameters or tokens, no object addresses."""
    text = ANSI.sub("", str(text)).replace("\r", " ")
    text = SECRET_QUERY.sub(lambda m: m[1] + "?<redacted>", text)
    text = SECRET_PARAM.sub(lambda m: m[1] + "=<redacted>", text)
    text = OBJECT_ADDRESS.sub("", text)
    return " ".join(text.split())[:limit]


def download_cause(text):
    """Class of a download failure; only timeouts, broken connections and HTTP 5xx are temporary."""
    t = text.lower()
    status = re.search(r"http error (\d{3})|\bhttp (\d{3})\b|status(?: code)?:? (\d{3})", t)
    code = next((int(g) for g in status.groups() if g), 0) if status else 0
    if re.search(r"sign in to confirm|private video|members-only|video unavailable|not available in your country|"
                 r"age-restricted|copyright|removed by the uploader", t) or code in (401, 403, 451):
        return "access"
    if code >= 500:
        return "http_5xx"
    if code:
        return f"http_{code}"
    if re.search(r"getaddrinfo|name or service not known|nodename nor servname|failed to resolve|"
                 r"name resolution|no address associated|nameresolutionerror", t):
        return "dns"
    if re.search(r"timed out|timeout", t):
        return "timeout"
    if re.search(r"connection (?:refused|reset|aborted)|remote ?disconnected|max retries exceeded|"
                 r"unable to connect|connectionerror|broken pipe|network is unreachable|eof occurred|"
                 r"incompleteread|connection to .* failed", t):
        return "connection"
    return "other"


def download_video(identifier, downloader=None, sleep=time.sleep):
    """Download one YouTube video into GAIA_DATA/<id>.mp4, validate it, keep it only if valid.

    Only a temporary network failure (timeout, broken connection, HTTP 5xx) is tried once more;
    access restrictions, DNS errors and invalid files are reported at once with their cause.
    """
    target = video_path(identifier)
    root = target.parent
    root.mkdir(parents=True, exist_ok=True)
    if downloader is None:
        try:
            from yt_dlp import YoutubeDL
        except ImportError as exc:
            raise MissingResource("yt_dlp is not installed", "yt_dlp", "pip install yt-dlp") from exc

        def downloader(url, folder):
            with YoutubeDL({
                "noplaylist": True, "quiet": True, "retries": 1, "socket_timeout": 15,
                "compat_opts": ["no-certifi"] if os.getenv("SSL_CERT_FILE") else [],
                "max_filesize": 150_000_000,
                # Same choice as the frame path of the runs where the count worked (webagent.specialists.video_file):
                # the best video-only stream up to 720p. "best[ext=mp4]" picked the combined 360p stream,
                # and its frames gave the vision model too little detail to tell species apart.
                "format": "bestvideo[height<=720]/best[height<=720]/bestvideo/best",
                "outtmpl": str(Path(folder) / "clip.%(ext)s"),
            }) as client:
                info = client.extract_info(url, download=True)
                return Path(client.prepare_filename(info))

    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        try:
            return _download_once(identifier, downloader, target, root)
        except MissingResource as exc:
            exc.attempts = attempt
            if exc.cause not in TRANSIENT or attempt == DOWNLOAD_ATTEMPTS:
                raise
            sleep(2.0 * attempt)
    raise AssertionError("unreachable")


def _download_once(identifier, downloader, target, root):
    # Each attempt writes into its own temporary folder; a valid file replaces the target atomically.
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        try:
            got = Path(downloader("https://www.youtube.com/watch?v=" + identifier, tmp))
        except MissingResource:
            raise
        except Exception as exc:  # noqa: BLE001 - every downloader failure is a missing resource
            detail = clean_error(f"{type(exc).__name__}: {exc}")
            cause = download_cause(detail)
            raise MissingResource(f"download failed ({cause}): {detail}", identifier,
                                  f"place {identifier}.mp4 in {root}", cause=cause) from exc
        state = check_video(got)
        if not state["ok"]:
            raise MissingResource(f"downloaded video is invalid: {state.get('error')}", identifier,
                                  f"place a valid {identifier}.mp4 in {root}", cause="invalid_file")
        if got.suffix.lower() != ".mp4":
            ffmpeg = ffmpeg_path()
            converted = Path(tmp) / "clip.mp4"
            subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-i", str(got), "-c", "copy", str(converted)],
                           capture_output=True, timeout=300)
            if not check_video(converted)["ok"]:
                raise MissingResource("download could not be stored as mp4", identifier,
                                      f"place {identifier}.mp4 in {root}", cause="invalid_file")
            got = converted
        os.replace(got, target)
    return target


def ensure_video(identifier, download=None, downloader=None, validate_local=True):
    """A valid local video for the ID. Downloads only with explicit permission.

    Raises MissingResource with a concrete fix when the video is missing or broken. The agent
    passes validate_local=False: an existing file is then decoded by the frame extraction itself
    (one decode instead of two); doctor always validates.
    """
    path = video_path(identifier)
    allowed = download_enabled() if download is None else download
    if path.is_file() and not validate_local:
        return path
    if path.is_file():
        state = check_video(path)
        if state["ok"]:
            return path
        if not allowed:
            raise MissingResource(f"local video {path.name} is unreadable: {state.get('error')}", identifier,
                                  f"replace {path} or set GAIA_VIDEO_DOWNLOAD=1")
    elif not allowed:
        raise MissingResource(f"local video missing: {path}", identifier,
                              f"place {identifier}.mp4 in {path.parent} or set GAIA_VIDEO_DOWNLOAD=1")
    return download_video(identifier, downloader)


# --- dataset requirements ----------------------------------------------------------------


def load_tasks(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if isinstance(raw, dict):
        raw = raw.get("tasks") or list(raw.values())
    out = []
    for t in raw:
        out.append(dict(task_id=str(t.get("task_id", "")), question=t.get("question") or t.get("Question") or "",
                        file_name=t.get("file_name") or ""))
    return out


def requirements(tasks):
    """Resources each task needs: attachments, video frames, speech, vision, OCR, chess engine."""
    from .core import visual_count

    needs = []
    for t in tasks:
        q, name, tid = t["question"], t["file_name"], t["task_id"]
        if name:
            needs.append(dict(kind="attachment", name=name, task=tid))
            ext = Path(name).suffix.lower()
            if ext in (".png", ".jpg", ".jpeg"):
                needs.append(dict(kind="vision", task=tid))
            if ext in (".mp3", ".wav", ".m4a", ".flac", ".ogg"):
                needs.append(dict(kind="speech", task=tid))
            if ext in (".png", ".jpg", ".jpeg") and re.search(r"\bchess\b", q, re.I):
                needs.append(dict(kind="chess_engine", task=tid))
        for vid in dict.fromkeys(VIDEO_ID.findall(q)):
            if visual_count(q) or re.search(r"\b(?:on (?:camera|screen)|visible|shown|appear|see)\b", q, re.I):
                needs += [dict(kind="video", id=vid, task=tid), dict(kind="vision", task=tid)]
            else:
                needs.append(dict(kind="transcript", id=vid, task=tid))
    return needs


# --- Ollama --------------------------------------------------------------------------------


def _png(width=32, height=32, rgb=(220, 30, 30)):
    """A tiny solid PNG without image libraries (vision probe)."""
    raw = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))

    def chunk(kind, data):
        return (len(data).to_bytes(4, "big") + kind + data
                + zlib.crc32(kind + data).to_bytes(4, "big"))

    header = width.to_bytes(4, "big") + height.to_bytes(4, "big") + b"\x08\x02\x00\x00\x00"
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def ollama_status(roles, probe_vision=True, base=OLLAMA, client=None):
    """Reachability, installed role models, vision capability and (optionally) one real vision call."""
    out = dict(ollama="unavailable", installed=[], missing_models=[], vision=None, problems=[])
    own = client is None
    client = client or httpx.Client(trust_env=False, timeout=6, base_url=base)
    try:
        try:
            tags = client.get("/api/tags").raise_for_status().json()
        except (httpx.HTTPError, ValueError) as exc:
            out["ollama_error"] = f"{type(exc).__name__}: {exc}"[:200]
            out["problems"].append(problem("INFRASTRUCTURE_ERROR", "ollama", out["ollama_error"],
                                           "start Ollama (ollama serve) and check OLLAMA_HOST"))
            return out
        out["ollama"] = "available"
        installed = [m["name"] for m in tags.get("models", [])]
        out["installed"] = installed

        def present(model):
            return model in installed or (":" not in model and model + ":latest" in installed)

        for role, model in roles.items():
            if model and not present(model):
                out["missing_models"].append(dict(role=role, model=model))
                out["problems"].append(problem("MISSING_RESOURCE", f"model {model}", f"role {role} not installed",
                                               f"ollama pull {model}", blocking=role != "embedding"))
        vision = roles.get("vision", "")
        if vision and present(vision):
            try:
                caps = client.post("/api/show", json={"model": vision}, timeout=15).raise_for_status().json()
                out["vision"] = "vision" in (caps.get("capabilities") or [])
            except (httpx.HTTPError, ValueError) as exc:
                out["vision_error"] = f"{type(exc).__name__}: {exc}"[:200]
            if out["vision"] is False:
                out["problems"].append(problem("MISSING_RESOURCE", f"model {vision}", "no vision capability",
                                               "set VISION_MODEL to a vision model, e.g. qwen2.5vl:3b"))
            if out["vision"] and probe_vision:
                started = time.monotonic()
                try:
                    r = client.post("/api/generate", timeout=180, json={
                        "model": vision, "stream": False, "options": {"temperature": 0, "num_predict": 8},
                        "prompt": "What is the main colour of this image? Answer with one word.",
                        "images": [base64.b64encode(_png()).decode()]}).raise_for_status().json()
                    answer = str(r.get("response", "")).strip().lower()
                    out["vision_probe"] = dict(answer=answer[:40], seconds=round(time.monotonic() - started, 1),
                                               ok="red" in answer)
                    if "red" not in answer:
                        out["problems"].append(problem("MODEL_REASONING_ERROR", f"model {vision}",
                                                       f"vision probe answered {answer[:40]!r} for a red image",
                                                       "check the vision model and its quantization",
                                                       blocking=False))
                except (httpx.HTTPError, ValueError) as exc:
                    out["vision_probe"] = dict(ok=False, error=f"{type(exc).__name__}: {exc}"[:200])
                    out["problems"].append(problem("INFRASTRUCTURE_ERROR", f"model {vision}",
                                                   out["vision_probe"]["error"],
                                                   "check GPU/CPU memory; Start-VisionCPU.ps1 runs it on CPU"))
        return out
    finally:
        if own:
            client.close()


# --- complete check ------------------------------------------------------------------------


def writable(path):
    p = Path(path)
    target = p if p.exists() else p.parent if p.parent.exists() else Path(".")
    if not os.access(target, os.W_OK):
        return False
    try:
        target = target if target.is_dir() else target.parent
        with tempfile.NamedTemporaryFile(dir=target, prefix=".gaia-write-test-", delete=True):
            pass
        return True
    except OSError:
        return False


def check_dataset(tasks, tools=None, download=None, downloader=None):
    """Per-task resource problems. With downloads allowed, missing videos are fetched and stored."""
    tools = tools or executables()
    root = data_root()
    problems, videos, files = [], {}, {}
    needs = requirements(tasks)
    allowed = download_enabled() if download is None else download
    for n in needs:
        if n["kind"] == "attachment":
            p = (root / n["name"])
            state = dict(present=p.is_file(), bytes=p.stat().st_size if p.is_file() else 0)
            if p.is_file() and p.suffix.lower() not in ATTACHMENT_TYPES:
                state["supported"] = False
            files[n["name"]] = state
            if not p.is_file():
                problems.append(problem("MISSING_RESOURCE", f"file {n['name']}", f"not in {root}",
                                        "run the benchmark without --dataset once (course download) or copy "
                                        "the attachment into GAIA_DATA", tasks=[n["task"]]))
            elif not os.access(p, os.R_OK) or not state["bytes"]:
                problems.append(problem("MISSING_RESOURCE", f"file {n['name']}", "unreadable or empty",
                                        "replace the attachment", tasks=[n["task"]]))
        elif n["kind"] == "video":
            vid = n["id"]
            if vid in videos:
                continue
            try:
                path = ensure_video(vid, allowed, downloader)
                videos[vid] = dict(check_video(path), stored=True)
            except MissingResource as exc:
                videos[vid] = dict(ok=False, error=str(exc), download=allowed)
                problems.append(problem("MISSING_RESOURCE", f"video {vid}", str(exc), exc.fix, tasks=[n["task"]]))
            except ValueError as exc:
                videos[vid] = dict(ok=False, error=str(exc))
                problems.append(problem("MISSING_RESOURCE", f"video {vid}", str(exc), tasks=[n["task"]]))
        elif n["kind"] == "speech":
            if not _module("faster_whisper"):
                problems.append(problem("MISSING_RESOURCE", "faster_whisper", "audio transcription unavailable",
                                        "pip install faster-whisper", tasks=[n["task"]]))
        elif n["kind"] == "chess_engine":
            if not tools["stockfish"]["path"]:
                problems.append(problem("MISSING_RESOURCE", "stockfish", "chess engine not found",
                                        "install Stockfish or set STOCKFISH_PATH", blocking=False,
                                        tasks=[n["task"]]))
        elif n["kind"] == "transcript":
            if not _module("youtube_transcript_api") and not _module("yt_dlp"):
                problems.append(problem("MISSING_RESOURCE", "youtube_transcript_api", "no transcript source",
                                        "pip install youtube-transcript-api", blocking=False, tasks=[n["task"]]))
    if any(n["kind"] == "video" for n in needs) and not tools["ffmpeg"]["path"]:
        problems.append(problem("INFRASTRUCTURE_ERROR", "ffmpeg", "video frames cannot be extracted",
                                "pip install imageio-ffmpeg or install ffmpeg",
                                tasks=[n["task"] for n in needs if n["kind"] == "video"]))
    # Tasks whose blocking problems are all fixed in a group.
    merged = {}
    for p in problems:
        key = (p["kind"], p["resource"], p["detail"])
        if key in merged:
            merged[key]["tasks"] = sorted(set(merged[key]["tasks"]) | set(p["tasks"]))
        else:
            merged[key] = p
    return dict(tasks=len(tasks), needs=sorted({n["kind"] for n in needs}), files=files, videos=videos,
                problems=list(merged.values()))


def _module(name):
    import importlib.util

    return bool(importlib.util.find_spec(name))


def doctor(roles, dataset=None, probe_vision=True, client=None, downloader=None):
    """Complete resource report. ok is False when any blocking problem remains."""
    tools = executables()
    report = dict(roles=roles, executables=tools, video_download=download_enabled(),
                  data=str(data_root()), data_exists=data_root().is_dir(),
                  writable=dict(data=writable(data_root()), runs=writable(Path("runs")),
                                cache=writable(Path(".gaia-cache"))))
    problems = []
    status = ollama_status(roles, probe_vision, client=client)
    problems += status.pop("problems")
    report.update(status)
    for key, fix in (("data", "make GAIA_DATA writable"), ("runs", "run from a writable folder"),
                     ("cache", "make .gaia-cache writable")):
        if not report["writable"][key] and (key != "data" or report["video_download"]):
            problems.append(problem("INFRASTRUCTURE_ERROR", f"write {key}", "no write access", fix))
    if report["video_download"] and not _module("yt_dlp"):
        problems.append(problem("MISSING_RESOURCE", "yt_dlp", "GAIA_VIDEO_DOWNLOAD=1 but yt_dlp is missing",
                                "pip install yt-dlp"))
    if dataset:
        tasks = load_tasks(dataset)
        found = check_dataset(tasks, tools, downloader=downloader)
        problems += found.pop("problems")
        report["dataset"] = dict(path=str(dataset), **found)
        needs = set(found["needs"])
        if "vision" in needs and report.get("vision") is not True:
            problems.append(problem("MISSING_RESOURCE", "vision model", "tasks need images or video frames, "
                                    "but no working vision model was found", "ollama pull qwen2.5vl:3b"))
    report["problems"] = problems
    report["ok"] = not any(p["blocking"] for p in problems)
    report["summary"] = {k: sum(p["kind"] == k for p in problems) for k in
                         sorted({p["kind"] for p in problems})}
    return report
