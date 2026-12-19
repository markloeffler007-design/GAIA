"""Task failures shared by the graph and benchmark runner."""

import re
import traceback

import httpx

from fastmcp.exceptions import ToolError


class DuplicateActionError(ToolError):
    pass


class SourcePaused(ToolError):
    """A source skipped because the local reliability history pauses it (no request was sent)."""


class NoProgressError(ValueError):
    pass


class UnsupportedAttachmentError(ValueError):
    pass


class PlannerFormatError(ValueError):
    pass


def transient_error(exc):
    if isinstance(exc, (TimeoutError, httpx.TransportError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in {202, 408, 425, 429} or 500 <= exc.response.status_code < 600
    if isinstance(exc, ToolError) and not isinstance(exc, (DuplicateActionError, SourcePaused)):
        return bool(re.search(
            r"\b(?:timeout|timed out|connecterror|readerror|"
            r"readtimeout|connecttimeout|rate limited|too many requests|connection reset)\b|"
            r"(?:HTTP(?: status)?|error|status code)[ :']+(?:202|408|425|429|5\d\d)\b",
            str(exc), re.I,
        ))
    return False


LOCAL_MODEL = re.compile(r"https?://(?:127\.0\.0\.1|localhost):1143\d")


def error_kind(exc):
    """One cause, one label: output limit, context, JSON, schema, local model, external HTTP,
    timeout, connection, empty source, blocked repeat or other."""
    text = str(exc)
    if isinstance(exc, DuplicateActionError):
        return "blocked_repeat"
    if isinstance(exc, SourcePaused):
        return "source_paused"
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)) or re.search(r"\btime(?:d )?out\b", text, re.I):
        return "timeout"
    if isinstance(exc, httpx.HTTPStatusError):
        local = LOCAL_MODEL.match(str(exc.request.url)) if exc.request is not None else None
        return "model_http" if local else "external_http"
    if isinstance(exc, httpx.TransportError):
        url = str(exc.request.url) if getattr(exc, "_request", None) is not None else ""
        return "model_unreachable" if LOCAL_MODEL.match(url) else "connection"
    if re.search(r"getaddrinfo|Name or service not known|nodename nor servname|Connection refused|"
                 r"ConnectError|ConnectionReset", text):
        return "connection"
    if "Unvollständige Modellantwort" in text or "done_reason=length" in text:
        return "output_length"
    if "Kontextbudget" in text:
        return "context_budget"
    if re.search(r"json_invalid|Invalid JSON|Expecting|Unterminated|JSONDecodeError", text) or \
            type(exc).__name__ == "JSONDecodeError":
        return "invalid_json"
    if type(exc).__name__ == "ValidationError" or isinstance(exc, PlannerFormatError):
        return "schema"
    if re.search(r"\b(?:empty|no text|leer)\b", text, re.I):
        return "empty_source"
    if isinstance(exc, ToolError) and re.search(r"HTTP(?: status)?[ :]+\d{3}", text):
        return "external_http"
    return "other"


def origin(exc):
    """File and line where the exception was raised, without the message."""
    frames = traceback.extract_tb(exc.__traceback__) if exc.__traceback__ else []
    if not frames:
        return ""
    last = frames[-1]
    return f"{last.filename.replace(chr(92), '/').rsplit('/', 1)[-1]}:{last.lineno} in {last.name}"


def failure(exc=None):
    if exc is None:
        return dict(error_type=None, error_message=None, traceback=None)
    text = str(exc).strip()
    if not text:
        # An empty message still names the type and where it came from.
        where = origin(exc)
        text = type(exc).__name__ + (f" at {where}" if where else "") + " (no message)"
    return dict(
        error_type=type(exc).__name__,
        error_message=text,
        error_kind=error_kind(exc),
        traceback="".join(traceback.format_exception(exc)),
    )
