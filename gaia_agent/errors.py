"""Task failures shared by the graph and benchmark runner."""

import re
import traceback

import httpx

from fastmcp.exceptions import ToolError


class DuplicateActionError(ToolError):
    pass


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
    if isinstance(exc, ToolError) and not isinstance(exc, DuplicateActionError):
        return bool(re.search(
            r"\b(?:timeout|timed out|provider|duckduckgo|ddgs|searxng|connecterror|readerror|"
            r"readtimeout|connecttimeout|rate limited|too many requests|connection reset)\b|"
            r"(?:HTTP(?: status)?|error|status code)[ :']+(?:202|408|425|429|5\d\d)\b",
            str(exc), re.I,
        ))
    return False


def failure(exc=None):
    if exc is None:
        return dict(error_type=None, error_message=None, traceback=None)
    return dict(
        error_type=type(exc).__name__,
        error_message=str(exc) or type(exc).__name__,
        traceback="".join(traceback.format_exception(exc)),
    )
