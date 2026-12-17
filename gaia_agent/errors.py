"""Task failures shared by the graph and benchmark runner."""

import traceback

from fastmcp.exceptions import ToolError


class DuplicateActionError(ToolError):
    pass


class NoProgressError(ValueError):
    pass


class UnsupportedAttachmentError(ValueError):
    pass


class PlannerFormatError(ValueError):
    pass


def failure(exc=None):
    if exc is None:
        return dict(error_type=None, error_message=None, traceback=None)
    return dict(
        error_type=type(exc).__name__,
        error_message=str(exc) or type(exc).__name__,
        traceback="".join(traceback.format_exception(exc)),
    )
