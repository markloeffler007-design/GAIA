"""Isolate optional shortcuts and their traces per asynchronous question."""
import os
from contextvars import ContextVar
from functools import wraps
from inspect import signature

_active = ContextVar("heuristics_trace", default=None)


def enabled():
    return os.getenv("GAIA_HEURISTICS", "1") != "0"


def traced(fn):
    params = signature(fn)

    @wraps(fn)
    async def run(*args, **kwargs):
        trace = params.bind(*args, **kwargs).arguments["trace"]
        token = _active.set((trace, set()))
        try:
            return await fn(*args, **kwargs)
        finally:
            _active.reset(token)

    return run


def record(name):
    active = _active.get()
    if active and enabled():
        trace, seen = active
        if name not in seen:
            seen.add(name)
            trace.append({"action": "heuristic", "name": name})


def optional(default):
    def decorate(fn):
        @wraps(fn)
        def apply(*args, **kwargs):
            if not enabled():
                return default
            result = fn(*args, **kwargs)
            if result:
                record(fn.__name__)
            return result
        return apply
    return decorate
