"""Bounded analysis of attached Python programs.

The program runs only after a static check: a small module allowlist, no file,
process, network or reflection access, no dunder attributes. It then runs in a
separate isolated interpreter (-I -S) in an empty temporary folder with a minimal
environment, a wall-clock timeout, capped output and, where the OS allows it,
CPU and memory limits. time.sleep is a no-op so waiting loops finish quickly.
Each program runs twice; differing output is reported as not reproducible.
"""

import ast
import os
import subprocess
import sys
import tempfile

ALLOWED = {
    "math", "random", "time", "itertools", "functools", "collections", "string", "re",
    "decimal", "fractions", "statistics", "datetime", "typing", "dataclasses", "heapq",
    "bisect", "operator", "enum", "abc", "copy", "numbers", "cmath",
}
FORBIDDEN = {
    "open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "input",
    "breakpoint", "getattr", "setattr", "delattr", "memoryview", "help", "exit", "quit",
}
PRELUDE = """import sys, time
time.sleep = lambda *a, **k: None
sys.setrecursionlimit(5000)
"""
LIMIT_SECONDS = 10
MAX_SOURCE = 20_000
MAX_OUTPUT = 4000


def static_check(source):
    """Return a reason string when the program may not run, else ''."""
    if len(source) > MAX_SOURCE:
        return "program too long"
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return f"syntax error: {exc.msg}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED:
                    return f"import of {a.name} is not allowed"
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED or node.level:
                return f"import from {node.module} is not allowed"
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN:
            return f"use of {node.id} is not allowed"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr != "__name__":
            return f"attribute {node.attr} is not allowed"
    return ""


def _limits():  # pragma: no cover - runs in the child on POSIX
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (LIMIT_SECONDS, LIMIT_SECONDS))
    resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))


def run_once(source):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "program.py")
        with open(path, "w", encoding="utf-8") as stream:
            stream.write(PRELUDE + source)
        env = {"PYTHONIOENCODING": "utf-8", "PYTHONHASHSEED": "0"}
        if os.name == "nt":
            env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", "")
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", path],
            cwd=tmp,
            env=env,
            capture_output=True,
            timeout=LIMIT_SECONDS + 2,
            stdin=subprocess.DEVNULL,
            preexec_fn=_limits if os.name == "posix" else None,
            check=False,
        )
    return result.returncode, result.stdout.decode(errors="replace")[:MAX_OUTPUT], \
        result.stderr.decode(errors="replace")[-600:]


def analyze(source, runs=2):
    """Run a checked program a few times and report output, errors and reproducibility."""
    reason = static_check(source)
    if reason:
        return {"ran": False, "deterministic": False, "reason": reason, "stdout": ""}
    outputs = []
    for _ in range(runs):
        try:
            code, out, err = run_once(source)
        except subprocess.TimeoutExpired:
            return {"ran": True, "deterministic": False, "reason": "time limit reached", "stdout": ""}
        if code < 0:
            return {"ran": True, "deterministic": False, "reason": "resource limit reached", "stdout": out}
        if code:
            last = err.strip().splitlines()[-1:] or [""]
            return {"ran": True, "deterministic": False, "reason": f"exit {code}: {last[0][:200]}",
                    "stdout": out}
        outputs.append(out)
    same = len(set(outputs)) == 1
    return {"ran": True, "deterministic": same, "runs": runs, "stdout": outputs[0],
            "reason": "" if same else "outputs differ between runs"}
