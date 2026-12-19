"""Record and replay MCP tool results, so that two code versions see the same tool data.

Works with any version of this repository: it wraps fastmcp.Client.call_tool and then runs
`python -m gaia_agent ...` from the chosen checkout. Model calls are not recorded.

    # live run of the old version, recording every tool result
    python scripts/tool_tape.py --mode record --tape gaia-tapes/l11.jsonl --repo ..\\GAIA-606bed3 -- benchmark ...
    # new version on the same tool data; unrecorded calls fail (strict) or go live and are added
    python scripts/tool_tape.py --mode replay --tape gaia-tapes/l11.jsonl -- benchmark ...
    python scripts/tool_tape.py --mode replay-record --tape gaia-tapes/l11.jsonl -- benchmark ...

The tape holds page texts and search results: keep it local (gaia-tapes/ is ignored by git).
"""

import argparse
import atexit
import json
import os
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

MODES = ("record", "replay", "replay-record")


def key_of(name, arguments):
    return json.dumps([name, arguments or {}], sort_keys=True, ensure_ascii=False, default=str)


class Tape:
    def __init__(self, path, mode):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.path = Path(path)
        self.mode = mode
        self.entries = {}
        self.stats = dict(hits=0, misses=0, recorded=0, live=0)
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    e = json.loads(line)
                    self.entries.setdefault(e["key"], e)
        elif mode == "replay":
            raise FileNotFoundError(self.path)

    def record(self, key, entry):
        if key in self.entries:
            return
        entry = dict(entry, key=key)
        self.entries[key] = entry
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
        self.stats["recorded"] += 1

    def install(self):
        """Wrap fastmcp.Client.call_tool for the whole process."""
        from fastmcp import Client
        from fastmcp.exceptions import ToolError

        original = Client.call_tool
        tape = self

        async def call_tool(client, name, arguments=None, *args, **kwargs):
            key = key_of(name, arguments)
            if tape.mode != "record" and key in tape.entries:
                tape.stats["hits"] += 1
                e = tape.entries[key]
                if not e["ok"]:
                    raise ToolError(e["error"])
                return SimpleNamespace(data=e["data"], meta=e.get("meta"), structured_content=e["data"],
                                       content=[], is_error=False)
            if tape.mode == "replay":
                tape.stats["misses"] += 1
                raise ToolError(f"not recorded in tape: {name}")
            tape.stats["live"] += 1
            try:
                result = await original(client, name, arguments, *args, **kwargs)
            except ToolError as exc:
                tape.record(key, dict(ok=False, tool=name, error=str(exc)[:2000]))
                raise
            tape.record(key, dict(ok=True, tool=name, data=result.data, meta=getattr(result, "meta", None)))
            return result

        Client.call_tool = call_tool
        return original


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    rest = []
    if "--" in argv:
        i = argv.index("--")
        argv, rest = argv[:i], argv[i + 1:]
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--tape", required=True)
    p.add_argument("--repo", default=".", help="checkout whose gaia_agent runs (default: current folder)")
    a = p.parse_args(argv)
    repo = str(Path(a.repo).resolve())
    sys.path.insert(0, repo)
    os.environ["GAIA_TOOL_TAPE"] = f"{a.mode}:{a.tape}"
    tape = Tape(a.tape, a.mode)
    tape.install()
    atexit.register(lambda: print(json.dumps({"tape": str(tape.path), "mode": a.mode, **tape.stats}),
                                  file=sys.stderr))
    sys.argv = ["gaia_agent", *rest]
    runpy.run_module("gaia_agent", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
