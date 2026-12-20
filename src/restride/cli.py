"""restride hunt | show"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import __version__
from .hunt import hunt
from .oracle import SILENT


def _key(f: dict[str, Any]) -> tuple[str, str, str]:
    return f["op"], f["mode"], f["kind"]


def table(findings: Sequence[dict[str, Any]]) -> str:
    """One line per finding, the silent ones first."""
    rows = sorted(findings, key=lambda f: (f["kind"] not in (*SILENT, "crashes", "hangs"), f["op"], f["mode"]))
    how = {"plain": "", "out": "(out=)", "inplace": "(in place)", "grad": "(backward)", "": ""}
    names = [f"{f['op']} {how[f['mode']]}".strip() for f in rows]
    width = max(map(len, names), default=0)
    return "\n".join(
        f"{f['kind']:21s} {n:{width}s}  {', '.join(f['layout']) or 'contiguous'}: {f['detail'][:110]}"
        for f, n in zip(rows, names)
    )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="restride",
        description="Finds PyTorch operators whose results depend on how tensors are laid out in memory.",
    )
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="command", required=True)
    h = sub.add_parser("hunt", help="check operators")
    h.add_argument(
        "ops", nargs="*", help="names from PyTorch's test catalogue, e.g. matmul nn.functional.gelu (default: all)"
    )
    h.add_argument("--device", default="cpu")
    h.add_argument("--dtype", action="append", help="repeatable; default float32")
    h.add_argument(
        "--samples",
        type=int,
        default=8,
        help="argument sets per operator, out of those that come with PyTorch (default 8)",
    )
    h.add_argument("--shapes", type=int, default=16, help="argument sets of other shapes, per operator (default 16)")
    h.add_argument("--layouts", type=int, default=8, help="random layouts per argument set and mode (default 8)")
    h.add_argument("--jobs", type=int, default=4)
    h.add_argument("--seed", type=int, default=0)
    h.add_argument("--json", metavar="FILE", help="write everything, including a script for each finding")
    h.add_argument("--baseline", metavar="FILE", help="only report findings that are not in this earlier result")
    h.add_argument(
        "--fail-on",
        choices=["silent", "any", "never"],
        default="silent",
        help="exit with status 1 (default: for silent errors)",
    )
    s = sub.add_parser("show", help="print the scripts in a result file")
    s.add_argument("file")
    s.add_argument("ops", nargs="*")
    a = ap.parse_args(argv)

    if a.command == "show":
        for f in json.loads(Path(a.file).read_text())["findings"]:
            if not a.ops or f["op"] in a.ops:
                print(f"# {f['op']} {f['mode']}: {f['kind']}, {f['detail']}\n{f['script'] or '# no script: it died'}")
        return 0

    began, done = time.time(), 0
    live = sys.stderr.isatty()

    def progress(name: str, cases: int, results: list[Any]) -> None:
        nonlocal done
        done += 1
        if live:
            print(f"\r\033[K{done} operators, {name}", end="", file=sys.stderr)

    dtypes = a.dtype or ["float32"]
    r = hunt(a.ops or None, a.device, dtypes, a.seed, a.samples, a.shapes, a.layouts, a.jobs, progress)
    if live:
        print("\r\033[K", end="", file=sys.stderr)
    if a.json:
        Path(a.json).write_text(json.dumps(r, indent=1))
    known = {_key(f) for f in json.loads(Path(a.baseline).read_text())["findings"]} if a.baseline else set()
    fresh = [f for f in r["findings"] if _key(f) not in known]
    print(
        f"PyTorch {r['torch']} on {a.device}: {r['operators']} operators, {r['cases']:,} comparisons, {time.time() - began:.0f} s"
    )
    print(table(fresh) or ("nothing new" if a.baseline else "no findings"))
    if gone := sorted({f"{op} ({mode})" for op, mode, _ in known - {_key(f) for f in r["findings"]}}):
        print(f"in {a.baseline} but not seen this time: {', '.join(gone)}")
    silent = any(f["kind"] != "refuses" for f in fresh)
    return int(a.fail_on != "never" and (silent or (a.fail_on == "any" and bool(fresh))))
