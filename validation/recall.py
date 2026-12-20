"""How many of the bugs in reported.py does restride find?

python validation/recall.py results/cpu-*.json

Three questions per report, each answered in a process of its own, since some of these bugs crash Python:
is the bug in the installed PyTorch, does a hunt with PyTorch's own sample inputs find it (looked up in the given
result files), and does restride.check find it when it is given ordinary arguments of the right shape?
"""

from __future__ import annotations

import json
import subprocess
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from reported import REPORTS, Report

import restride


def present(r: Report) -> bool:
    try:
        got, want = r.show()
    except RuntimeError:
        return True  # refuses, where a contiguous copy is accepted
    return not torch.allclose(got, want, rtol=1e-3, atol=1e-4, equal_nan=True)


def caught(r: Report) -> bool:
    how = {} if r.mode == "plain" else {r.mode: True}
    try:
        restride.check(r.fn, *r.args(), trials=400, **how)
    except AssertionError as e:
        print(e)
        return True
    return False


def alone(r: Report, question: str) -> bool:
    """Yes if the answer is yes, or if finding out kills the process."""
    run = subprocess.run([sys.executable, __file__, question, str(r.number)], capture_output=True, text=True)
    if run.returncode not in (0, 1, 3):
        return True
    if run.returncode == 1:
        raise RuntimeError(f"{question} {r.number}\n{run.stderr}")
    return run.returncode == 3


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    if sys.argv[1:2] in (["present"], ["caught"]):
        torch.manual_seed(0)
        report = next(r for r in REPORTS if str(r.number) == sys.argv[2])
        sys.exit(3 if globals()[sys.argv[1]](report) else 0)

    found = {(f["op"], f["mode"]) for p in sys.argv[1:] for f in json.loads(Path(p).read_text())["findings"]}
    with ThreadPoolExecutor(4) as pool:
        rows = [
            dict(number=r.number, date=r.date, what=r.what, op=r.op, present=a, hunt=(r.op, r.mode) in found if r.op else None, check=b)
            for r, a, b in zip(REPORTS, pool.map(lambda r: alone(r, "present"), REPORTS), pool.map(lambda r: alone(r, "caught"), REPORTS))
        ]  # fmt: skip
    say = {True: "yes", False: "NO", None: "-"}
    print(f"PyTorch {torch.__version__}\n{'':8s}{'':62s}present  hunt  check")
    for x in rows:
        print(f"{x['number']:<8d}{x['what']:62s}{say[x['present']]:7s}  {say[x['hunt']]:4s}  {say[x['check']]}")
    here = [x for x in rows if x["present"]]
    listed = [x for x in here if x["op"]]
    print(f"\nhunt: {sum(x['hunt'] for x in listed)} of the {len(listed)} in PyTorch's catalogue")
    print(f"check, given the right shapes: {sum(x['check'] for x in here)} of {len(here)}")
    if sys.argv[1:]:
        Path(__file__).parent.parent.joinpath("results/recall.json").write_text(
            json.dumps(dict(torch=torch.__version__, reports=rows), indent=1) + "\n"
        )
