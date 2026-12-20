"""Runs every script here in processes of its own and says which bugs the installed PyTorch still has.

python findings/check.py
"""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

HERE = Path(__file__).parent
TRIES = 5  # memory corruption does not always show at once


def run(script: Path) -> tuple[int, str]:
    r = subprocess.run([sys.executable, "-W", "ignore", script], capture_output=True, text=True)
    return r.returncode, r.stderr


def verdict(runs: list[tuple[int, str]]) -> str:
    if all("needs an Apple GPU" in err for _, err in runs):
        return "skipped, needs an Apple GPU"
    # 0 and 1 are the script's own answers, but Python also exits with 1 if it cannot run the script at all.
    if broken := [err for code, err in runs if code == 1 and "Traceback" in err]:
        return "could not be checked: " + broken[0].strip().splitlines()[-1]
    crashed = sum(code not in (0, 1) for code, _ in runs)
    if crashed:
        return f"CRASHES Python ({crashed} of {TRIES} runs)"
    return "wrong" if any(code for code, _ in runs) else "right"


if __name__ == "__main__":
    print(f"PyTorch {torch.__version__}")
    with ThreadPoolExecutor(4) as pool:
        scripts = [s for s in sorted(HERE.glob("[a-z]*.py")) if s.name != "check.py"]
        jobs = {s: [pool.submit(run, s) for _ in range(TRIES)] for s in scripts}
        for script, futures in jobs.items():
            print(f"  {script.stem:24s} {verdict([f.result() for f in futures])}", flush=True)
