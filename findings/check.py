"""Runs every script here in its own process and says which bugs the installed PyTorch still has.

python findings/check.py
"""

import subprocess
import sys
from pathlib import Path

import torch

HERE = Path(__file__).parent

if __name__ == "__main__":
    print(f"PyTorch {torch.__version__}")
    for script in sorted(HERE.glob("[a-z]*.py")):
        if script.name == "check.py":
            continue
        # Memory corruption does not always show at once, so each script gets a few chances.
        codes = [
            subprocess.run([sys.executable, "-W", "ignore", script], capture_output=True, text=True) for _ in range(5)
        ]
        crashed = sum(c.returncode not in (0, 1) for c in codes)
        if all("needs an Apple GPU" in c.stderr for c in codes):
            verdict = "skipped, needs an Apple GPU"
        elif crashed:
            verdict = f"CRASHES Python ({crashed} of 5 runs)"
        else:
            verdict = "wrong" if any(c.returncode for c in codes) else "right"
        print(f"  {script.stem:24s} {verdict}")
