"""Writes the example and the recall table into README.md. --check only says whether they are up to date."""

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent


FIRST = 5  # bugs found by the first version, commit 18c9597, by the same rule


def example() -> str:
    run = subprocess.run([sys.executable, ROOT / "examples/forgets_strides.py"], capture_output=True, text=True)
    return "```\n" + run.stderr[run.stderr.index("AssertionError") :].strip() + "\n```"


def recall() -> str:
    rows = [r for r in json.loads((ROOT / "results/recall.json").read_text())["reports"] if r["present"]]
    listed = [r for r in rows if r["op"]]
    say = {True: "found", False: "**missed**", None: "not in the catalogue"}
    text = (
        f"* **Told the operator and given ordinary arguments of the right shape, `restride.check` finds "
        f"{sum(r['check'] for r in rows)} of {len(rows)}.** It is not told which layout causes the trouble.\n"
        f"* **On its own, a hunt finds {sum(r['hunt'] for r in listed)} of the {len(listed)} that concern an operator in PyTorch's "
        f"catalogue.** The first version found {FIRST}, which is why hunts now make up shapes. The list was used for that "
        "improvement, so expect less on the next one.\n\n"
    )
    lines = ["| reported | | hunt | check |", "|---|---|---|---|"]
    for r in rows:
        links = ", ".join(
            f"[#{n}](https://github.com/pytorch/pytorch/issues/{n})" for n in (r["number"], r["also"]) if n
        )
        lines.append(f"| {links} | {r['what']} | {say[r['hunt']]} | {say[r['check']]} |")
    return f"{text}<details><summary>The {len(rows)} bugs</summary>\n\n" + "\n".join(lines) + "\n\n</details>"


if __name__ == "__main__":
    path = ROOT / "README.md"
    old = new = path.read_text()
    for block in (example, recall):
        mark = re.compile(rf"(<!-- {block.__name__} -->\n).*?(<!-- /{block.__name__} -->)", re.S)
        assert len(mark.findall(new)) == 1, f"README.md needs exactly one {block.__name__} block"
        text = block()
        new = mark.sub(lambda m, text=text: f"{m[1]}{text}\n{m[2]}", new)
    print("up to date" if new == old else "README.md is out of date")
    if "--check" in sys.argv:
        sys.exit(new != old)
    path.write_text(new)
