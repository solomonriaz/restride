"""Writes the recall table into README.md from results/recall.json. --check only says whether it is up to date."""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent


def recall() -> str:
    rows = [r for r in json.loads((ROOT / "results/recall.json").read_text())["reports"] if r["present"]]
    listed = [r for r in rows if r["op"]]
    say = {True: "found", False: "**missed**", None: "not in the catalogue"}
    text = (
        f"* **Told the operator and given ordinary arguments of the right shape, `restride.check` finds "
        f"{sum(r['check'] for r in rows)} of {len(rows)}.** It is not told which layout causes the trouble.\n"
        f"* **On its own, a hunt finds {sum(r['hunt'] for r in listed)} of the {len(listed)} in PyTorch's catalogue of operators.** The first version "
        "found 7, which is why it now makes up shapes. The list was used for that improvement, so expect less on the next one.\n\n"
    )
    lines = ["| reported | | hunt | check |", "|---|---|---|---|"]
    for r in rows:
        link = f"https://github.com/pytorch/pytorch/issues/{r['number']}"
        lines.append(f"| [#{r['number']}]({link}) | {r['what']} | {say[r['hunt']]} | {say[r['check']]} |")
    return f"{text}<details><summary>The {len(rows)} reports</summary>\n\n" + "\n".join(lines) + "\n\n</details>"


if __name__ == "__main__":
    path = ROOT / "README.md"
    old = path.read_text()
    new = re.sub(r"(<!-- recall -->\n).*?(<!-- /recall -->)", lambda m: f"{m[1]}{recall()}\n{m[2]}", old, flags=re.S)
    assert "<!-- recall -->" in new
    print("up to date" if new == old else "README.md is out of date")
    if "--check" in sys.argv:
        sys.exit(new != old)
    path.write_text(new)
