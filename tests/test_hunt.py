import importlib
import json

import pytest

import restride
from restride import cli
from restride.catalogue import operators

pytest.importorskip("expecttest")


def test_healthy_operators_give_no_findings():
    r = restride.hunt(["add", "nn.functional.relu", "sum"], samples=3, layouts=4, jobs=2)
    assert r["findings"] == [] and r["cases"] > 50 and r["operators"] == 3 and not r["untested"]


def test_hunts_are_reproducible():
    a, b = (restride.hunt(["take_along_dim"], samples=3, layouts=6, jobs=1, seed=5) for _ in range(2))
    assert a == b


def test_unknown_names_are_refused():
    with pytest.raises(ValueError, match="no_such_op"):
        restride.hunt(["no_such_op"])


def test_exemptions_have_reasons_and_leave_most_operators_in():
    ops = operators()
    out = [o for o in ops if o.exempt]
    assert 0 < len(out) < len(ops) / 4
    assert not {"matmul", "add", "median", "index_copy", "nn.functional.scaled_dot_product_attention", "triu"} & {
        o.name for o in out
    }


def test_a_dying_process_is_a_finding_and_not_the_end(monkeypatch):
    """hunt() survives operators that take the process down with them."""
    module = importlib.import_module("restride.hunt")
    starts = []

    class Doomed(module._Worker):
        def __init__(self, shard, options, folder):
            starts.append(list(shard))
            super().__init__(shard, options, folder)
            if len(starts) == 1:
                self.process.kill()

    monkeypatch.setattr(module, "_Worker", Doomed)
    r = restride.hunt(["add", "mul"], samples=1, layouts=2, jobs=1)
    assert starts == [["add", "mul"], ["mul"]]
    assert [(f["op"], f["kind"]) for f in r["findings"]] == [("add", "crashes")] and r["cases"] > 0


def test_command_line(tmp_path, capsys):
    out = tmp_path / "r.json"
    assert cli.main(["hunt", "sum", "--samples", "2", "--layouts", "2", "--jobs", "1", "--json", str(out)]) == 0
    assert "no findings" in capsys.readouterr().out
    finding = dict(op="matmul", mode="out", kind="wrong result", layout=["gaps"], detail="x", script="print(1)")
    (tmp_path / "old.json").write_text(json.dumps(dict(findings=[finding])))
    assert cli.main(["show", str(tmp_path / "old.json")]) == 0
    assert "print(1)" in capsys.readouterr().out
    assert "matmul (out=)" in cli.table([finding])
