"""A finding comes with a script. It has to run on its own and show what is wrong."""

import contextlib
import io

import pytest
import torch

from restride.arena import Layout
from restride.oracle import Call, Oracle
from restride.report import script
from restride.shrink import shrink

TURNED = Layout((2, 3), (1, 2))


def flat(x):  # the cells as they come
    return torch.empty(0).set_(x.untyped_storage(), x.storage_offset(), (x.numel(),), (1,))


def misreads(x):
    return flat(x).reshape(x.shape) * 2


def overreads(x):
    return torch.empty(0).set_(x.untyped_storage(), x.storage_offset(), (x.numel() + 2,), (1,)).sum()


def overwrites(x):
    y = x * 2
    x.zero_()
    return y


def misplaces(x, out=None):
    if out is None:
        return x * 2
    return flat(out).copy_((x * 2).flatten())


def refuses(x):
    return x.view(-1)


def first_of_two(x):
    """Wrong only if what lies next to x is not a large number."""
    return torch.minimum(x[..., 0].sum(), flat(x)[1]).nan_to_num(0.0)


def misreads_either_way(x, out=None):
    return misreads(x) if out is None else out.copy_(misreads(x))


class Stubborn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.mark = x.is_contiguous()
        return x * 2

    @staticmethod
    def backward(ctx, g):
        if not ctx.mark:
            raise RuntimeError("view size is no good")
        return g * 2


class Crooked(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.mark = x.is_contiguous()
        return x * 2

    @staticmethod
    def backward(ctx, g):
        return g * (2 if ctx.mark else 3)


def misreads_if_training(x):
    return misreads(x.detach()) + 0 * x if x.requires_grad else x * 2


@pytest.mark.parametrize(
    "fn, mode, kind",
    [
        (misreads, "plain", "wrong result"),
        (overreads, "plain", "reads out of bounds"),
        (overwrites, "plain", "modifies its input"),
        (misplaces, "out", "wrong result"),
        (refuses, "plain", "refuses"),
        (Crooked.apply, "grad", "wrong gradient"),
        (misreads_if_training, "grad", "wrong result"),
        (misreads_either_way, "out", "wrong result"),
        (first_of_two, "plain", "reads out of bounds"),
        (Stubborn.apply, "grad", "refuses"),
    ],
)
def test_scripts_show_the_problem(fn, mode, kind):
    x = torch.arange(1.0, 7.0).reshape(2, 3)
    extra = {"out": torch.zeros(2, 3)} if mode == "out" else {}
    odd = {overreads: Layout((2, 3), (3, 1), 1), first_of_two: Layout((2, 3), (0, 0))}.get(fn, TURNED)
    layouts = {-1 if fn is misplaces else 0: odd}
    found = Oracle("cpu").check(Call("op", fn, (x,), extra, mode), layouts)
    assert found and found.kind == kind
    text = script(shrink(found), "op")
    out, marked = io.StringIO(), text.replace("\nprint(", "\nprint('@@@')\nprint(")
    with contextlib.redirect_stdout(out):
        if kind == "refuses":
            with pytest.raises(RuntimeError, match="view size"):
                exec(marked, {"op": fn})
            return
        exec(marked, {"op": fn})
    shown = out.getvalue().split("@@@\n")[1:]
    assert shown[0] != shown[1], text
