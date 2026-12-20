"""Makes a failing case small enough to read: plainer layouts, fewer and simpler numbers."""

from __future__ import annotations

from collections.abc import Iterator

import torch

from .arena import Layout, natural, simpler
from .oracle import REFUSALS, Call, Failure, Layouts, Oracle, Skip, run


def _still_fails(oracle: Oracle, call: Call, layouts: Layouts, like: Failure) -> Failure | None:
    """The failure, if the simpler case shows it too. Cutting tensors down can make the arguments invalid, an index
    pointing past the end for instance. GPUs do not always check that, so the CPU is asked first."""
    try:
        if oracle.device != "cpu":
            run(call, {}, 0, "cpu")
    except REFUSALS:
        return None
    try:
        f = oracle.check(call, layouts)
    except Skip:
        return None
    # If ordinary numbers around the tensor show the problem, do not settle for a case that takes NaNs.
    return f if f and f.kind == like.kind and f.poison >= like.poison else None


def _resized(call: Call, layouts: Layouts, old: int, new: int) -> tuple[Call, Layouts] | None:
    """The call with every dimension of size ``old`` cut down to ``new``."""
    leaves, changed, any_cut = list(call.leaves()[0]), {}, False
    for i in call.slots():
        t = leaves[i]
        if old in t.shape:
            any_cut = True
            leaves[i] = t[tuple(slice(0, new) if n == old else slice(None) for n in t.shape)].contiguous().clone()
    for i, layout in layouts.items():
        shape = tuple(new if n == old else n for n in layout.shape)
        # Keep what is odd about the layout: scale each stride as a contiguous one would scale.
        before, after = natural(layout.shape), natural(shape)
        stride = tuple(s if b == 0 or s % b else s // b * a for s, b, a in zip(layout.stride, before, after))
        new_layout = Layout(shape, stride, layout.offset)
        changed[i] = (
            new_layout
            if new_layout.shares_cells <= layout.shares_cells
            else Layout(shape, layout.stride, layout.offset)
        )
    if not any_cut:
        return None
    return call.with_leaves(leaves), changed


def _smaller(f: Failure) -> Iterator[tuple[Call, Layouts]]:
    """Simpler cases to try, boldest first."""
    call, layouts = f.call, f.layouts
    for i in layouts:  # give a tensor its ordinary layout back
        yield call, {k: v for k, v in layouts.items() if k != i}
    sizes = {n for i in call.slots() for n in call.leaves()[0][i].shape if n > 1}
    for n in sorted(sizes, reverse=True):
        for m in sorted({1, 2, n // 2, n - 1}):
            if 0 < m < n and (r := _resized(call, layouts, n, m)):
                yield r
    for i, layout in layouts.items():
        for s in simpler(layout):
            yield call, {**layouts, i: s}
    leaves = call.leaves()[0]
    for i in call.slots():  # readable numbers
        t = leaves[i]
        if t.numel() and t.dtype.is_floating_point:
            count = torch.arange(1, t.numel() + 1, dtype=t.dtype).reshape(t.shape)
            for v in (count, t.round(), (t * 4).round() / 4):
                if not torch.equal(v, t):
                    yield call.with_leaves([v if k == i else x for k, x in enumerate(leaves)]), layouts


def shrink(f: Failure, budget: int = 400) -> Failure:
    """The simplest failure of the same kind that can be reached within ``budget`` attempts."""
    oracle, tried = Oracle(f.device), 0
    progress = True
    seen_values: set[int] = set()
    while progress and tried < budget:
        progress = False
        for call, layouts in _smaller(f):
            tried += 1
            if tried > budget:
                break
            same_shape = [tuple(x.shape) for x in call.leaves()[0] if isinstance(x, torch.Tensor)] == [
                tuple(x.shape) for x in f.call.leaves()[0] if isinstance(x, torch.Tensor)
            ]
            if same_shape and layouts == f.layouts:  # only numbers changed: accept each such change once
                key = hash(str([x.tolist() if isinstance(x, torch.Tensor) else x for x in call.leaves()[0]]))
                if key in seen_values:
                    continue
                seen_values.add(key)
            smaller = _still_fails(oracle, call, layouts, f)
            if smaller:
                f, progress = smaller, True
                break
    return f
