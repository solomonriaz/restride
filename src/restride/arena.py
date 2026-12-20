"""Tensors in awkward places.

A tensor is a window onto a flat buffer: element (i, j) lives at offset + i * stride[0] + j * stride[1]. An
operator has to honour that, and must give the same answer wherever the numbers happen to be. An
:class:`Arena` puts a tensor's values into a larger buffer according to a :class:`Layout` and fills every
other cell with poison, so that touching memory outside the window leaves a trace.

The window is computed here, with NumPy and plain arithmetic. PyTorch is only trusted to copy a flat buffer to a
device and to describe the window with ``as_strided``.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace

import numpy as np
import torch

GUARD = 6  # poisoned cells after the window; an offset puts some before it

ORDINARY = {
    torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
    torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.complex64, torch.complex128,
}  # fmt: skip


def natural(shape: tuple[int, ...]) -> tuple[int, ...]:
    """Strides of a contiguous tensor."""
    out, n = [], 1
    for s in reversed(shape):
        out.append(n)
        n *= max(s, 1)
    return tuple(reversed(out))


@dataclass(frozen=True)
class Layout:
    """Where the elements of a tensor of a given shape live, in units of elements."""

    shape: tuple[int, ...]
    stride: tuple[int, ...]
    offset: int = 0

    @staticmethod
    def plain(shape: tuple[int, ...]) -> Layout:
        return Layout(tuple(shape), natural(tuple(shape)))

    @staticmethod
    def channels_last(shape: tuple[int, ...]) -> Layout:
        """(batch, channels, height, width) with the channels of a pixel side by side, as vision models like it."""
        order = (0, *range(2, len(shape)), 1)
        stride = dict(zip(order, natural(tuple(shape[d] for d in order))))
        return Layout(tuple(shape), tuple(stride[d] for d in range(len(shape))))

    def loosened(self, rng: random.Random) -> Layout:
        """The same cells, with other strides where they mean nothing: in dimensions of size 1. PyTorch makes such
        tensors all the time, by slicing and transposing, and kernels that ask for a stride there get nonsense."""
        s = tuple(rng.choice([0, 1, 1, 2, 7, s, s]) if n == 1 else s for n, s in zip(self.shape, self.stride))
        return replace(self, stride=s)

    @property
    def is_plain(self) -> bool:
        return self.offset == 0 and self.stride == natural(self.shape)

    @property
    def reach(self) -> int:
        """Cells from the first to the last element, inclusive."""
        return 0 if 0 in self.shape else 1 + sum(s * (n - 1) for s, n in zip(self.stride, self.shape))

    def cells(self) -> np.ndarray:
        """The buffer index of every element, in an array of the tensor's shape."""
        out = np.full(self.shape, self.offset, dtype=np.int64)
        for d, (n, s) in enumerate(zip(self.shape, self.stride)):
            out += (np.arange(n) * s).reshape([-1 if i == d else 1 for i in range(len(self.shape))])
        return out

    @property
    def shares_cells(self) -> bool:
        """Whether two elements live in the same cell, as after ``expand``. Writing to such a tensor is illegal."""
        c = self.cells()
        return len(np.unique(c)) < c.size

    def features(self) -> set[str]:
        """What is unusual about this layout, in words."""
        f = set()
        real = [(n, s) for n, s in zip(self.shape, self.stride) if n > 1]
        if self.offset:
            f.add("offset")
        if any(s == 0 for _, s in real):
            f.add("expanded")
        elif self.shares_cells:
            f.add("overlapping")
        order = [s for _, s in real if s]
        if order != sorted(order, reverse=True):
            f.add("transposed")
        if (real and "overlapping" not in f and min((s for _, s in real if s), default=1) > 1) or (
            real and not f & {"overlapping", "expanded"} and math.prod(n for n, _ in real) != self.reach
        ):
            f.add("gaps")
        if any(n == 1 and s != w for n, s, w in zip(self.shape, self.stride, natural(self.shape))):
            f.add("unit dimension with an odd stride")
        return f


def draw(shape: tuple[int, ...], rng: random.Random, writable: bool = False) -> Layout:
    """A random legal layout: permuted, with gaps, shifted, with meaningless strides on dimensions of size 1,
    and, unless it has to be writable, with elements that share memory."""
    n = len(shape)
    stride = [0] * n
    order = list(range(n))
    if rng.random() < 0.6:
        rng.shuffle(order)
    extent = 1
    gap_rate, unit_rate, share_rate = (
        rng.choice([0, 0, 0.4]),
        rng.choice([0, 0.7]),
        0 if writable else rng.choice([0, 0, 0.5]),
    )
    for d in reversed(order):
        if shape[d] == 1:
            stride[d] = rng.choice([0, 1, 2, 3, 7]) if rng.random() < unit_rate else extent
            continue
        if rng.random() < share_rate:
            stride[d] = rng.choice([0, 0, 0, 1])
            extent = max(extent, 1 + stride[d] * (shape[d] - 1))
            continue
        stride[d] = extent * (rng.choice([2, 3]) if rng.random() < gap_rate else 1)
        extent = stride[d] * shape[d]
    return Layout(tuple(shape), tuple(stride), rng.choice([0, 0, 0, 1, 2, 3, 5, 8]))


def poisons(dtype: torch.dtype) -> tuple[float | int | bool, float | int | bool]:
    """Two different values for the cells around a tensor. A result that depends on which one was used has
    looked where it must not."""
    if dtype == torch.bool:
        return True, False
    if dtype.is_floating_point or dtype.is_complex:
        return float("nan"), 1234.0
    top = torch.iinfo(dtype).max
    return top, top // 3


class Arena:
    """One tensor's values, laid out in a poisoned buffer on a device."""

    def __init__(self, values: torch.Tensor, layout: Layout, poison: float | int | bool, device: str) -> None:
        self.layout, self.device, self.dtype = layout, device, values.dtype
        size = layout.offset + layout.reach + GUARD
        flat = torch.full((size,), poison, dtype=values.dtype)
        cells = torch.from_numpy(layout.cells().ravel())
        if values.numel():
            flat[cells] = values.detach().cpu().contiguous().ravel()
        self.before = flat
        self.mine = torch.zeros(size, dtype=torch.bool)
        self.mine[cells] = True
        self.buffer = flat.to(device, copy=True)
        self.tensor = self.buffer.as_strided(layout.shape, layout.stride, layout.offset)
        # What the tensor really holds. If elements share memory, not every set of values can be represented.
        self.values = flat[cells].reshape(layout.shape) if values.numel() else values.detach().cpu().clone()

    def contents(self) -> torch.Tensor:
        """The window's current values, read back without trusting the device to follow strides."""
        flat = self.buffer.cpu()
        return flat[torch.from_numpy(self.layout.cells().ravel())].reshape(self.layout.shape)

    def trespassed(self) -> bool:
        """Whether a cell outside the window has changed."""
        return not same_bits(self.buffer.cpu()[~self.mine], self.before[~self.mine])

    def touched(self) -> bool:
        """Whether a cell inside the window has changed."""
        return not same_bits(self.buffer.cpu()[self.mine], self.before[self.mine])


def same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Byte for byte: the question is whether memory was written to, not whether numbers are equal."""
    return a.shape == b.shape and (
        a.numel() == 0 or torch.equal(*(x.contiguous().view(-1).view(torch.uint8) for x in (a, b)))
    )


def simpler(layout: Layout) -> list[Layout]:
    """Layouts with one oddity less, for shrinking a failure."""
    out = []
    if not layout.is_plain:
        out.append(Layout.plain(layout.shape))
    if layout.offset:
        out += [replace(layout, offset=0), replace(layout, offset=1)]
    want = natural(layout.shape)
    for d, (n, s) in enumerate(zip(layout.shape, layout.stride)):
        options = [want[d]] if n == 1 else [s // 2, s // 3, 1]
        for t in options:
            if t != s and t >= 0 and (n == 1 or t > 0):
                new = replace(layout, stride=(*layout.stride[:d], t, *layout.stride[d + 1 :]))
                if new.shares_cells <= layout.shares_cells:
                    out.append(new)
    return [x for x in dict.fromkeys(out) if x != layout]
