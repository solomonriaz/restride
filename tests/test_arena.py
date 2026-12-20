import random

import numpy as np
import torch
from hypothesis import given
from hypothesis import strategies as st

from restride.arena import ORDINARY, Arena, Layout, draw, natural, poisons, simpler

shapes = st.lists(st.integers(1, 5), min_size=0, max_size=4).map(tuple)


@given(shapes, st.integers(0, 10**6), st.booleans())
def test_windows_show_exactly_the_values_put_there(shape, seed, writable):
    """The arithmetic here and PyTorch's as_strided must agree on where every element is."""
    layout = draw(shape, random.Random(seed), writable)
    values = torch.arange(1.0, 1 + int(np.prod(shape))).reshape(shape)
    a = Arena(values, layout, poisons(torch.float32)[0], "cpu")
    assert a.tensor.shape == torch.Size(shape) and a.tensor.storage_offset() == layout.offset
    assert torch.equal(a.tensor, a.values) and torch.equal(a.contents(), a.values)
    if not layout.shares_cells:
        assert torch.equal(a.values, values)
    assert not a.tensor.isnan().any()
    assert a.buffer.isnan().sum() == len(a.buffer) - len(np.unique(layout.cells()))
    if writable:
        assert not layout.shares_cells


@given(shapes, st.integers(0, 10**6))
def test_traces_are_noticed(shape, seed):
    layout = draw(shape, random.Random(seed), writable=True)
    a = Arena(torch.ones(shape), layout, poisons(torch.float32)[1], "cpu")
    assert not a.touched() and not a.trespassed()
    a.tensor.add_(1)
    assert a.touched() and not a.trespassed()
    a.buffer[int((~a.mine).nonzero()[0])] = 0
    assert a.trespassed()


def test_natural_strides_are_pytorchs():
    for shape in ((), (3,), (2, 3), (4, 1, 5), (2, 3, 4, 5)):
        assert natural(shape) == torch.zeros(shape).stride()


@given(shapes, st.integers(0, 10**6))
def test_simplifying_ends_at_a_plain_layout(shape, seed):
    layout, steps = draw(shape, random.Random(seed)), 0
    while options := simpler(layout):
        layout, steps = options[-1], steps + 1
        assert steps < 200
    assert layout.offset <= 1


def test_layouts_are_described_in_words():
    assert Layout.plain((2, 3)).features() == set()
    assert Layout((2, 3), (1, 2), 0).features() == {"transposed"}
    assert Layout((2, 3), (0, 1), 4).features() == {"expanded", "offset"}
    assert Layout((2, 3), (6, 2), 0).features() == {"gaps"}
    assert Layout((4, 3), (1, 1), 0).features() == {"overlapping"}
    assert Layout((1, 3), (7, 1), 0).features() == {"unit dimension with an odd stride"}


def test_every_number_format_can_be_guarded():
    for d in ORDINARY:
        a, b = (Arena(torch.ones(2, 3, dtype=d), Layout((2, 3), (1, 2), 1), p, "cpu") for p in poisons(d))
        assert not a.touched() and not a.trespassed() and torch.equal(a.contents(), b.contents())
        assert a.buffer[0].ne(b.buffer[0]) or a.buffer[0].isnan()
        a.buffer[0] = 1 if d != torch.bool else ~a.buffer[0]
        assert a.trespassed()
