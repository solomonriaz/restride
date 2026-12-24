"""Operators with known defects, one for every kind of failure. Each must be caught and named correctly, and
the healthy versions must pass."""

import random

import pytest
import torch

import restride
from restride import Call, Layout, Oracle, Skip, draw, shrink


def raw(x):
    """The whole buffer behind a tensor, as a careless kernel sees it."""
    return torch.empty(0, dtype=x.dtype).set_(x.untyped_storage())


# ---- healthy
def double(x):
    return x * 2


def weighted_sum(x, w):
    return (x * w).sum(-1)


def double_(x):
    return x.mul_(2)


# ---- careless
def ignores_strides(x):
    """Reads numel() cells from the start of the window, whatever the strides are."""
    return raw(x)[x.storage_offset() : x.storage_offset() + x.numel()].reshape(x.shape) * 2


def ignores_offset(x):
    return raw(x).as_strided(x.shape, x.stride(), 0) * 2


def ignores_order(x):
    """Right numbers, wrong places: sorts strides, as a kernel assuming row-major data would."""
    return x.as_strided(x.shape, sorted(x.stride(), reverse=True), x.storage_offset()) * 2


def scribbles(x):
    """Correct result, but uses the cell after the window as scratch space."""
    last = x.storage_offset() + sum(s * (n - 1) for s, n in zip(x.stride(), x.shape))
    raw(x)[last + 1] = 5
    return x * 2


def clobbers_input(x):
    y = x * 2
    if not x.is_contiguous():
        x.view(-1)[:1].add_(1) if x.dim() == 1 else x.select(0, 0).add_(1)
    return y


def forgets_to_write_back_(x):
    """Works on a contiguous copy, as many GPU kernels do, and drops it."""
    y = x if x.is_contiguous() else x.contiguous()
    return y.mul_(2)


def demands_contiguous(x):
    return x.view(-1).sum()


class WrongBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.plain = x.is_contiguous()
        return x * 2

    @staticmethod
    def backward(ctx, g):
        return g * 2 if ctx.plain else g * 3


X = torch.arange(1.0, 13.0).reshape(3, 4)
GAPS = Layout((3, 4), (8, 2), 0)
SHIFTED = Layout((3, 4), (4, 1), 3)
TURNED = Layout((3, 4), (1, 3), 0)


def judge(fn, layout, mode="plain", x=X):
    return Oracle("cpu").check(Call(fn.__name__ if hasattr(fn, "__name__") else "f", fn, (x,), {}, mode), {0: layout})


@pytest.mark.parametrize(
    "fn, layout, mode, kind",
    [
        (ignores_strides, GAPS, "plain", "reads out of bounds"),
        (ignores_strides, TURNED, "plain", "wrong result"),
        (ignores_offset, SHIFTED, "plain", "reads out of bounds"),
        (ignores_order, TURNED, "plain", "wrong result"),
        (scribbles, SHIFTED, "plain", "writes out of bounds"),
        (clobbers_input, TURNED, "plain", "modifies its input"),
        (forgets_to_write_back_, GAPS, "inplace", "loses a write"),
        (demands_contiguous, TURNED, "plain", "refuses"),
        (WrongBackward.apply, GAPS, "grad", "wrong gradient"),
    ],
)
def test_every_kind_of_defect_is_caught_and_named(fn, layout, mode, kind):
    f = judge(fn, layout, mode)
    assert f and f.kind == kind, f and (f.kind, f.detail)


@pytest.mark.parametrize("layout", [GAPS, SHIFTED, TURNED, Layout((3, 4), (0, 1), 0), Layout((3, 4), (1, 1), 2)])
def test_healthy_operators_pass(layout):
    assert judge(double, layout) is None and judge(double, layout, "grad") is None
    if not layout.shares_cells:
        assert judge(double_, layout, "inplace") is None


def test_pytorchs_own_basics_pass():
    rng = random.Random(0)
    for fn, args in (
        (torch.add, (X, X + 1)),
        (torch.matmul, (X, X.T.clone())),
        (torch.softmax, (X, 1)),
        (torch.sum, (X, 0)),
        (torch.nn.functional.gelu, (X,)),
    ):
        for _ in range(25):
            call = Call(fn.__name__, fn, args)
            layouts = {i: draw(tuple(call.leaves()[0][i].shape), rng) for i in call.slots()}
            assert Oracle("cpu").check(call, layouts) is None


def test_overreading_is_caught_even_on_a_plain_tensor():
    peek = lambda x: x.sum() + torch.nan_to_num(raw(x)[x.storage_offset() + x.numel()], nan=7.0)  # noqa: E731
    f = judge(peek, Layout.plain((3, 4)))
    assert f and f.kind == "reads out of bounds"


def test_random_and_ill_conditioned_operators_are_left_alone():
    with pytest.raises(Skip, match="random"):
        judge(lambda x: x + torch.rand_like(x), GAPS)
    with pytest.raises(Skip, match="ill-conditioned"):
        judge(lambda x: torch.sin(x * 1e6), GAPS)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64])
def test_rounding_noise_around_zero_is_not_a_defect(dtype):
    """The spread of equal numbers is 0 up to rounding, and the rounding depends on the order. This once produced
    false reports against masked.std, for complex inputs, and against std, det and others for double precision."""
    same = torch.full((3, 4), 0.505, dtype=dtype)
    last = torch.finfo(dtype).eps
    spread = lambda x: (x - x.mean() * (1 + last * x.is_contiguous())).abs().pow(2).mean().sqrt()  # noqa: E731
    try:
        found = judge(spread, TURNED, x=same)
    except Skip:
        found = None
    assert found is None


def test_tiny_results_are_compared_with_the_inputs():
    """gelu(-5) is 0 or -3e-7, depending on who computes it. If the whole result is that small, it used to count as
    wrong."""
    tail = lambda e: lambda x: x * (0 if x.is_contiguous() else e)  # noqa: E731
    assert judge(tail(6e-8), TURNED, x=torch.full((3, 4), -5.0)) is None
    assert judge(tail(1e-4), TURNED, x=torch.full((3, 4), -5.0)).kind == "wrong result"


def test_last_digit_jitter_is_not_a_stray_read():
    """GPUs add in whatever order threads finish. This once produced false reports against index_reduce."""
    calls = []

    def jitter(x):
        calls.append(1)
        return x * 2 * (1 + 1e-7 * (len(calls) % 3))

    assert judge(jitter, GAPS) is None and judge(jitter, TURNED) is None


def test_documented_side_effects_are_allowed():
    def normalise(x, running_mean):
        running_mean.mul_(0.9).add_(x.mean(0), alpha=0.1)
        return x - x.mean(0)

    for args, kwargs, updates in (
        ((X, torch.zeros(4)), {}, (1,)),
        ((X,), {"running_mean": torch.zeros(4)}, ("running_mean",)),
    ):
        call = Call("normalise", normalise, args, kwargs, updates=updates)
        assert Oracle("cpu").check(call, {0: GAPS}) is None
        assert Oracle("cpu").check(Call("normalise", normalise, args, kwargs), {0: GAPS}).kind == "modifies its input"


def test_rounding_is_not_a_defect():
    """Adding up in another order may change the last few digits. It may not change the first three."""
    off_by = lambda e: lambda x: x.sum() * (1 if x.is_contiguous() else 1 + e)  # noqa: E731
    assert judge(off_by(1e-6), TURNED) is None
    assert judge(off_by(1e-3), TURNED).kind == "wrong result"


# ---- check(), shrink() and the scripts they produce
def test_check_is_usable_in_a_test_suite():
    restride.check(weighted_sum, torch.rand(3, 4), torch.rand(4), grad=True)
    restride.check(double_, torch.rand(3, 4), inplace=True)
    with pytest.raises(AssertionError, match="ignores_strides reads out of bounds") as e:
        restride.check(ignores_strides, torch.rand(5, 6))
    assert "as_strided" in str(e.value)
    with pytest.raises(ValueError, match="cannot be checked"):
        restride.check(lambda x: x + torch.rand_like(x), torch.rand(3))


def test_the_verdict_does_not_depend_on_the_first_layout():
    matrix = torch.tensor([[4.0, 1, 0], [1, 3, 1], [0, 1, 5]])
    for seed in range(20):
        with pytest.raises(ValueError, match="random"):
            restride.check(lambda x: x + torch.rand_like(x), torch.rand(4), trials=20, seed=seed)
        restride.check(torch.linalg.inv, matrix, trials=20, seed=seed)
    with pytest.raises(ValueError, match="no tensor"):
        restride.check(lambda n: n + 1, 3)
    restride.check(torch.arange, 5, out=True)  # takes no tensor, but writes to one


def test_failures_shrink_to_something_readable():
    f = judge(ignores_strides, Layout((6, 8), (3, 40), 5), x=torch.rand(6, 8))
    small = shrink(f)
    assert small.kind == f.kind
    t = small.call.leaves()[0][0]
    assert t.numel() <= 4 and small.layouts[0].offset == 0 and all(float(v).is_integer() for v in t.ravel())
