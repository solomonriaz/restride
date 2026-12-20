"""Layout bugs that other people reported against PyTorch: an answer key that restride had no part in.

Sources, all from 20 December 2026:
* the searches below in PyTorch's issue tracker
* the fixes in pull requests 203893 to 203899, a stack that one of the results belongs to

Kept: single operators on ordinary tensors, on the CPU or an Apple GPU, that go wrong in PyTorch 2.16.0 on an M4 Mac. Left
out: CUDA, torch.compile, distributed and sparse tensors, ``out=`` buffers that overlap an input, copies between devices, and
reports that do not reproduce here. Two reports of the same defect count once. Reports that were only found by looking up
something that restride had already shown are left out as well, such as 185650 (kron): restride finds those by definition.

Each case shows the bug the way it was reported, in ``show``, without any help from restride. ``args`` are ordinary
contiguous arguments of the same shapes, for :func:`restride.check`, which is not told what the odd layout is.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

SILENT = 'is:issue label:"module: correctness (silent)" created:>2026-03-01 '
SEARCHES = [
    *(SILENT + words for words in ("stride in:title", "strided", '"non-contiguous"', "noncontiguous", "expanded in:title", "transposed", "overlap in:title")),
    'is:issue "non-contiguous" in:title wrong created:>2026-03-01',
    'is:issue "out=" in:title view created:>2026-03-01',
    'is:issue "out of bounds" in:title stride created:>2026-03-01',
    "is:pr strides in:title fix created:>2026-07-01",
    'is:pr "non-contiguous" in:title fix created:>2026-07-01',
]  # fmt: skip

LAST = torch.channels_last
f64 = torch.float64


def plain(t: torch.Tensor) -> torch.Tensor:
    return t.clone(memory_format=torch.contiguous_format)


def turned(t: torch.Tensor) -> torch.Tensor:
    """The same numbers, stored column by column."""
    return plain(t.transpose(0, 1)).transpose(0, 1)


def gradient(fn: Callable[..., torch.Tensor], *xs: torch.Tensor, at: int = 0) -> torch.Tensor:
    xs = tuple(x.detach().requires_grad_() for x in xs)
    y = fn(*xs)
    (y * torch.linspace(0.5, 1.5, y.numel(), dtype=y.dtype).reshape(y.shape)).sum().backward()
    return xs[at].grad


@dataclass(frozen=True)
class Report:
    number: int
    date: str
    what: str
    show: Callable[[], tuple[torch.Tensor, torch.Tensor]]
    """Returns what PyTorch computes and what it computes for contiguous copies."""
    fn: Callable[..., Any]
    args: Callable[[], tuple[Any, ...]]
    op: str = ""
    """The operator's name in PyTorch's test catalogue. Empty: not in there, so a hunt cannot find it."""
    mode: str = "plain"
    silent: bool = True
    """Whether it gives no error. The others refuse a legal layout."""
    also: int = 0
    """Another report of the same defect."""


def _into(
    fn: Callable[..., Any], buffer: torch.Tensor, view: Callable[[torch.Tensor], torch.Tensor], *args: Any, **kw: Any
):
    """Writes to a view of a buffer. Returns the view, and the result without ``out=``."""
    fn(*args, out=view(buffer), **kw)
    return view(buffer), fn(*args, **kw)


def _conv(x, w):
    return F.conv2d(x.transpose(2, 3), w, padding=1, groups=2)


def _conv_args():
    return torch.randn(1, 6, 1, 8, dtype=f64), torch.randn(2, 3, 3, 3, dtype=f64)


def _show_conv():
    x, w = _conv_args()
    return gradient(_conv, x.to(memory_format=LAST), w.to(memory_format=LAST), at=1), gradient(_conv, x, w, at=1)


def _norm_eval(x):
    c = x.shape[1]
    return F.batch_norm(x, torch.zeros(c), torch.ones(c), training=False)


def _narrow(shape):
    """Images of width 1 with channels and height swapped in memory. That is channels-last, except to some."""
    x = torch.randn(shape)
    return plain(x.transpose(1, 2)).transpose(1, 2), x


def _show_norm(fn, shape):
    odd, x = _narrow(shape)
    return gradient(fn, odd), gradient(fn, x)


def _softmax(x, out=None):
    """The version of softmax that autograd uses. The public one protects itself."""
    return torch._softmax(x, 0, False) if out is None else torch.ops.aten._softmax.out(x, 0, False, out=out)


def _sgd(p, g):
    p = p.detach().clone().requires_grad_()
    p.grad = g
    torch.optim.SGD([p], lr=1.0, fused=True).step()
    return p.detach()


def _show_sgd():
    p, g = torch.zeros(2, 3), torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    return _sgd(p, turned(g)), _sgd(p, g)


def _onednn_norm(w, b):
    x = torch.arange(32.0).reshape(2, 4, 2, 2) / 10
    return F.batch_norm(x.to_mkldnn(), torch.zeros(4), torch.ones(4), w, b, training=False).to_dense()


def _show_onednn():
    w = torch.tensor([1.0, 10, 2, 20, 3, 30, 4, 40])[::2]
    return _onednn_norm(w, torch.zeros(4)), _onednn_norm(plain(w), torch.zeros(4))


def _show_fill():
    t = torch.zeros(7, 3)
    t[:, :2].fill_diagonal_(1, wrap=True)
    return t[:, :2], torch.zeros(7, 2).fill_diagonal_(1, wrap=True)


def _show_scatter():
    index, ones = torch.tensor([[0], [2]]).expand(2, 16), torch.ones(2, 16)
    return tuple(torch.zeros(3, 32).scatter_add(0, i, ones) for i in (index, plain(index)))


def _lu_args():
    a = torch.tensor([[[2.0, 1], [1, 3]], [[4.0, 1], [2, 5]]], dtype=f64)
    lu, pivots = torch.linalg.lu_factor(a)
    return plain(lu[:, None]), plain(pivots[:, None]), torch.tensor([[[1.0], [2.0]]], dtype=f64)


def _show_lu():
    lu, pivots, b = _lu_args()
    as_lapack = plain(lu[:, 0].mT).mT[:, None]  # column by column, the way lu_factor returns it
    return torch.linalg.lu_solve(as_lapack, pivots, b), torch.linalg.lu_solve(lu, pivots, b)


def _show_segments():
    x, n = torch.arange(12.0).view(1, 4, 3).transpose(0, 1), torch.ones(4, 1, dtype=torch.long)
    return tuple(torch._segment_reduce(t, "sum", lengths=n, axis=1) for t in (x, plain(x)))


def _show_masked():
    x, m = torch.arange(24.0).reshape(4, 6).sin(), torch.arange(24).reshape(4, 6) % 5 == 0
    return torch._masked_softmax(turned(x), m, 1), torch._masked_softmax(x, m, 1)


def _pair(fn, odd):
    return fn(odd), fn(plain(odd))


def _series(*shape, dtype=torch.float32):
    n = int(torch.tensor(shape).prod())
    return torch.arange(1.0, 1 + n, dtype=dtype).reshape(shape)


REPORTS = [
    Report(192609, "2026-08-08", "fftfreq into a column", lambda: _into(torch.fft.fftfreq, torch.zeros(8, 3), lambda b: b[:, 0], 8), torch.fft.fftfreq, lambda: (8,), "", "out"),
    Report(199211, "2026-09-30", "isin refuses a transposed matrix", lambda: _pair(lambda t: torch.isin(torch.arange(9.0), t), _series(2, 3).t()), torch.isin, lambda: (torch.arange(9.0), _series(3, 2)), "isin", silent=False),
    Report(200542, "2026-10-10", "triu and tril into swapped batch dimensions", lambda: _into(torch.triu, torch.zeros(3, 2, 4, 4), lambda b: b.transpose(0, 1), _series(2, 3, 4, 4)), torch.triu, lambda: (_series(2, 3, 4, 4),), "triu", "out"),
    Report(200599, "2026-10-12", "lu_solve with a batch dimension of size 1", _show_lu, torch.linalg.lu_solve, _lu_args, "linalg.lu_solve"),
    Report(201719, "2026-10-22", "matrix_exp refuses a channels-last batch", lambda: _pair(torch.matrix_exp, (_series(8, 3, 4, 4) / 400).to(memory_format=LAST)), torch.matrix_exp, lambda: (_series(8, 3, 4, 4) / 400,), "matrix_exp", silent=False),
    Report(203078, "2026-11-02", "scatter_add with an expanded index", _show_scatter, torch.Tensor.scatter_add, lambda: (torch.zeros(3, 32), 0, torch.tensor([[0] * 16, [2] * 16]), torch.ones(2, 16)), "scatter_add"),
    Report(203893, "2026-11-07", "_segment_reduce with a batch dimension of size 1", _show_segments, lambda x, n: torch._segment_reduce(x, "sum", lengths=n, axis=1), lambda: (_series(4, 1, 3), torch.ones(4, 1, dtype=torch.long))),
    Report(204181, "2026-11-10", "fill_diagonal_ with wrap on a narrow view", _show_fill, lambda t: t.fill_diagonal_(1, wrap=True), lambda: (torch.zeros(7, 2),), "", "inplace"),
    Report(204365, "2026-11-11", "oneDNN batch norm with strided weights", _show_onednn, _onednn_norm, lambda: (_series(4), torch.zeros(4))),
    Report(205063, "2026-11-15", "median of an expanded tensor", lambda: _pair(lambda t: t.median(0).values, torch.tensor([3.0, 1.0, 2.0]).expand(2, 3)), lambda t: torch.median(t, 0).values, lambda: (_series(2, 3),), "median"),
    Report(205497, "2026-11-18", "fused optimizers with a transposed gradient", _show_sgd, _sgd, lambda: (torch.zeros(2, 3), _series(2, 3))),
    Report(206219, "2026-11-23", "matmul, vector @ matrix, into a column", lambda: _into(torch.matmul, torch.zeros(2, 4), lambda b: b[:, 0], _series(2), _series(2, 2)), torch.matmul, lambda: (_series(2), _series(2, 2)), "matmul", "out"),
    Report(206423, "2026-11-24", "narrow_copy into a transposed buffer", lambda: _into(torch.narrow_copy, torch.zeros(2, 3), torch.t, _series(3, 4), 1, 1, 2), torch.narrow_copy, lambda: (_series(3, 4), 1, 1, 2), "narrow_copy", "out"),
    Report(207526, "2026-12-02", "_masked_softmax of a transposed tensor", _show_masked, torch._masked_softmax, lambda: (_series(4, 6).sin(), torch.arange(24).reshape(4, 6) % 5 == 0, 1)),
    Report(208365, "2026-12-06", "batch_norm backward, channels last with width 1", lambda: _show_norm(_norm_eval, (2, 8, 8, 1)), _norm_eval, lambda: (torch.randn(2, 8, 8, 1),), "nn.functional.batch_norm", "grad", also=209309),
    Report(209458, "2026-12-14", "gelu into a transposed buffer", lambda: _into(F.gelu, torch.zeros(4, 2), torch.t, _series(2, 4)), F.gelu, lambda: (_series(2, 4),), "nn.functional.gelu", "out"),
    Report(209459, "2026-12-14", "_softmax.out into a transposed buffer", lambda: _into(_softmax, torch.zeros(4, 2), torch.t, _series(2, 4)), _softmax, lambda: (_series(2, 4),), "", "out"),
    Report(209571, "2026-12-14", "conv2d backward, grouped, channels last", _show_conv, _conv, _conv_args, "nn.functional.conv2d", "grad"),
]  # fmt: skip
