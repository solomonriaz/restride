"""Every operator PyTorch tests, with arguments that make sense for it.

PyTorch ships its own test catalogue (``op_db``): some 700 operators, each with functions that produce valid
sample inputs. It is an internal module, so this is the only file that touches it.
"""

from __future__ import annotations

import random
import re
import warnings
from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import Any

import torch
from torch.overrides import resolve_name

from .oracle import REFUSALS, Call, Mode, run, tensors

# Operators for which "same numbers, same answer" is not the contract.
EXEMPT: dict[str, str] = {
    r"view|view_as|as_strided.*|reshape|reshape_as|contiguous|ravel|flatten|unflatten|chunk|resize_.*|_chunk_cat": "returns a view or a copy, or refuses, depending on the layout by design",
    r"view_as_complex|view_as_real|real|imag|resolve_.*|conj": "returns a view; some need a particular layout, as documented",
    r"(new_)?empty.*|rand.*|(log_)?normal.*|bernoulli|multinomial|cauchy|exponential|geometric|uniform|.*dropout.*|.*rrelu.*|.*gumbel.*|.*fractional_max.*|(svd|pca)_lowrank": "random or uninitialised",
    r"svd|linalg\.(svd|eig|eigh|qr|lstsq.*|ldl.*|householder.*)|lu|lu_solve|lu_unpack|geqrf|ormqr|triangular_solve|lobpcg": "any of several answers is correct",
    r"to_sparse.*|sparse.*|_.*|torch\._.*|torch\.ops\..*|jiterator.*|histogramdd|item|tolist|to|nonzero_static": "internal, or not an operation on dense tensors",
}
EXEMPT_RE = [(re.compile(f"(?:{k})$"), why) for k, why in EXEMPT.items()]

# With repeated values these may return any of several equally valid indices.
TIES = re.compile(
    r"(arg)?sort|argm(ax|in)|topk|kthvalue|(nan)?median|mode|(max|min)_reduction_with_dim|cum(max|min)|nn\.functional\.(adaptive_)?max_pool.*|unique.*"
)


# With repeated indices, which of the competing values is kept is up to the thread that comes last.
LAST_ONE_WINS = re.compile(r"nn\.functional\.max_unpool.*|index_copy|index_put|scatter$|put")

# Arguments that an operator is documented to modify: running statistics, and weights with max_norm.
UPDATES: dict[str, tuple[int | str, ...]] = {
    r"(nn\.functional\.|native_)(batch|instance)_norm.*": (1, 2, 3, 4, "running_mean", "running_var"),
    r"nn\.functional\.embedding(_bag)?": (0, 1, "weight"),
}


LARGEST = 4096  # elements per call, to keep a hunt short


@dataclass(frozen=True)
class Operator:
    name: str
    info: Any

    @property
    def exempt(self) -> str | None:
        return next((why for pattern, why in EXEMPT_RE if pattern.match(self.name)), None)

    @property
    def public_name(self) -> str:
        """How a user would write it: ``torch.nn.functional.pad``."""
        try:
            name = resolve_name(self.info.op)
        except Exception:
            name = None
        return name or f"torch.{self.info.name}"

    def modes(self, device: str) -> list[Mode]:
        out: list[Mode] = ["plain"]
        if self.info.inplace_variant is not None:
            out.append("inplace")
        if self.info.supports_out:
            out.append("out")
        if self.info.supports_autograd:
            out.append("grad")
        return out

    def calls(self, dtype: torch.dtype, limit: int) -> Iterator[Call]:
        """Up to ``limit`` calls on sample inputs made on the CPU, evenly spread over those available."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.manual_seed(0)
            try:
                samples = list(self.info.sample_inputs("cpu", dtype, requires_grad=False))
            except Exception:
                return
        size = {id(s): sum(t.numel() for t in tensors((s.input, s.args, s.kwargs))) for s in samples}
        if not any(size.values()):  # makes a tensor out of nothing: only where it is written to can vary
            samples = samples if self.info.supports_out else []
        else:
            samples = [s for s in samples if size[id(s)]]
            samples = [s for s in samples if size[id(s)] <= LARGEST] or sorted(samples, key=lambda s: size[id(s)])[:1]
        updates = next((v for k, v in UPDATES.items() if re.fullmatch(k, self.name)), ())
        for s in samples[:: max(1, len(samples) // limit)][:limit]:
            yield Call(self.name, self.info.op, (s.input, *s.args), dict(s.kwargs), updates=updates)


def variant(op: Operator, call: Call, mode: Mode) -> Call | None:
    """The in-place, out= or differentiated form of a call, if it has one."""
    if mode in ("plain", "grad"):
        return replace(call, mode=mode)
    if mode == "inplace":
        if not isinstance(call.args[0], torch.Tensor):
            return None
        return replace(call, fn=op.info.inplace_variant, mode=mode)
    try:
        result = call.fn(*call.args, **call.kwargs)
    except Exception:
        return None
    if not isinstance(result, torch.Tensor):
        return None
    return replace(call, kwargs={**call.kwargs, "out": torch.zeros(result.shape, dtype=result.dtype)}, mode=mode)


MOVES = ("cut", "grow", "add")

# Asking an operator whether it takes a shape only works if it checks. These do not.
UNCHECKED = re.compile(r"native_.*|nn\.functional\.(ctc_loss|embedding_bag)")

# Elements that share memory are equal. That makes matrices singular and spreads zero, and the answer undefined.
UNDEFINED_IF_EQUAL = re.compile(r"(linalg\.)?(slog|log)?det.*|corrcoef")


def reshaped(call: Call, move: str, at: int, rng: random.Random) -> Call | None:
    """The call with a dimension of its main tensor cut down to 1, made longer, or added, if the operator accepts that.

    PyTorch's sample inputs are small and seldom have dimensions of size 1 or more than one batch dimension, but that
    is where kernels branch. No rule here says which shapes an operator takes. It is simply asked: whatever it accepts
    in contiguous tensors, it has to handle in others. The other tensors follow suit, or do not, at random."""
    leaves = list(call.leaves()[0])
    where = [i for i in call.slots() if leaves[i].numel() and leaves[i].dim()]
    if not where or UNCHECKED.match(call.name):
        return None
    main = max(where, key=lambda i: leaves[i].dim())  # the first of those with the most dimensions
    if rng.random() < 0.2:
        main = rng.choice(where)
    d = at % leaves[main].dim()
    n, alone = leaves[main].shape[d], rng.random() < 0.5
    like = [(main, d)] if alone else [(i, e) for i in where for e in range(leaves[i].dim()) if leaves[i].shape[e] == n]
    if move == "add":
        copies = rng.choice((1, 1, 2, 3))
        for i in [main] if alone else where:
            if d <= leaves[i].dim():
                leaves[i] = _copies(leaves[i].unsqueeze(d), d, copies)
    elif move == "cut" and n > 1:
        for i, e in like:
            leaves[i] = leaves[i].narrow(e, 0, 1).contiguous()
    else:
        copies = rng.choice((2, 4, 8))
        for i, e in like:
            leaves[i] = _copies(leaves[i], e, copies)
    if sum(t.numel() for t in leaves if isinstance(t, torch.Tensor)) > LARGEST:
        return None
    new = call.with_leaves(leaves)
    try:
        run(new, {}, 0, "cpu")
    except REFUSALS:
        return None
    return new


def _copies(t: torch.Tensor, dim: int, n: int) -> torch.Tensor:
    """``t`` n times in a row. Not exact copies if they are numbers, because mixing up equal ones would go unnoticed."""
    factors = [1 + 0.25 * k for k in range(n)] if t.dtype.is_floating_point or t.dtype.is_complex else [1] * n
    return torch.cat([t * f if f != 1 else t for f in factors], dim)


def operators() -> list[Operator]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            from torch.testing._internal.common_methods_invocations import op_db
        except ModuleNotFoundError as e:
            raise SystemExit(f"PyTorch's test catalogue needs {e.name}. Run: pip install {e.name}") from None
    out: dict[str, Operator] = {}
    for info in op_db:
        name = info.name + (f".{info.variant_test_name}" if info.variant_test_name else "")
        out.setdefault(name, Operator(name, info))
    return [out[k] for k in sorted(out)]
