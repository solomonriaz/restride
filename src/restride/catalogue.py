"""Every operator PyTorch tests, with arguments that make sense for it.

PyTorch ships its own test catalogue (``op_db``): some 700 operators, each with functions that produce valid
sample inputs. It is an internal module, so this is the only file that touches it.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import Any

import torch
from torch.overrides import resolve_name

from .oracle import Call, Mode, tensors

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
        samples = [s for s in samples if 0 < sum(t.numel() for t in tensors((s.input, s.args, s.kwargs))) <= 4096]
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


def operators() -> list[Operator]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from torch.testing._internal.common_methods_invocations import op_db
    out: dict[str, Operator] = {}
    for info in op_db:
        name = info.name + (f".{info.variant_test_name}" if info.variant_test_name else "")
        out.setdefault(name, Operator(name, info))
    return [out[k] for k in sorted(out)]
