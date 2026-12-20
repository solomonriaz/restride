"""Runs an operator on the same numbers in two places, and judges the difference.

The reference is the operator itself on plain contiguous copies. No second device, library or specification is
needed, and the checker has no opinion about what the right answer is: only that there is one.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten

from .arena import ORDINARY, Arena, Layout, poisons

Kind = Literal[
    "wrong result",
    "reads out of bounds",
    "writes out of bounds",
    "loses a write",
    "modifies its input",
    "wrong gradient",
    "refuses",
]
SILENT: tuple[Kind, ...] = (
    "wrong result",
    "reads out of bounds",
    "writes out of bounds",
    "loses a write",
    "modifies its input",
    "wrong gradient",
)
Mode = Literal["plain", "inplace", "out", "grad"]


# How operators say no. Anything else, a NameError for instance, is a mistake in restride and must surface as one.
REFUSALS = (RuntimeError, ValueError, TypeError, IndexError, AssertionError)


@dataclass(frozen=True)
class Call:
    """An operator with concrete arguments. Tensors inside ``args`` are the values to lay out in memory."""

    name: str
    fn: Callable[..., Any]
    args: tuple[Any, ...]
    kwargs: dict[str, Any] = field(default_factory=dict)
    mode: Mode = "plain"
    updates: tuple[int | str, ...] = ()
    """Arguments, by position or name, that the operator is documented to modify, like the running statistics
    of batch norm."""

    def leaves(self) -> tuple[list[Any], Any]:
        return tree_flatten((self.args, self.kwargs))

    def slots(self) -> list[int]:
        """Which leaves are tensors that can be laid out differently."""
        return [
            i
            for i, x in enumerate(self.leaves()[0])
            if isinstance(x, torch.Tensor) and x.layout == torch.strided and x.dtype in ORDINARY
        ]

    def updated(self) -> set[int]:
        """Slots of the tensors in ``updates``."""
        named = dict(enumerate(self.args)) | self.kwargs
        mine = {id(t) for n in self.updates for t in tensors(named.get(n))}
        leaves = self.leaves()[0]
        return {i for i in self.slots() if id(leaves[i]) in mine}

    def with_leaves(self, leaves: Sequence[Any]) -> Call:
        args, kwargs = tree_unflatten(list(leaves), self.leaves()[1])
        return replace(self, args=args, kwargs=kwargs)


Layouts = dict[int, Layout]
"""A layout for some of a call's tensors, by leaf index. "out" tensors use index -1."""


@dataclass(frozen=True)
class Failure:
    call: Call
    layouts: Layouts
    kind: Kind
    detail: str
    device: str
    got: Any = None
    want: Any = None
    poison: int = 1
    """Which of the two poisons shows it."""


class Skip(Exception):
    """The case says nothing about the operator."""


@dataclass
class Outcome:
    result: Any
    arenas: dict[int, Arena]
    gradients: list[torch.Tensor | None]


def tensors(x: Any) -> list[torch.Tensor]:
    return [t for t in tree_flatten(x)[0] if isinstance(t, torch.Tensor)]


def run(call: Call, layouts: Layouts, which: int, device: str, seed: int = 0) -> Outcome:
    """Executes the call with every tensor in an arena. ``which`` picks one of the two poisons."""
    leaves, _ = call.leaves()
    arenas: dict[int, Arena] = {}
    placed = list(leaves)
    for i in call.slots():
        t = leaves[i]
        a = arenas[i] = Arena(t, layouts.get(i) or Layout.plain(tuple(t.shape)), poisons(t.dtype)[which], device)
        placed[i] = a.tensor
    live = call.with_leaves(placed)
    torch.manual_seed(seed)
    grads: list[torch.Tensor | None] = []
    if call.mode == "grad":
        inputs = [
            placed[i].detach().requires_grad_() if leaves[i].dtype.is_floating_point else placed[i]
            for i in call.slots()
        ]
        for i, x in zip(call.slots(), inputs):
            placed[i] = x
        live = call.with_leaves(placed)
        result = live.fn(*live.args, **live.kwargs)
        outs = [t for t in tensors(result) if t.requires_grad and t.dtype.is_floating_point]
        wanted = [x for x in inputs if x.requires_grad]
        if not outs or not wanted:
            raise Skip
        # An uneven weighting, so that gradients landing in the wrong place cannot cancel out.
        loss = sum(
            (
                t
                * torch.linspace(0.5, 1.5, max(t.numel(), 1), device=t.device, dtype=t.dtype)[: t.numel()].reshape(
                    t.shape
                )
            ).sum()
            for t in outs
        )
        grads = [None if g is None else g.detach().cpu() for g in torch.autograd.grad(loss, wanted, allow_unused=True)]  # type: ignore[arg-type]
    elif call.mode == "out":
        template = call.kwargs["out"]
        target = arenas[-1] = Arena(
            torch.zeros_like(template, device="cpu"),
            layouts.get(-1) or Layout.plain(tuple(template.shape)),
            poisons(template.dtype)[which],
            device,
        )
        live.fn(*live.args, **{**live.kwargs, "out": target.tensor})
        result = target.tensor
    else:
        result = live.fn(*live.args, **live.kwargs)
    return Outcome(result, arenas, grads)


def _values(x: Any) -> list[Any]:
    return [
        t.detach().resolve_conj().resolve_neg().cpu().clone() if isinstance(t, torch.Tensor) else t
        for t in tree_flatten(x)[0]
    ]


def spread(a: Sequence[Any], b: Sequence[Any], floor: float = 1e-6) -> float:
    """Largest difference between two results, relative to their size, or to ``floor`` if they are smaller than that.
    Infinite if they differ in kind."""
    if len(a) != len(b):
        return float("inf")
    worst = 0.0
    for x, y in zip(a, b):
        if not isinstance(x, torch.Tensor):
            if isinstance(x, float) and isinstance(y, float):
                x, y = torch.tensor(x), torch.tensor(y)
            else:
                if type(x) is not type(y) or (isinstance(x, (int, bool, str)) and x != y):
                    return float("inf")
                continue
        if not isinstance(y, torch.Tensor) or x.shape != y.shape or x.dtype != y.dtype:
            return float("inf")
        if x.layout != torch.strided or x.numel() == 0:
            continue
        if not (x.dtype.is_floating_point or x.dtype.is_complex):
            if not torch.equal(x, y):
                return float("inf")
            continue
        if x.dtype.is_complex:
            x, y = torch.view_as_real(x.to(torch.complex128)), torch.view_as_real(y.to(torch.complex128))
        x, y = x.double(), y.double()
        odd = ~(x.isfinite() & y.isfinite())
        if not bool(((x[odd] == y[odd]) | (x[odd].isnan() & y[odd].isnan())).all()):
            return float("inf")
        x, y = x[~odd], y[~odd]
        if x.numel():
            size = max(float(x.abs().max()), float(y.abs().max()), floor)
            worst = max(worst, float((x - y).abs().max()) / size)
    return worst


def _nudged(call: Call, rng: torch.Generator) -> Call:
    """The same call with its real and complex inputs changed by a few units in the last place."""
    leaves = list(call.leaves()[0])
    for i in call.slots():
        t = leaves[i]
        if t.dtype.is_floating_point or t.dtype.is_complex:
            noise = 2 * torch.rand(t.shape, generator=rng, dtype=torch.float64) - 1  # float32 would round to nothing
            leaves[i] = (t * (1 + 4 * torch.finfo(t.dtype).eps * noise)).to(t.dtype)
    return call.with_leaves(leaves)


def _floor(call: Call) -> float:
    """Below which size a result is compared with the inputs instead of with itself. Two ways to compute gelu(-5) give 0
    and -3e-7. That is all the first digits wrong, and yet only the last digit of something multiplied by 5."""
    sizes = [
        t.abs()[t.isfinite()] for t in tensors((call.args, call.kwargs)) if t.is_floating_point() or t.is_complex()
    ]
    return max([1e-6, *(0.02 * float(t.max()) for t in sizes if t.numel())])


class Oracle:
    """Judges one operator call on one device."""

    def __init__(self, device: str) -> None:
        self.device = device

    def _representable(self, call: Call, layouts: Layouts) -> Call:
        """The call with the values its tensors really hold once laid out, since elements may share memory."""
        leaves = list(call.leaves()[0])
        for i, layout in layouts.items():
            if i >= 0:
                leaves[i] = Arena(leaves[i], layout, poisons(leaves[i].dtype)[1], "cpu").values
        return call.with_leaves(leaves)

    def reference(self, call: Call) -> tuple[Outcome, float] | Failure:
        """The result on plain copies, and how much it may legitimately vary. Raises :class:`Skip` if the
        call fails, is random, or is so ill-conditioned that rounding decides the answer."""
        try:
            base = run(call, {}, 0, self.device, seed=0)
            if call.mode in ("out", "inplace"):
                # A target of another shape may be resized, or refused. Either way the case is about that.
                target = call.kwargs["out"] if call.mode == "out" else call.args[0]
                right = (
                    base.result
                    if call.mode == "inplace"
                    else call.fn(*call.args, **{k: v for k, v in call.kwargs.items() if k != "out"})
                )
                if not isinstance(right, torch.Tensor) or right.shape != target.shape:
                    raise Skip("the target has the wrong shape")
            other_seed = run(call, {}, 0, self.device, seed=1)
            other_poison = run(call, {}, 1, self.device, seed=0)
        except Skip:
            raise
        except REFUSALS as e:
            raise Skip(f"{type(e).__name__}: {(str(e).splitlines() or [''])[0][:120]}") from None
        # GPUs add numbers up in whatever order threads finish, so identical calls may differ in the last digits.
        floor = _floor(call)
        if _differ(base, other_seed, floor) > _rounding(call):
            raise Skip("random, or leaves memory uninitialised")
        if _differ(base, other_poison, floor) > _rounding(call):
            return Failure(
                call,
                {},
                "reads out of bounds",
                "the result depends on what lies around the tensor",
                self.device,
                _values(other_poison.result),
                _values(base.result),
            )
        try:
            rough = run(_nudged(call, torch.Generator().manual_seed(0)), {}, 0, self.device)
        except Exception:
            raise Skip("fails for slightly different inputs") from None
        wobble = _differ(base, rough, floor)
        if wobble > 1e-3:
            raise Skip("ill-conditioned")
        return base, wobble

    def check(self, call: Call, layouts: Layouts) -> Failure | None:
        """None if the operator gives the same answer with its tensors laid out as ``layouts``."""
        call = self._representable(call, layouts)
        standard = self.reference(call)
        if isinstance(standard, Failure):
            return standard
        base, wobble = standard
        allowed, floor = max(50 * wobble, _rounding(call)), _floor(call)

        def off(a: list[Any], b: list[Any]) -> float:
            return spread(a, b, floor)

        def fail(kind: Kind, detail: str, got: Any = None, want: Any = None, poison: int = 1) -> Failure:
            return Failure(call, layouts, kind, detail, self.device, got, want, poison)

        seen = []
        for which in (0, 1):
            try:
                seen.append(run(call, layouts, which, self.device))
            except Skip:
                raise
            except REFUSALS as e:
                return fail("refuses", f"{type(e).__name__}: {(str(e).splitlines() or [''])[0][:160]}")
        written = {-1} if call.mode == "out" else {call.slots()[0]} if call.mode == "inplace" else set()
        expected = written | call.updated()
        for one in seen:
            for i, a in one.arenas.items():
                if a.trespassed():
                    return fail("writes out of bounds", f"cells around tensor {i} were overwritten")
                if i not in expected and a.touched():
                    return fail("modifies its input", f"tensor {i} changed")
        want = _values(base.result)
        got = [_values(r.result) for r in seen]
        if call.mode in ("inplace", "out"):
            # Judge what is in memory, not what the operator says it returned.
            (w,) = written
            want, got = [base.arenas[w].contents()], [[r.arenas[w].contents()] for r in seen]
        if off(want, got[0]) > allowed or off(want, got[1]) > allowed:
            worse = 1 if off(want, got[1]) > allowed else 0
            if off(got[0], got[1]) > allowed:
                return fail(
                    "reads out of bounds", "the result depends on what lies around the tensor", got[worse], want, worse
                )
            if (
                written
                and all(not r.arenas[next(iter(written))].touched() for r in seen)
                and base.arenas[next(iter(written))].touched()
            ):
                return fail("loses a write", "the target was left unchanged", got[0], want)
            return fail(
                "wrong result",
                f"off by {min(off(want, got[worse]), 9.99e9):.2g} of the largest value",
                got[worse],
                want,
                worse,
            )
        g = [_grads(r) for r in seen]
        if call.mode == "grad" and (off(_grads(base), g[0]) > allowed or off(_grads(base), g[1]) > allowed):
            worse = 1 if off(_grads(base), g[1]) > allowed else 0
            return fail("wrong gradient", "the result is right, its gradient is not", g[worse], _grads(base), worse)
        return None


def _differ(a: Outcome, b: Outcome, floor: float) -> float:
    return max(spread(_values(a.result), _values(b.result), floor), spread(_grads(a), _grads(b), floor))


def _grads(o: Outcome) -> list[Any]:
    return [g for g in o.gradients if g is not None]


def _rounding(call: Call) -> float:
    """Summing in a different order is allowed to change the last few digits."""
    eps = [
        torch.finfo(t.dtype).eps
        for t in tensors((call.args, call.kwargs))
        if t.dtype.is_floating_point or t.dtype.is_complex
    ]
    return 200 * max(eps, default=1e-7)
