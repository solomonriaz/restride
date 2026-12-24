"""Goes through the catalogue looking for trouble, in worker processes that are allowed to die."""

from __future__ import annotations

import json
import multiprocessing as mp
import random
import re
import shutil
import tempfile
import time
import traceback
import warnings
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import torch

from .arena import Layout, draw
from .catalogue import LAST_ONE_WINS, MOVES, TIES, UNDEFINED_IF_EQUAL, Operator, operators, reshaped, variant
from .oracle import Call, Failure, Layouts, Oracle, Skip
from .report import script
from .shrink import shrink


@dataclass
class Finding:
    op: str
    mode: str
    kind: str
    dtype: str
    device: str
    layout: list[str]
    detail: str
    cases: int
    script: str
    tensors: list[dict[str, Any]] = field(default_factory=list)

    asdict = asdict


def random_layouts(call: Call, rng: random.Random) -> Layouts:
    """A layout for one or more of the call's tensors. The one that is written to must not overlap itself."""
    leaves, slots = call.leaves()[0], call.slots()
    if call.mode == "out":
        slots = [i for i in slots if leaves[i] is not call.kwargs["out"]]
    updated = call.updated()
    out: Layouts = {}
    if any(leaves[i].dim() in (4, 5) for i in slots) and rng.random() < 0.15:  # the whole model, as people do
        loose = rng.random() < 0.5
        out = {i: Layout.channels_last(tuple(leaves[i].shape)) for i in slots if leaves[i].dim() in (4, 5)}
        out = {i: v.loosened(rng) if loose else v for i, v in out.items()}
        return {i: v for i, v in out.items() if not v.is_plain}
    for i in slots:
        if rng.random() < (1 if len(slots) == 1 else 0.6):
            writable = (call.mode == "inplace" and i == slots[0]) or i in updated
            out[i] = draw(tuple(leaves[i].shape), rng, writable)
    if call.mode == "out":
        out[-1] = draw(tuple(call.kwargs["out"].shape), rng, writable=True)
    return {i: v for i, v in out.items() if not v.is_plain}


def _ambiguous(call: Call, layouts: Layouts) -> bool:
    """Whether several answers are right: because equal values make any of their indices correct, or because
    several values are sent to the same place and whichever arrives last stays."""
    if LAST_ONE_WINS.match(call.name):
        targets = [t for t in (call.leaves()[0][i] for i in call.slots()) if t.dtype in (torch.int32, torch.int64)]
        return any(t.unique().numel() < t.numel() for t in targets)
    if UNDEFINED_IF_EQUAL.match(call.name):
        return any(v.shares_cells for v in layouts.values())
    if not TIES.match(call.name):
        return False
    if any(v.shares_cells for v in layouts.values()):
        return call.name not in ("median", "nanmedian", "kthvalue", "sort", "topk", "mode") or call.mode != "plain"
    values = [call.leaves()[0][i] for i in call.slots()]
    return any(t.is_complex() or t.unique().numel() < t.numel() for t in values)


def _values_only(call: Call) -> Call:
    """For (values, indices) results, judge the values: with repeated values any index will do."""
    fn = call.fn
    if not TIES.match(call.name) or call.mode != "plain":
        return call
    return replace(call, fn=lambda *a, **k: (lambda r: r[0] if isinstance(r, tuple) else r)(fn(*a, **k)))


# A refusal of made-up shapes means nothing, they may just be wrong, unless it is the layout that is complained about.
ABOUT_LAYOUT = re.compile(r"view size|contiguous|stride|memory.?format|\.reshape\(|overlap|out of bounds for storage")


def _convincing(f: Failure) -> bool:
    """Whether a failure on made-up shapes says anything. It does not if the shapes may simply be wrong: if the
    operator leaves contiguous tensors too, or refuses for a reason other than the layout."""
    if f.kind == "refuses":
        return bool(ABOUT_LAYOUT.search(f.detail))
    return bool(f.layouts) or "out of bounds" not in f.kind


def _family(calls: list[Call], shapes: int, rng: random.Random) -> Iterator[tuple[Call, bool]]:
    """The calls, and then up to ``shapes`` others like them with tensors of other shapes, which are marked as such.

    Goes through every way to change one dimension before it repeats any, each time with another of the calls."""
    yield from ((c, False) for c in calls)
    rank = max((c.leaves()[0][i].dim() for c in calls for i in c.slots()), default=0)
    ways: list[tuple[str, int]] = []
    tries = 0
    while rank and shapes and tries < 8 * shapes:
        if not ways:
            ways = [(move, d) for move in MOVES for d in range(rank)]
            rng.shuffle(ways)
        tries += 1
        if new := reshaped(rng.choice(calls), *ways.pop(), rng):
            if rng.random() < 0.3:
                new = reshaped(new, rng.choice(MOVES), rng.randrange(rank), rng) or new
            shapes -= 1
            yield new, True


def examine(
    op: Operator,
    device: str,
    dtypes: Sequence[torch.dtype],
    rng: random.Random,
    samples: int,
    shapes: int,
    layouts: int,
    log: Any = None,
) -> Iterator[tuple[str, Any]]:
    """Yields ("case", None) per comparison, ("skip", reason) and ("failure", (as called, as judged, made up))."""
    oracle = Oracle(device)
    for dtype in dtypes:
        for call, made_up in _family(list(op.calls(dtype, samples)), shapes, rng):
            for mode in op.modes(device):
                if mode == "grad" and not dtype.is_floating_point:
                    continue
                v = variant(op, call, mode)
                if v is None or not v.slots():
                    continue
                for _ in range(layouts):
                    plan = random_layouts(v, rng)
                    if not plan or _ambiguous(v, plan):
                        continue
                    if log:
                        log(op.name, mode, str(dtype), {k: (x.shape, x.stride, x.offset) for k, x in plan.items()})
                    try:
                        f = oracle.check(_values_only(v), plan)
                    except Skip as e:
                        yield "skip", str(e).split(":")[0]
                        break
                    yield "case", None
                    if f and (not made_up or _convincing(f)):
                        yield "failure", (replace(f, call=v), f, made_up)


def _work(*args: Any) -> None:
    """A mistake in restride must never look like one in PyTorch: pass it on as what it is."""
    try:
        _examine_all(*args)
    except BaseException:
        args[-1].put(traceback.format_exc())
        args[-1].close()
        args[-1].join_thread()


def _examine_all(
    names: list[str],
    device: str,
    dtypes: list[str],
    seed: int,
    samples: int,
    shapes: int,
    layouts: int,
    path: str,
    queue: Any,
) -> None:
    torch.set_num_threads(1)
    warnings.simplefilter("ignore")
    wanted, known = set(names), {o.name: o for o in operators()}

    def log(*case: Any) -> None:
        with open(path, "w") as f:
            f.write(json.dumps(case, default=str))

    for name in names:
        op, cases = known[name], 0
        skips: dict[str, int] = {}
        found: dict[tuple[str, str], list[Any]] = {}
        rng = random.Random(f"{seed}/{name}")
        for what, data in examine(op, device, [getattr(torch, d) for d in dtypes], rng, samples, shapes, layouts, log):
            if what == "case":
                cases += 1
            elif what == "skip":
                skips[data] = skips.get(data, 0) + 1
            else:
                call, judged, made_up = data
                key = (call.call.mode, judged.kind)
                found.setdefault(key, [0, judged, made_up])[0] += 1
        results = []
        for (mode, kind), (n, f, made_up) in found.items():
            small = shrink(f)
            if made_up and not _convincing(small):  # it fails in contiguous tensors as well
                continue
            results.append(
                Finding(
                    name,
                    mode,
                    kind,
                    str(next(t for t in small.call.leaves()[0] if isinstance(t, torch.Tensor)).dtype).removeprefix(
                        "torch."
                    ),
                    device,
                    sorted({x for v in small.layouts.values() for x in v.features()}),
                    small.detail,
                    n,
                    script(small, op.public_name),
                    [dict(shape=v.shape, stride=v.stride, offset=v.offset) for v in small.layouts.values()],
                ).asdict()
            )
        queue.put((name, cases, skips, results))
        wanted.discard(name)
    queue.put(None)


class _Worker:
    """A process going through a list of operators. It may crash or hang, and the list can be taken over."""

    def __init__(self, shard: list[str], options: tuple[Any, ...], folder: Path) -> None:
        context = mp.get_context("spawn")
        self.left, self.heard = list(shard), time.time()
        self.fresh = True  # still at its first operator, so no other can have corrupted its memory
        self.path = folder / f"{time.time_ns()}.json"
        self.queue: Any = context.Queue()
        self.process = context.Process(target=_work, args=(shard, *options, str(self.path), self.queue), daemon=True)
        self.process.start()

    def results(self) -> Iterator[Any]:
        while not self.queue.empty():
            self.heard = time.time()
            yield self.queue.get()

    def last_case(self) -> str:
        return self.path.read_text() if self.path.exists() else ""

    def stop(self) -> None:
        self.process.kill()
        self.process.join()


def _resolve(name: str, known: dict[str, Operator]) -> str:
    """The catalogue's name for an operator: "gelu" will do for "nn.functional.gelu"."""
    if name in known:
        return name
    like = [k for k in known if k.endswith(f".{name}")]
    if len(like) != 1:
        hint = f", only {' and '.join(like)}" if like else ""
        raise ValueError(f"not in PyTorch's test catalogue: {name}{hint}")
    return like[0]


def hunt(
    names: Sequence[str] | None = None,
    device: str = "cpu",
    dtypes: Sequence[str] = ("float32",),
    seed: int = 0,
    samples: int = 8,
    shapes: int = 16,
    layouts: int = 6,
    jobs: int = 4,
    progress: Callable[[str, int, list[dict[str, Any]]], None] | None = None,
    patience: float = 180.0,
) -> dict[str, Any]:
    """Checks operators by name (default: all that are not exempt).

    An operator that crashes or hangs its process is tried again in a fresh one, because memory may have been
    corrupted by another that ran before it. If that dies too it is reported, and the hunt goes on."""
    known = {o.name: o for o in operators()}
    names = [_resolve(n, known) for n in names or ()]
    todo = names or [n for n in known if not known[n].exempt]
    cases, skipped, findings, untested = 0, dict[str, int](), list[dict[str, Any]](), list[str]()
    options = (device, list(dtypes), seed, samples, shapes, layouts)
    folder = Path(tempfile.mkdtemp(prefix="restride-"))
    workers = [_Worker(shard, options, folder) for i in range(jobs) if (shard := todo[i::jobs])]

    def tell(name: str, n: int, found: list[dict[str, Any]]) -> None:
        findings.extend(found)
        if progress:
            progress(name, n, found)

    while workers:
        time.sleep(0.05)
        for w in list(workers):
            finished = False
            for item in w.results():
                if item is None:
                    finished = True
                elif isinstance(item, str):
                    for other in workers:
                        other.stop()
                    raise RuntimeError(f"restride failed while checking {w.left[0] if w.left else '?'}:\n{item}")
                else:
                    name, n, skips, found = item
                    w.left.remove(name)
                    w.fresh = False
                    cases += n
                    if not n:
                        untested.append(name)
                    for reason, k in skips.items():
                        skipped[reason] = skipped.get(reason, 0) + k
                    tell(name, n, found)
            hung = time.time() - w.heard > patience
            if finished:
                w.process.join()
                workers.remove(w)
            elif hung or (not w.process.is_alive() and w.queue.empty()):
                w.stop()
                workers.remove(w)
                if w.fresh:
                    name, kind = w.left.pop(0), "hangs" if hung else "crashes"
                    detail = f"exit code {w.process.exitcode}; last case {w.last_case()}"
                    tell(name, 0, [Finding(name, "", kind, "", device, [], detail, 1, "").asdict()])
                if w.left:
                    workers.append(_Worker(w.left, options, folder))
    shutil.rmtree(folder, ignore_errors=True)
    return dict(
        torch=torch.__version__,
        device=device,
        dtypes=list(dtypes),
        seed=seed,
        samples=samples,
        shapes=shapes,
        layouts=layouts,
        operators=len(todo),
        exempt=sum(bool(o.exempt) for o in known.values()),
        cases=cases,
        skipped=dict(sorted(skipped.items())),
        untested=sorted(untested),
        findings=sorted(findings, key=lambda f: (f["op"], f["mode"], f["kind"])),
    )


def check(
    fn: Any,
    *args: Any,
    device: str = "cpu",
    trials: int = 200,
    seed: int = 0,
    grad: bool = False,
    inplace: bool = False,
    out: bool = False,
    **kwargs: Any,
) -> None:
    """Asserts that ``fn`` gives the same answer however its tensor arguments are laid out in memory.

    For your own operators and kernels: ``restride.check(my_softmax, torch.randn(4, 8), -1)``. Raises
    AssertionError with a shrunken reproduction. ``grad`` checks the backward pass as well, and ``out`` the
    result written to an ``out=`` argument; ``inplace`` says that ``fn`` writes to its first argument."""
    name = getattr(fn, "__qualname__", getattr(fn, "__name__", repr(fn)))
    modes = ["inplace"] if inplace else ["plain"] + ["grad"] * grad + ["out"] * out
    rng, oracle = random.Random(seed), Oracle(device)
    compared = False
    for mode in modes:
        extra = {"out": torch.zeros_like(fn(*args, **kwargs), device="cpu")} if mode == "out" else {}
        call = Call(name, fn, args, kwargs | extra, mode)  # type: ignore[arg-type]
        judged, reason = False, ""
        for _ in range(trials):
            plan = random_layouts(call, rng)
            if not plan:
                continue
            try:
                f = oracle.check(call, plan)
            except Skip as e:  # may be due to this layout: elements that share memory make a matrix singular
                reason = str(e)
                continue
            judged = compared = True
            if f:
                f = shrink(f)
                odd = ", ".join(sorted({x for v in f.layouts.values() for x in v.features()})) or "contiguous"
                raise AssertionError(f"{name} {f.kind} (layout: {odd}): {f.detail}\n\n{script(f, name)}")
        if reason and not judged:
            raise ValueError(f"{name} cannot be checked with these arguments: {reason}")
    if not compared:
        raise ValueError(f"{name} cannot be checked with these arguments: no tensor to lay out differently")


__all__ = ["Finding", "Layout", "check", "examine", "hunt", "random_layouts"]
