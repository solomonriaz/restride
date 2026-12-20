"""Turns a failure into a script that anyone can paste into a Python prompt."""

from __future__ import annotations

from typing import Any

import torch

from .arena import GUARD, Arena, Layout, poisons
from .oracle import Failure


def _tensor(t: torch.Tensor) -> str:
    flat = [round(x, 4) if isinstance(x, float) else x for x in t.tolist()] if t.dim() == 1 else t.tolist()
    kind = "" if t.dtype in (torch.float32, torch.int64, torch.bool) else f", dtype={t.dtype}"
    return f"torch.tensor({flat}{kind})".replace("nan", "float('nan')")


def _literal(x: Any, names: dict[int, str]) -> str:
    if isinstance(x, torch.Tensor):
        return names.get(id(x)) or _tensor(x)
    if isinstance(x, (list, tuple)):
        inner = ", ".join(_literal(v, names) for v in x)
        return f"[{inner}]" if isinstance(x, list) else f"({inner}{',' if len(x) == 1 else ''})"
    if isinstance(x, (torch.dtype, torch.device)):
        return f"torch.device({str(x)!r})" if isinstance(x, torch.device) else str(x)
    return repr(x)


def script(f: Failure, public_name: str) -> str:
    """A standalone reproduction: the same numbers twice, with different answers."""
    call, lines, names, plain = f.call, ["import torch", ""], {}, {}
    if call.mode != "out" or any(i >= 0 and not v.is_plain for i, v in f.layouts.items()):
        # clone() alone would keep an unusual order of dimensions
        lines += ["plain = lambda t: t.clone(memory_format=torch.contiguous_format)", ""]
    on = "" if f.device == "cpu" else f", device={f.device!r}"
    leaves = call.leaves()[0]
    shown = [i for i in call.slots() if leaves[i] is not call.kwargs.get("out")]
    # Everything but a wrong gradient shows in the forward pass. It may still take inputs that require gradients.
    forward = call.mode == "grad" and f.kind not in ("wrong gradient", "refuses")
    spare = GUARD if f.kind == "reads out of bounds" else 1
    everywhere = f.kind == "reads out of bounds" and all(v.is_plain for v in f.layouts.values())
    for n, i in enumerate(shown):
        t, var = leaves[i], "xyzwabcd"[n] if n < 8 else f"t{n}"
        layout = f.layouts.get(i)
        if everywhere:
            layout = Layout.plain(tuple(t.shape))
        if layout is None or (layout.is_plain and not everywhere):
            lines.append(f"{var} = {_tensor(t)[:-1]}{on})")
        else:
            a = Arena(t, layout, poisons(t.dtype)[f.poison], "cpu")
            size = layout.offset + layout.reach + spare
            lines.append(
                f"{var} = {_tensor(a.before[:size])[:-1]}{on}).as_strided({layout.shape}, {layout.stride}, {layout.offset})"
            )
        if forward and t.dtype.is_floating_point:
            lines.append(f"{var}.requires_grad_()")
        names[id(t)], plain[id(t)] = var, f"plain({var})"
    method = call.mode == "inplace"

    def invoke(who: dict[int, str], out: str | None = None) -> str:
        kw = "".join(f", {k}={_literal(v, who)}" for k, v in call.kwargs.items() if k != "out") + (
            f", out={out}" if out else ""
        )
        if method:
            rest = ", ".join(_literal(a, who) for a in call.args[1:]) + kw
            return f"{who[id(call.args[0])]}.{public_name.rsplit('.', 1)[-1].rstrip('_')}_({rest.removeprefix(', ')})"
        return f"{public_name}({', '.join(_literal(a, who) for a in call.args)}{kw})"

    if call.mode == "out":
        layout = f.layouts.get(-1) or Layout.plain(tuple(call.kwargs["out"].shape))
        dtype = call.kwargs["out"].dtype
        lines += [
            f"buffer = torch.zeros({layout.offset + layout.reach + 1}, dtype={dtype}{on})",
            f"out = buffer.as_strided({layout.shape}, {layout.stride}, {layout.offset})",
            "",
        ]
        lines += [
            "right = " + invoke({**names, **{id(leaves[i]): plain[id(leaves[i])] for i in f.layouts if i in shown}}),
            "view = out[...]  # the same cells, in case the call replaces out's strides",
            invoke(names, "out"),
            "print(view)",
            "print(right)  # what should be there",
            "print(buffer)  # cells that are not part of the view should still be 0",
        ]
    elif f.kind == "modifies its input":
        lines += [
            "",
            f"before = [{', '.join(plain.values())}]",
            invoke(names),
            f"print([{', '.join(names.values())}])",
            "print(before)  # what the arguments were",
        ]
    elif call.mode == "grad" and not forward:
        lines += [
            "",
            "def gradient(*inputs):",
            "    inputs = [t.detach().requires_grad_() if t.is_floating_point() else t for t in inputs]",
        ]
        local = {id(leaves[i]): f"inputs[{n}]" for n, i in enumerate(shown)}
        lines += [
            f"    y = {invoke(local)}",
            "    y = y if isinstance(y, torch.Tensor) else y[0]",
            "    (y * torch.linspace(0.5, 1.5, y.numel(), device=y.device).reshape(y.shape)).sum().backward()",
            "    return [t.grad for t in inputs if t.is_floating_point()]",
            "",
            f"print(gradient({', '.join(names.values())}))",
            f"print(gradient({', '.join(plain.values())}))  # same numbers, contiguous",
        ]
    elif method:
        first = names[id(call.args[0])]
        lines += [
            "",
            f"want = plain({first})",
            invoke({**plain, id(call.args[0]): "want"}),
            invoke(names),
            f"print({first})",
            "print(want)  # same numbers, contiguous",
        ]
    else:
        lines += ["", f"print({invoke(names)})", f"print({invoke(plain)})  # same numbers, contiguous"]
    return "\n".join(lines) + "\n"
