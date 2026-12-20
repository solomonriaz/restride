"""Shared by the scripts here: compares, prints, and sets the exit status (1 = the bug is present)."""

import sys

import torch


def compare(what, got, want):
    ok = got.shape == want.shape and torch.allclose(got, want, rtol=1e-3, atol=1e-5, equal_nan=True)
    print(f"{what}: {'right' if ok else 'WRONG'}")
    if not ok:
        print("got\n", got, "\nshould be\n", want, sep="")
    sys.exit(not ok)


def contiguous(t):
    """The same numbers in row-major order. clone() alone would keep a transposed tensor transposed."""
    return t.clone(memory_format=torch.contiguous_format)
