"""Tensor.index_copy_ on Apple GPUs: writing through a one-element view with a step. Nothing is written."""

import sys

import torch

from _show import compare

if not torch.backends.mps.is_available():
    sys.exit("needs an Apple GPU")
x = torch.zeros(4, device="mps")
x[::2][:1].index_copy_(0, torch.tensor([0], device="mps"), torch.tensor([7.0], device="mps"))
compare("x[::2][:1].index_copy_(0, [0], [7])", x.cpu(), torch.tensor([7.0, 0, 0, 0]))
