"""A custom operator with the classic mistake: it reads its input from the data pointer, as if it were contiguous."""

import torch

import restride


def softmax(x, dim):
    flat = torch.empty(0).set_(x.untyped_storage(), x.storage_offset(), (x.numel(),), (1,))
    return torch.softmax(flat.reshape(x.shape), dim)


torch.manual_seed(0)
restride.check(softmax, torch.randn(4, 8), -1)
