"""batch_norm on the CPU, backward: images of width 1 whose channels and height are swapped in memory."""

import torch
import torch.nn.functional as F

from _show import compare, contiguous

torch.manual_seed(0)
x = contiguous(torch.randn(2, 4, 3, 1)).transpose(1, 2)  # (batch 2, 3 channels, height 4, width 1)
weight = torch.randn(2, 3, 4, 1)


def gradient(x):
    x = x.detach().requires_grad_()
    (F.batch_norm(x, None, None, training=True) * weight).sum().backward()
    return x.grad


compare("gradient of batch_norm(x)", gradient(x).flatten(1), gradient(contiguous(x)).flatten(1))
