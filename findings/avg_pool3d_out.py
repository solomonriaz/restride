"""avg_pool3d, out=: the buffer's strides are ignored."""

import torch
import torch.nn.functional as F

from _show import compare

x = torch.arange(1.0, 1 + 2 * 3 * 8).reshape(2, 3, 2, 2, 2)
buffer = torch.zeros(3, 2, 1, 1, 1)
F.avg_pool3d(x, 2, out=buffer.transpose(0, 1))
compare(
    "avg_pool3d(x, 2, out=buffer.transpose(0, 1))", buffer.transpose(0, 1).flatten(1), F.avg_pool3d(x, 2).flatten(1)
)
