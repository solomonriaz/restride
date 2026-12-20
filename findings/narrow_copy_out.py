"""torch.narrow_copy, out=: the buffer's strides are ignored."""

import torch

from _show import compare

x = torch.arange(12.0).reshape(3, 4)
buffer = torch.zeros(2, 3)
torch.narrow_copy(x, 1, 1, 2, out=buffer.t())
compare("narrow_copy(x, 1, 1, 2, out=buffer.t())", buffer.t(), torch.narrow_copy(x, 1, 1, 2))
