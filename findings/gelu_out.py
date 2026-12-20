"""gelu on the CPU, out=: nothing is written to a transposed buffer. Its sister functions are fine."""

import torch
import torch.nn.functional as F

from _show import compare

x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
buffer = torch.zeros(2, 2)
F.gelu(x, out=buffer.t())
compare("gelu(x, out=buffer.t())", buffer.t(), F.gelu(x))
