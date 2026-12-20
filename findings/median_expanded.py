"""torch.median and torch.nanmedian on the CPU: an expanded tensor, reduced along the repeated dimension.

Reads the cells next to the tensor, and past the end of its memory.
"""

import torch

from _show import compare

x = torch.tensor([3.0, 1.0, 2.0])
compare("median of two identical copies", torch.median(x.expand(2, 3), 0).values, x)
