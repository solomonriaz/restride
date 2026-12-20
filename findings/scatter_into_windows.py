"""torch.select_scatter, slice_scatter and diagonal_scatter on sliding windows.

They promise a fresh copy with one part replaced. The copy of overlapping windows still overlaps, so replacing
one element also changes its neighbours.
"""

import torch

from _show import compare, contiguous

windows = torch.arange(5.0).unfold(0, 3, 1)  # [[0, 1, 2], [1, 2, 3], [2, 3, 4]]
new = torch.tensor([-1.0, -2.0, -3.0])
compare(
    "select_scatter(windows, new, 0, 0)",
    torch.select_scatter(windows, new, 0, 0),
    torch.select_scatter(contiguous(windows), new, 0, 0),
)
