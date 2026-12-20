"""scaled_dot_product_attention on the CPU, with sliding windows as queries.

Every window of a series attends to a separate memory. No warning.
"""

import torch
import torch.nn.functional as F

from _show import compare, contiguous

torch.manual_seed(0)
series, memory = torch.randn(2, 12), torch.randn(2, 7, 8)
query = series.unfold(1, 8, 1)  # (batch 2, 5 windows, 8 values)
compare(
    "attention(windows, memory, memory)",
    F.scaled_dot_product_attention(query, memory, memory),
    F.scaled_dot_product_attention(contiguous(query), memory, memory),
)
