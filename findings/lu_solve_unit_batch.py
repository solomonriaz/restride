"""torch.linalg.lu_solve on the CPU: factors with an extra batch dimension of size 1, as after [:, None]."""

import torch

from _show import compare, contiguous

a = torch.tensor([[[2.0, 1.0], [1.0, 3.0]], [[4.0, 1.0], [2.0, 5.0]]])
b = torch.tensor([[[1.0], [2.0]]])
lu, pivots = torch.linalg.lu_factor(a)
compare(
    "lu_solve(lu[:, None], pivots[:, None], b)",
    torch.linalg.lu_solve(lu[:, None], pivots[:, None], b).flatten(),
    torch.linalg.lu_solve(contiguous(lu[:, None]), pivots[:, None], b).flatten(),
)
