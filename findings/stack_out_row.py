"""torch.stack and torch.cat, out=: one vector written to part of a row, seen as a column. Nothing is written.

The kernel divides by the stride of the dimension of size 1, which has no meaning. If the row is as long as the
vector, the division works out and all is well.
"""

import torch

from _show import compare

vector = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
row = torch.zeros(1, 8)
torch.stack([vector], 1, out=row[:, :5].t())
compare("stack([vector], 1, out=row[:, :5].t())", row, torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 0.0, 0.0, 0.0]]))
