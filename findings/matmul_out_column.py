"""torch.matmul, out=: vector @ matrix written to a column of a table.

The numbers go along the first row instead. A warning claims that the output had the wrong shape; it did not.
"""

import torch

from _show import compare

vector, matrix = torch.tensor([1.0, 2.0]), torch.tensor([[1.0, 2.0], [3.0, 4.0]])
table = torch.zeros(2, 4)
torch.matmul(vector, matrix, out=table[:, 0])
want = torch.zeros(2, 4)
want[:, 0] = torch.matmul(vector, matrix)
compare("matmul(vector, matrix, out=table[:, 0])", table, want)
