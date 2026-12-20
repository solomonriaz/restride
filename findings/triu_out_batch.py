"""torch.triu and torch.tril, out=: a batch written to a buffer whose batch dimensions are swapped.

Writes outside the buffer. Depending on what is there, Python crashes or the result is wrong.
"""

import torch

from _show import compare

matrices = torch.arange(1.0, 1 + 2 * 3 * 4 * 4).reshape(2, 3, 4, 4)
buffer = torch.zeros(3, 2, 4, 4)
torch.triu(matrices, out=buffer.transpose(0, 1))
compare("triu(batch, out=buffer.transpose(0, 1))", buffer.transpose(0, 1), torch.triu(matrices))
