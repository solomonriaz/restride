"""torch.cov with weights: if there is a single observation, the input is overwritten with zeros.

Has nothing to do with strides. It came up because restride also asks whether inputs are left alone.
"""

import torch

from _show import compare

x = torch.tensor([[1.0], [2.0], [3.0]])
torch.cov(x, fweights=torch.tensor([1]))
compare("x after cov(x, fweights=[1])", x, torch.tensor([[1.0], [2.0], [3.0]]))
