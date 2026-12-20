"""conv3d on the CPU: grouped, channels last, with the weights of a 2-D convolution and a new last dimension.

Needs a PyTorch built with oneDNN. A model that was converted as a whole, with .to(memory_format=...), is fine.
"""

import torch
import torch.nn.functional as F

from _show import compare, contiguous

torch.manual_seed(0)
x = torch.randn(1, 4, 6, 6, 1).to(memory_format=torch.channels_last_3d)
weight = torch.randn(4, 2, 3, 3).to(memory_format=torch.channels_last).unsqueeze(-1)
compare(
    "conv3d(x, weight, groups=2)",
    F.conv3d(x, weight, groups=2).flatten(1),
    F.conv3d(contiguous(x), contiguous(weight), groups=2).flatten(1),
)
