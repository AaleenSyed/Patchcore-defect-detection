import torch
from torch import nn


class TinyExtractor(nn.Module):
    """Stand-in for the CNN: the mean colour of each 8 x 8 patch.

    (B, 3, 32, 32) -> (B, 16, 3)
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.avg_pool2d(x, 8).flatten(2).transpose(1, 2)
