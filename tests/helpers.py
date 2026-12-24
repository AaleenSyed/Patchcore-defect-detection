import pytest
import torch
from torch import nn

# Unwritten code raises NotImplementedError: the test is an expected failure (xfail).
# Once the code is written, a correct answer shows as XPASS and a wrong one as FAILED.
# Remove this mark from a test file when its milestone is done.
not_written_yet = pytest.mark.xfail(raises=NotImplementedError, reason="not written yet")


class TinyExtractor(nn.Module):
    """Stand-in for the CNN: the mean colour of each 8 x 8 patch.

    (B, 3, 32, 32) -> (B, 16, 3)
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.avg_pool2d(x, 8).flatten(2).transpose(1, 2)
