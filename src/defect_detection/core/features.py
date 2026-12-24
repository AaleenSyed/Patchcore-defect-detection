import torch
from torch import nn


class FeatureExtractor(nn.Module):
    """Frozen pretrained CNN that turns an image into one feature vector per patch."""

    def __init__(self, backbone: str = "resnet18", pretrained: bool = True) -> None:
        """
        Args:
            backbone: name of a torchvision ResNet.
            pretrained: load ImageNet weights. Tests use False to avoid a download.
        """
        super().__init__()
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract patch features from layer2 and layer3.

        Args:
            x: normalized images (B, 3, S, S).

        Returns:
            (B, P, C), where P = patches per image and C = channels per patch.
            Patches are in row order: left to right, then top to bottom.
            resnet18 with S = 224 gives (B, 784, 384).
        """
        raise NotImplementedError
