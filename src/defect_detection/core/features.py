import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import get_model


class FeatureExtractor(nn.Module):
    """Frozen pretrained CNN that turns an image into one feature vector per patch."""

    def __init__(self, backbone: str = "resnet18", pretrained: bool = True) -> None:
        """
        Args:
            backbone: name of a torchvision ResNet.
            pretrained: load ImageNet weights. Tests use False to avoid a download.
        """
        super().__init__()
        net = get_model(backbone, weights="DEFAULT" if pretrained else None)
        self.up_to_layer2 = nn.Sequential(
            net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2
        )
        self.layer3 = net.layer3

        self.requires_grad_(False)  # never change the weights
        self.eval()  # make BatchNorm use its saved statistics

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract patch features from layer2 and layer3.

        Args:
            x: normalized images (B, 3, S, S).

        Returns:
            (B, P, C), where P = patches per image and C = channels per patch.
            Patches are in row order: left to right, then top to bottom.
            resnet18 with S = 224 gives (B, 784, 384).
        """
        layer2 = self.up_to_layer2(x)  # (B, 128, 28, 28) for resnet18
        layer3 = self.layer3(layer2)  # (B, 256, 14, 14)

        # Average each square with its neighbours (3 x 3). The grid size stays the same.
        layer2 = F.avg_pool2d(layer2, kernel_size=3, stride=1, padding=1)
        layer3 = F.avg_pool2d(layer3, kernel_size=3, stride=1, padding=1)

        # Resize layer3 to the layer2 grid, then stack the channels.
        layer3 = F.interpolate(layer3, size=layer2.shape[-2:], mode="bilinear")
        features = torch.cat([layer2, layer3], dim=1)  # (B, 384, 28, 28)

        # One row per patch: (B, 384, 28, 28) -> (B, 384, 784) -> (B, 784, 384)
        return features.flatten(2).transpose(1, 2)
