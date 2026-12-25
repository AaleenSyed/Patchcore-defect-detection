import math

import torch
from torch.nn import functional as F
from torchvision.transforms.v2.functional import gaussian_blur


def patch_distances(
    patches: torch.Tensor, bank: torch.Tensor, chunk_size: int = 1024
) -> torch.Tensor:
    """Euclidean distance from each patch to its nearest row in the bank.

    Args:
        patches: (B, P, C).
        bank: (M, C).
        chunk_size: how many rows to compare at once, to limit memory use.
            It must not change the result.

    Returns:
        (B, P).
    """
    rows = patches.flatten(0, 1)  # (B * P, C)
    nearest = []
    for chunk in rows.split(chunk_size):
        distances = torch.cdist(chunk, bank)  # (chunk_size, M)
        nearest.append(distances.min(dim=1).values)  # (chunk_size,)
    return torch.cat(nearest).view(patches.shape[:2])


def image_score(distances: torch.Tensor) -> torch.Tensor:
    """Turn patch distances into one score per image: the largest distance.

    Args:
        distances: (B, P).

    Returns:
        (B,).
    """
    return distances.max(dim=1).values


def anomaly_map(
    distances: torch.Tensor, image_size: int = 224, sigma: float = 4.0
) -> torch.Tensor:
    """Turn patch distances into a heatmap: bilinear resize, then Gaussian blur.

    Args:
        distances: (B, P). The patches form a square grid in row order.
        image_size: side length of the heatmap, called S below.
        sigma: strength of the blur, in pixels.

    Returns:
        (B, 1, S, S).
    """
    grid = math.isqrt(distances.shape[1])  # 784 patches -> 28
    heatmap = distances.reshape(-1, 1, grid, grid)
    heatmap = F.interpolate(heatmap, size=(image_size, image_size), mode="bilinear")
    kernel_size = 2 * round(4 * sigma) + 1  # wide enough for the whole blur, and odd
    return gaussian_blur(heatmap, [kernel_size, kernel_size], [sigma, sigma])
