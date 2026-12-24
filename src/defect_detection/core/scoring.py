import torch


def patch_distances(
    patches: torch.Tensor, bank: torch.Tensor, chunk_size: int = 4096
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
    raise NotImplementedError


def image_score(distances: torch.Tensor) -> torch.Tensor:
    """Turn patch distances into one score per image: the largest distance.

    Args:
        distances: (B, P).

    Returns:
        (B,).
    """
    raise NotImplementedError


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
    raise NotImplementedError
