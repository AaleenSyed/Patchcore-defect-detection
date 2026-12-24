from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader


class PatchCore:
    """Joins the feature extractor, memory bank and scoring."""

    def __init__(
        self, extractor: nn.Module, coreset_ratio: float = 0.1, seed: int = 0
    ) -> None:
        """
        Args:
            extractor: maps (B, 3, S, S) to (B, P, C).
            coreset_ratio: fraction of the bank to keep. 1.0 keeps all of it.
            seed: seed for the coreset.
        """
        raise NotImplementedError

    def fit(self, loader: DataLoader) -> None:
        """Build the memory bank from good training images."""
        raise NotImplementedError

    def predict(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Score a batch of images.

        Args:
            images: (B, 3, S, S).

        Returns:
            image scores (B,) and heatmaps (B, 1, S, S).
        """
        raise NotImplementedError

    def save(self, path: Path) -> None:
        """Save the memory bank and settings. The extractor is not saved."""
        raise NotImplementedError

    @classmethod
    def load(cls, path: Path, extractor: nn.Module) -> "PatchCore":
        """Load a saved model. Pass the same kind of extractor it was fitted with."""
        raise NotImplementedError
