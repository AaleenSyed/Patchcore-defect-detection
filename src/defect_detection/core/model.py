from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from defect_detection.core.memory_bank import build_memory_bank, coreset_subsample
from defect_detection.core.scoring import anomaly_map, image_score, patch_distances
from defect_detection.device import get_device


class PatchCore:
    """Joins the feature extractor, memory bank and scoring."""

    def __init__(
        self,
        extractor: nn.Module,
        coreset_ratio: float = 0.1,
        seed: int = 0,
        blur_sigma: float = 4.0,
    ) -> None:
        """
        Args:
            extractor: maps (B, 3, S, S) to (B, P, C).
            coreset_ratio: fraction of the bank to keep. 1.0 keeps all of it.
            seed: seed for the coreset.
            blur_sigma: strength of the heatmap blur, in pixels.
        """
        self.device = get_device()
        self.extractor = extractor.to(self.device)
        self.coreset_ratio = coreset_ratio
        self.seed = seed
        self.blur_sigma = blur_sigma

    def fit(self, loader: DataLoader) -> None:
        """Build the memory bank from good training images."""
        bank = build_memory_bank(self.extractor, loader, self.device)
        if self.coreset_ratio < 1:
            bank = coreset_subsample(bank, self.coreset_ratio, self.seed)
        self.bank = bank  # (M, C)

    def predict(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Score a batch of images.

        Args:
            images: (B, 3, S, S).

        Returns:
            image scores (B,) and heatmaps (B, 1, S, S).
        """
        patches = self.extractor(images.to(self.device))  # (B, P, C)
        distances = patch_distances(patches, self.bank)  # (B, P)
        heatmaps = anomaly_map(distances, images.shape[-1], self.blur_sigma)
        return image_score(distances), heatmaps

    def save(self, path: Path) -> None:
        """Save the memory bank and settings. The extractor is not saved."""
        state = {
            "bank": self.bank.cpu(),
            "coreset_ratio": self.coreset_ratio,
            "seed": self.seed,
            "blur_sigma": self.blur_sigma,
        }
        torch.save(state, path)

    @classmethod
    def load(cls, path: Path, extractor: nn.Module) -> "PatchCore":
        """Load a saved model. Pass the same kind of extractor it was fitted with."""
        state = torch.load(path)
        bank = state.pop("bank")
        model = cls(extractor, **state)
        model.bank = bank.to(model.device)
        return model
