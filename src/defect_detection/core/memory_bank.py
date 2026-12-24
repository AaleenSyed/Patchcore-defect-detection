import torch
from torch import nn
from torch.utils.data import DataLoader


def build_memory_bank(
    extractor: nn.Module, loader: DataLoader, device: torch.device
) -> torch.Tensor:
    """Collect the patch features of every good training image.

    Args:
        extractor: maps (B, 3, S, S) to (B, P, C).
        loader: yields batches from MVTecDataset, split "train".
        device: where the extractor runs.

    Returns:
        (N, C), where N = number of images x P.
    """
    raise NotImplementedError


def coreset_subsample(bank: torch.Tensor, ratio: float, seed: int) -> torch.Tensor:
    """Keep a representative part of the bank, using greedy farthest-point selection.

    Args:
        bank: (N, C).
        ratio: fraction of rows to keep, between 0 and 1.
        seed: the same seed must give the same result.

    Returns:
        (M, C), where M = int(N * ratio). Every row is a row of bank.
    """
    raise NotImplementedError
