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
    extractor.to(device)
    rows = []
    for batch in loader:
        images = batch["image"].to(device)
        features = extractor(images)  # (B, P, C)
        rows.append(features.flatten(0, 1))  # (B * P, C)
    return torch.cat(rows, dim=0)


def coreset_subsample(bank: torch.Tensor, ratio: float, seed: int) -> torch.Tensor:
    """Keep a representative part of the bank, using greedy farthest-point selection.

    Args:
        bank: (N, C).
        ratio: fraction of rows to keep, between 0 and 1.
        seed: the same seed must give the same result.

    Returns:
        (M, C), where M = int(N * ratio). Every row is a row of bank.
    """
    count = int(len(bank) * ratio)
    generator = torch.Generator().manual_seed(seed)
    newest = torch.randint(len(bank), (1,), generator=generator).item()

    kept = [newest]
    nearest = (bank - bank[newest]).norm(dim=1)  # (N,), distance to the nearest kept row
    while len(kept) < count:
        newest = nearest.argmax().item()
        kept.append(newest)
        distance = (bank - bank[newest]).norm(dim=1)  # (N,)
        nearest = torch.minimum(nearest, distance)
    return bank[kept]
