import torch
from torch.utils.data import DataLoader

from defect_detection.core.model import PatchCore


def auroc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Chance that a random defective item scores higher than a random good one.

    Args:
        scores: (N,), higher means more suspicious.
        labels: (N,), 1 = defective, 0 = good.

    Returns:
        1.0 = perfect, 0.5 = guessing. A tie counts as half.
    """
    # Rank every score from 1 (lowest) to N. Equal scores share their average rank.
    _, group, counts = scores.unique(return_inverse=True, return_counts=True)
    ranks = (counts.cumsum(0) - (counts.double() - 1) / 2)[group]

    defective = labels.bool()
    n_bad = int(defective.sum())
    n_good = len(labels) - n_bad
    # Pairs won = rank sum of the defective items - the smallest it could be.
    pairs_won = ranks[defective].sum().item() - n_bad * (n_bad + 1) / 2
    return pairs_won / (n_bad * n_good)


def evaluate(model: PatchCore, loader: DataLoader) -> dict[str, float]:
    """Compute metrics on a test set.

    Args:
        model: a fitted PatchCore.
        loader: yields batches from MVTecDataset, split "test".

    Returns:
        dict with "image_auroc" and "pixel_auroc". AUPRO is added later.
    """
    scores, labels, heatmaps, masks = [], [], [], []
    for batch in loader:
        batch_scores, batch_heatmaps = model.predict(batch["image"])
        scores.append(batch_scores.cpu())
        heatmaps.append(batch_heatmaps.cpu())
        labels.append(batch["label"])
        masks.append(batch["mask"])

    return {
        "image_auroc": auroc(torch.cat(scores), torch.cat(labels)),
        "pixel_auroc": auroc(torch.cat(heatmaps).flatten(), torch.cat(masks).flatten()),
    }
