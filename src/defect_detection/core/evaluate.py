from types import SimpleNamespace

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


def aupro(heatmaps: torch.Tensor, masks: torch.Tensor) -> float:
    """Like pixel AUROC, but every defect counts equally, however small it is.

    Uses anomalib's version, with false positive rates up to 0.3.

    Args:
        heatmaps: (N, 1, S, S).
        masks: (N, 1, S, S), 1 on defect pixels.
    """
    from anomalib.metrics import AUPRO  # only needed for the comparison

    metric = AUPRO(fields=["anomaly_map", "gt_mask"])
    metric.update(SimpleNamespace(anomaly_map=heatmaps[:, 0], gt_mask=masks[:, 0].int()))
    return metric.compute().item()


def evaluate(
    model: PatchCore, loader: DataLoader, with_aupro: bool = False
) -> dict[str, float]:
    """Compute metrics on a test set.

    Args:
        model: a fitted PatchCore.
        loader: yields batches from MVTecDataset, split "test".
        with_aupro: also compute AUPRO. Needs the baseline dependency group.

    Returns:
        dict with "image_auroc", "pixel_auroc" and maybe "aupro".
    """
    scores, labels, heatmaps, masks = [], [], [], []
    for batch in loader:
        batch_scores, batch_heatmaps = model.predict(batch["image"])
        scores.append(batch_scores.cpu())
        heatmaps.append(batch_heatmaps.cpu())
        labels.append(batch["label"])
        masks.append(batch["mask"])

    heatmaps, masks = torch.cat(heatmaps), torch.cat(masks)
    metrics = {
        "image_auroc": auroc(torch.cat(scores), torch.cat(labels)),
        "pixel_auroc": auroc(heatmaps.flatten(), masks.flatten()),
    }
    if with_aupro:
        metrics["aupro"] = aupro(heatmaps, masks)
    return metrics
