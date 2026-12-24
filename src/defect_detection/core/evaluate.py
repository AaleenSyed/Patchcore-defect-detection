from torch.utils.data import DataLoader

from defect_detection.core.model import PatchCore


def evaluate(model: PatchCore, loader: DataLoader) -> dict[str, float]:
    """Compute metrics on a test set.

    Args:
        model: a fitted PatchCore.
        loader: yields batches from MVTecDataset, split "test".

    Returns:
        dict with "image_auroc" and "pixel_auroc". AUPRO is added later.
    """
    raise NotImplementedError
