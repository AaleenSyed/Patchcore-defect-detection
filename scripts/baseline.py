"""Run anomalib's PatchCore on the same images, weights and metrics as ours.

Needs the baseline group: uv sync --group baseline
"""

import numpy as np
import torch
from anomalib.models.image.patchcore.torch_model import PatchcoreModel
from torch.utils.data import DataLoader
from torchvision.models import get_model

from defect_detection.config import Config, configs_from_args
from defect_detection.core.evaluate import evaluate
from defect_detection.device import get_device
from defect_detection.run import make_loader, save_result


class AnomalibPatchCore:
    """Gives anomalib's model the same fit and predict methods as our PatchCore."""

    def __init__(self, config: Config) -> None:
        self.device = get_device()
        self.coreset_ratio = config.coreset_ratio
        # Same torchvision weights as ours. Everything else is anomalib's default.
        backbone = get_model(config.backbone, weights="DEFAULT")
        self.model = PatchcoreModel(layers=["layer2", "layer3"], backbone=backbone)
        self.model.to(self.device)

    def fit(self, loader: DataLoader) -> None:
        self.model.train()
        for batch in loader:
            self.model(batch["image"].to(self.device))
        self.model.subsample_embedding(self.coreset_ratio)
        self.model.eval()

    def predict(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        output = self.model(images.to(self.device))
        return output.pred_score, output.anomaly_map


def main() -> None:
    for config in configs_from_args():
        # anomalib's random projection uses NumPy's generator as well as PyTorch's.
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)
        model = AnomalibPatchCore(config)
        model.fit(make_loader(config, "train"))
        metrics = evaluate(model, make_loader(config, "test"), with_aupro=True)
        bank_rows = len(model.model.memory_bank)
        save_result(f"anomalib_{config.name}", metrics, bank_rows, config)


if __name__ == "__main__":
    main()
