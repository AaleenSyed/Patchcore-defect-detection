"""Load a saved memory bank, compute metrics and write them to results/."""

import json
from dataclasses import asdict
from pathlib import Path

from torch.utils.data import DataLoader

from defect_detection.config import config_from_args
from defect_detection.core.dataset import MVTecDataset
from defect_detection.core.evaluate import evaluate
from defect_detection.core.features import FeatureExtractor
from defect_detection.core.model import PatchCore


def main() -> None:
    config = config_from_args()
    dataset = MVTecDataset(
        config.data_root, config.category, "test", config.resize_size, config.image_size
    )
    loader = DataLoader(
        dataset, batch_size=config.batch_size, num_workers=config.num_workers
    )

    model = PatchCore.load(
        Path("artifacts") / f"{config.name}.pt", FeatureExtractor(config.backbone)
    )
    metrics = evaluate(model, loader)

    result = {
        "metrics": metrics,
        "bank_rows": len(model.bank),
        "test_images": len(dataset),
        "config": asdict(config),
    }
    path = Path("results") / f"{config.name}.json"
    path.write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(f"{metrics}\nSaved to {path}")


if __name__ == "__main__":
    main()
