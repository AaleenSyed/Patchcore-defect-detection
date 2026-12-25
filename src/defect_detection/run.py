"""Small helpers shared by the scripts."""

import json
from dataclasses import asdict
from pathlib import Path

from torch.utils.data import DataLoader

from defect_detection.config import Config
from defect_detection.core.dataset import MVTecDataset
from defect_detection.core.features import FeatureExtractor
from defect_detection.core.model import PatchCore


def make_loader(config: Config, split: str) -> DataLoader:
    dataset = MVTecDataset(
        config.data_root, config.category, split, config.resize_size, config.image_size
    )
    return DataLoader(
        dataset, batch_size=config.batch_size, num_workers=config.num_workers
    )


def bank_path(config: Config) -> Path:
    return Path("artifacts") / f"{config.name}.pt"


def load_model(config: Config) -> PatchCore:
    return PatchCore.load(bank_path(config), FeatureExtractor(config.backbone))


def save_result(name: str, metrics: dict, bank_rows: int, config: Config) -> None:
    result = {"metrics": metrics, "bank_rows": bank_rows, "config": asdict(config)}
    path = Path("results") / f"{name}.json"
    path.write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(name, {key: round(value, 4) for key, value in metrics.items()}, flush=True)
