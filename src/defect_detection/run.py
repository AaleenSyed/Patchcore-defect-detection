"""Small helpers shared by the scripts."""

import json
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset, random_split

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


def split_held_out(config: Config) -> tuple[Subset, Subset]:
    """Split the good training photos: about 10% held out for the demo's limit, the rest for the bank."""
    train = make_loader(config, "train").dataset
    count = len(train) // 10
    generator = torch.Generator().manual_seed(config.seed)
    held_out, kept = random_split(train, [count, len(train) - count], generator)
    return held_out, kept


def bank_path(config: Config) -> Path:
    return Path("artifacts") / f"{config.name}.pt"


def demo_bank_path(config: Config) -> Path:
    return Path("artifacts") / f"{config.name}_demo.pt"


def demo_result_path(config: Config) -> Path:
    return Path("results") / f"{config.name}_demo.json"


def load_model(config: Config) -> PatchCore:
    return PatchCore.load(bank_path(config), FeatureExtractor(config.backbone))


def save_result(name: str, metrics: dict, bank_rows: int, config: Config) -> None:
    result = {"metrics": metrics, "bank_rows": bank_rows, "config": asdict(config)}
    path = Path("results") / f"{name}.json"
    path.write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(name, {key: round(value, 4) for key, value in metrics.items()}, flush=True)
