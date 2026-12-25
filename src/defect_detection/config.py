import argparse
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    """Settings for one run. Saved next to every result."""

    category: str = "bottle"
    data_root: Path = Path("data")
    backbone: str = "resnet18"
    resize_size: int = 256
    image_size: int = 224
    coreset_ratio: float = 1.0
    blur_sigma: float = 4.0
    batch_size: int = 16
    num_workers: int = 0
    seed: int = 0

    @property
    def name(self) -> str:
        """Name used for the files of this run."""
        return f"{self.category}_{self.backbone}_{self.coreset_ratio}"


def config_from_args() -> Config:
    """Read the settings that change between runs from the command line."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", default=Config.category)
    parser.add_argument("--backbone", default=Config.backbone)
    parser.add_argument("--coreset-ratio", type=float, default=Config.coreset_ratio)
    return Config(**vars(parser.parse_args()))
