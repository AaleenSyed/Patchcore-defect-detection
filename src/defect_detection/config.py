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
    coreset_ratio: float = 0.1
    blur_sigma: float = 4.0
    batch_size: int = 16
    num_workers: int = 0
    seed: int = 0
