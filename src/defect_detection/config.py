import argparse
from dataclasses import dataclass
from pathlib import Path

CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
    "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper",
]  # fmt: skip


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

    @property
    def name(self) -> str:
        """Name used for the files of this run."""
        return f"{self.category}_{self.backbone}_{self.coreset_ratio}"


def configs_from_args() -> list[Config]:
    """Read the command line. Returns one Config per category and coreset ratio."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--category", nargs="+", default=["bottle"], choices=[*CATEGORIES, "all"]
    )
    parser.add_argument("--backbone", default=Config.backbone)
    parser.add_argument(
        "--coreset-ratio", nargs="+", type=float, default=[Config.coreset_ratio]
    )
    args = parser.parse_args()
    categories = CATEGORIES if "all" in args.category else args.category
    return [
        Config(category=category, backbone=args.backbone, coreset_ratio=ratio)
        for category in categories
        for ratio in args.coreset_ratio
    ]
