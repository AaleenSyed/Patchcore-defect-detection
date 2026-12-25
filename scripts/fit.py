"""Build a memory bank from the good training images and save it to artifacts/."""

from pathlib import Path

from torch.utils.data import DataLoader

from defect_detection.config import config_from_args
from defect_detection.core.dataset import MVTecDataset
from defect_detection.core.features import FeatureExtractor
from defect_detection.core.model import PatchCore


def main() -> None:
    config = config_from_args()
    dataset = MVTecDataset(
        config.data_root, config.category, "train", config.resize_size, config.image_size
    )
    loader = DataLoader(
        dataset, batch_size=config.batch_size, num_workers=config.num_workers
    )

    extractor = FeatureExtractor(config.backbone)
    model = PatchCore(extractor, config.coreset_ratio, config.seed, config.blur_sigma)
    model.fit(loader)

    path = Path("artifacts") / f"{config.name}.pt"
    path.parent.mkdir(exist_ok=True)
    model.save(path)
    print(f"Saved {tuple(model.bank.shape)} bank from {len(dataset)} images to {path}")


if __name__ == "__main__":
    main()
