"""Build memory banks from the good training images and save them to artifacts/."""

from defect_detection.config import configs_from_args
from defect_detection.core.features import FeatureExtractor
from defect_detection.core.model import PatchCore
from defect_detection.run import bank_path, make_loader


def main() -> None:
    for config in configs_from_args():
        extractor = FeatureExtractor(config.backbone)
        model = PatchCore(
            extractor, config.coreset_ratio, config.seed, config.blur_sigma
        )
        model.fit(make_loader(config, "train"))

        path = bank_path(config)
        path.parent.mkdir(exist_ok=True)
        model.save(path)
        print(f"Saved {tuple(model.bank.shape)} bank to {path}", flush=True)


if __name__ == "__main__":
    main()
