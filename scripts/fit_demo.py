"""Fit the memory banks for the demo and set a pass/fail line for each category.

About 10% of the good training photos are held out of the bank. The line is the highest score
among them, so it never depends on the test photos. The test photos are only counted afterwards.
"""

import json

import torch
from torch.utils.data import DataLoader

from defect_detection.config import Config, configs_from_args
from defect_detection.core.features import FeatureExtractor
from defect_detection.core.model import PatchCore
from defect_detection.run import demo_bank_path, demo_result_path, make_loader, split_held_out


def score(model: PatchCore, loader: DataLoader) -> torch.Tensor:
    return torch.cat([model.predict(batch["image"])[0].cpu() for batch in loader])


def fit(config: Config) -> dict:
    held_out, kept = split_held_out(config)
    extractor = FeatureExtractor(config.backbone)
    model = PatchCore(extractor, config.coreset_ratio, config.seed, config.blur_sigma)
    model.fit(DataLoader(kept, batch_size=config.batch_size))
    demo_bank_path(config).parent.mkdir(exist_ok=True)
    model.save(demo_bank_path(config))
    threshold = score(model, DataLoader(held_out, batch_size=config.batch_size)).max().item()

    test = make_loader(config, "test")
    flagged = score(model, test) > threshold
    defective = torch.tensor([path.parent.name != "good" for path in test.dataset.items])
    return {
        "threshold": threshold,
        "held_out": len(held_out),
        "good_photos": int((~defective).sum()),
        "good_flagged": int((flagged & ~defective).sum()),
        "defective_photos": int(defective.sum()),
        "defective_flagged": int((flagged & defective).sum()),
    }


def main() -> None:
    for config in configs_from_args():
        result = fit(config)
        demo_result_path(config).write_text(json.dumps(result, indent=2) + "\n")
        print(config.category, result, flush=True)


if __name__ == "__main__":
    main()
