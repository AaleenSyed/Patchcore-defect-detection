"""Measure how much the scores move when the coreset starts from a different patch.

Writes results/{name}_seeds.json. Saved banks and other results are not touched.
Needs the baseline group for AUPRO (uv sync --group baseline).
"""

import json
from pathlib import Path

import torch

from defect_detection.config import configs_from_args
from defect_detection.core.evaluate import evaluate
from defect_detection.core.features import FeatureExtractor
from defect_detection.core.memory_bank import build_memory_bank
from defect_detection.core.model import PatchCore
from defect_detection.run import make_loader

SEEDS = range(5)


def coreset_rows(bank: torch.Tensor, ratio: float) -> torch.Tensor:
    """Same method as coreset_subsample, for all seeds at once (about 4x faster).

    Takes the bank (N, C). Returns the kept row numbers (M, S), one column per seed.
    """
    starts = [
        torch.randint(len(bank), (1,), generator=torch.Generator().manual_seed(seed))
        for seed in SEEDS
    ]
    newest = torch.cat(starts).to(bank.device)  # (S,)
    kept = [newest]
    nearest = torch.full((len(bank), len(SEEDS)), torch.inf, device=bank.device)
    while len(kept) < int(len(bank) * ratio):
        distance = torch.cdist(
            bank, bank[newest], compute_mode="donot_use_mm_for_euclid_dist"
        )  # (N, S)
        nearest = torch.minimum(nearest, distance)
        newest = nearest.argmax(dim=0)
        kept.append(newest)
    return torch.stack(kept)


def main() -> None:
    for config in configs_from_args():
        model = PatchCore(FeatureExtractor(config.backbone), config.coreset_ratio)
        train = make_loader(config, "train")
        full_bank = build_memory_bank(model.extractor, train, model.device)
        rows = coreset_rows(full_bank, config.coreset_ratio)
        test = list(make_loader(config, "test"))  # read the photos only once

        results = {}
        for seed in SEEDS:
            model.bank = full_bank[rows[:, seed]]
            results[seed] = evaluate(model, test, with_aupro=True)
            scores = {key: round(value, 4) for key, value in results[seed].items()}
            print(config.category, "seed", seed, scores, flush=True)
        path = Path("results") / f"{config.name}_seeds.json"
        path.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
