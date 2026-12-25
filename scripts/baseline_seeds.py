"""Measure how much anomalib's scores move between seeds.

The seed sets anomalib's random projection and the first patch of its coreset.
Writes results/anomalib_{name}_seeds.json. Other results are not touched.
Needs the baseline group: uv sync --group baseline
"""

import json
from pathlib import Path

import numpy as np
import torch
from anomalib.models.components.sampling.k_center_greedy import KCenterGreedy
from baseline import AnomalibPatchCore

from defect_detection.config import configs_from_args
from defect_detection.core.evaluate import evaluate
from defect_detection.run import make_loader

SEEDS = range(5)


def update_distances(self: KCenterGreedy, cluster_center: torch.Tensor) -> None:
    """Same distances as anomalib's own method, but over 2x faster."""
    center = self.features[cluster_center].view(1, -1)  # (1, D)
    distances = torch.cdist(
        self.features, center, compute_mode="donot_use_mm_for_euclid_dist"
    )  # (N, 1)
    if self.min_distances is not None:
        distances = torch.minimum(self.min_distances, distances)
    self.min_distances = distances


def main() -> None:
    KCenterGreedy.update_distances = update_distances
    for config in configs_from_args():
        train = list(make_loader(config, "train"))  # read the photos only once
        test = list(make_loader(config, "test"))

        results = {}
        for seed in SEEDS:
            # anomalib's random projection uses NumPy's generator as well as PyTorch's.
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = AnomalibPatchCore(config)
            model.fit(train)
            results[seed] = evaluate(model, test, with_aupro=True)
            scores = {key: round(value, 4) for key, value in results[seed].items()}
            print(config.category, "seed", seed, scores, flush=True)
        path = Path("results") / f"anomalib_{config.name}_seeds.json"
        path.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
