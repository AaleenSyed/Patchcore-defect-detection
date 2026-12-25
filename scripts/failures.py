"""Score and draw the five mistakes in the README's failure analysis. Run fit_demo.py first."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle
from torch.nn import functional as F
from torch.utils.data import DataLoader

from defect_detection.config import Config
from defect_detection.core.features import FeatureExtractor
from defect_detection.core.model import PatchCore
from defect_detection.core.scoring import patch_distances
from defect_detection.run import demo_bank_path, demo_result_path, make_loader, split_held_out
from defect_detection.viz import to_displayable

PHOTOS = {
    "pill": ["color/000", "crack/024", "faulty_imprint/005"],
    "leather": ["good/030", "good/024"],
}
PATCH = 8  # pixels between patches


def score(model: PatchCore, dataset) -> list[float]:
    loader = DataLoader(dataset, batch_size=16)
    return torch.cat([model.predict(batch["image"])[0].cpu() for batch in loader]).tolist()


def draw(axes: np.ndarray, title: str, sample: dict, distances: np.ndarray, limit: float) -> None:
    """Fill one column: photo, zoom, and patch distances."""
    image, mask = to_displayable(sample["image"]), sample["mask"][0].numpy()
    row, column = np.unravel_index(distances.argmax(), distances.shape)
    # Zoom on the true defect, or on the highest patch if the photo is good.
    rows, columns = np.nonzero(mask) if mask.any() else ([row * PATCH + 4], [column * PATCH + 4])
    half = min(max(np.ptp(rows), np.ptp(columns)) / 2 + (14 if mask.any() else 26), 100)
    y = np.clip((min(rows) + max(rows)) / 2, half, len(image) - half)
    x = np.clip((min(columns) + max(columns)) / 2, half, len(image) - half)

    axes[0].imshow(image)
    axes[0].add_patch(Rectangle((x - half, y - half), 2 * half, 2 * half, fill=False, ec="white", ls="--"))
    axes[0].set_title(title, fontsize=10)
    axes[1].imshow(image)
    axes[1].set(xlim=(x - half, x + half), ylim=(y + half, y - half))
    size = len(image)
    axes[2].imshow(distances, vmin=0.4 * limit, vmax=limit, extent=(0, size, size, 0))
    axes[2].set_title(f"score {distances.max():.2f}, limit {limit:.2f}", fontsize=10)
    for axis in axes[1:]:
        if mask.any():
            axis.contour(mask, [0.5], colors="red", linewidths=1)
        axis.add_patch(Rectangle((column * PATCH, row * PATCH), PATCH, PATCH, fill=False, ec="#ff7a1a", lw=2))
    for axis in axes:
        axis.set(xticks=[], yticks=[])


def main() -> None:
    results = {}
    figure, axes = plt.subplots(3, 5, figsize=(13, 8.4), layout="constrained")
    slots = iter(axes.T)
    for category, names in PHOTOS.items():
        config = Config(category=category)
        model = PatchCore.load(demo_bank_path(config), FeatureExtractor(config.backbone))
        limit = json.loads(demo_result_path(config).read_text())["threshold"]
        test = make_loader(config, "test").dataset
        keys = [f"{path.parent.name}/{path.stem}" for path in test.items]
        result = results[category] = {
            "limit": limit,
            "held_out_scores": sorted(score(model, split_held_out(config)[0])),
            "test_scores": dict(zip(keys, score(model, test))),
            "photos": {},
        }
        for name in names:
            sample = test[keys.index(name)]
            patches = model.extractor(sample["image"][None].to(model.device))
            distances = patch_distances(patches, model.bank)[0].cpu()  # (P,)
            on_defect = F.avg_pool2d(sample["mask"], PATCH).flatten() > 0  # (P,)
            facts = {"score": distances.max().item(), "defect_patches": int(on_defect.sum())}
            if on_defect.any():
                best = distances[on_defect].max()
                facts["highest_on_defect"] = best.item()
                facts["patches_above_defect"] = int((distances > best).sum())
                facts["top_20_on_defect"] = int(on_defect[distances.topk(20).indices].sum())
            result["photos"][name] = facts
            grid = distances.view(28, 28).numpy()
            draw(next(slots), f"{category}, {name}", sample, grid, limit)

    Path("results/failures.json").write_text(json.dumps(results, indent=2) + "\n")
    figure.savefig("assets/failures.png", dpi=110)


if __name__ == "__main__":
    main()
