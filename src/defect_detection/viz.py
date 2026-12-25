from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from defect_detection.core.dataset import MVTecDataset

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def to_displayable(image: torch.Tensor) -> np.ndarray:
    """Undo the normalization: (3, S, S) tensor -> (S, S, 3) array from 0 to 1."""
    image = image.cpu() * IMAGENET_STD + IMAGENET_MEAN
    return image.clamp(0, 1).permute(1, 2, 0).numpy()


def plot_samples(dataset: MVTecDataset, path: Path, count: int = 4) -> None:
    """Save a figure of good and defective images, with the masks drawn in red."""
    good = [i for i, item in enumerate(dataset.items) if item.parent.name == "good"]
    bad = [i for i, item in enumerate(dataset.items) if item.parent.name != "good"]
    # Spread the defective picks out, so they cover different defect types.
    bad = [bad[int(i)] for i in np.linspace(0, len(bad) - 1, count)]
    samples = [dataset[i] for i in good[:count] + bad]

    figure, axes = plt.subplots(2, len(samples), figsize=(2 * len(samples), 4.6))
    for column, sample in enumerate(samples):
        image, mask = to_displayable(sample["image"]), sample["mask"][0].numpy()
        file = Path(sample["path"])
        axes[0, column].imshow(image)
        axes[0, column].set_title(f"{file.parent.name}\n{file.name}", fontsize=9)
        axes[1, column].imshow(image)
        axes[1, column].imshow(np.ma.masked_equal(mask, 0), cmap="autumn", alpha=0.6)
    for axis in axes.flat:
        axis.axis("off")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120)
    plt.close(figure)


def plot_heatmaps(samples: list[dict], heatmaps: torch.Tensor, path: Path) -> None:
    """Save a figure with three rows: image, true mask, heatmap.

    Args:
        samples: items from MVTecDataset.
        heatmaps: (len(samples), 1, S, S). All share one colour scale.
        path: where to save the figure.
    """
    heatmaps = heatmaps.cpu()
    low, high = heatmaps.min().item(), heatmaps.max().item()

    figure, axes = plt.subplots(3, len(samples), figsize=(2 * len(samples), 6.6))
    for column, (sample, heatmap) in enumerate(zip(samples, heatmaps)):
        image, mask = to_displayable(sample["image"]), sample["mask"][0].numpy()
        file = Path(sample["path"])
        axes[0, column].set_title(f"{file.parent.name}\n{file.name}", fontsize=9)
        for row in range(3):
            axes[row, column].imshow(image)
        axes[1, column].imshow(np.ma.masked_equal(mask, 0), cmap="autumn", alpha=0.6)
        axes[2, column].imshow(heatmap[0], cmap="jet", vmin=low, vmax=high, alpha=0.5)
    for axis in axes.flat:
        axis.axis("off")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120)
    plt.close(figure)


if __name__ == "__main__":
    plot_samples(
        MVTecDataset(Path("data"), "bottle", "test"), Path("artifacts/bottle_samples.png")
    )
