# Defect detection with PatchCore

PatchCore written in PyTorch and tested on all 15 categories of the MVTec AD dataset. It learns
only from photos of good products, then finds and highlights defects in new ones. It matches the
[anomalib](https://github.com/open-edge-platform/anomalib) library's version on all three metrics.

## Results

Both versions use the same photos, ResNet18 weights, 10% coreset ratio and metric code. Each number
is the mean of five seeds.

| Category | Image AUROC, ours | anomalib | Pixel AUROC, ours | anomalib | AUPRO, ours | anomalib |
|---|---|---|---|---|---|---|
| bottle | 1.000 | 1.000 | 0.978 | 0.978 | 0.918 | 0.919 |
| cable | 0.986 | 0.983 | 0.982 | 0.981 | 0.925 | 0.924 |
| capsule | 0.953 | 0.953 | 0.985 | 0.986 | 0.908 | 0.910 |
| carpet | 0.987 | 0.987 | 0.988 | 0.988 | 0.943 | 0.943 |
| grid | 0.958 | 0.956 | 0.972 | 0.973 | 0.898 | 0.898 |
| hazelnut | 0.999 | 0.999 | 0.983 | 0.983 | 0.927 | 0.929 |
| leather | 1.000 | 1.000 | 0.990 | 0.990 | 0.965 | 0.966 |
| metal_nut | 0.997 | 0.998 | 0.979 | 0.978 | 0.920 | 0.920 |
| pill | 0.938 | 0.942 | 0.971 | 0.969 | 0.922 | 0.921 |
| screw | 0.963 | 0.964 | 0.992 | 0.992 | 0.960 | 0.961 |
| tile | 0.985 | 0.985 | 0.934 | 0.934 | 0.756 | 0.756 |
| toothbrush | 1.000 | 1.000 | 0.987 | 0.987 | 0.884 | 0.885 |
| transistor | 0.999 | 0.999 | 0.971 | 0.970 | 0.942 | 0.942 |
| wood | 0.987 | 0.986 | 0.928 | 0.928 | 0.853 | 0.854 |
| zipper | 0.984 | 0.981 | 0.986 | 0.986 | 0.945 | 0.946 |
| **Mean** | **0.982** | **0.982** | **0.975** | **0.975** | **0.911** | **0.912** |

Between seeds, the 15-category mean image AUROC moved from 0.9819 to 0.9834 for ours and from 0.9817
to 0.9829 for anomalib. The ranges overlap, so neither version is better on this metric. The seed
matters most on `screw`, `pill` and `grid`.

![Mean and range of image AUROC over five seeds for each category, ours next to anomalib](assets/auroc_by_category.png)

### Smaller memory banks

Means over the 15 categories. A 10% bank is about 6 times faster than the full one, with no loss of
average accuracy. The hardest hit category is `screw`, which loses 0.006 image AUROC on average and
0.009 with the worst seed. The 10% row is the mean of five seeds and the 1% row is one seed. The full
bank has nothing random in it.

| Bank kept | Image AUROC | Pixel AUROC | AUPRO | Time per image | Bank size |
|---|---|---|---|---|---|
| 100% | 0.9823 | 0.9735 | 0.9081 | 38.1 ms | 291 MB |
| 10% | 0.9824 | 0.9751 | 0.9111 | 6.3 ms | 29 MB |
| 1% | 0.9837 | 0.9732 | 0.9025 | 3.4 ms | 3 MB |

![Accuracy against time per image for three bank sizes](assets/accuracy_vs_speed.png)

Timed on an NVIDIA GeForce RTX 4070 Laptop GPU (Windows 11, PyTorch 2.16.0): one photo at a time,
from a photo in memory to its score and heatmap. Reading the file from disk is not included.

## Setup

Install [uv](https://docs.astral.sh/uv/), then run:

```
uv sync
uv run pytest
```

Download [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) and unzip it so that
`data/bottle/` exists. Then fit and evaluate one category:

```
uv run python scripts/fit.py --category bottle
uv run python scripts/evaluate.py --category bottle
```

To reproduce every number above:

```
uv sync --group baseline
uv run python scripts/fit.py --category all --coreset-ratio 1.0 0.1 0.01
uv run python scripts/evaluate.py --category all --coreset-ratio 1.0 0.1 0.01
uv run python scripts/seeds.py --category all
uv run python scripts/baseline.py --category all
uv run python scripts/baseline_seeds.py --category all
uv run python scripts/benchmark.py --category all --coreset-ratio 1.0 0.1 0.01
uv run python scripts/report.py
```

## Credits

- Dataset: MVTec AD, MVTec Software GmbH, licensed CC BY-NC-SA 4.0 (no commercial use).
- Method: Roth et al., "Towards Total Recall in Industrial Anomaly Detection".
- Comparison: anomalib.
