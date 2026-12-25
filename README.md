# Defect detection with PatchCore

PatchCore written in PyTorch and tested on all 15 categories of the MVTec AD dataset. It learns
only from photos of good products, then finds and highlights defects in new ones. It matches the
[anomalib](https://github.com/open-edge-platform/anomalib) library's version on all three metrics.

## Results

Both versions use the same photos, ResNet18 weights, 10% coreset ratio and metric code. One seed.

| Category | Image AUROC, ours | anomalib | Pixel AUROC, ours | anomalib | AUPRO, ours | anomalib |
|---|---|---|---|---|---|---|
| bottle | 1.000 | 1.000 | 0.978 | 0.978 | 0.918 | 0.919 |
| cable | 0.986 | 0.984 | 0.982 | 0.981 | 0.927 | 0.924 |
| capsule | 0.953 | 0.952 | 0.985 | 0.985 | 0.909 | 0.911 |
| carpet | 0.989 | 0.985 | 0.988 | 0.988 | 0.943 | 0.943 |
| grid | 0.961 | 0.953 | 0.973 | 0.974 | 0.902 | 0.900 |
| hazelnut | 0.999 | 0.999 | 0.983 | 0.983 | 0.926 | 0.927 |
| leather | 1.000 | 1.000 | 0.990 | 0.990 | 0.965 | 0.966 |
| metal_nut | 0.996 | 0.996 | 0.979 | 0.979 | 0.921 | 0.921 |
| pill | 0.940 | 0.943 | 0.971 | 0.969 | 0.923 | 0.923 |
| screw | 0.970 | 0.965 | 0.991 | 0.992 | 0.959 | 0.962 |
| tile | 0.986 | 0.983 | 0.934 | 0.933 | 0.757 | 0.756 |
| toothbrush | 1.000 | 1.000 | 0.987 | 0.987 | 0.885 | 0.885 |
| transistor | 1.000 | 1.000 | 0.972 | 0.969 | 0.942 | 0.942 |
| wood | 0.988 | 0.987 | 0.929 | 0.927 | 0.853 | 0.854 |
| zipper | 0.983 | 0.980 | 0.986 | 0.986 | 0.945 | 0.944 |
| **Mean** | **0.983** | **0.982** | **0.975** | **0.975** | **0.912** | **0.912** |

![Image AUROC for each category, ours next to anomalib](assets/auroc_by_category.png)

### Smaller memory banks

Means over the 15 categories. A 10% bank is about 6 times faster than the full one, with no loss of
accuracy.

| Bank kept | Image AUROC | Pixel AUROC | AUPRO | Time per image | Bank size |
|---|---|---|---|---|---|
| 100% | 0.9823 | 0.9735 | 0.9081 | 38.1 ms | 291 MB |
| 10% | 0.9834 | 0.9753 | 0.9117 | 6.3 ms | 29 MB |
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
uv run python scripts/baseline.py --category all
uv run python scripts/benchmark.py --category all --coreset-ratio 1.0 0.1 0.01
uv run python scripts/report.py
```

## Credits

- Dataset: MVTec AD, MVTec Software GmbH, licensed CC BY-NC-SA 4.0 (no commercial use).
- Method: Roth et al., "Towards Total Recall in Industrial Anomaly Detection".
- Comparison: anomalib.
