# Defect detection with PatchCore

[![tests](https://github.com/AaleenSyed/Patchcore-defect-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/AaleenSyed/Patchcore-defect-detection/actions/workflows/tests.yml)

PatchCore written from scratch in PyTorch and tested on all 15 categories of the MVTec AD dataset. It
learns only from photos of good products, then finds and highlights defects in new ones.

- **Accurate:** 0.982 mean image AUROC over five seeds, the same as the
  [anomalib](https://github.com/open-edge-platform/anomalib) library's PatchCore.
- **Fast:** a 10 times smaller memory bank (29 MB) takes 6.3 ms per photo on a laptop GPU. That is about
  6 times faster than the full bank, with no loss of average accuracy.
- **Examined:** a [failure analysis](#failure-analysis) of five photos it gets wrong, and why.

![The demo checking a good bottle, a broken bottle and a hazelnut with print on it](assets/demo.gif)

*Photos: MVTec AD, MVTec Software GmbH, CC BY-NC-SA 4.0.*

## How it works

1. **Describe:** a frozen, pretrained ResNet18 turns each 224 x 224 photo into 784 patches, with 384
   numbers per patch. Nothing is trained.
2. **Remember:** the patches of all good training photos go into a memory bank. For `bottle`, that is
   163,856 patches. A greedy coreset keeps a representative 10% of them.
3. **Compare:** each patch of a new photo gets its distance to the nearest patch in the bank. The
   largest distance is the photo's score, and all the distances together make the heatmap.

The code is in [`src/defect_detection/core/`](src/defect_detection/core/). For diagrams, design choices
and known limits, download [`docs/documentation.html`](docs/documentation.html) and open it in a browser.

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

## Failure analysis

AUROC only checks that defects score higher than good photos. The demo also has to say yes or no, so
it needs a limit: the highest score among good training photos that were kept out of the bank. No
test label is used to set it.

With one seed, the demo catches 1,015 of the 1,258 defective test photos and wrongly flags 37 of the
467 good ones. It does worst on `pill`, where it misses 99 of 141 defects, and on `leather`, where it
flags 14 of 32 good photos. These five mistakes show why.

![Five mistakes: three broken pills that passed and two good leather photos that were rejected](assets/failures.png)

*Top: the photo. Middle: a zoom on the dashed box. Bottom: the distance of every patch, where yellow
means at the limit. Red outline: the true defect. Orange square: the highest distance. Photos: MVTec
AD, MVTec Software GmbH, CC BY-NC-SA 4.0.*

**Pill, small red dot (`color/000`).** The model passed this broken pill because its score was 1.61
and the limit was 2.32. The distances were small because the good pills in the memory bank have
similar red specks, so the dot looked almost normal. Lowering the limit wouldn't fix it: catching this
pill would also reject 19 of the 26 good ones.

**Pill, crack (`crack/024`).** The model missed this crack because it is very faint. Its highest
distance was only 1.36, while a harmless dark speck elsewhere on the pill scored 1.61. In total, 27
patches scored higher than the crack. Even if the limit were lowered enough to reject the pill, the
heatmap would point to the speck instead of the real defect. The demo missed all 26 cracked pills in
the test set.

**Pill, faulty imprint (`faulty_imprint/005`).** The model looked in the right place: 18 of the 20
highest patches were on the defect. The pill still passed because the limit was too high. It was set
by the single highest score among the held-out good pills (2.32), while no good test pill scored above
1.91. A limit of 1.92 would have caught 12 of the 19 faulty imprints instead of none. This pill scored
only 1.75, so it would still be missed, and a limit low enough to catch it would also reject 7 of the
26 good pills.

**Leather, two good photos (`good/030` and `good/024`).** The model rejected both, with scores of 1.30
and 1.26 against a limit of 1.15. The limit was too low: the good test photos scored higher as a group
(middle score 1.15) than the 24 held-out photos that set it (1.06). The scores themselves were fine,
because every defective photo scored at least 1.54. In `good/030`, the highest patch was on a tiny
white dot, while in `good/024` there was just normal leather.

The other limits mentioned here only explain the mistakes. The demo doesn't use them, because picking
a limit from test results would be tuning on the test set.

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

### Demo

Fit the demo banks, then open the app. Fitting takes a few minutes per category on a GPU.

```
uv run python scripts/fit_demo.py --category bottle hazelnut
uv run --group app python app/demo.py
```

Pick a category and click a photo to see its score, verdict and heatmap.

### Reproduce the results

```
uv sync --group baseline
uv run python scripts/fit.py --category all --coreset-ratio 1.0 0.1 0.01
uv run python scripts/evaluate.py --category all --coreset-ratio 1.0 0.1 0.01
uv run python scripts/seeds.py --category all
uv run python scripts/baseline.py --category all
uv run python scripts/baseline_seeds.py --category all
uv run python scripts/benchmark.py --category all --coreset-ratio 1.0 0.1 0.01
uv run python scripts/fit_demo.py --category all
uv run python scripts/failures.py
uv run python scripts/report.py
```

## Credits

- Dataset: MVTec AD, MVTec Software GmbH, licensed CC BY-NC-SA 4.0 (no commercial use).
- Method: Roth et al., "Towards Total Recall in Industrial Anomaly Detection".
- Comparison: anomalib.
