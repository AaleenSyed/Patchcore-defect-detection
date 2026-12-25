"""Turn the files in results/ into summary.csv, two figures and a README table."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt

from defect_detection.config import CATEGORIES

RESULTS, ASSETS = Path("results"), Path("assets")
METRICS = ["image_auroc", "pixel_auroc", "aupro"]
RATIOS = [1.0, 0.1, 0.01]
SEEDED = 0.1  # the bank size we ran with five seeds
BLUE, ORANGE, INK, GREY, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
        "text.color": INK,
        "axes.labelcolor": GREY,
        "axes.edgecolor": "#c2c2c2",
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": GRID,
        "xtick.color": GREY,
        "ytick.color": GREY,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
    }
)


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def mean(rows: list[dict], key: str) -> float:
    return sum(row[key] for row in rows) / len(rows)


def collect() -> dict[tuple[str, float], list[dict]]:
    """Read every run. Keys are (method, coreset ratio), values are in CATEGORIES order.

    Scores are means over the seeds. "low" and "high" are the range of image AUROC.
    """
    runs = {}
    for method, prefix, ratios in [("ours", "", RATIOS), ("anomalib", "anomalib_", [SEEDED])]:
        for ratio in ratios:
            rows = runs[method, ratio] = []
            for category in CATEGORIES:
                name = f"{prefix}{category}_resnet18_{ratio}"
                result = load(name)
                seeds = [result["metrics"]]
                if ratio == SEEDED:
                    seeds = list(load(f"{name}_seeds").values())
                image = [scores["image_auroc"] for scores in seeds]
                rows.append(
                    {"category": category, "bank_rows": result["bank_rows"], "seeds": len(seeds),
                     "low": min(image), "high": max(image),
                     **{metric: mean(seeds, metric) for metric in METRICS}}
                )  # fmt: skip
    return runs


def write_csv(runs: dict) -> None:
    with (RESULTS / "summary.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "coreset_ratio", "category", "bank_rows", "seeds", *METRICS])
        for (method, ratio), rows in runs.items():
            for row in rows:
                scores = [f"{row[metric]:.4f}" for metric in METRICS]
                about = [method, ratio, row["category"], row["bank_rows"], row["seeds"]]
                writer.writerow([*about, *scores])


def plot_categories(ours: list[dict], other: list[dict]) -> None:
    """Image AUROC per category. Dots are means, lines run from the worst to the best seed."""
    order = sorted(range(len(ours)), key=lambda i: ours[i]["image_auroc"])
    figure, axis = plt.subplots(figsize=(7.5, 5.4))
    for rows, color, label, shift in [(ours, BLUE, "ours", 0.17), (other, ORANGE, "anomalib", -0.17)]:
        y = [position + shift for position in range(len(order))]
        axis.hlines(y, [rows[i]["low"] for i in order], [rows[i]["high"] for i in order],
                    color=color, linewidth=2)  # fmt: skip
        axis.scatter([rows[i]["image_auroc"] for i in order], y, s=42, color=color, label=label,
                     edgecolor="white", linewidth=1, zorder=2)  # fmt: skip
    axis.set_yticks(range(len(order)), [ours[i]["category"] for i in order])
    axis.set_xlabel("Image AUROC (the axis does not start at 0)")
    axis.set_title("Image AUROC by category: mean and range of 5 seeds", loc="left", fontsize=12)
    axis.grid(axis="y", visible=False)
    axis.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 0.02))
    figure.savefig(ASSETS / "auroc_by_category.png")


def plot_speed(runs: dict, benchmark: dict) -> None:
    """Mean accuracy against mean time per image, for the three bank sizes."""
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for axis, metric, title in zip(axes, METRICS, ["Image AUROC", "Pixel AUROC"]):
        points = []
        for ratio in RATIOS:
            rows = [row for row in benchmark["rows"] if row["coreset_ratio"] == ratio]
            points.append((mean(rows, "median_ms"), mean(runs["ours", ratio], metric)))
        x, y = zip(*points)
        axis.plot(x, y, color=BLUE, linewidth=2)
        axis.scatter(x, y, s=70, color=BLUE, edgecolor="white", linewidth=1.5, zorder=2)
        for ratio, point in zip(RATIOS, points):
            offset = -18 if ratio == min(RATIOS) else 9  # keep labels off the line
            axis.annotate(f"{ratio:.0%} bank", point, xytext=(0, offset),
                          textcoords="offset points", ha="center", fontsize=9)  # fmt: skip
        axis.set_title(f"{title}, mean of 15 categories", loc="left", fontsize=11)
        axis.set_xlabel("Time per image (ms, log scale)")
        axis.set_xscale("log")
        axis.set_xlim(min(x) / 1.4, max(x) * 1.4)
        axis.set_xticks([3, 5, 10, 20, 40], ["3", "5", "10", "20", "40"])
        axis.minorticks_off()
        axis.set_ylim(min(y) - 0.004, max(y) + 0.004)
    figure.savefig(ASSETS / "accuracy_vs_speed.png")


def print_tables(runs: dict, benchmark: dict) -> None:
    ours, other = runs["ours", 0.1], runs["anomalib", 0.1]
    print("| Category | Image AUROC | | Pixel AUROC | | AUPRO | |")
    print("|---|---|---|---|---|---|---|")
    print("| | ours | anomalib | ours | anomalib | ours | anomalib |")
    for a, b in zip(ours, other):
        cells = [f"{row[metric]:.3f}" for metric in METRICS for row in (a, b)]
        print(f"| {a['category']} | {' | '.join(cells)} |")
    cells = [f"**{mean(rows, metric):.3f}**" for metric in METRICS for rows in (ours, other)]
    print(f"| **Mean** | {' | '.join(cells)} |\n")

    for method in ("ours", "anomalib"):  # how far the 15-category mean moves between seeds
        files = [load(f"{'' if method == 'ours' else 'anomalib_'}{category}_resnet18_{SEEDED}_seeds")
                 for category in CATEGORIES]  # fmt: skip
        for metric in METRICS:
            means = [mean([file[seed] for file in files], metric) for seed in files[0]]
            print(f"{method} {metric}: {min(means):.4f} to {max(means):.4f}")

    print("\n| Bank kept | Image AUROC | Pixel AUROC | AUPRO | Time per image | Bank size |")
    print("|---|---|---|---|---|---|")
    for ratio in RATIOS:
        rows = [row for row in benchmark["rows"] if row["coreset_ratio"] == ratio]
        cells = [f"{mean(runs['ours', ratio], metric):.4f}" for metric in METRICS]
        speed = f"{mean(rows, 'median_ms'):.1f} ms | {mean(rows, 'bank_mb'):.0f} MB"
        print(f"| {ratio:.0%} | {' | '.join(cells)} | {speed} |")
    print(f"\nMachine: {benchmark['machine']}")

    demo = [load(f"{category}_resnet18_{SEEDED}_demo") for category in CATEGORIES]
    keys = ["good_flagged", "good_photos", "defective_flagged", "defective_photos"]
    print("\nDemo limit:", {key: sum(row[key] for row in demo) for key in keys})


def main() -> None:
    runs, benchmark = collect(), load("benchmark")
    write_csv(runs)
    plot_categories(runs["ours", 0.1], runs["anomalib", 0.1])
    plot_speed(runs, benchmark)
    print_tables(runs, benchmark)


if __name__ == "__main__":
    main()
