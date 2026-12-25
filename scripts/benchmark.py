"""Measure time per image and memory for saved memory banks.

Times one image at a time, from an image already in memory to its score and heatmap.
Reading the file from disk is not included.
"""

import json
import platform
import statistics
import time
from pathlib import Path

import torch

from defect_detection.config import Config, configs_from_args
from defect_detection.run import load_model, make_loader

IMAGES = 30


def wait_for_gpu() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def benchmark(config: Config) -> dict:
    model = load_model(config)
    dataset = make_loader(config, "test").dataset
    images = [dataset[i]["image"][None] for i in range(min(IMAGES, len(dataset)))]

    for image in images[:5]:  # warm up
        model.predict(image)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    times = []
    for image in images:
        wait_for_gpu()
        start = time.perf_counter()
        model.predict(image)
        wait_for_gpu()
        times.append((time.perf_counter() - start) * 1000)

    row = {
        "category": config.category,
        "coreset_ratio": config.coreset_ratio,
        "bank_mb": model.bank.numel() * 4 / 1e6,
        "median_ms": statistics.median(times),
    }
    if torch.cuda.is_available():
        row["peak_gpu_mb"] = torch.cuda.max_memory_allocated() / 1e6
    return row


def main() -> None:
    rows = []
    for config in configs_from_args():
        rows.append(benchmark(config))
        print(rows[-1], flush=True)

    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else None
    result = {
        "machine": {"os": platform.platform(), "gpu": gpu, "torch": torch.__version__},
        "rows": rows,
    }
    Path("results/benchmark.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
