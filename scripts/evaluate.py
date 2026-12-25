"""Load saved memory banks, compute metrics and write them to results/.

AUPRO is included when the baseline group is installed (uv sync --group baseline).
"""

from importlib.util import find_spec

from defect_detection.config import configs_from_args
from defect_detection.core.evaluate import evaluate
from defect_detection.run import load_model, make_loader, save_result


def main() -> None:
    for config in configs_from_args():
        model = load_model(config)
        metrics = evaluate(
            model, make_loader(config, "test"), with_aupro=find_spec("anomalib") is not None
        )
        save_result(config.name, metrics, len(model.bank), config)


if __name__ == "__main__":
    main()
