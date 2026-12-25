"""Local demo: pick a category, click a photo, see the heatmap and the score.

Fit the banks first with scripts/fit_demo.py. The demo only loads them, it never fits.
"""

import json
from functools import cache

import gradio as gr
import numpy as np

from defect_detection.config import CATEGORIES, Config
from defect_detection.core.dataset import MVTecDataset
from defect_detection.core.features import FeatureExtractor
from defect_detection.core.model import PatchCore
from defect_detection.run import demo_bank_path, demo_result_path, make_loader
from defect_detection.viz import overlay_heatmap, to_displayable

GOOD, DEFECTIVE = 3, 6  # example photos per category
# The photos are only 224 pixels wide, so stretch them to fill their box.
CSS = ".result img { width: 100%; }"
CREDIT = "Photos: MVTec AD, MVTec Software GmbH, CC BY-NC-SA 4.0 (no commercial use)."


@cache
def load_extractor() -> FeatureExtractor:
    return FeatureExtractor(Config.backbone)


@cache
def load_category(category: str) -> tuple[PatchCore, float, MVTecDataset, list[int]]:
    """Load the bank, the pass/fail line and the example photos of one category."""
    config = Config(category=category)
    model = PatchCore.load(demo_bank_path(config), load_extractor())
    threshold = json.loads(demo_result_path(config).read_text())["threshold"]

    dataset = make_loader(config, "test").dataset
    good = [i for i, path in enumerate(dataset.items) if path.parent.name == "good"]
    bad = [i for i, path in enumerate(dataset.items) if path.parent.name != "good"]
    # Evenly spaced picks, so the examples are not chosen by how well the model does.
    examples = [good[int(i)] for i in np.linspace(0, len(good) - 1, GOOD)]
    examples += [bad[int(i)] for i in np.linspace(0, len(bad) - 1, DEFECTIVE)]
    return model, threshold, dataset, examples


def show_examples(category: str) -> tuple:
    """Fill the gallery and clear the last result."""
    _, _, dataset, examples = load_category(category)
    photos = [
        (to_displayable(dataset[i]["image"]), dataset.items[i].parent.name.replace("_", " "))
        for i in examples
    ]
    return gr.Gallery(photos, selected_index=None), None, None, "Click a photo to check it."


def check_photo(category: str, event: gr.SelectData) -> tuple:
    """Score the clicked photo."""
    model, threshold, dataset, examples = load_category(category)
    sample = dataset[examples[event.index]]
    scores, heatmaps = model.predict(sample["image"][None])  # (1,), (1, 1, S, S)
    score, heatmap = scores.item(), heatmaps[0, 0].cpu().numpy()

    photo = to_displayable(sample["image"])
    found = score > threshold
    answer = "right" if found == bool(sample["label"]) else "wrong"
    verdict = (
        f"## {'Defect found' if found else 'Looks good'}\n"
        f"Score **{score:.2f}**, limit {threshold:.2f}. The model is **{answer}** on this photo."
    )
    return photo, overlay_heatmap(photo, heatmap, threshold), verdict


def build(categories: list[str]) -> gr.Blocks:
    with gr.Blocks(title="Defect detection with PatchCore") as demo:
        gr.Markdown(
            "# Defect detection with PatchCore\n"
            "The model has only seen photos of good products. It marks what looks different."
        )
        with gr.Row():
            with gr.Column(scale=2):
                category = gr.Dropdown(categories, value=categories[0], label="Category")
                gr.Markdown("Test photos, evenly spaced rather than hand-picked:")
                gallery = gr.Gallery(
                    columns=GOOD, height=400, object_fit="contain",
                    show_label=False, allow_preview=False, buttons=[],
                )  # fmt: skip
            with gr.Column(scale=3):
                verdict = gr.Markdown()
                with gr.Row():
                    photo = gr.Image(label="Photo", buttons=[], elem_classes="result")
                    heatmap = gr.Image(label="Heatmap", buttons=[], elem_classes="result")
        gr.Markdown(f"The limit is the highest score among good photos kept out of the bank. {CREDIT}")

        outputs = [gallery, photo, heatmap, verdict]
        demo.load(show_examples, category, outputs)
        category.change(show_examples, category, outputs)
        gallery.select(check_photo, category, [photo, heatmap, verdict])
    return demo


def main() -> None:
    ready = [name for name in CATEGORIES if demo_bank_path(Config(category=name)).exists()]
    if not ready:
        raise SystemExit("No banks yet. Run: uv run python scripts/fit_demo.py --category bottle")
    build(ready).launch(inbrowser=True, footer_links=[], css=CSS)


if __name__ == "__main__":
    main()
