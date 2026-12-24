from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from defect_detection.core.dataset import MVTecDataset
from helpers import not_written_yet

pytestmark = not_written_yet


def save_image(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """Fake "bottle" category: 3 train good, 2 test good, 2 test defective."""
    bottle = tmp_path / "bottle"
    black = np.zeros((300, 300, 3), dtype=np.uint8)
    for i in range(3):
        save_image(bottle / "train" / "good" / f"{i:03}.png", black)
    for i in range(2):
        save_image(bottle / "test" / "good" / f"{i:03}.png", black)

    # The defect is a white rectangle, off centre, in both the image and the mask.
    mask = np.zeros((300, 300), dtype=np.uint8)
    mask[60:120, 150:240] = 255
    defective = np.stack([mask] * 3, axis=-1)
    for i in range(2):
        save_image(bottle / "test" / "broken" / f"{i:03}.png", defective)
        save_image(bottle / "ground_truth" / "broken" / f"{i:03}_mask.png", mask)
    return tmp_path


def test_counts_and_labels(root: Path):
    train = MVTecDataset(root, "bottle", "train")
    test = MVTecDataset(root, "bottle", "test")
    assert [train[i]["label"] for i in range(len(train))] == [0, 0, 0]
    assert sorted(test[i]["label"] for i in range(len(test))) == [0, 0, 1, 1]


def test_shapes(root: Path):
    for split in ("train", "test"):
        dataset = MVTecDataset(root, "bottle", split)
        for i in range(len(dataset)):
            assert dataset[i]["image"].shape == (3, 224, 224)
            assert dataset[i]["mask"].shape == (1, 224, 224)


def test_good_images_have_an_empty_mask(root: Path):
    dataset = MVTecDataset(root, "bottle", "test")
    good = [dataset[i] for i in range(len(dataset)) if dataset[i]["label"] == 0]
    assert len(good) == 2
    assert all(sample["mask"].sum() == 0 for sample in good)


def test_defect_mask_is_binary_and_lines_up_with_the_image(root: Path):
    dataset = MVTecDataset(root, "bottle", "test")
    defective = [dataset[i] for i in range(len(dataset)) if dataset[i]["label"] == 1]
    assert len(defective) == 2
    for sample in defective:
        mask = sample["mask"]
        assert set(mask.unique().tolist()) == {0.0, 1.0}
        white = sample["image"][:1] > 0
        # Allow a few different pixels on the border, where the image resize blurs.
        assert (white != mask.bool()).float().mean() < 0.01
