import pytest
import torch
from torch.utils.data import DataLoader

from defect_detection.core.evaluate import auroc, evaluate


def test_auroc_by_hand():
    # Pairs (defective, good): 2 > 1 yes, 2 > 3 no, 4 > 1 yes, 4 > 3 yes. 3 of 4 won.
    scores = torch.tensor([1.0, 3.0, 2.0, 4.0])
    labels = torch.tensor([0, 0, 1, 1])
    assert auroc(scores, labels) == 0.75


def test_auroc_matches_counting_every_pair():
    torch.manual_seed(0)
    scores = torch.randint(0, 20, (200,)).float()  # few values, so many ties
    labels = torch.randint(0, 2, (200,))
    bad, good = scores[labels == 1][:, None], scores[labels == 0][None]
    expected = ((bad > good).double() + (bad == good).double() / 2).mean().item()
    assert auroc(scores, labels) == pytest.approx(expected)


class CheatingModel:
    """Copies the answer from the image, which holds the mask in this test."""

    def __init__(self, sign: int) -> None:
        self.sign = sign

    def predict(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        heatmaps = self.sign * images[:, :1]
        return self.sign * images.amax(dim=(1, 2, 3)), heatmaps


@pytest.mark.parametrize("sign, expected", [(1, 1.0), (-1, 0.0)])
def test_evaluate_with_perfect_and_opposite_answers(sign: int, expected: float):
    masks = torch.zeros(4, 1, 8, 8)
    masks[2:, :, 2:4, 5:7] = 1
    samples = [
        {"image": mask.repeat(3, 1, 1), "mask": mask, "label": int(mask.any())}
        for mask in masks
    ]
    metrics = evaluate(CheatingModel(sign), DataLoader(samples, batch_size=3))
    assert metrics == {"image_auroc": expected, "pixel_auroc": expected}
