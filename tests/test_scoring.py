import torch

from defect_detection.core.scoring import anomaly_map, image_score, patch_distances
from helpers import not_written_yet

pytestmark = not_written_yet

BANK = torch.tensor([[2.0, 0.0], [0.0, 0.0]])
PATCHES = torch.tensor([[[2.0, 0.0], [0.0, 0.0], [2.0, 1.0], [0.0, 2.0]]])


def test_patch_distances_toy_example():
    distances = patch_distances(PATCHES, BANK)
    assert torch.allclose(distances, torch.tensor([[0.0, 0.0, 1.0, 2.0]]))


def test_image_score_is_the_largest_distance():
    distances = torch.tensor([[0.0, 0.0, 1.0, 2.0], [3.0, 0.0, 1.0, 0.0]])
    assert torch.equal(image_score(distances), torch.tensor([2.0, 3.0]))


def test_chunk_size_does_not_change_distances():
    patches, bank = torch.rand(2, 16, 8), torch.rand(50, 8)
    whole = patch_distances(patches, bank, chunk_size=1000)
    chunked = patch_distances(patches, bank, chunk_size=7)
    assert whole.shape == (2, 16)
    assert torch.allclose(whole, chunked, atol=1e-5)


def test_anomaly_map_puts_the_peak_in_the_right_place():
    # 4 x 4 grid. Patch 3 is the top right corner.
    distances = torch.zeros(2, 16)
    distances[:, 3] = 1.0
    heatmap = anomaly_map(distances, image_size=64)
    assert heatmap.shape == (2, 1, 64, 64)
    row, column = divmod(heatmap[0, 0].argmax().item(), 64)
    assert row < 16 and column >= 48
