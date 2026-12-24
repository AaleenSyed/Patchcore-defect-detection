import torch
from torch.utils.data import DataLoader

from defect_detection.core.memory_bank import build_memory_bank, coreset_subsample
from helpers import TinyExtractor, not_written_yet

pytestmark = not_written_yet


def test_bank_holds_every_patch_of_every_image():
    images = torch.rand(5, 3, 32, 32)
    # Batches of 2, 2 and 1, so the last batch is smaller.
    loader = DataLoader([{"image": image} for image in images], batch_size=2)
    bank = build_memory_bank(TinyExtractor(), loader, torch.device("cpu"))
    assert bank.shape == (5 * 16, 3)
    assert torch.allclose(bank, TinyExtractor()(images).reshape(-1, 3))


def test_coreset_size_and_rows():
    bank = torch.rand(50, 4)
    coreset = coreset_subsample(bank, ratio=0.2, seed=0)
    assert coreset.shape == (10, 4)
    bank_rows = {tuple(row) for row in bank.tolist()}
    kept_rows = {tuple(row) for row in coreset.tolist()}
    assert kept_rows <= bank_rows
    assert len(kept_rows) == 10  # no row is kept twice


def test_coreset_repeats_with_the_same_seed():
    bank = torch.rand(50, 4)
    first = coreset_subsample(bank, ratio=0.2, seed=0)
    second = coreset_subsample(bank, ratio=0.2, seed=0)
    assert torch.equal(first, second)


def test_coreset_keeps_the_far_away_point():
    # Ten points near 0 and one at 100. Keeping 2 must include the one at 100.
    bank = torch.cat([torch.arange(10.0) / 10, torch.tensor([100.0])]).unsqueeze(1)
    for seed in range(5):
        assert 100.0 in coreset_subsample(bank, ratio=0.2, seed=seed)
