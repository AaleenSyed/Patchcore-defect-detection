from pathlib import Path

import torch
from torch.utils.data import DataLoader

from defect_detection.core.model import PatchCore
from helpers import TinyExtractor, not_written_yet

pytestmark = not_written_yet


def test_save_then_load_gives_the_same_prediction(tmp_path: Path):
    train = [{"image": image} for image in torch.rand(4, 3, 32, 32)]
    images = torch.rand(2, 3, 32, 32)

    model = PatchCore(TinyExtractor(), coreset_ratio=0.5)
    model.fit(DataLoader(train, batch_size=2))
    scores, heatmaps = model.predict(images)
    assert scores.shape == (2,)
    assert heatmaps.shape == (2, 1, 32, 32)

    model.save(tmp_path / "bottle.pt")
    loaded = PatchCore.load(tmp_path / "bottle.pt", TinyExtractor())
    loaded_scores, loaded_heatmaps = loaded.predict(images)
    assert torch.equal(scores, loaded_scores)
    assert torch.equal(heatmaps, loaded_heatmaps)
