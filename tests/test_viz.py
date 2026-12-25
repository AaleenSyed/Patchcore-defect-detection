import numpy as np

from defect_detection.viz import overlay_heatmap


def test_overlay_only_colours_unusual_parts():
    image = np.full((2, 2, 3), 0.5)
    heatmap = np.array([[0.0, 1.0], [2.0, 3.0]])  # with threshold 2, colour starts at 1
    overlay = overlay_heatmap(image, heatmap, threshold=2.0)

    assert overlay.shape == (2, 2, 3)
    assert overlay.min() >= 0 and overlay.max() <= 1
    assert np.array_equal(overlay[0], image[0])  # at or below half the threshold
    assert not np.allclose(overlay[1, 0], image[1, 0])
    change = np.abs(overlay - image).sum(axis=2)
    assert change[1, 1] > 0 and change[1, 0] > 0
