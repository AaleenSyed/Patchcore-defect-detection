import torch

from defect_detection.core.features import FeatureExtractor
from helpers import not_written_yet

pytestmark = not_written_yet


def test_output_shape():
    extractor = FeatureExtractor("resnet18", pretrained=False)
    assert extractor(torch.rand(2, 3, 224, 224)).shape == (2, 784, 384)


def test_same_input_gives_same_output():
    extractor = FeatureExtractor("resnet18", pretrained=False)
    x = torch.rand(2, 3, 224, 224)
    assert torch.equal(extractor(x), extractor(x))


def test_no_gradients_are_stored():
    extractor = FeatureExtractor("resnet18", pretrained=False)
    assert not extractor(torch.rand(1, 3, 224, 224)).requires_grad
