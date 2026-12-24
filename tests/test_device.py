import torch

from defect_detection.device import get_device


def test_device_can_hold_a_tensor():
    device = get_device()
    assert torch.ones(2, device=device).sum().item() == 2


def test_cuda_is_used_when_available():
    if torch.cuda.is_available():
        assert get_device().type == "cuda"
