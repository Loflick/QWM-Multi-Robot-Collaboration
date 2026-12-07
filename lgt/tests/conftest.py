"""Shared test helpers. The stub backbone lets GoalTask tests run in seconds on CPU."""
from __future__ import annotations

import pytest
import torch
from torch import Tensor

CHANNELS = 64


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "slow: loads real backbone weights; deselect with -m 'not slow'")


class StubBackbone:
    """The part of lgt.backbone.Backbone that GoalTask and encode_scenes use.

    The features are the image pooled to G x G cells and a fixed random projection of the three
    colour channels to 64 channels. The projection uses a local generator, so the global random
    stream stays unchanged.
    """

    def __init__(self, g: int = 4, device: str = "cpu") -> None:
        self.g, self.device, self.hash = g, torch.device(device), "stub"
        self.proj = torch.randn(3, CHANNELS, generator=torch.Generator().manual_seed(123))

    def features(self, img: Tensor) -> Tensor:
        pooled = torch.nn.functional.adaptive_avg_pool2d(img.to(self.device), self.g)
        return (pooled.permute(0, 2, 3, 1) @ self.proj.to(self.device)).half()


@pytest.fixture
def stub_backbone() -> StubBackbone:
    return StubBackbone()
