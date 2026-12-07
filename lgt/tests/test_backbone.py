"""Backbone tests. PLAN.md sections 5.3 and 8."""
from __future__ import annotations

import pytest
import torch

from lgt.backbone import CHANNELS, NAMES, Backbone, fit_pca, pca_hash, short_name
from lgt.render import render
from lgt.sim import SimConfig
from lgt.task import draw_box, free_robot


def test_short_name_accepts_both_names() -> None:
    for short, full in NAMES.items():
        assert short_name(short) == short and short_name(full) == short
    with pytest.raises(ValueError):
        short_name("vit_huge")


def test_fit_pca_shapes_and_scale() -> None:
    gen = torch.Generator().manual_seed(0)
    pooled = torch.randn(32, 4, 4, 384, generator=gen)
    pca = fit_pca(pooled)
    assert pca["mean"].shape == (384,) and pca["basis"].shape == (384, CHANNELS)
    proj = (pooled.reshape(-1, 384) - pca["mean"]) @ pca["basis"] / pca["scale"]
    assert abs(float(proj.std()) - 1.0) < 1e-3
    assert pca_hash(pca) == pca_hash({k: v.clone() if torch.is_tensor(v) else v for k, v in pca.items()})
    with pytest.raises(ValueError):
        fit_pca(pooled[:8])


@pytest.mark.slow
@pytest.mark.parametrize("short", sorted(NAMES))
def test_backbone_shapes(short: str) -> None:
    cfg, gen = SimConfig(), torch.Generator().manual_seed(0)
    box = draw_box(64, cfg, gen)
    img = render(box, free_robot(box, cfg, gen), "pusher", cfg)
    bare = Backbone(short, 4)
    with pytest.raises(RuntimeError):
        bare.features(img[:2])
    for g in (4, 8):
        pca = fit_pca(bare.pooled(img, g))
        bb = Backbone(short, g, pca)
        feat = bb.features(img)
        assert feat.shape == (64, g, g, CHANNELS) and feat.dtype == torch.float16
        assert bool(torch.isfinite(feat).all())
        assert bb.hash == pca_hash(pca)
