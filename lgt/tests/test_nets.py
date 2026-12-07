"""Network tests. PLAN.md sections 5.4 and 8."""
from __future__ import annotations

import inspect

import torch

from lgt.nets import ACT, CHANNELS, HEADS, PROPRIO, Z_B, Z_W, Nets


def _nets() -> Nets:
    torch.manual_seed(0)
    return Nets(4)


def test_world_model_has_no_action_argument() -> None:
    nets = _nets()
    assert list(inspect.signature(nets.f_w).parameters) == ["z_w", "z_b", "z_b_next"]
    assert nets.world[0].in_features == Z_W + 2 * Z_B

    gen = torch.Generator().manual_seed(1)
    z_w = nets.norm_w(torch.randn(5, Z_W, generator=gen))
    z_b = nets.norm_b(torch.randn(5, Z_B, generator=gen))
    fixed = nets.norm_b(torch.randn(5, Z_B, generator=gen))
    a1, a2 = torch.rand(5, ACT, generator=gen) * 2 - 1, torch.rand(5, ACT, generator=gen) * 2 - 1
    # Hold the predicted next z_b fixed: then the action must not change the next z_w.
    nets.f_b = lambda zb, a: fixed
    w1, b1 = nets.roll(z_w, z_b, a1)
    w2, b2 = nets.roll(z_w, z_b, a2)
    assert torch.equal(w1, w2) and torch.equal(b1, fixed)


def test_shapes_and_normalization() -> None:
    nets = _nets()
    gen = torch.Generator().manual_seed(2)
    feat = torch.randn(6, 4, 4, CHANNELS, generator=gen).half()
    z_w, z_b = nets.e_w(feat), nets.e_b(torch.randn(6, PROPRIO, generator=gen))
    assert z_w.shape == (6, Z_W) and z_b.shape == (6, Z_B)
    assert torch.allclose(z_w.mean(-1), torch.zeros(6), atol=1e-5)
    a, logp = nets.act_sample(z_w, z_b, z_w, gen, count=9)
    assert a.shape == (6, 9, ACT) and logp.shape == (6, 9) and float(a.detach().abs().max()) <= 1.0
    assert nets.q(z_w, z_b, z_w, a[:, 0]).shape == (6, HEADS)
