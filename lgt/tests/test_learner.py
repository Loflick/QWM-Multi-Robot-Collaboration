"""Learner tests. PLAN.md sections 5.5 and 8.

Each loss term is differentiated alone. A part "gets a gradient" when the term reaches at least
one of its parameters through the graph. A detach removes the path, so autograd returns None.
"""
from __future__ import annotations

import copy

import pytest
import torch

from lgt.learner import ARMS, Learner, LearnerConfig
from lgt.nets import ACT, CHANNELS, PROPRIO, Nets
from lgt.probe import canonical_correlations, fit_mlp, fit_ridge, participation_ratio

G = 4
PARTS = ("enc_w", "enc_b", "actor", "critic", "body", "world")


def _batch(b: int, seed: int) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    feat = lambda: torch.randn(b, G, G, CHANNELS, generator=gen).half()
    prop = lambda: torch.randn(b, PROPRIO, generator=gen)
    act = lambda: torch.rand(b, ACT, generator=gen) * 1.8 - 0.9
    return {"feat": feat(), "proprio": prop(), "action": act(), "goal": feat(), "next_feat": feat(),
            "next_proprio": prop(), "ret": torch.rand(b, generator=gen), "disc": torch.full((b,), 0.95),
            "has_target": torch.ones(b, dtype=torch.bool), "boot_feat": feat(), "boot_proprio": prop(),
            "boot_action": act()}


def _learner(arm: str, nets: Nets) -> Learner:
    return Learner(copy.deepcopy(nets), LearnerConfig(arm=arm), seed=0)


@pytest.fixture(scope="module")
def base_nets() -> Nets:
    torch.manual_seed(0)
    return Nets(G)


def _reach(learner: Learner, out: dict, term: str) -> set[str]:
    """The parts (and log_alpha) that `term` gives a gradient to."""
    groups = {p: list(getattr(learner.nets, p).parameters()) for p in PARTS}
    groups["log_alpha"] = [learner.log_alpha]
    reached = set()
    for name, params in groups.items():
        grads = torch.autograd.grad(out[term], params, allow_unused=True, retain_graph=True)
        present = [g for g in grads if g is not None]
        if present:
            assert any(bool(g.abs().sum() > 0) for g in present), f"{term} -> {name}: a path with zero gradient"
            reached.add(name)
    return reached


def _expected(arm: str) -> dict[str, set[str]]:
    """PLAN.md section 5.5, the table and the bullets."""
    return {
        "q": {"enc_w", "enc_b", "critic"},
        "wm_b": {"body"},
        "wm_w": {"body", "world"} | ({"enc_w"} if arm in ("on", "on_nc") else set()),
        "clone": {"actor"} | ({"enc_w", "enc_b"} if arm in ("on", "off") else set()),
        "pi": {"actor"},
        "alpha": {"log_alpha"},
    }


def _losses(arm: str, nets: Nets) -> tuple[Learner, dict]:
    learner = _learner(arm, nets)
    offline = torch.arange(8) < 4
    return learner, learner.losses(_batch(8, seed=1), offline)


@pytest.mark.parametrize("arm", ARMS)
def test_gradient_table_per_arm(arm: str, base_nets: Nets) -> None:
    learner, out = _losses(arm, base_nets)
    for term, want in _expected(arm).items():
        assert _reach(learner, out, term) == want, f"arm {arm}, term {term}"


def test_arm_off_blocks_gradient(base_nets: Nets) -> None:
    for arm in ARMS:
        learner, out = _losses(arm, base_nets)
        assert ("enc_w" in _reach(learner, out, "wm_w")) == (arm != "off"), arm
        for term in ("wm_b", "wm_w"):
            assert "enc_b" not in _reach(learner, out, term), (arm, term)


def test_arm_on_nc_blocks_cloning_gradient(base_nets: Nets) -> None:
    for arm in ARMS:
        learner, out = _losses(arm, base_nets)
        reach = _reach(learner, out, "clone")
        assert "actor" in reach, arm
        encoders = reach & {"enc_w", "enc_b"}
        assert encoders == (set() if arm == "on_nc" else {"enc_w", "enc_b"}), arm


def test_arms_share_loss_values(base_nets: Nets) -> None:
    """A detach changes no forward value, so the arms give equal losses on equal inputs."""
    values = {arm: _losses(arm, base_nets)[1] for arm in ARMS}
    for arm in ("off", "on_nc"):
        for k in ("q", "wm_b", "wm_w", "clone", "pi", "alpha"):
            assert torch.equal(values[arm][k], values["on"][k]), (arm, k)


def test_losses_restore_critic_requires_grad(base_nets: Nets) -> None:
    learner, _ = _losses("on", base_nets)
    assert all(p.requires_grad for p in learner.nets.critic.parameters())


def test_update_moves_target_by_tau(base_nets: Nets) -> None:
    learner = _learner("on", base_nets)
    with torch.no_grad():
        gen = torch.Generator().manual_seed(5)
        for q in learner.target.parameters():
            q.add_(torch.randn(q.shape, generator=gen) * 0.1)
    before = [q.clone() for q in learner.target.parameters()]
    out = learner.update(_batch(4, seed=2), _batch(4, seed=3))
    assert all(bool(torch.isfinite(v).all()) for v in out.values())
    tau = learner.cfg.tau
    for p, q, q0 in zip(learner.nets.parameters(), learner.target.parameters(), before):
        assert torch.allclose(q, q0 + tau * (p - q0), atol=1e-6)
    assert all(not q.requires_grad for q in learner.target.parameters())


def test_no_decoder_gradient(base_nets: Nets) -> None:
    nets = copy.deepcopy(base_nets)
    gen = torch.Generator().manual_seed(4)
    z_w = nets.e_w(torch.randn(300, G, G, CHANNELS, generator=gen))
    z_b = nets.e_b(torch.randn(300, PROPRIO, generator=gen))
    y = torch.randn(300, 2, generator=gen)
    for z in (z_w, z_b):
        assert z.requires_grad
        ridge, mlp = fit_ridge(z, y), fit_mlp(z, y, steps=5)
        assert not ridge(z).requires_grad and not mlp(z).requires_grad
        participation_ratio(z)
    cc = canonical_correlations(z_w[:200], z_b[:200], z_w[200:], z_b[200:])
    assert not cc.requires_grad
    assert all(p.grad is None for p in nets.parameters()), "a probe wrote a gradient into the networks"
