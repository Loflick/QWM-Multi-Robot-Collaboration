"""Simulator tests. PLAN.md sections 5.1 and 8."""
from __future__ import annotations

import pytest
import torch

from lgt.sim import FORMS, GoalSim, Scripted, SimConfig, scripted_success


@pytest.mark.parametrize("form", FORMS)
def test_scripted_success(form: str) -> None:
    result = scripted_success(form, num_envs=256, seed=0)
    assert result["success"] >= 0.9, result


def test_sim_rng_isolated() -> None:
    before = torch.get_rng_state()
    for form in FORMS:
        sim = GoalSim(16, form, seed=3)
        ctrl = Scripted(sim, noise=0.2, seed=3)
        for _ in range(50):
            sim.step(ctrl.act())
        mask = torch.arange(16) % 2 == 0
        sim.reset(mask)
        ctrl.reset(mask)
    assert torch.equal(before, torch.get_rng_state())


def test_step_does_not_reset() -> None:
    cfg = SimConfig(horizon=12)
    sim = GoalSim(8, "pusher", cfg, seed=1)
    box0, robot0 = sim.box.clone(), sim.robot.clone()
    for _ in range(cfg.horizon):
        _, term, trunc = sim.step(torch.zeros(8, 3))
    # A zero action moves nothing, so the time limit ends every episode.
    assert bool(trunc.all()) and not bool(term.any())
    assert torch.equal(sim.box, box0) and torch.equal(sim.robot, robot0)
    assert bool((sim.t == cfg.horizon).all())

    mask = torch.arange(8) < 4
    sim.reset(mask)
    assert torch.equal(sim.box[~mask], box0[~mask]) and torch.equal(sim.robot[~mask], robot0[~mask])
    assert not torch.equal(sim.box[mask], box0[mask])
    assert bool((sim.t[mask] == 0).all()) and bool((sim.t[~mask] == cfg.horizon).all())


def test_step_keeps_pose_after_success() -> None:
    sim = GoalSim(32, "gripper", seed=2)
    ctrl = Scripted(sim)
    for _ in range(sim.cfg.horizon):
        _, term, _ = sim.step(ctrl.act())
        if bool(term.any()):
            break
    assert bool(term.any())
    dist = (sim.box[term, :2] - sim.goal[term]).norm(dim=-1)
    assert bool((dist < sim.cfg.pos_tol).all()), "the env reset itself after the success"
    assert bool((sim.t[term] > 0).all())
