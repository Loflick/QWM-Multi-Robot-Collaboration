"""Search and evaluation tests. PLAN.md sections 5.6, 7.2 and 8."""
from __future__ import annotations

import pytest
import torch

from lgt.evaluate import MODES, evaluate
from lgt.nets import Z_B, Z_W, Nets
from lgt.search import search
from lgt.sim import SimConfig
from lgt.task import GoalTask

E, CFG = 4, SimConfig(horizon=6)


@pytest.fixture(scope="module")
def nets() -> Nets:
    torch.manual_seed(0)
    return Nets(4)


def _task(stub_backbone, seed: int = 1) -> GoalTask:
    return GoalTask(E, "pusher", stub_backbone, CFG, seed=seed)


def _latents(nets: Nets, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    return (nets.norm_w(torch.randn(E, Z_W, generator=gen)), nets.norm_b(torch.randn(E, Z_B, generator=gen)),
            nets.norm_w(torch.randn(E, Z_W, generator=gen)))


def test_search_shape_range_determinism_and_rng(nets: Nets) -> None:
    z_w, z_b, g = _latents(nets, seed=3)
    before = torch.get_rng_state()
    a1 = search(nets, z_w, z_b, g, torch.Generator().manual_seed(7))
    a2 = search(nets, z_w, z_b, g, torch.Generator().manual_seed(7))
    assert torch.equal(before, torch.get_rng_state())
    assert a1.shape == (E, 3) and float(a1.abs().max()) <= 1.0
    assert torch.equal(a1, a2)


def test_eval_keeps_global_rng(nets: Nets, stub_backbone) -> None:
    tasks = [_task(stub_backbone) for _ in MODES]
    before = torch.get_rng_state()
    for mode, task in zip(MODES, tasks):
        out = evaluate(nets, task, mode, torch.Generator().manual_seed(0))
        assert out["success"].shape == (E,) and bool((out["length"] <= CFG.horizon).all())
    assert torch.equal(before, torch.get_rng_state())


@pytest.mark.parametrize("mode", MODES)
def test_goal_fn_replaces_goal(nets: Nets, stub_backbone, mode: str) -> None:
    task = _task(stub_backbone)
    with torch.no_grad():
        native = nets.e_w(task.goal_feat)
        goal = _latents(nets, seed=9)[2]
    assert (native - goal).abs().amax() > 0.1
    seen: list[torch.Tensor] = []
    # The actor input is (z_w, z_b, g). The critic input is (z_w, z_b, g, action).
    take_g = lambda module, args: seen.append(args[0].reshape(-1, args[0].shape[-1])[:, Z_W + Z_B: 2 * Z_W + Z_B])
    hooks = [nets.actor.register_forward_pre_hook(take_g), nets.critic.register_forward_pre_hook(take_g)]
    try:
        evaluate(nets, task, mode, torch.Generator().manual_seed(0), goal_latent=goal)
    finally:
        for h in hooks:
            h.remove()
    used = torch.cat(seen)
    assert used.shape[0] > 0
    exact = (used[:, None, :] == goal[None]).all(-1).any(-1)
    assert bool(exact.all()), "the actor or the critic saw a goal latent that is not goal_latent"
    assert float((used[:, None, :] - native[None]).abs().amax(-1).min()) > 0.1


def test_evaluate_rejects_bad_input(nets: Nets, stub_backbone) -> None:
    gen = torch.Generator().manual_seed(0)
    with pytest.raises(ValueError):
        evaluate(nets, _task(stub_backbone), "greedy", gen)
    with pytest.raises(ValueError):
        evaluate(nets, _task(stub_backbone), "mean", gen, goal_latent=torch.zeros(E, Z_W + 1))
    task = _task(stub_backbone)
    task.step(torch.zeros(E, 3))
    with pytest.raises(ValueError):
        evaluate(nets, task, "mean", gen)
