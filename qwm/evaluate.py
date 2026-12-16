"""Evaluation protocol. docs/design.md section 9.

One batch runs `num_envs` episodes from reset and records the outcome of the first episode in
every env. Later episodes in the same env are cut by the batch length, so they are not counted.
The success rate of a batch is the mean over envs. The reported number is the mean over batches
with its standard error.
"""

from __future__ import annotations

import math
import time

import torch

from qwm.belief import BeliefConfig
from qwm.compute import sync
from qwm.buffer import Buffer
from qwm.rlpd import Agent
from qwm.rollout import Runner
from qwm.search import SearchConfig

HISTORY = 32


def run_batch(agent: Agent, env, belief_cfg: BeliefConfig, policy: str,
              search_cfg: SearchConfig | None, steps: int, hook=None) -> dict[str, float]:
    """One batch. hook is an optional planner hook (jev/workshop/hook.py); None is the baseline."""
    E = env.num_envs
    dev = agent.device
    hist = Buffer(E, HISTORY, env.types, dev, agent.cfg.full_dim, agent.cfg.local_dim)
    runner = Runner(env, hist, belief_cfg, agent.nets, agent.cfg.obs_mode)
    if hook is not None:
        hook.check(agent.cfg.obs_mode, policy, search_cfg)
    done_first = torch.zeros(E, dtype=torch.bool, device=dev)
    success = torch.zeros(E, dtype=torch.bool, device=dev)
    length = torch.zeros(E, device=dev)
    pos_err = torch.zeros(E, device=dev)
    ang_err = torch.zeros(E, device=dev)
    sync(dev)
    t0 = time.time()
    for t in range(steps):
        if hook is not None:
            hook.live = ~done_first  # the counters cover the first episode only
        out = runner.step(policy, search_cfg=search_cfg, hook=hook)
        done = out["terminated"] | out["truncated"]
        first = done & ~done_first
        success |= first & out["info"]["success"]
        length = torch.where(first, torch.full_like(length, t + 1), length)
        pos_err = torch.where(first, out["info"]["final_pos_error"], pos_err)
        ang_err = torch.where(first, out["info"]["final_angle_error"], ang_err)
        done_first |= done
    sync(dev)
    wall = (time.time() - t0) / steps
    s = success.float()
    stats = {k: sum(v) / len(v) for k, v in runner.search_stats.items()}
    counters = {} if hook is None else {"hook_counters": hook.report()}
    return {
        **stats,
        **counters,
        "success": s.mean().item(),
        "length_on_success": (length * s).sum().item() / max(s.sum().item(), 1),
        "pos_error": pos_err.mean().item(),
        "angle_error": ang_err.mean().item(),
        "pos_error_on_success": (pos_err * s).sum().item() / max(s.sum().item(), 1),
        "angle_error_on_success": (ang_err * s).sum().item() / max(s.sum().item(), 1),
        "ms_per_step": 1000 * wall,
        "finished": done_first.float().mean().item(),
        "envs": E,
        "per_env_success": success.int().tolist(),
    }


def evaluate(agent: Agent, make_env, belief_cfg: BeliefConfig, policy: str = "mean",
             search_cfg: SearchConfig | None = None, batches: int = 3, seed: int = 1000,
             make_hook=None, action_seed: int | None = None) -> dict:
    """Mean and standard error over batches. `make_env(seed)` builds a fresh env.

    `make_hook(batch, seed, env)` builds the planner hook of a batch. None is the baseline. The
    counters of the hook go to `per_batch_hook_counters`.

    `seed` sets the scenes and the draws of the actions. `action_seed` gives the draws another seed, so
    the robot tries the same scenes again (jev/design/SECOND_TRY.md). None keeps the draws of `seed`.

    The call leaves the global torch RNG as it found it. Without this, an evaluation inside a
    training set the RNG to the same state in each run, so two training seeds shared the noise of
    the exploration and the minibatch draws after each evaluation.
    """
    rows = []
    cpu_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        for i in range(batches):
            # The candidate samples of the search and the dropout draws use the torch RNG. Seeding
            # it per batch makes a cell repeatable across scripts. Before this seed the same cell
            # differed by up to four points between sweep groups (results.md section 13.9).
            torch.manual_seed((seed if action_seed is None else action_seed) + i)
            env = make_env(seed + i)
            hook = None if make_hook is None else make_hook(i, seed + i, env)
            rows.append(run_batch(agent, env, belief_cfg, policy, search_cfg, env.cfg.horizon, hook))
    finally:
        torch.random.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)
    out = {"per_batch_success": [r.pop("per_env_success") for r in rows]}
    if make_hook is not None:
        out["per_batch_hook_counters"] = [r.pop("hook_counters") for r in rows]
    for k in rows[0]:
        vals = [r[k] for r in rows]
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / max(len(vals) - 1, 1)
        out[k] = mean
        out[k + "_se"] = math.sqrt(var / len(vals))
    out["batches"] = batches
    return out


def is_flat(curve: list[float], window: int, gain: float, least: float = 0.0) -> bool:
    """Return true when a curve of evaluations rises no more and the robot has success.

    The curve is flat when the mean of its last `window` values is less than `gain` above the mean
    of the `window` values before them. A curve with fewer than two windows is not flat. A curve
    whose last window has a mean of `least` or less is not flat: a training that has no success
    yet must not stop (jev/LABELS.md decision 22)."""
    if window <= 0:
        raise ValueError(f"window must be 1 or more, got {window}.")
    if len(curve) < 2 * window:
        return False
    last, before = sum(curve[-window:]) / window, sum(curve[-2 * window : -window]) / window
    return last > least and last - before < gain
