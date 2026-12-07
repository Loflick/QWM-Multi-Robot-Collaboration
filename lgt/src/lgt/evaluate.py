"""Evaluation: the first episode of each env. PLAN.md sections 7.2 and 9.

evaluate() never touches the global random stream; it takes a torch.Generator on the device of
the networks. With a `goal_latent`, that latent replaces the goal latent for the whole episode
and the native goal latent is never computed.
"""
from __future__ import annotations

import torch
from torch import Tensor

from lgt.nets import Nets
from lgt.search import SearchConfig, search
from lgt.task import GoalTask, encode_scenes

MODES = ("mean", "sample", "search")
ACTION_SEED_OFFSET = 9_000_000      # the action generator of an evaluation never shares a seed with its env


@torch.no_grad()
def evaluate(nets: Nets, task: GoalTask, mode: str, gen: torch.Generator, goal_latent: Tensor | None = None,
             search_cfg: SearchConfig = SearchConfig(), keep_latents: bool = False) -> dict[str, Tensor]:
    """Run one episode in every env of a fresh task.

    Returns success [E] bool, length [E], the final and the first distance from the box to the
    goal [E], and with `keep_latents` the z_w of every 8th step.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}.")
    if bool((task.sim.t != 0).any()):
        raise ValueError("evaluate() needs a fresh task: an env has already stepped.")
    if goal_latent is None:
        g = nets.e_w(task.goal_feat)
    else:
        if goal_latent.shape != (task.n, nets.norm_w.normalized_shape[0]):
            raise ValueError(f"goal_latent must have shape {(task.n, nets.norm_w.normalized_shape[0])}, "
                             f"got {tuple(goal_latent.shape)}.")
        g = goal_latent
    n, dev = task.n, task.device
    done = torch.zeros(n, dtype=torch.bool, device=dev)
    success = torch.zeros(n, dtype=torch.bool, device=dev)
    length = torch.full((n,), float(task.cfg.horizon), device=dev)
    first = task.goal_distance().clone()
    final = first.clone()
    latents = []
    z_w = torch.zeros(n, g.shape[1], device=dev)
    for step in range(task.cfg.horizon):
        # An env that ended needs no image. The policy still runs on every env, so the random
        # numbers of an env do not depend on which other envs ended; two maps on the same
        # episodes then share their noise.
        live = (~done).nonzero().squeeze(-1)
        feat = encode_scenes(task.bb, task.sim.box[live], task.sim.robot[live], task.form, task.cfg)
        z_live = nets.e_w(feat)
        z_w = z_w.index_copy(0, live, z_live)
        z_b = nets.e_b(task.proprio())
        if keep_latents and step % 8 == 0:
            latents.append(z_live)
        if mode == "mean":
            action = nets.act_mean(z_w, z_b, g)
        elif mode == "sample":
            action = nets.act_sample(z_w, z_b, g, gen)[0]
        else:
            action = search(nets, z_w, z_b, g, gen, search_cfg)
        action = torch.where(done[:, None], torch.zeros_like(action), action)
        _, term, trunc = task.step(action)
        end = (term | trunc) & ~done
        success |= term & ~done
        length = torch.where(end, torch.full_like(length, step + 1.0), length)
        final = torch.where(done, final, task.goal_distance())
        done |= term | trunc
        if bool(done.all()):
            break
    out = {"success": success, "length": length, "final_dist": final, "first_dist": first}
    if keep_latents:
        out["z_w"] = torch.cat(latents)
    return out
