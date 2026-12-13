"""Task Deliver: the robot brings each crate to its bay (jev/WORKSHOP.md).

The arithmetic is the arithmetic of the core at commit 224ed82, moved here with no change, so that
the baseline runs and their checkpoints stay valid (tests/test_workshop_golden.py).
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from qwm.workshop import WorkshopConfig, WorkshopEnv, heading_vec
from qwm.workshop_tasks.base import CARRY, Layout, Sizes, Subgoal, Task

MAX_CRATES = 3
LOCAL_DIM = 28  # with pillars, the observation has 2 more columns for each pillar
FALLBACK_RADIUS = 2.2  # the fixed layout puts the crates and the bays on a circle of this radius


def _door_walls(cfg: WorkshopConfig) -> Layout:
    """One wall along x = 0 from edge to edge, with a door in its middle. No gate."""
    a, w, d = cfg.arena_half, cfg.wall_half, cfg.door_half
    return ((-w, d, w, a), (-w, -a, w, -d)), ((-w, -d, w, d),), ()


class Deliver(Task):
    name = "deliver"
    fields = frozenset({"num_crates", "bay_tol", "door_half", "wall_half"})
    layouts = {"open": lambda cfg: ((), (), ()), "door": _door_walls}

    def sizes(self, cfg: WorkshopConfig) -> Sizes:
        if not 1 <= cfg.num_crates <= MAX_CRATES:
            raise ValueError(f"num_crates must be 1 to {MAX_CRATES}, got {cfg.num_crates}.")
        return Sizes(crates=cfg.num_crates, points=2 * cfg.num_crates, obs=5 * MAX_CRATES + MAX_CRATES)

    def tensors(self, env: WorkshopEnv) -> dict[str, Tensor]:
        return {"bays": torch.zeros(env.num_envs, env.num_crates, 2, device=env.device)}

    def fallback(self, env: WorkshopEnv) -> Tensor:
        # The robot in the middle, crates and bays in turn on a circle.
        points = 1 + 2 * env.num_crates
        angle = torch.arange(points - 1, device=env.device) * (2 * math.pi / (points - 1))
        ring = FALLBACK_RADIUS * heading_vec(angle)
        order = torch.cat((torch.arange(0, points - 1, 2), torch.arange(1, points - 1, 2))).to(env.device)
        return torch.cat((torch.zeros(1, 2, device=env.device), ring[order]), dim=0)

    def reset(self, env: WorkshopEnv, mask: Tensor, points: Tensor) -> None:
        n = env.num_crates
        env.crates[mask] = points[:, :n]
        env.bays[mask] = points[:, n : 2 * n]

    def in_bay(self, env: WorkshopEnv) -> Tensor:
        """Return [E, N]: true for a crate whose centre is inside its bay."""
        return torch.linalg.vector_norm(env.crates - env.bays, dim=-1) < env.cfg.bay_tol

    def _target(self, env: WorkshopEnv) -> Tensor:
        """Return [E]: the held crate, else the nearest crate that is not in its bay."""
        dist = torch.linalg.vector_norm(env.crates - env.robot[:, None, :2], dim=-1)
        nearest = torch.where(self.in_bay(env), torch.full_like(dist, math.inf), dist).argmin(dim=1)
        return torch.where(env.held >= 0, env.held, nearest)

    def success(self, env: WorkshopEnv) -> Tensor:
        return self.in_bay(env).all(dim=1) & (env.held < 0)

    def progress(self, env: WorkshopEnv) -> tuple[Tensor, Tensor]:
        gap = torch.linalg.vector_norm(env.crates - env.bays, dim=-1).mean(dim=1)
        return gap, self.in_bay(env).to(torch.float32).mean(dim=1)

    def target(self, env: WorkshopEnv) -> tuple[Tensor, Tensor, Tensor]:
        """Return for the target crate: crate minus robot, bay minus crate, and the goal vector
        (to the bay when the robot holds the crate, else to the crate). All [E, 2], in metres."""
        index = self._target(env)
        crate = env.crates[env._rows, index]
        bay = env.bays[env._rows, index]
        xy = env.robot[:, :2]
        goal = torch.where((env.held >= 0)[:, None], bay - xy, crate - xy)
        return crate - xy, bay - crate, goal

    def observe(self, env: WorkshopEnv) -> Tensor:
        scale, n = env.cfg.arena_half, env.num_crates
        xy = env.robot[:, :2]
        holding = (env.held >= 0).to(torch.float32)[:, None]
        per_crate = torch.zeros(env.num_envs, MAX_CRATES, 5, device=env.device)
        per_crate[:, :n, 0:2] = (env.crates - xy[:, None, :]) / scale
        per_crate[:, :n, 2:4] = (env.bays - env.crates) / scale
        per_crate[:, :n, 4] = self.in_bay(env).to(torch.float32)
        one_hot = torch.zeros(env.num_envs, MAX_CRATES, device=env.device)
        one_hot[env._rows, env.held.clamp(min=0)] = holding[:, 0]
        return torch.cat((per_crate.flatten(1), one_hot), dim=-1)

    def extra_state(self, env: WorkshopEnv) -> dict[str, Tensor]:
        return {"bays": env.bays.clone(), "in_bay": self.in_bay(env), "target": self._target(env)}

    def subgoal(self, env: WorkshopEnv) -> Subgoal:
        target = self._target(env)
        return Subgoal(
            kind=torch.full((env.num_envs,), CARRY, dtype=torch.long, device=env.device),
            crate=target,
            point=env.bays[env._rows, target],
            settled=self.in_bay(env),
            speed=torch.ones(env.num_envs, device=env.device),
        )


TASK = Deliver()
