"""Task Deliver: the robot brings each crate to its bay (jev/WORKSHOP.md).

The arithmetic is the arithmetic of the core at commit 224ed82, moved here with no change, so that
the baseline runs and their checkpoints stay valid (tests/test_workshop_golden.py).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from qwm.workshop import WorkshopConfig, WorkshopEnv, heading_vec
from qwm.workshop_tasks.base import CARRY, Layout, Sizes, Subgoal, Task

if TYPE_CHECKING:
    from qwm.camera import SceneSpec, Shapes

MAX_CRATES = 3
DRAW_KEYS = ("robot", "crates", "bays", "pillars", "held")  # the keys of a state that draw reads
CRATE_COLOURS = ("crate_0", "crate_1", "crate_2")  # the keys of COLOURS in qwm/camera.py, one for each crate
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

    def draw(self, state: dict[str, Tensor], spec: SceneSpec) -> tuple[Shapes, ...]:
        """Return the draw list of a state for qwm/camera.py (jev/design/CAMERA.md section 7.2).

        The state holds robot [E, 3], crates [E, N, 2], bays [E, N, 2], pillars [E, M, 2], held [E],
        and crate_on [E, N] when present. A state of another task raises ValueError.
        """
        # The world runs without the camera, so the camera loads only when a draw is asked for.
        from qwm.camera import COLOURS, Shapes

        missing = [k for k in DRAW_KEYS if k not in state]
        if missing:
            raise ValueError(f"Deliver.draw: the state has no keys {missing}. Nothing was drawn. Pass a state of the Deliver task.")
        robot, crates, bays, pillars, held = (state[k] for k in DRAW_KEYS)
        e, n, dev = crates.shape[0], crates.shape[1], crates.device
        if n > len(CRATE_COLOURS):
            raise ValueError(
                f"Deliver.draw: the state has {n} crates and the colour table has {len(CRATE_COLOURS)} crate colours. "
                "Nothing was drawn. Add a checked crate colour to COLOURS."
            )
        a = spec.arena_half
        xy, u = robot[:, :2], torch.stack((torch.cos(robot[:, 2]), torch.sin(robot[:, 2])), dim=-1)
        rows = torch.arange(e, device=dev)

        def colours(names) -> Tensor:
            return torch.tensor([COLOURS[k] for k in names], dtype=torch.uint8, device=dev).reshape(-1, 3)

        def col(like: Tensor, value: float) -> Tensor:
            return torch.full((*like.shape[:-1], 1), value, device=dev)

        if spec.body_handle == "grip":
            arm, arm_show = torch.cat((xy, xy + spec.body_reach * u), dim=-1), None
        else:
            arm = torch.cat((xy - spec.body_reach * u, crates[rows, held.clamp(min=0)]), dim=-1)
            arm_show = (held >= 0)[:, None]
        floor = torch.tensor([[-a, -a, a, a]], dtype=torch.float32, device=dev).expand(e, 1, 4)
        walls = torch.tensor(spec.walls, dtype=torch.float32, device=dev).reshape(1, -1, 4).expand(e, -1, 4)
        return (
            Shapes("floor", "box", floor.contiguous(), colours(["floor"])),
            Shapes("walls", "box", walls.contiguous(), colours(["static"] * len(spec.walls))),
            Shapes("pillars", "disc", torch.cat((pillars, col(pillars, spec.pillar_radius)), dim=-1), colours(["static"] * pillars.shape[1])),
            Shapes("bays", "ring", torch.cat((bays, col(bays, spec.bay_tol), col(bays, 0.06)), dim=-1), colours(CRATE_COLOURS[:n])),
            Shapes("arm", "segment", torch.cat((arm, col(xy, 0.04)), dim=-1)[:, None], colours(["arm"]), arm_show),
            Shapes(
                "held_rim", "ring", torch.cat((crates, col(crates, spec.crate_radius), col(crates, 0.3)), dim=-1),
                colours(["held_rim"] * n), held[:, None] == torch.arange(n, device=dev)[None, :],
            ),
            Shapes("crates", "disc", torch.cat((crates, col(crates, spec.crate_radius)), dim=-1), colours(CRATE_COLOURS[:n]), state.get("crate_on")),
            Shapes("body", "disc", torch.cat((xy, col(xy, spec.body_radius)), dim=-1)[:, None], colours(["robot"])),
            Shapes("nose", "segment", torch.cat((xy, xy + 1.9 * spec.body_radius * u, col(xy, 0.05)), dim=-1)[:, None], colours(["robot"])),
        )


TASK = Deliver()
