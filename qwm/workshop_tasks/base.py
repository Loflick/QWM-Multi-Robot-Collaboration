"""The task seam of the workshop world (jev/design/KIT.md section 4).

A task is a stateless object. Its tensors live on the env as attributes, so snapshot and restore
hold them. Each method reads and writes the env.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor

if TYPE_CHECKING:
    from qwm.workshop import WorkshopConfig, WorkshopEnv
    from qwm.workshop_script import WorkshopScript

Box = tuple[float, float, float, float]  # x0, y0, x1, y1 in metres
Layout = tuple[tuple[Box, ...], tuple[Box, ...], tuple[Box, ...]]  # walls, doors, gates

# The kinds of a subgoal of the shared script (KIT.md section 11).
CARRY, GO, WAIT, TAKE, CUSTOM = 0, 1, 2, 3, 4


@dataclass(frozen=True)
class Sizes:
    crates: int  # N, 1 or more
    points: int  # P, the points that the sampler places after the robot
    obs: int  # T, the task columns of local
    movers: int = 0  # V
    mover_radius: float = 0.0  # m, for mover_touch
    strict_contact: bool = False  # the strict contact rule of jev/design/KIT.md section 5.9


@dataclass
class Subgoal:
    kind: Tensor  # [E] long, one of CARRY, GO, WAIT, TAKE, CUSTOM
    crate: Tensor  # [E] long, the crate of CARRY and TAKE (other kinds: any valid index)
    point: Tensor  # [E, 2] m, the drop point of CARRY, the goal of GO
    settled: Tensor  # [E, N] bool, the crates that the robot must not knock
    speed: Tensor  # [E] float, a cap from 0 to 1


def on_pad(xy: Tensor, box: Tensor) -> Tensor:
    """Return true where the point xy [..., 2] is inside the box [..., 4] (x0, y0, x1, y1)."""
    return ((xy >= box[..., :2]) & (xy <= box[..., 2:])).all(dim=-1)


class ScriptTools:
    """The shared routines of the script, for the method `script` of a task (kind CUSTOM)."""

    def __init__(self, script: WorkshopScript) -> None:
        self._script = script
        self.body = script.env.body
        self.clear_free = script._clear_free
        self.clear_hold = script._clear_hold

    def route(self, xy: Tensor, goal: Tensor, holding: Tensor) -> Tensor:
        """Return the next point [E, 2] of the way from xy to goal round the static walls."""
        return self._script._route_held(xy, goal, holding)

    def detour(self, xy: Tensor, way: Tensor, active: Tensor, clearance: Tensor | float) -> Tensor:
        """Return way [E, 2], or a point round the first active present crate or pillar on the path."""
        return self._script._detour(xy, way, active, clearance)

    def goto(self, xy: Tensor, theta: Tensor, way: Tensor) -> tuple[Tensor, Tensor]:
        """Return the forward speed and the turn [E] of a heading body that drives to way."""
        return self._script._goto(xy, theta, way)

    def fork(
        self, xy: Tensor, theta: Tensor, way: Tensor, direct: Tensor, offset: Tensor, holding: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Return the forward speed and the steering [E] of the car drive with a front grip."""
        return self._script._fork(xy, theta, way, direct, offset, holding)

    def go(self, point: Tensor) -> Tensor:
        """Return the action [E, 3] of the kind GO to point [E, 2] for this body."""
        return self._script._go(point)


class Task:
    """The interface of a task. A method with a body here is the default of a task with no need.

    Each method that raises NotImplementedError is required.
    """

    name: str = ""
    fields: frozenset[str] = frozenset()  # WorkshopConfig fields that the task reads, other than CORE_FIELDS
    layouts: dict[str, Callable[[WorkshopConfig], Layout]] = {}

    def sizes(self, cfg: WorkshopConfig) -> Sizes:
        """Return the sizes. Raise ValueError for a value of cfg that the task cannot use."""
        raise NotImplementedError

    def tensors(self, env: WorkshopEnv) -> dict[str, Tensor]:
        """Return zeros [E, ...] of the task tensors. The env stores them as attributes."""
        raise NotImplementedError

    def regions(self, env: WorkshopEnv) -> Tensor | None:
        """Return [1 + P, 4] boxes for the robot and the task points, or None for the whole arena."""
        return None

    def gaps(self, env: WorkshopEnv) -> Tensor | None:
        """Return [1 + P, 2]: the gap from walls and gates, and the gap from the other points, in m.
        None keeps the values of the configuration."""
        return None

    def fallback(self, env: WorkshopEnv) -> Tensor | None:
        """Return a fixed layout [1 + P, 2] for an open arena, or None to sample the scene again."""
        return None

    def reset(self, env: WorkshopEnv, mask: Tensor, points: Tensor) -> None:
        """Write the rows of mask [E] bool. points [C, P, 2] are the sampled task points."""
        raise NotImplementedError

    def rules(self, env: WorkshopEnv) -> Tensor:
        """Update the task tensors after the physics. Return failed [E] bool."""
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def success(self, env: WorkshopEnv) -> Tensor:
        """Return [E] bool."""
        raise NotImplementedError

    def progress(self, env: WorkshopEnv) -> tuple[Tensor, Tensor]:
        """Return the error in m [E] and the share of the chain done, 0 to 1 [E]."""
        raise NotImplementedError

    def target(self, env: WorkshopEnv) -> tuple[Tensor, Tensor, Tensor]:
        """Return vec_a, vec_b, and goal (next target minus robot), each [E, 2] in m."""
        raise NotImplementedError

    def observe(self, env: WorkshopEnv) -> Tensor:
        """Return the T task columns of local [E, T], scaled by the task."""
        raise NotImplementedError

    def extra_state(self, env: WorkshopEnv) -> dict[str, Tensor]:
        """Return copies of the task values that state() adds."""
        return {}

    def final(self, env: WorkshopEnv) -> dict[str, Tensor]:
        """Return the [E] values of the ended scene. The core adds a copy of each to info as
        final_<name>. A name must not be local, full, pos_error, angle_error, or in_bay."""
        return {}

    def subgoal(self, env: WorkshopEnv) -> Subgoal:
        """Return the subgoal of the shared script."""
        raise NotImplementedError

    def draw(self, state: dict[str, Tensor], spec: object) -> object:
        """Return the draw list for the camera (FD9). Built in a later step."""
        raise NotImplementedError(f"Task {self.name!r} has no draw method yet. The camera step adds it.")
