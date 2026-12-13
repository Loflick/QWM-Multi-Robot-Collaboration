"""The workshop world: one robot of one of five bodies does one task in a batch of scenes.

The design is jev/WORKSHOP.md, and the task seam and the kit are jev/design/KIT.md. The core holds
the bodies, the drive, the handles, the contacts, the gates, the movers, and the step order. A task
of qwm/workshop_tasks gives the goal. The class keeps the contract of qwm/env.py for a team of one
robot, so the learner trains on it with no change.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import torch
from torch import Tensor

from qwm.workshop_tasks import load_task
from qwm.workshop_tasks.base import Box, Task

MAX_PILLARS = 4
TARGET_DIM = 6
CORE_DIM = 10  # columns of local that the core writes, other than the pillars, gates, and movers
LAYOUT_TRIES = 20
LAYOUT_ROUNDS = 50  # with walls or pillars: how often a scene with no valid layout is sampled again
MIN_WALL = 0.5  # a part moves up to 0.33 m in a physics step, so a thinner wall lets it pass


@dataclass(frozen=True)
class Body:
    """One row of the body table of jev/WORKSHOP.md section 4."""

    drive: str  # "omni", "diff", or "car"
    v_max: float  # top speed in m/s
    turn: float  # diff: turn rate in rad/s. car: steering limit in rad. omni: not used.
    radius: float  # body disc in m
    handle: str  # "grip" or "tow"
    reach: float  # grip: the grip point ahead of the centre. tow: the hitch behind the centre.
    catch: float  # a crate centre within this distance of the grip point or the hitch is in range


BODIES: dict[str, Body] = {
    "omni": Body("omni", 1.5, 0.0, 0.20, "grip", 0.0, 0.65),
    "diff": Body("diff", 1.5, 2.0, 0.20, "grip", 0.5, 0.2),
    "car": Body("car", 1.8, 0.6, 0.25, "tow", 0.25, 0.45),
    "reach": Body("diff", 1.0, 1.5, 0.25, "grip", 1.2, 0.2),
    "fork": Body("car", 1.5, 0.6, 0.25, "grip", 0.5, 0.2),
}


@dataclass(frozen=True)
class WorkshopConfig:
    """Every constant of the world. The defaults are the values of jev/WORKSHOP.md."""

    arena_half: float = 4.5
    edge_margin: float = 1.8  # kept from the first build, so that the scenes do not change
    min_gap: float = 1.1
    crate_radius: float = 0.3
    bay_tol: float = 0.35
    num_crates: int = 3
    dt: float = 0.25
    substeps: int = 2
    horizon: int = 200
    carry_slow: float = 0.6
    wheel_base: float = 0.5
    tow_link: float = 0.6
    layout: str = "open"  # the wall map, a key of task.layouts
    door_half: float = 1.2  # layout "door": half of the width of the door
    wall_half: float = 0.3  # layout "door": half of the thickness of the wall
    wall_gap: float = 0.8  # the robot, a crate, and a bay keep this distance from each wall and each door
    # A pillar keeps this distance from them. The value is kept from the first build, so that the scenes do not change.
    pillar_gap: float = 1.6
    num_pillars: int = 0
    pillar_radius: float = 0.3
    tow_step: float = 0.25  # with walls: a towed crate moves at most this far to its place in a physics step
    tow_slack: float = 0.15  # with walls: the tow link breaks when it is this much too long
    task: str = "deliver"  # a module of qwm/workshop_tasks


# The fields that every task may set. A task names the other fields that it reads in task.fields.
CORE_FIELDS = frozenset(
    {
        "arena_half", "edge_margin", "min_gap", "crate_radius", "dt", "substeps", "horizon", "carry_slow",
        "wheel_base", "tow_link", "layout", "wall_gap", "pillar_gap", "num_pillars", "pillar_radius",
        "tow_step", "tow_slack", "task",
    }
)
# The core tensors of a snapshot. The env adds the names of the task tensors.
CORE_SAVED = (
    "robot", "crates", "crate_on", "pillars", "held", "hold_offset", "step_count",
    "gate_closed", "mover_track", "mover_s", "mover_v", "mover_touch",
)
GATE_ROOM = 0.02  # m: a gate closes only when the robot, each present crate, and a tow link keep this distance from its box
STRICT_ROOM = 0.01  # m: with Sizes.strict_contact, the largest overlap of a pair of bodies after a physics step
# With Sizes.strict_contact, the rounds of crate contact in a physics step (KIT.md section 5.9). With 16
# rounds, a robot at full speed that pushes a train of 3 crates leaves an overlap of 0.004 m or less.
STRICT_ROUNDS = 16


def heading_vec(theta: Tensor) -> Tensor:
    """Return the unit vector of a heading, [..., 2]."""
    return torch.stack((torch.cos(theta), torch.sin(theta)), dim=-1)


def rotate(vec: Tensor, theta: Tensor) -> Tensor:
    """Rotate vec [..., 2] by theta [...]."""
    c, s = torch.cos(theta), torch.sin(theta)
    return torch.stack((c * vec[..., 0] - s * vec[..., 1], s * vec[..., 0] + c * vec[..., 1]), dim=-1)


class WorkshopEnv:
    """A batch of scenes of one task for one body."""

    def __init__(
        self,
        num_envs: int,
        body: str = "omni",
        device: str | torch.device = "cuda",
        cfg: WorkshopConfig = WorkshopConfig(),
        seed: int = 0,
        task: Task | None = None,
    ) -> None:
        if num_envs < 1:
            raise ValueError(f"num_envs must be at least 1, got {num_envs}.")
        if body not in BODIES:
            raise ValueError(f"body must be one of {sorted(BODIES)}, got {body!r}.")
        if task is None:
            task = load_task(cfg.task)
        elif cfg.task != task.name:
            raise ValueError(f"cfg.task is {cfg.task!r}, but the task object is {task.name!r}. Set cfg.task to {task.name!r}.")
        self.task = task
        allowed = CORE_FIELDS | task.fields
        defaults = WorkshopConfig()
        foreign = [f.name for f in dataclasses.fields(cfg) if f.name not in allowed and getattr(cfg, f.name) != getattr(defaults, f.name)]
        if foreign:
            raise ValueError(
                f"Task {task.name!r} does not read the fields {foreign}. Keep them at their defaults. "
                f"Valid fields for this task: {sorted(allowed)}."
            )
        if cfg.layout not in task.layouts:
            raise ValueError(f"layout must be one of {sorted(task.layouts)} for task {task.name!r}, got {cfg.layout!r}.")
        if not 0 <= cfg.num_pillars <= MAX_PILLARS:
            raise ValueError(f"num_pillars must be 0 to {MAX_PILLARS}, got {cfg.num_pillars}.")
        sizes = task.sizes(cfg)
        if sizes.crates < 1 or sizes.points < 0 or sizes.obs < 0 or sizes.movers < 0:
            raise ValueError(f"Task {task.name!r} gave the sizes {sizes}. crates must be 1 or more, the others 0 or more.")
        boxes, doors, gates = task.layouts[cfg.layout](cfg)
        thin = [box for box in boxes + gates if min(box[2] - box[0], box[3] - box[1]) < MIN_WALL]
        if thin:
            raise ValueError(f"Each wall and gate must be {MIN_WALL} m thick or more, else a part passes through it. Thin boxes: {thin}.")
        self.num_envs, self.cfg, self.device = num_envs, cfg, torch.device(device)
        self.body_name, self.body = body, BODIES[body]
        self.sizes = sizes
        self.num_robots = 1
        self.types = torch.zeros(1, dtype=torch.long, device=self.device)
        self.num_crates, self.num_gates, self.num_movers = sizes.crates, len(gates), sizes.movers
        self.local_dim = self.full_dim = CORE_DIM + sizes.obs + 2 * cfg.num_pillars + self.num_gates + 4 * self.num_movers
        # Scenes for which the sampler found no place: they got the fixed layout (open arena) or
        # were sampled again (with walls, gates, or pillars).
        self.fallback_layouts = 0
        self.walls = torch.tensor(boxes, dtype=torch.float32, device=self.device).reshape(-1, 4)
        self.gates = torch.tensor(gates, dtype=torch.float32, device=self.device).reshape(-1, 4)
        self._keep_out = torch.tensor(boxes + doors + gates, dtype=torch.float32, device=self.device).reshape(-1, 4)
        self._static = bool(boxes) or bool(gates) or cfg.num_pillars > 0  # walls, gates, or pillars exist
        self._sides = torch.tensor([[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]], device=self.device)

        n = self.num_crates
        self.robot = torch.zeros(num_envs, 3, device=self.device)
        self.crates = torch.zeros(num_envs, n, 2, device=self.device)
        self.pillars = torch.zeros(num_envs, cfg.num_pillars, 2, device=self.device)
        self.held = torch.full((num_envs,), -1, dtype=torch.long, device=self.device)
        self.hold_offset = torch.zeros(num_envs, 2, device=self.device)
        self.step_count = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        # The kit (KIT.md section 5.1): absent crates, gates, and movers. With all crates present, no
        # gate, and no mover, each of them leaves the arithmetic of Deliver as it was.
        self.crate_on = torch.ones(num_envs, n, dtype=torch.bool, device=self.device)
        self.gate_closed = torch.zeros(num_envs, self.num_gates, dtype=torch.bool, device=self.device)
        v = self.num_movers
        self.mover_radius = sizes.mover_radius
        self.mover_track = torch.zeros(num_envs, v, 4, device=self.device)
        self.mover_s = torch.zeros(num_envs, v, device=self.device)
        self.mover_v = torch.zeros(num_envs, v, device=self.device)
        self.mover_touch = torch.zeros(num_envs, v, dtype=torch.bool, device=self.device)
        self._rows = torch.arange(num_envs, device=self.device)
        task_tensors = task.tensors(self)
        clash = [name for name in task_tensors if hasattr(self, name) or name in ("generator", "task")]
        if clash:
            raise ValueError(f"Task {task.name!r} names tensors that the env already uses: {clash}. Rename them in the task.")
        for name, value in task_tensors.items():
            setattr(self, name, value)
        self._gen = torch.Generator(device=self.device)
        self._gen.manual_seed(int(seed))
        # tow: the largest angle of the link from the line straight behind, with the crate at the body.
        touch = self.body.radius + cfg.crate_radius
        cos_limit = (touch**2 - self.body.reach**2 - cfg.tow_link**2) / (2 * max(self.body.reach, 1e-6) * cfg.tow_link)
        self._link_limit = math.acos(max(-1.0, min(1.0, cos_limit))) - 0.02
        self._SAVED = CORE_SAVED + tuple(task_tensors)
        self._check_place_shapes()
        self._reset_masked(torch.ones(num_envs, dtype=torch.bool, device=self.device))
        core = {"local", "full", "pos_error", "angle_error", "in_bay"}  # the final_* keys of step()
        taken = sorted(core & set(task.final(self)))
        if taken:
            raise ValueError(
                f"Task {task.name!r}: final() returns the names {taken}, whose info keys final_<name> the core "
                f"already sets. The constructor stopped. Rename them in final(); the core names are {sorted(core)}."
            )
        width = self._observe()["local"].shape[-1]
        if width != self.local_dim:
            raise ValueError(
                f"Task {task.name!r}: local has {width} columns, the sizes give {self.local_dim}. "
                f"Make observe() return sizes().obs = {sizes.obs} columns."
            )

    def _check_place_shapes(self) -> None:
        """Refuse regions() and gaps() of a wrong shape, before the sampler reads them."""
        rows = 1 + self.sizes.points
        for method, cols in (("regions", 4), ("gaps", 2)):
            value = getattr(self.task, method)(self)
            if value is not None and (not isinstance(value, Tensor) or tuple(value.shape) != (rows, cols)):
                got = tuple(value.shape) if isinstance(value, Tensor) else type(value).__name__
                raise ValueError(
                    f"Task {self.task.name!r}: {method}() returned {got}, not a tensor of shape ({rows}, {cols}) "
                    f"or None. The constructor stopped. Return one row for the robot and one for each of the "
                    f"{self.sizes.points} points."
                )

    # ---- geometry -------------------------------------------------------------------------

    def handle_point(self) -> Tensor:
        """Return the grip point (grip) or the hitch (tow) in the world, [E, 2]."""
        sign = -1.0 if self.body.handle == "tow" else 1.0
        return self.robot[:, :2] + sign * self.body.reach * heading_vec(self.robot[:, 2])

    # ---- reset ----------------------------------------------------------------------------

    def reset(self) -> dict[str, Tensor]:
        """Start a new scene in every env and return the observation."""
        self._reset_masked(torch.ones(self.num_envs, dtype=torch.bool, device=self.device))
        return self._observe()

    def _wall_distance(self, points: Tensor, doors: bool = False) -> Tensor:
        """Return the distance of each point [..., 2] to the nearest wall, and with `doors` to the
        nearest wall or door. It is 0 inside one."""
        boxes = self._keep_out if doors else self.walls
        if boxes.shape[0] == 0:
            # No wall: each point is infinitely far from one. amin over zero boxes would raise.
            return torch.full(points.shape[:-1], math.inf, device=points.device)
        nearest = torch.maximum(torch.minimum(points[..., None, :], boxes[:, 2:]), boxes[:, :2])
        return torch.linalg.vector_norm(points[..., None, :] - nearest, dim=-1).amin(dim=-1)

    def _place(self, count: int) -> tuple[Tensor, Tensor]:
        """Place the robot, the task points, and the pillars of `count` scenes, one point after the
        other. Returns points [count, 1 + P + M, 2] and a mask of the scenes with a point that found no place."""
        cfg = self.cfg
        task_points = 1 + self.sizes.points
        points = task_points + cfg.num_pillars
        limit = cfg.arena_half - cfg.edge_margin
        regions = self.task.regions(self)
        gaps = self.task.gaps(self)
        if gaps is not None:
            # The gap of a pair is the larger of the gaps of its two points. A pillar uses min_gap.
            pair_gap = torch.cat((gaps[:, 1].to(self.device), torch.full((cfg.num_pillars,), cfg.min_gap, device=self.device)))
        out = torch.zeros(count, points, 2, device=self.device)
        failed = torch.zeros(count, dtype=torch.bool, device=self.device)
        for p in range(points):
            placed = torch.zeros(count, dtype=torch.bool, device=self.device)
            for _ in range(LAYOUT_TRIES):
                draw = torch.rand(count, 2, device=self.device, generator=self._gen)
                if regions is not None and p < task_points:
                    box = regions[p].to(self.device)
                    cand = box[:2] + draw * (box[2:] - box[:2])
                else:
                    cand = (draw * 2 - 1) * limit
                good = ~placed
                if self._keep_out.shape[0]:
                    if p >= task_points:
                        gap_wall = cfg.pillar_gap
                    elif gaps is not None:
                        gap_wall = float(gaps[p, 0])
                    else:
                        gap_wall = cfg.wall_gap
                    good = good & (self._wall_distance(cand, doors=True) >= gap_wall)
                if p and gaps is not None:
                    dist = torch.linalg.vector_norm(cand[:, None, :] - out[:, :p, :], dim=-1)
                    good = good & (dist >= torch.maximum(pair_gap[:p], pair_gap[p])).all(dim=1)
                elif p:
                    gap = torch.linalg.vector_norm(cand[:, None, :] - out[:, :p, :], dim=-1).amin(dim=1)
                    good = good & (gap >= cfg.min_gap)
                out[:, p] = torch.where(good[:, None], cand, out[:, p])
                placed = placed | good
                if bool(placed.all()):
                    break
            failed = failed | ~placed
        return out, failed

    def _sample_layout(self, count: int) -> tuple[Tensor, Tensor]:
        """Return the points of `count` scenes [count, P, 2] and a mask of the scenes for which the
        first try found no place."""
        out, failed = self._place(count)
        fixed = None if self._static or not bool(failed.any()) else self.task.fallback(self)
        if (self._static or fixed is None) and bool(failed.any()):
            # The fixed layout does not fit each wall map. Sample the scene again.
            again = failed.clone()
            for _ in range(LAYOUT_ROUNDS):
                rows = again.nonzero()[:, 0]
                out[rows], again[rows] = self._place(rows.numel())
                if not bool(again.any()):
                    return out, failed
            raise RuntimeError(
                f"The sampler found no layout for {int(again.sum())} scenes in {LAYOUT_ROUNDS} rounds. "
                "The wall map has no room for the points. Use fewer pillars, a smaller gap, or a larger arena."
            )
        if fixed is not None:
            # The fixed layout of the task. The core uses it only with no walls, gates, or pillars.
            out = torch.where(failed[:, None, None], fixed.to(self.device)[None], out)
        return out, failed

    def _reset_masked(self, mask: Tensor) -> None:
        count = int(mask.sum())
        if count == 0:
            return
        p = self.sizes.points
        points, failed = self._sample_layout(count)
        self.fallback_layouts += int(failed.sum())
        heading = (torch.rand(count, device=self.device, generator=self._gen) * 2 - 1) * math.pi
        if self.body.drive == "omni":
            heading = torch.zeros_like(heading)  # this body has no heading
        self.robot[mask] = torch.cat((points[:, 0], heading[:, None]), dim=-1)
        self.pillars[mask] = points[:, 1 + p :]
        self.held[mask] = -1
        self.hold_offset[mask] = 0.0
        self.step_count[mask] = 0
        self.crate_on[mask] = True
        self.gate_closed[mask] = False
        self.mover_track[mask] = 0.0
        self.mover_s[mask] = 0.0
        self.mover_v[mask] = 0.0
        self.mover_touch[mask] = False
        self.task.reset(self, mask, points[:, 1 : 1 + p])
        if self.num_movers:
            self._check_tracks(mask)
        if self._static:
            # The sampler tests the centre of the robot, not each disc of the robot group.
            # Move the robot out now, so that the first step shows no move that no action caused.
            # For the five bodies the shift is 0 (measured: layout "door", 2 pillars, 61,440 resets each).
            for _ in range(2):
                shift, _ = self._overlap()
                self.robot[mask, :2] = self.robot[mask, :2] + shift[mask]

    # ---- step -----------------------------------------------------------------------------

    def step(
        self, actions: Tensor
    ) -> tuple[dict[str, Tensor], Tensor, Tensor, Tensor, dict[str, Tensor]]:
        """Advance every env one control step and reset the scenes that ended.

        The caller passes finite actions [E, 1, 3] in [-1, 1]. The env clips them. A wrong shape or
        a value that is not finite raises ValueError and changes no state.

        info carries the last observation and the last error of the ended scene. For an env that
        did not end they equal the values of the returned observation.
        """
        expected = (self.num_envs, 1, 3)
        if actions.shape != expected:
            raise ValueError(f"actions must have shape {expected}, got {tuple(actions.shape)}.")
        bad = int((~torch.isfinite(actions)).sum())
        if bad:
            raise ValueError(f"actions hold {bad} values that are not finite. Pass finite values in -1 to 1.")
        cfg = self.cfg
        act = actions.to(self.device, torch.float32).clamp(-1.0, 1.0)[:, 0]
        self.mover_touch = torch.zeros_like(self.mover_touch)
        self._latch(act[:, 2] > 0)
        for _ in range(cfg.substeps):
            if self.num_movers:
                self._move_movers(cfg.dt / cfg.substeps)
            self._physics(act, cfg.dt / cfg.substeps)
            if self.num_movers:
                self._touch_movers()
        for name in ("robot", "crates", "mover_s"):
            if not bool(torch.isfinite(getattr(self, name)).all()):
                raise RuntimeError(f"The state tensor {name} holds a value that is not finite. This is a defect of the world.")

        self.step_count = self.step_count + 1
        failed = self.task.rules(self)
        if failed.shape != (self.num_envs,) or failed.dtype != torch.bool:
            raise RuntimeError(
                f"Task {self.task.name!r}: rules() returned {failed.dtype} of shape {tuple(failed.shape)}, "
                f"not bool of shape ({self.num_envs},). The step stopped. Fix rules() of the task."
            )
        # A failure wins over a success in the same step (FD1).
        success = self.task.success(self) & ~failed
        terminated = success | failed
        truncated = (self.step_count >= cfg.horizon) & ~terminated
        reward = success.to(torch.float32)
        # The task can return its own tensors, and the reset below writes over them in place.
        # So info holds copies of the values of the ended scene.
        error, share = (value.clone() for value in self.task.progress(self))
        ended = self._observe()
        info = {
            "success": success,
            "failed": failed.clone(),
            "final_local": ended["local"],
            "final_full": ended["full"],
            "final_pos_error": error,
            "final_angle_error": torch.zeros_like(error),
            "final_in_bay": share,
        }
        for name, value in self.task.final(self).items():
            info[f"final_{name}"] = value.clone()
        self._reset_masked(terminated | truncated)
        return self._observe(), reward, terminated, truncated, info

    def _latch(self, want: Tensor) -> None:
        """Release the crate when the robot lets go. Take the nearest crate in range when it holds."""
        body = self.body
        self.held = torch.where(want, self.held, torch.full_like(self.held, -1))
        dist = torch.linalg.vector_norm(self.crates - self.handle_point()[:, None, :], dim=-1)
        in_range = (dist <= body.catch) & self.crate_on  # an absent crate is not taken
        nearest = torch.where(in_range, dist, torch.full_like(dist, math.inf)).argmin(dim=1)
        take = want & (self.held < 0) & in_range.any(dim=1)
        self.held = torch.where(take, nearest, self.held)
        offset = rotate(self.crates[self._rows, nearest] - self.robot[:, :2], -self.robot[:, 2])
        self.hold_offset = torch.where(take[:, None], offset, self.hold_offset)

    def _drive(self, act: Tensor, h: float) -> None:
        """Move the robot by its drive model for a time h."""
        body, cfg = self.body, self.cfg
        speed = body.v_max * torch.where(self.held >= 0, cfg.carry_slow, 1.0)
        xy, theta = self.robot[:, :2], self.robot[:, 2]
        if body.drive == "omni":
            vel = act[:, :2] / torch.linalg.vector_norm(act[:, :2], dim=-1, keepdim=True).clamp(min=1.0)
            xy = xy + vel * speed[:, None] * h
        elif body.drive == "diff":
            theta = theta + body.turn * act[:, 1] * h
            xy = xy + (speed * act[:, 0] * h)[:, None] * heading_vec(theta)
        else:
            forward = speed * act[:, 0]
            theta = theta + forward / cfg.wheel_base * torch.tan(body.turn * act[:, 1]) * h
            xy = xy + (forward * h)[:, None] * heading_vec(theta)
        theta = torch.atan2(torch.sin(theta), torch.cos(theta))
        self.robot = torch.cat((xy, theta[:, None]), dim=-1)

    def _carry(self) -> None:
        """Put the held crate where the handle rule says."""
        holding = self.held >= 0
        index = self.held.clamp(min=0)
        if self.body.handle == "grip":
            place = self.robot[:, :2] + rotate(self.hold_offset, self.robot[:, 2])
        else:
            # The link turns about the hitch. Its angle from the line straight behind the robot
            # stops where the crate touches the body, as the angle of a trailer does.
            hitch = self.handle_point()
            line = self.crates[self._rows, index] - hitch
            back = self.robot[:, 2] + math.pi
            angle = torch.atan2(line[:, 1], line[:, 0]) - back
            angle = torch.atan2(torch.sin(angle), torch.cos(angle)).clamp(-self._link_limit, self._link_limit)
            place = hitch + self.cfg.tow_link * heading_vec(back + angle)
        current = self.crates[self._rows, index]
        self.crates[self._rows, index] = torch.where(holding[:, None], place, current)

    def _pushers(self) -> list[tuple[Tensor, float, Tensor]]:
        """Return the discs of the robot that push a free crate: (centres [E, 2], radius, active [E])."""
        on = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        discs = [(self.robot[:, :2], self.body.radius, on)]
        holding = self.held >= 0
        discs.append((self.crates[self._rows, self.held.clamp(min=0)], self.cfg.crate_radius, holding))
        return discs

    def _physics(self, act: Tensor, h: float) -> None:
        """One physics step, in the order of jev/WORKSHOP.md section 3."""
        cfg = self.cfg
        limit_robot = cfg.arena_half - self.body.radius
        limit_crate = cfg.arena_half - cfg.crate_radius
        before = self.robot
        start = self.crates.clone() if self.sizes.strict_contact else None
        towed = self.crates[self._rows, self.held.clamp(min=0)]  # a copy: the place before the link moves it
        self._drive(act, h)
        xy = self.robot[:, :2].clamp(-limit_robot, limit_robot)
        self.robot = torch.cat((xy, self.robot[:, 2:]), dim=-1)
        self._carry()
        holding = self.held >= 0
        index = self.held.clamp(min=0)
        crate = self.crates[self._rows, index]
        inside = crate.clamp(-limit_crate, limit_crate)
        if self.body.handle == "grip":
            # A gripped crate past the edge moves the robot and the crate back together.
            over = torch.where(holding[:, None], crate - inside, torch.zeros_like(crate))
            self.robot = torch.cat((self.robot[:, :2] - over, self.robot[:, 2:]), dim=-1)
            self._carry()
        else:
            # A towed crate stops at the edge. The link takes its length again in the next step.
            self.crates[self._rows, index] = torch.where(holding[:, None], inside, crate)
        if self._static:
            self._settle(before)
            if self.body.handle == "tow":
                self._tow_past_walls(towed)

        # A free crate takes part in contact: not held and present.
        free = (torch.arange(self.num_crates, device=self.device)[None, :] != self.held[:, None]) & self.crate_on
        # Under strict contact, one round leaves a part of a push as an overlap in a train of crates,
        # and the rule then sends the train back. More rounds take the push through the train.
        for _ in range(STRICT_ROUNDS if start is not None else 1):
            for _ in range(2):
                for centre, radius, active in self._pushers():
                    self._push_out(centre, radius, active[:, None] & free)
            self.crates = torch.where(free[..., None], self._bounded(self.crates), self.crates)
            if start is None:
                self._spread(free)
            else:
                self._spread_all(free)
            self.crates = torch.where(free[..., None], self._bounded(self.crates), self.crates)

        # A crate that could not move stops the robot: move the robot back by the deepest overlap.
        shift = torch.zeros(self.num_envs, 2, device=self.device)
        depth = torch.zeros(self.num_envs, device=self.device)
        for centre, radius, active in self._pushers():
            line = centre[:, None, :] - self.crates
            dist = torch.linalg.vector_norm(line, dim=-1)
            pen = ((radius + cfg.crate_radius - dist) * (active[:, None] & free)).clamp(min=0.0)
            worst, which = pen.max(dim=1)
            unit = line[self._rows, which] / dist[self._rows, which].clamp(min=1e-6)[:, None]
            better = worst > depth
            shift = torch.where(better[:, None], unit * worst[:, None], shift)
            depth = torch.where(better, worst, depth)
        self.robot = torch.cat(((self.robot[:, :2] + shift).clamp(-limit_robot, limit_robot), self.robot[:, 2:]), dim=-1)
        if self.body.handle == "grip":
            self._carry()
        if self._static:
            self._settle(before)  # the move back from a crate can end in a wall
        if start is not None:
            self._strict(before, start)

    # ---- walls and pillars ----------------------------------------------------------------

    def _out_of_static(self, pos: Tensor, radius: float) -> Tensor:
        """Return the disc centres pos [E, D, 2] moved out of each pillar and then out of each wall."""
        x_axis = torch.tensor([1.0, 0.0], device=self.device)
        for m in range(self.cfg.num_pillars):
            line = pos - self.pillars[:, m, None, :]
            dist = torch.linalg.vector_norm(line, dim=-1, keepdim=True)
            unit = torch.where(dist > 1e-6, line / dist.clamp(min=1e-6), x_axis)
            pos = pos + unit * (radius + self.cfg.pillar_radius - dist).clamp(min=0.0)
        return self._out_of_walls(pos, radius)

    def _out_of_walls(self, pos: Tensor, radius: float) -> Tensor:
        """Return the disc centres pos [E, D, 2] moved out of each wall and then out of each closed gate."""
        for wall in self.walls:
            pos = self._out_of_box(pos, radius, wall)
        for g in range(self.num_gates):
            moved = self._out_of_box(pos, radius, self.gates[g])
            pos = torch.where(self.gate_closed[:, g, None, None], moved, pos)
        return pos

    def _out_of_box(self, pos: Tensor, radius: float, box: Tensor) -> Tensor:
        """Return the disc centres pos [E, D, 2] moved out of one box [4]."""
        lo, hi = box[:2], box[2:]
        line = pos - torch.maximum(torch.minimum(pos, hi), lo)
        dist = torch.linalg.vector_norm(line, dim=-1, keepdim=True)
        outside = pos + line / dist.clamp(min=1e-6) * (radius - dist).clamp(min=0.0)
        # A centre inside the box leaves by the nearest side.
        exits = torch.stack((pos[..., 0] - lo[0], hi[0] - pos[..., 0], pos[..., 1] - lo[1], hi[1] - pos[..., 1]), dim=-1)
        depth, side = exits.min(dim=-1, keepdim=True)
        inside = pos + self._sides[side[..., 0]] * (depth + radius)
        return torch.where(dist > 1e-6, outside, inside)

    # ---- kit: gates, absent crates, movers ------------------------------------------------

    def _box_distance(self, points: Tensor, box: Tensor) -> Tensor:
        """Return the distance of each point [..., 2] to the box [4]. It is 0 inside it."""
        nearest = torch.maximum(torch.minimum(points, box[2:]), box[:2])
        return torch.linalg.vector_norm(points - nearest, dim=-1)

    def set_gates(self, want: Tensor) -> None:
        """Open each gate where want [E, G] is false, at the call. Close it where want is true and its
        box is free of the robot, each present crate, and a tow link. Else the close waits."""
        expected = (self.num_envs, self.num_gates)
        if want.shape != expected or want.dtype != torch.bool:
            raise ValueError(f"set_gates needs bool of shape {expected}, got {want.dtype} of shape {tuple(want.shape)}. No gate changed.")
        want = want.to(self.device)
        free = torch.ones(expected, dtype=torch.bool, device=self.device)
        hitch = self.handle_point()
        towed = self.crates[self._rows, self.held.clamp(min=0)]
        towing = (self.held >= 0) & (self.body.handle == "tow")
        for g in range(self.num_gates):
            box = self.gates[g]
            robot_in = self._box_distance(self.robot[:, :2], box) < self.body.radius + GATE_ROOM
            crate_in = ((self._box_distance(self.crates, box) < self.cfg.crate_radius + GATE_ROOM) & self.crate_on).any(dim=1)
            share = torch.tensor([0.25, 0.5, 0.75], device=self.device)[None, :, None]
            link = hitch[:, None, :] + share * (towed - hitch)[:, None, :]
            link_in = towing & (self._box_distance(link, box) < GATE_ROOM).any(dim=1)
            free[:, g] = ~(robot_in | crate_in | link_in)
        self.gate_closed = want & (self.gate_closed | free)

    def set_crates_on(self, on: Tensor) -> None:
        """Write crate_on [E, N]. The robot lets go of a held crate that becomes absent."""
        expected = (self.num_envs, self.num_crates)
        if on.shape != expected or on.dtype != torch.bool:
            raise ValueError(f"set_crates_on needs bool of shape {expected}, got {on.dtype} of shape {tuple(on.shape)}. No crate changed.")
        on = on.to(self.device)
        if self.sizes.strict_contact:
            self._check_new_crates(on)
        self.crate_on = on.clone()
        lost = (self.held >= 0) & ~self.crate_on[self._rows, self.held.clamp(min=0)]
        self.held = torch.where(lost, torch.full_like(self.held, -1), self.held)

    def _check_new_crates(self, on: Tensor) -> None:
        """Refuse a crate that becomes present with an overlap above STRICT_ROOM with the robot disc or
        with a present crate. `_strict` rests on each pair that starts a physics step within STRICT_ROOM."""
        new = on & ~self.crate_on
        index = torch.arange(self.num_crates, device=self.device)
        robot, pair = self._depths(self.robot[:, :2], self.crates)
        pair = pair.masked_fill(index[:, None] == index[None, :], -1.0)
        depth = torch.maximum(robot, (pair * on[:, None, :]).amax(dim=2))
        bad = new & (depth > STRICT_ROOM)
        if bool(bad.any()):
            env, crate = (int(v) for v in bad.nonzero()[0])
            raise ValueError(
                f"Task {self.task.name!r}: set_crates_on makes crate {crate} of env {env} present with an overlap of "
                f"{float(depth[env, crate]):.3f} m with the robot or a crate, and strict contact allows "
                f"{STRICT_ROOM} m. No crate changed. Move the crate to a free place before it becomes present."
            )

    def movers(self) -> Tensor:
        """Return the mover centres [E, V, 2]: a + s * unit(b - a) on each track."""
        a, b = self.mover_track[..., :2], self.mover_track[..., 2:]
        length = torch.linalg.vector_norm(b - a, dim=-1, keepdim=True)
        return a + self.mover_s[..., None] * (b - a) / length.clamp(min=1e-6)

    def _move_movers(self, h: float) -> None:
        """Move each mover along its track for a time h. It turns back at each end."""
        length = torch.linalg.vector_norm(self.mover_track[..., 2:] - self.mover_track[..., :2], dim=-1)
        s, v = self.mover_s + self.mover_v * h, self.mover_v
        over = s > length
        s, v = torch.where(over, 2 * length - s, s), torch.where(over, -v, v)
        under = s < 0
        self.mover_s, self.mover_v = torch.where(under, -s, s), torch.where(under, -v, v)

    def _check_tracks(self, mask: Tensor) -> None:
        """Refuse a track that a mover can leave. `_move_movers` folds a step back one time at each
        end. So the step must be at most one track length, else s goes out of [0, L]."""
        h = self.cfg.dt / self.cfg.substeps
        length = torch.linalg.vector_norm(self.mover_track[mask, :, 2:] - self.mover_track[mask, :, :2], dim=-1)
        travel = self.mover_v[mask].abs() * h
        bad = travel > length
        if bool(bad.any()):
            at = bad.nonzero()[0]
            raise ValueError(
                f"Task {self.task.name!r}: a mover has a track of length {float(length[at[0], at[1]]):.4f} m and "
                f"moves {float(travel[at[0], at[1]]):.4f} m in one physics step. The reset stopped. "
                "Make each track longer than one physics step, or make the speed lower."
            )

    def _touch_movers(self) -> None:
        """Mark each mover that overlaps the robot disc or a present crate after a physics step."""
        centre = self.movers()
        robot = torch.linalg.vector_norm(centre - self.robot[:, None, :2], dim=-1) < self.body.radius + self.mover_radius
        dist = torch.linalg.vector_norm(centre[:, :, None, :] - self.crates[:, None, :, :], dim=-1)
        crate = ((dist < self.cfg.crate_radius + self.mover_radius) & self.crate_on[:, None, :]).any(dim=2)
        self.mover_touch = self.mover_touch | robot | crate

    def _bounded(self, crates: Tensor) -> Tensor:
        """Return the crates [E, N, 2] moved out of the pillars, the walls, and the arena edge."""
        limit = self.cfg.arena_half - self.cfg.crate_radius
        if self._static:
            crates = self._out_of_static(crates, self.cfg.crate_radius)
        return crates.clamp(-limit, limit)

    def _overlap(self) -> tuple[Tensor, Tensor]:
        """Return the move [E, 2] that takes the part of the robot group with the largest overlap out
        of the walls and the pillars, and the size of that overlap [E]. The group is the body and a
        gripped crate. A towed crate is not a part of it."""
        discs = self._pushers()
        if self.body.handle != "grip":
            discs = discs[:-1]
        shift = torch.zeros(self.num_envs, 2, device=self.device)
        depth = torch.zeros(self.num_envs, device=self.device)
        for centre, radius, active in discs:
            move = self._out_of_static(centre[:, None, :], radius)[:, 0] - centre
            size = torch.linalg.vector_norm(move, dim=-1) * active
            better = size > depth
            shift = torch.where(better[:, None], move, shift)
            depth = torch.where(better, size, depth)
        return shift, depth

    def _settle(self, before: Tensor) -> None:
        """Move the robot group out of the walls and the pillars. A group that finds no free place
        in two moves goes back to the pose `before`, the pose at the start of the physics step."""
        cfg, grip = self.cfg, self.body.handle == "grip"
        limit = cfg.arena_half - self.body.radius
        for _ in range(2):
            shift, _ = self._overlap()
            self.robot = torch.cat(((self.robot[:, :2] + shift).clamp(-limit, limit), self.robot[:, 2:]), dim=-1)
            if grip:
                self._carry()
        _, depth = self._overlap()
        stuck = depth > 0.01
        if grip:
            crate = self.crates[self._rows, self.held.clamp(min=0)]
            past_edge = crate.abs().amax(dim=-1) > cfg.arena_half - cfg.crate_radius + 0.01
            stuck = stuck | ((self.held >= 0) & past_edge)
        self.robot = torch.where(stuck[:, None], before, self.robot)
        if grip:
            self._carry()

    def _tow_past_walls(self, start: Tensor) -> None:
        """Keep a towed crate on its side of a wall. `start` is its place before the link moved it.

        The crate moves at most cfg.tow_step to its place on the link, which is less than its radius,
        and then leaves the walls and the pillars. So it cannot pass through a wall. A link that a
        wall stretches by more than cfg.tow_slack breaks."""
        cfg = self.cfg
        holding = self.held >= 0
        index = self.held.clamp(min=0)
        crate = self.crates[self._rows, index]
        step = crate - start
        length = torch.linalg.vector_norm(step, dim=-1, keepdim=True)
        capped = start + step * (cfg.tow_step / length.clamp(min=1e-6)).clamp(max=1.0)
        capped = self._bounded(capped[:, None, :])[:, 0]
        self.crates[self._rows, index] = torch.where(holding[:, None], capped, crate)
        link = torch.linalg.vector_norm(capped - self.handle_point(), dim=-1)
        broken = holding & (link > cfg.tow_link + cfg.tow_slack)
        self.held = torch.where(broken, torch.full_like(self.held, -1), self.held)

    def _push_out(self, centre: Tensor, radius: float, mask: Tensor) -> None:
        """Move each crate of the mask [E, N] out of the disc at centre [E, 2]."""
        line = self.crates - centre[:, None, :]
        dist = torch.linalg.vector_norm(line, dim=-1, keepdim=True)
        # A crate exactly on the centre moves along x.
        unit = torch.where(dist > 1e-6, line / dist.clamp(min=1e-6), torch.tensor([1.0, 0.0], device=self.device))
        pen = (radius + self.cfg.crate_radius - dist).clamp(min=0.0) * mask[..., None]
        self.crates = self.crates + unit * pen

    def _spread(self, free: Tensor) -> None:
        """Push two free crates that overlap apart, each by half of the overlap."""
        n = self.num_crates
        for i in range(n):
            for j in range(i + 1, n):
                line = self.crates[:, j] - self.crates[:, i]
                dist = torch.linalg.vector_norm(line, dim=-1, keepdim=True)
                unit = torch.where(dist > 1e-6, line / dist.clamp(min=1e-6), torch.tensor([1.0, 0.0], device=self.device))
                both = (free[:, i] & free[:, j])[:, None]
                move = 0.5 * (2 * self.cfg.crate_radius - dist).clamp(min=0.0) * both * unit
                self.crates[:, i] = self.crates[:, i] - move
                self.crates[:, j] = self.crates[:, j] + move

    def _spread_all(self, free: Tensor) -> None:
        """Push two free crates that overlap apart, each by half of the overlap. Unlike `_spread`, each
        pair moves from the same poses, so the result does not depend on the labels of the crates."""
        line = self.crates[:, None, :, :] - self.crates[:, :, None, :]  # [E, i, j]: crate j - crate i
        dist = torch.linalg.vector_norm(line, dim=-1, keepdim=True)
        index = torch.arange(self.num_crates, device=self.device)
        # Two crates on one centre move apart along x, the lower label to -x.
        along = torch.where(index[:, None, None] < index[None, :, None], 1.0, -1.0) * torch.tensor([1.0, 0.0], device=self.device)
        unit = torch.where(dist > 1e-6, line / dist.clamp(min=1e-6), along)
        both = free[:, :, None] & free[:, None, :] & (index[:, None] != index[None, :])
        pen = (2 * self.cfg.crate_radius - dist).clamp(min=0.0) * both[..., None]
        self.crates = self.crates - 0.5 * (pen * unit).sum(dim=2)

    def _depths(self, xy: Tensor, crates: Tensor) -> tuple[Tensor, Tensor]:
        """Return the overlap of the robot disc at xy [E, 2] with each crate [E, N], and of each two
        crates [E, N, N]. A negative value is a gap."""
        r = self.cfg.crate_radius
        robot = self.body.radius + r - torch.linalg.vector_norm(crates - xy[:, None, :], dim=-1)
        pair = 2 * r - torch.linalg.vector_norm(crates[:, :, None, :] - crates[:, None, :, :], dim=-1)
        return robot, pair

    def _strict(self, before: Tensor, start: Tensor) -> None:
        """Send back each body that ends the physics step in a crate (jev/design/KIT.md section 5.9).

        `before` and `start` are the robot pose and the crates at the start of the physics step. A
        body is the robot group (the robot and a gripped crate) or one other crate. A pair is the
        robot disc and a present crate that it does not grip, or two present crates. A pair breaks
        the rule when its overlap is above STRICT_ROOM.

        Each pass sends both bodies of each pair that breaks the rule back to their start poses. Each
        pair starts the step within STRICT_ROOM: the last step held the rule, a reset keeps the points
        apart, and set_crates_on refuses a crate that would overlap. So a pair that breaks the rule
        has a body that is not back yet, and each such pass sends back one more body. There are at
        most 1 + N bodies, so after 1 + N passes no pair breaks the rule. A body at its start pose is
        out of the walls, as a body that stays is, so the walls hold too."""
        cfg = self.cfg
        n = self.num_crates
        index = torch.arange(n, device=self.device)
        holding = self.held >= 0
        gripped = (index[None, :] == self.held[:, None]) & (self.body.handle == "grip")
        robot_pairs = self.crate_on & ~gripped
        crate_pairs = self.crate_on[:, :, None] & self.crate_on[:, None, :] & (index[:, None] != index[None, :])
        back_robot = torch.zeros_like(holding)
        back = torch.zeros_like(self.crate_on)
        for _ in range(n + 1):
            robot_depth, crate_depth = self._depths(self.robot[:, :2], self.crates)
            bad_robot = robot_pairs & (robot_depth > STRICT_ROOM)
            bad_crate = (crate_pairs & (crate_depth > STRICT_ROOM)).any(dim=2)
            group = bad_robot.any(dim=1) | (gripped & bad_crate).any(dim=1)
            back_robot = back_robot | group
            back = back | bad_robot | bad_crate | (gripped & group[:, None])
            self.robot = torch.where(back_robot[:, None], before, self.robot)
            self.crates = torch.where(back[..., None], start, self.crates)
        if self.body.handle == "tow":
            # A towed crate that the rule holds back stretches the link. The rule of the walls
            # (_tow_past_walls) breaks a link that is too long. This line applies it with no walls too.
            crate = self.crates[self._rows, self.held.clamp(min=0)]
            link = torch.linalg.vector_norm(crate - self.handle_point(), dim=-1)
            broken = holding & back[self._rows, self.held.clamp(min=0)] & (link > cfg.tow_link + cfg.tow_slack)
            self.held = torch.where(broken, torch.full_like(self.held, -1), self.held)

    # ---- observation ----------------------------------------------------------------------

    def _observe(self) -> dict[str, Tensor]:
        cfg, scale = self.cfg, self.cfg.arena_half
        xy, theta = self.robot[:, :2], self.robot[:, 2]
        holding = (self.held >= 0).to(torch.float32)[:, None]
        _, _, goal = self.task.target(self)
        goal_dir = goal / torch.linalg.vector_norm(goal, dim=-1, keepdim=True).clamp(min=1e-6)
        time = (self.step_count.to(torch.float32) / cfg.horizon)[:, None]
        pillars = ((self.pillars - xy[:, None, :]) / scale).flatten(1)
        parts = [xy / scale, heading_vec(theta), holding, goal / scale, goal_dir, self.task.observe(self), time, pillars]
        if self.num_gates:
            parts.append(self.gate_closed.to(torch.float32))
        if self.num_movers:
            track = self.mover_track[..., 2:] - self.mover_track[..., :2]
            vel = self.mover_v[..., None] * track / torch.linalg.vector_norm(track, dim=-1, keepdim=True).clamp(min=1e-6)
            parts.append(torch.cat(((self.movers() - xy[:, None, :]) / scale, vel / scale), dim=-1).flatten(1))
        local = torch.cat(parts, dim=-1)[:, None, :]
        comm = torch.ones(self.num_envs, 1, 1, dtype=torch.bool, device=self.device)
        return {"local": local, "full": local, "comm": comm}

    def state(self) -> dict[str, Tensor]:
        """Return the physical state and the decoder target of jev/WORKSHOP.md section 6."""
        scale = self.cfg.arena_half
        vec_a, vec_b, _ = self.task.target(self)
        _, share = self.task.progress(self)
        decoder_target = torch.cat(
            (vec_a / scale, vec_b / scale, (self.held >= 0).to(torch.float32)[:, None], share[:, None]),
            dim=-1,
        )[:, None, :]
        # Copies: a step writes into the tensors of the world in place.
        state = {
            "robot": self.robot.clone(),
            "crates": self.crates.clone(),
            "crate_on": self.crate_on.clone(),
            "pillars": self.pillars.clone(),
            "walls": self.walls.clone(),
            "gates": self.gates.clone(),
            "gate_closed": self.gate_closed.clone(),
            "movers": self.movers(),
            "mover_touch": self.mover_touch.clone(),
            "held": self.held.clone(),
            "decoder_target": decoder_target,
        }
        state.update(self.task.extra_state(self))
        return state

    # ---- save and restore -----------------------------------------------------------------

    def snapshot(self) -> dict[str, Tensor | str]:
        """Return a copy of the state of every env, with the state of the random generator and the task name."""
        saved: dict[str, Tensor | str] = {name: getattr(self, name).clone() for name in self._SAVED}
        saved["generator"] = self._gen.get_state()
        saved["task"] = self.task.name
        return saved

    def restore(self, saved: dict[str, Tensor | str], env_ids: Tensor | None = None) -> None:
        """Write a snapshot back, for every env or for the rows of env_ids.

        A restore of every env also restores the random generator, so a scene that starts after the
        restore is the scene that started after the snapshot. A restore of some rows leaves the
        generator as it is, because the rows share it.
        """
        if "task" not in saved:
            raise ValueError(
                "The snapshot has no key 'task'. It comes from code before the task seam. The restore "
                "stopped and changed no state. Make a new snapshot with this code."
            )
        if saved["task"] != self.task.name:
            raise ValueError(
                f"The snapshot is of task {saved.get('task')!r}, this world runs {self.task.name!r}. "
                "Restore a snapshot of the same task."
            )
        expected = set(self._SAVED) | {"generator", "task"}
        missing, extra = sorted(expected - set(saved)), sorted(set(saved) - expected)
        if missing or extra:
            raise ValueError(
                f"The snapshot has missing keys {missing} and extra keys {extra}. Expected keys: {sorted(expected)}. "
                "Restore a snapshot of this world."
            )
        for name in self._SAVED:
            if saved[name].shape != getattr(self, name).shape:
                raise ValueError(
                    f"The snapshot holds {name} of shape {tuple(saved[name].shape)}, this world "
                    f"{tuple(getattr(self, name).shape)}. Restore a snapshot of the same world size."
                )
        for name in self._SAVED:
            value = saved[name].to(self.device)
            if env_ids is None:
                setattr(self, name, value.clone())
            else:
                rows = env_ids.to(self.device)
                getattr(self, name)[rows] = value[rows]
        if env_ids is None:
            self._gen.set_state(saved["generator"])
