"""Scripted controllers for the workshop world (jev/WORKSHOP.md section 7).

One routine for each handle: grip, tow, push. Each routine is a function of the present state of
the world. Only the push routine keeps a memory: one counter for each scene, which it clears at
the first step of a scene.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from qwm.workshop import WorkshopEnv, heading_vec

RELEASE_AT = 0.15  # grip: let go when the crate is this near to its bay (the bay accepts 0.35 m)
NEAR_BAY = 0.2  # push: stop when the crate is this near to its bay
TOW_RELEASE = 0.25  # tow: let go when the crate is this near to its bay
DETOUR = 1.3  # a detour point lies at this factor of the clearance from the crate in the way


def wrap(angle: Tensor) -> Tensor:
    """Return the angle in -pi to pi."""
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def unit(vec: Tensor, fallback: Tensor) -> Tensor:
    """Return vec / |vec|, or the fallback where vec is about zero."""
    length = torch.linalg.vector_norm(vec, dim=-1, keepdim=True)
    return torch.where(length > 1e-6, vec / length.clamp(min=1e-6), fallback)


class WorkshopScript:
    """Scripted policy for a WorkshopEnv. `act()` returns [E, 1, 3]."""

    def __init__(self, env: WorkshopEnv, noise: float = 0.0, seed: int = 0) -> None:
        if noise < 0:
            raise ValueError(f"noise must be 0 or more, got {noise}.")
        self.env, self.noise = env, noise
        self._gen = torch.Generator(device=env.device)
        self._gen.manual_seed(int(seed))
        self._back = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)  # push routine only

    def act(self) -> Tensor:
        routine = {"grip": self._grip, "tow": self._tow, "push": self._push}[self.env.body.handle]
        action = routine()
        if self.noise > 0:
            action = action + self.noise * torch.randn(action.shape, device=action.device, generator=self._gen)
        return action.clamp(-1.0, 1.0)[:, None, :]

    # ---- shared ---------------------------------------------------------------------------

    def _scene(self) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Return the robot position and heading, the target crate and its bay, the mask of the
        other crates [E, N], and the holding flag."""
        env = self.env
        target = env._target()
        crate = env.crates[env._rows, target]
        bay = env.bays[env._rows, target]
        others = torch.arange(env.cfg.num_crates, device=env.device)[None, :] != target[:, None]
        return env.robot[:, :2], env.robot[:, 2], crate, bay, others, env.held >= 0

    def _detour(self, xy: Tensor, way: Tensor, active: Tensor, clearance: Tensor | float) -> Tensor:
        """Return `way`, or a point that goes round the first active crate on the straight path."""
        env = self.env
        seg = way - xy
        rel = env.crates - xy[:, None, :]
        t = ((rel * seg[:, None, :]).sum(-1) / (seg * seg).sum(-1).clamp(min=1e-6)[:, None]).clamp(0.0, 1.0)
        away = xy[:, None, :] + t[..., None] * seg[:, None, :] - env.crates
        dist = torch.linalg.vector_norm(away, dim=-1)
        radius = torch.as_tensor(clearance, dtype=dist.dtype, device=env.device).expand(env.num_envs)[:, None]
        block = active & (dist < radius) & (t > 0.02) & (t < 0.98)
        first = torch.where(block, t, torch.full_like(t, math.inf)).argmin(dim=1)
        # The side of the crate on which the path passes. A path through the centre goes left.
        left = unit(torch.stack((-seg[:, 1], seg[:, 0]), dim=-1), heading_vec(torch.zeros_like(seg[:, 0])))
        side = unit(away[env._rows, first], left)
        point = env.crates[env._rows, first] + DETOUR * radius * side
        limit = env.cfg.arena_half - env.body.radius - 0.05
        return torch.where(block.any(dim=1)[:, None], point.clamp(-limit, limit), way)

    def _goto(self, xy: Tensor, theta: Tensor, way: Tensor) -> tuple[Tensor, Tensor]:
        """Forward speed and turn for a body with a heading that goes to a point."""
        line = way - xy
        dist = torch.linalg.vector_norm(line, dim=-1)
        err = wrap(torch.atan2(line[:, 1], line[:, 0]) - theta)
        # Drive in an arc: full speed when the point is ahead, no speed when it is at the side.
        forward = (dist / 0.5).clamp(max=1.0) * torch.cos(err).clamp(min=0.0) ** 2
        return forward, (2.5 * err).clamp(-1.0, 1.0)

    # ---- grip -----------------------------------------------------------------------------

    def _grip(self) -> Tensor:
        env = self.env
        body, cfg = env.body, env.cfg
        xy, theta, crate, bay, others, holding = self._scene()
        clear_free = body.radius + cfg.crate_radius + 0.2
        clear_hold = clear_free + 2 * cfg.crate_radius
        clearance = torch.where(holding, clear_hold, clear_free)
        to_bay = torch.linalg.vector_norm(crate - bay, dim=-1)
        in_range = torch.linalg.vector_norm(crate - env.handle_point(), dim=-1) <= body.catch - 0.03
        hold = torch.where(holding, to_bay >= RELEASE_AT, in_range).to(torch.float32) * 2 - 1

        if body.drive == "omni":
            # With a crate, the robot moves by the vector that brings the crate to its bay.
            way = self._detour(xy, torch.where(holding[:, None], xy + bay - crate, crate), others, clearance)
            line = way - xy
            dist = torch.linalg.vector_norm(line, dim=-1, keepdim=True)
            vel = line / dist.clamp(min=1e-6) * (dist / 0.3).clamp(max=1.0)
            return torch.cat((vel, hold[:, None]), dim=-1)

        # A body with a heading. The crate sits at the grip point, ahead of the centre.
        offset = torch.where(holding[:, None], env.hold_offset, torch.tensor([body.reach, 0.0], device=env.device))
        arm = torch.linalg.vector_norm(offset, dim=-1)
        arm_angle = torch.atan2(offset[:, 1], offset[:, 0])
        goal = torch.where(holding[:, None], bay, crate)
        way = self._detour(xy, goal, others, clearance)
        direct = (way == goal).all(dim=-1)
        line = goal - xy
        dist = torch.linalg.vector_norm(line, dim=-1)
        err = wrap(torch.atan2(line[:, 1], line[:, 0]) - arm_angle - theta)
        gate = torch.where(holding, 0.3, 0.4)
        forward = torch.where(err.abs() < gate, ((dist - arm) / 0.4).clamp(-1.0, 1.0), torch.zeros_like(dist))
        turn = (2.5 * err).clamp(-1.0, 1.0)
        far_forward, far_turn = self._goto(xy, theta, way)
        forward = torch.where(direct, forward, far_forward)
        turn = torch.where(direct, turn, far_turn)
        return torch.stack((forward, turn, hold), dim=-1)

    # ---- tow ------------------------------------------------------------------------------

    def _tow(self) -> Tensor:
        env = self.env
        body, cfg = env.body, env.cfg
        xy, theta, crate, bay, _, holding = self._scene()
        ahead = heading_vec(theta)
        to_bay = torch.linalg.vector_norm(crate - bay, dim=-1)
        in_range = torch.linalg.vector_norm(crate - env.handle_point(), dim=-1) <= body.catch - 0.05
        hold = torch.where(holding, to_bay >= TOW_RELEASE, in_range).to(torch.float32) * 2 - 1

        # Without a crate: bring the back to the crate. Turn by driving forward, then reverse.
        line = crate - xy
        dist = torch.linalg.vector_norm(line, dim=-1)
        rear_err = wrap(torch.atan2(line[:, 1], line[:, 0]) - theta - math.pi)
        backing = rear_err.abs() < 0.6
        free_forward = torch.where(backing, -((dist - 0.6) / 0.5).clamp(0.15, 1.0), torch.ones_like(dist))
        free_steer = torch.where(backing, (-2.0 * rear_err).clamp(-1.0, 1.0), torch.sign(rear_err))

        # With a crate: drive forward through the bay, to the point where the crate is on the bay.
        behind = body.reach + cfg.tow_link
        limit = cfg.arena_half - body.radius - 0.05
        point = (bay + behind * unit(bay - crate, ahead)).clamp(-limit, limit)
        line = point - xy
        err = wrap(torch.atan2(line[:, 1], line[:, 0]) - theta)
        tow_forward = (torch.linalg.vector_norm(line, dim=-1) / 0.5).clamp(0.3, 1.0)
        tow_steer = (2.0 * err).clamp(-1.0, 1.0)

        forward = torch.where(holding, tow_forward, free_forward)
        steer = torch.where(holding, tow_steer, free_steer)
        return torch.stack((forward, steer, hold), dim=-1)

    # ---- push -----------------------------------------------------------------------------

    def _push(self) -> Tensor:
        env = self.env
        body, cfg = env.body, env.cfg
        xy, theta = env.robot[:, :2], env.robot[:, 2]
        ahead = heading_vec(theta)
        touch = cfg.blade_ahead + cfg.blade_radius + cfg.crate_radius  # centre distance at contact
        # The end of the blade turns on a circle of this radius. A crate inside it gets a knock
        # when the robot turns on the spot.
        sweep = math.hypot(cfg.blade_ahead + cfg.blade_horn, cfg.blade_half) + cfg.blade_radius + cfg.crate_radius

        # A crate in the blade stays the target until it is within NEAR_BAY of its bay. The world
        # accepts a crate at 0.35 m, and a crate that stops there leaves the bay at a small knock.
        to_crate = env.crates - xy[:, None, :]
        bearing = wrap(torch.atan2(to_crate[..., 1], to_crate[..., 0]) - theta[:, None]).abs()
        in_blade = (torch.linalg.vector_norm(to_crate, dim=-1) < touch + 0.15) & (bearing < 0.5)
        gap = torch.linalg.vector_norm(env.crates - env.bays, dim=-1)
        unfinished = in_blade & (gap >= NEAR_BAY)
        target = torch.where(unfinished.any(dim=1), unfinished.to(torch.float32).argmax(dim=1), env._target())
        crate = env.crates[env._rows, target]
        bay = env.bays[env._rows, target]
        others = torch.arange(cfg.num_crates, device=env.device)[None, :] != target[:, None]

        along_bay = unit(bay - crate, ahead)
        rel = xy - crate
        along = (rel * along_bay).sum(-1)
        lateral = rel[:, 0] * along_bay[:, 1] - rel[:, 1] * along_bay[:, 0]
        bay_angle = torch.atan2(along_bay[:, 1], along_bay[:, 0])
        face_err = wrap(bay_angle - theta)
        aligned = (along < -0.5) & (lateral.abs() < 0.35) & (face_err.abs() < 0.5)

        # Push: the crate moves the way the robot faces, so face the way from the crate to its bay.
        # A sharp turn sweeps the crate off the blade, so the turn is limited. Near the bay that
        # direction changes fast, so the robot drives straight there.
        to_bay = torch.linalg.vector_norm(bay - crate, dim=-1)
        push_turn = torch.where(to_bay > 0.5, (1.5 * face_err).clamp(-0.5, 0.5), torch.zeros_like(face_err))

        # Else go to the point behind the crate, round the other crates and round the crate itself.
        point = crate - (sweep + 0.05) * along_bay
        way = self._detour(xy, point, others, sweep + 0.05)
        way = torch.where((way == point).all(dim=-1, keepdim=True), self._detour(xy, point, ~others, sweep), way)
        forward, turn = self._goto(xy, theta, way)
        at_point = torch.linalg.vector_norm(point - xy, dim=-1) < 0.15
        forward = torch.where(at_point, torch.zeros_like(forward), forward)
        turn = torch.where(at_point, (2.5 * face_err).clamp(-1.0, 1.0), turn)

        forward = torch.where(aligned, torch.ones_like(forward), forward)
        turn = torch.where(aligned, push_turn, turn)

        # After a delivery the crate sits in the blade. Reverse for three steps, so that the next
        # turn does not sweep the blade through it. This counter is the only memory of the script.
        delivered = (in_blade & (gap < NEAR_BAY)).any(dim=1)
        self._back = torch.where(env.step_count == 0, torch.zeros_like(self._back), self._back)
        self._back = torch.where(delivered & (self._back == 0), torch.full_like(self._back, 3), self._back)
        backing = self._back > 0
        forward = torch.where(backing, -torch.ones_like(forward), forward)
        turn = torch.where(backing, torch.zeros_like(turn), turn)
        self._back = (self._back - 1).clamp(min=0)
        return torch.stack((forward, turn, torch.zeros_like(forward)), dim=-1)
