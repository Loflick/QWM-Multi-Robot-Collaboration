"""Reference simulator for the gate: one robot, one box, a goal position. CPU tested.

Two forms move the box in different ways.
  pusher : it touches a face and pushes the box along the inward normal of that face.
  gripper: it latches to the box and drags it in any direction.
The box does not turn. Its angle is drawn at reset and stays fixed for the episode.

Action [E, 3] in [-1, 1]: (vx, vy, effort). Success: the box center is within pos_tol of the goal.
step() does not reset. The caller calls reset(mask) for the envs that ended.
All random draws use the generator of the env, never the global torch stream.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

FORMS = ("pusher", "gripper")


@dataclass(frozen=True)
class SimConfig:
    arena_half: float = 3.0
    box_hx: float = 0.8
    box_hy: float = 0.4
    robot_radius: float = 0.2
    contact_gap: float = 0.05     # the robot acts on the box within this gap to the surface
    dt: float = 0.1
    horizon: int = 200
    robot_speed: float = 1.5      # m/s at full command
    box_speed: float = 0.5        # m/s at full effort
    pos_tol: float = 0.3
    goal_dist_min: float = 1.0
    goal_dist_max: float = 2.5
    start_clear: float = 1.3      # robot start distance from the box center, at least
    # The box and the goal stay this far from the arena center, per axis. A pusher must fit
    # between any face and the wall: 3.0 - 1.6 = 1.4 > circumradius 0.894 + robot diameter 0.4.
    spawn_limit: float = 1.6


def to_local(p: Tensor, box: Tensor) -> Tensor:
    """World points [E, 2] -> box frame."""
    d = p - box[:, :2]
    c, s = torch.cos(box[:, 2]), torch.sin(box[:, 2])
    return torch.stack((d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c), -1)


def to_world_vec(v: Tensor, box: Tensor) -> Tensor:
    c, s = torch.cos(box[:, 2]), torch.sin(box[:, 2])
    return torch.stack((v[:, 0] * c - v[:, 1] * s, v[:, 0] * s + v[:, 1] * c), -1)


def surface(local: Tensor, hx: float, hy: float) -> tuple[Tensor, Tensor, Tensor]:
    """Nearest surface point, outward normal (box frame), and signed distance for points [E, 2]."""
    half = torch.tensor([hx, hy], device=local.device)
    q = local.abs() - half
    outside = (q > 0).any(-1)
    near_out = torch.maximum(torch.minimum(local, half), -half)
    # Inside: project to the closest face.
    use_x = (q[:, 0] > q[:, 1])
    sign = torch.where(local >= 0, 1.0, -1.0)
    near_in = torch.where(use_x[:, None], torch.stack((sign[:, 0] * hx, local[:, 1]), -1),
                          torch.stack((local[:, 0], sign[:, 1] * hy), -1))
    near = torch.where(outside[:, None], near_out, near_in)
    diff = local - near
    dist = diff.norm(dim=-1)
    n_out = diff / dist.clamp(min=1e-9)[:, None]
    n_in = torch.where(use_x[:, None], torch.stack((sign[:, 0], torch.zeros_like(dist)), -1),
                       torch.stack((torch.zeros_like(dist), sign[:, 1]), -1))
    normal = torch.where((outside & (dist > 1e-9))[:, None], n_out, n_in)
    return near, normal, torch.where(outside, dist, -dist)


class GoalSim:
    def __init__(self, num_envs: int, form: str, cfg: SimConfig = SimConfig(), seed: int = 0,
                 device: str = "cpu") -> None:
        if form not in FORMS:
            raise ValueError(f"form must be one of {FORMS}, got {form!r}.")
        if num_envs < 1:
            raise ValueError(f"num_envs must be at least 1, got {num_envs}.")
        self.n, self.form, self.cfg, self.device = num_envs, form, cfg, torch.device(device)
        self.gen = torch.Generator(device=self.device).manual_seed(int(seed))
        z = lambda *s: torch.zeros(*s, device=self.device)
        self.box, self.goal, self.robot = z(num_envs, 3), z(num_envs, 2), z(num_envs, 2)
        self.latched = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.latch_local = z(num_envs, 2)
        self.touch = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.last_action = z(num_envs, 3)
        self.t = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.box_limit = cfg.arena_half - math.hypot(cfg.box_hx, cfg.box_hy)
        need = math.hypot(cfg.box_hx, cfg.box_hy) + 2 * cfg.robot_radius
        if cfg.arena_half - cfg.spawn_limit < need:
            raise ValueError(f"spawn_limit {cfg.spawn_limit} leaves no room for a robot behind the box; "
                             f"it must be at most {cfg.arena_half - need:.3f}.")
        self.robot_limit = cfg.arena_half - cfg.robot_radius
        self.reset()

    def _rand(self, *shape: int) -> Tensor:
        return torch.rand(*shape, generator=self.gen, device=self.device)

    def reset(self, mask: Tensor | None = None) -> None:
        cfg, n = self.cfg, self.n
        mask = torch.ones(n, dtype=torch.bool, device=self.device) if mask is None else mask
        box = torch.cat(((self._rand(n, 2) * 2 - 1) * cfg.spawn_limit, (self._rand(n, 1) * 2 - 1) * math.pi), -1)
        goal = torch.zeros(n, 2, device=self.device)
        todo = torch.ones(n, dtype=torch.bool, device=self.device)
        for _ in range(64):  # a goal at the drawn distance that lies inside the limit
            ang = self._rand(n) * 2 * math.pi
            dist = cfg.goal_dist_min + self._rand(n) * (cfg.goal_dist_max - cfg.goal_dist_min)
            cand = box[:, :2] + torch.stack((torch.cos(ang), torch.sin(ang)), -1) * dist[:, None]
            ok = (cand.abs() <= cfg.spawn_limit).all(-1) & todo
            goal[ok], todo = cand[ok], todo & ~ok
        if todo.any():
            raise RuntimeError("reset found no goal inside the arena in 64 draws; check SimConfig.")
        robot = torch.zeros(n, 2, device=self.device)
        todo = torch.ones(n, dtype=torch.bool, device=self.device)
        for _ in range(64):
            cand = (self._rand(n, 2) * 2 - 1) * self.robot_limit
            ok = ((cand - box[:, :2]).norm(dim=-1) >= cfg.start_clear) & todo
            robot[ok], todo = cand[ok], todo & ~ok
        if todo.any():
            raise RuntimeError("reset found no free robot start in 64 draws; check SimConfig.")
        m2, m3 = mask[:, None], mask[:, None]
        self.box = torch.where(m3, box, self.box)
        self.goal = torch.where(m2, goal, self.goal)
        self.robot = torch.where(m2, robot, self.robot)
        self.latched = self.latched & ~mask
        self.touch = self.touch & ~mask
        self.last_action = torch.where(m3, torch.zeros_like(self.last_action), self.last_action)
        self.t = torch.where(mask, torch.zeros_like(self.t), self.t)

    def step(self, action: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Advance one step. Returns reward [E], terminated [E], truncated [E]."""
        cfg = self.cfg
        if action.shape != (self.n, 3):
            raise ValueError(f"action must have shape {(self.n, 3)}, got {tuple(action.shape)}.")
        if not torch.isfinite(action).all():
            raise ValueError("action holds a value that is not finite.")
        a = action.to(self.device, torch.float32).clamp(-1.0, 1.0)
        cmd, effort = a[:, :2], a[:, 2]
        reach = cfg.robot_radius + cfg.contact_gap

        local = to_local(self.robot, self.box)
        near, normal, sdist = surface(local, cfg.box_hx, cfg.box_hy)
        touching = sdist <= reach
        if self.form == "gripper":
            fresh = touching & (effort > 0) & ~self.latched
            self.latch_local = torch.where(fresh[:, None], near + normal * cfg.robot_radius, self.latch_local)
            self.latched = (self.latched | fresh) & (effort > 0)
            pull = cmd / cmd.norm(dim=-1).clamp(min=1.0)[:, None]
            box_vel = pull * cfg.box_speed * self.latched[:, None]
        else:
            push = (touching & (effort > 0)).float() * effort.clamp(min=0.0)
            box_vel = -to_world_vec(normal, self.box) * (cfg.box_speed * push)[:, None]

        new_xy = (self.box[:, :2] + box_vel * cfg.dt).clamp(-self.box_limit, self.box_limit)
        self.box = torch.cat((new_xy, self.box[:, 2:]), -1)

        robot = (self.robot + cmd * cfg.robot_speed * cfg.dt).clamp(-self.robot_limit, self.robot_limit)
        local = to_local(robot, self.box)
        near, normal, sdist = surface(local, cfg.box_hx, cfg.box_hy)
        inside = sdist < cfg.robot_radius  # keep the disc out of the box
        fixed = self.box[:, :2] + to_world_vec(near + normal * cfg.robot_radius, self.box)
        robot = torch.where(inside[:, None], fixed, robot)
        if self.form == "gripper":
            ride = self.box[:, :2] + to_world_vec(self.latch_local, self.box)
            robot = torch.where(self.latched[:, None], ride, robot)
        self.robot = robot.clamp(-self.robot_limit, self.robot_limit)
        self.touch = to_touch(self, reach)
        self.last_action = a
        self.t = self.t + 1

        terminated = (self.box[:, :2] - self.goal).norm(dim=-1) < cfg.pos_tol
        truncated = (self.t >= cfg.horizon) & ~terminated
        return terminated.float(), terminated, truncated

    def proprio(self) -> Tensor:
        """[E, 7]: position / arena_half (2), touch flag, latched flag, last action (3)."""
        return torch.cat((self.robot / self.cfg.arena_half, self.touch[:, None].float(),
                          self.latched[:, None].float(), self.last_action), -1)


def to_touch(sim: GoalSim, reach: float) -> Tensor:
    _, _, sdist = surface(to_local(sim.robot, sim.box), sim.cfg.box_hx, sim.cfg.box_hy)
    return sdist <= reach + 1e-6


class Scripted:
    """Scripted controller from the true state. It fills the offline buffer."""

    RING = 1.15       # orbit radius around the box center; above circumradius + robot radius
    AXIS_DONE = 0.08  # leave an axis when the goal offset along it is below this value

    def __init__(self, sim: GoalSim, noise: float = 0.0, seed: int = 0) -> None:
        self.sim, self.noise = sim, float(noise)
        self.gen = torch.Generator(device=sim.device).manual_seed(int(seed))
        self.use_x = torch.zeros(sim.n, dtype=torch.bool, device=sim.device)
        self.fresh = torch.ones(sim.n, dtype=torch.bool, device=sim.device)

    def reset(self, mask: Tensor) -> None:
        self.fresh = self.fresh | mask

    def act(self) -> Tensor:
        sim, cfg = self.sim, self.sim.cfg
        d = to_local(sim.goal, sim.box)  # goal offset in the box frame
        if sim.form == "gripper":
            local = to_local(sim.robot, sim.box)
            _, _, sdist = surface(local, cfg.box_hx, cfg.box_hy)
            go = sim.box[:, :2] - sim.robot
            approach = go / go.norm(dim=-1).clamp(min=1e-6)[:, None]
            to_goal = sim.goal - sim.box[:, :2]
            dist = to_goal.norm(dim=-1)
            drag = to_goal / dist.clamp(min=1e-6)[:, None] * (dist / 0.1).clamp(max=1.0)[:, None]
            cmd = torch.where(sim.latched[:, None], drag, approach)
            effort = torch.ones(sim.n, device=sim.device)
        else:
            # Push along one box axis at a time. Hold the axis until its offset is small.
            dominant = d[:, 0].abs() >= d[:, 1].abs()
            cur = torch.where(self.use_x, d[:, 0].abs(), d[:, 1].abs())
            switch = self.fresh | (cur < self.AXIS_DONE)
            self.use_x = torch.where(switch, dominant, self.use_x)
            self.fresh = torch.zeros_like(self.fresh)
            comp = torch.where(self.use_x, d[:, 0], d[:, 1])
            side = -torch.where(comp >= 0, 1.0, -1.0)  # stand on the face opposite to the motion
            zero = torch.zeros(sim.n, device=sim.device)
            n_out = torch.where(self.use_x[:, None], torch.stack((side, zero), -1), torch.stack((zero, side), -1))
            half = torch.where(self.use_x, cfg.box_hx, cfg.box_hy)
            target = n_out * (half + cfg.robot_radius)[:, None]
            local = to_local(sim.robot, sim.box)
            clear = ((local - n_out * half[:, None]) * n_out).sum(-1) >= 0.0
            r = local.norm(dim=-1).clamp(min=1e-6)
            unit = local / r[:, None]
            cross = unit[:, 0] * n_out[:, 1] - unit[:, 1] * n_out[:, 0]
            step = torch.atan2(cross, (unit * n_out).sum(-1)).clamp(-0.9, 0.9)
            c, s = torch.cos(step), torch.sin(step)
            orbit = torch.stack((unit[:, 0] * c - unit[:, 1] * s, unit[:, 0] * s + unit[:, 1] * c), -1) * self.RING
            goto = torch.where(clear[:, None], target, orbit)
            err = to_world_vec(goto - local, sim.box)
            cmd = (err * 5.0).clamp(-1.0, 1.0)
            lateral = ((local - target) * (1.0 - n_out.abs())).abs().sum(-1)
            _, _, sdist = surface(local, cfg.box_hx, cfg.box_hy)
            ready = clear & (lateral < 0.15) & (sdist <= cfg.robot_radius + cfg.contact_gap)
            effort = torch.where(ready & (comp.abs() >= self.AXIS_DONE / 2), 1.0, -1.0)
        action = torch.cat((cmd, effort[:, None]), -1)
        if self.noise > 0.0:
            action = action + torch.randn(action.shape, generator=self.gen, device=sim.device) * self.noise
        return action.clamp(-1.0, 1.0)


def scripted_success(form: str, num_envs: int = 256, seed: int = 0, noise: float = 0.0) -> dict:
    sim = GoalSim(num_envs, form, seed=seed)
    ctrl = Scripted(sim, noise=noise, seed=seed)
    done = torch.zeros(num_envs, dtype=torch.bool)
    ok = torch.zeros(num_envs, dtype=torch.bool)
    length = torch.zeros(num_envs)
    for t in range(sim.cfg.horizon):
        _, term, trunc = sim.step(ctrl.act())
        end = (term | trunc) & ~done
        ok |= term & ~done
        length = torch.where(end, torch.full_like(length, t + 1.0), length)
        done |= term | trunc
        if done.all():
            break
    return {"form": form, "noise": noise, "success": ok.float().mean().item(),
            "mean_length": length[ok].mean().item() if ok.any() else None}


if __name__ == "__main__":
    for form in FORMS:
        for noise in (0.0, 0.2):
            print(scripted_success(form, noise=noise))
