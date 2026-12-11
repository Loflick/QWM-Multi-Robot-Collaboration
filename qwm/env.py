"""Batched 2D cooperative transport environment.

The world, the actions, the payload dynamics, and the observation layout follow docs/design.md
section 3. Every state tensor carries a leading env dimension E and lives on one device. The step
function runs one batched update with no python loop over envs or robots.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor

TYPE_PUSHER = 0
TYPE_GRIPPER = 1
TYPE_SCOUT = 2
NUM_TYPES = 3

LOCAL_DIM = 16
OBST_DIM = 6  # nearest wall and patch
OBST_FULL = 5  # per obstacle, full obs
MOVER_NEAR = 2  # movers in the local observation
MOVER_DIM = 3 * MOVER_NEAR  # for each: the vector to the mover and a seen flag
MOVER_FULL = 5  # per mover, full obs: position, velocity, radius
RECORD_DIM = 3 + 3 * MOVER_NEAR  # the object record: 2 velocity columns and 1 spread for the payload and each near mover
FAR = 100.0  # parks unused obstacles

DEFAULT_TEAM: tuple[int, ...] = (
    TYPE_PUSHER,
    TYPE_PUSHER,
    TYPE_PUSHER,
    TYPE_GRIPPER,
    TYPE_GRIPPER,
    TYPE_SCOUT,
)


def full_dim(num_robots: int) -> int:
    """Return the width of the centralized observation for a team of this size."""
    return LOCAL_DIM + 4 + 3 * num_robots


@dataclass(frozen=True)
class EnvConfig:
    """Every physical constant of the task. The defaults are the values in docs/design.md."""

    arena_half: float = 5.0
    payload_hx: float = 0.8
    payload_hy: float = 0.4
    robot_radius: float = 0.2
    dt: float = 0.1
    horizon: int = 150
    v_max: float = 1.5
    # Measured from the robot center. The disc edge is then within 0.25 m of the boundary.
    contact_dist: float = 0.45
    push_force: float = 1.0
    grip_force: float = 0.3
    friction_f0: float = 3.5
    friction_df: float = 1.0
    friction_fmin: float = 0.5
    torque_frac: float = 0.5
    drag_lin: float = 2.0
    drag_ang: float = 2.0
    pos_tol: float = 0.3
    ang_tol: float = 0.2
    comm_range: float = 6.0
    sense_range: tuple[float, float, float] = (3.0, 3.0, 15.0)
    goal_dist_min: float = 1.5
    goal_dist_max: float = 3.0
    goal_angle_max: float = math.pi / 4
    start_clear: float = 1.0
    spawn_margin: float = 1.0
    # "quasistatic": velocity follows the excess force at once (the original task).
    # "momentum": the payload carries velocity; force accelerates it and Coulomb friction with the
    # same thresholds decelerates it. Mass and inertia below apply to the momentum model only.
    dynamics: str = "quasistatic"
    payload_mass: float = 2.0
    # Obstacles, docs/obstacles.md. Zero counts give the original task.
    num_walls: int = 0
    num_rough: int = 0
    wall_half: tuple[float, float] = (0.8, 0.15)  # turned 90 degrees at random
    rough_half: float = 0.8
    rough_mult: float = 1.5  # friction factor on a patch
    obstacle_clear: float = 0.5  # wall gap to start and goal
    obstacle_on_path: float = 0.7  # share placed on the path
    obstacle_sense: bool = True  # adds OBST_DIM features
    # Movers, jev/e0/MOVERS.md: discs with a constant velocity that the team does not cause. Zero
    # movers give the original task. A mover does not interact with a wall, a patch, or a mover.
    num_movers: int = 0
    mover_radius: float = 0.3
    mover_speed: tuple[float, float] = (0.3, 0.6)  # m/s, low and high; the fast set is (0.9, 1.5)
    mover_turn: float = 0.01  # chance in each step of a new random direction
    mover_sense: bool = True  # adds MOVER_DIM features
    # Sensing range for movers by robot type. 0 means the sense_range of the type.
    mover_range: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # Steps for which a robot cannot act after a mover hits it. 0 means that a mover only blocks.
    mover_stun: int = 0
    # The object record of jev/e0/ORACLE.md: the exact relative velocity of the payload and of the near movers.
    object_record: bool = False


def wrap_angle(angle: Tensor) -> Tensor:
    """Return the angle folded into [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _sign_nz(x: Tensor) -> Tensor:
    """Return +1 or -1. Plain sign returns 0 at the origin and that breaks a face choice."""
    return x.ge(0).to(x.dtype) * 2.0 - 1.0


def to_local(points: Tensor, pose: Tensor) -> Tensor:
    """Transform world points [E, N, 2] into the payload frame given the pose [E, 3]."""
    cos = torch.cos(pose[:, 2]).unsqueeze(-1)
    sin = torch.sin(pose[:, 2]).unsqueeze(-1)
    rel = points - pose[:, None, :2]
    return torch.stack(
        (rel[..., 0] * cos + rel[..., 1] * sin, -rel[..., 0] * sin + rel[..., 1] * cos), dim=-1
    )


def to_world_vec(vecs: Tensor, pose: Tensor) -> Tensor:
    """Rotate vectors [E, N, 2] from the payload frame into the world frame."""
    cos = torch.cos(pose[:, 2]).unsqueeze(-1)
    sin = torch.sin(pose[:, 2]).unsqueeze(-1)
    return torch.stack(
        (vecs[..., 0] * cos - vecs[..., 1] * sin, vecs[..., 0] * sin + vecs[..., 1] * cos), dim=-1
    )


class Contact(NamedTuple):
    """The result of one closest point query against the payload rectangle."""

    sdist: Tensor
    point: Tensor
    normal: Tensor
    local: Tensor


def rect_contact(points: Tensor, pose: Tensor, hx: float, hy: float) -> Contact:
    """Return the signed distance, the closest boundary point, and the outward normal.

    The query runs in the payload frame because a clamp to the half extents gives the closest point
    there. A point inside the rectangle leaves along the axis of least penetration, which keeps the
    normal continuous for the projection in step. The signed distance is negative inside.
    """
    local = to_local(points, pose)
    lx, ly = local[..., 0], local[..., 1]
    qx, qy = lx.clamp(-hx, hx), ly.clamp(-hy, hy)
    dx, dy = lx - qx, ly - qy
    dist = torch.sqrt(dx * dx + dy * dy)

    inside = (lx.abs() <= hx) & (ly.abs() <= hy)
    pen_x, pen_y = hx - lx.abs(), hy - ly.abs()
    use_x = pen_x <= pen_y
    sx, sy = _sign_nz(lx), _sign_nz(ly)
    zero = torch.zeros_like(lx)

    safe = dist.clamp(min=1e-9)
    close_x = torch.where(inside, torch.where(use_x, sx * hx, lx), qx)
    close_y = torch.where(inside, torch.where(use_x, ly, sy * hy), qy)
    norm_x = torch.where(inside, torch.where(use_x, sx, zero), dx / safe)
    norm_y = torch.where(inside, torch.where(use_x, zero, sy), dy / safe)
    sdist = torch.where(inside, -torch.where(use_x, pen_x, pen_y), dist)

    close_local = torch.stack((close_x, close_y), dim=-1)
    normal_local = torch.stack((norm_x, norm_y), dim=-1)
    point = pose[:, None, :2] + to_world_vec(close_local, pose)
    return Contact(sdist, point, to_world_vec(normal_local, pose), close_local)


def segment_hits_box(p0: Tensor, p1: Tensor, hx: float, hy: float) -> Tensor:
    """Return true where the segment p0 to p1 crosses the axis aligned box.

    Both endpoints are already in the payload frame. The test is the slab test. It requires a
    crossing of positive length so that a gripper that sits on the boundary does not occlude
    itself.
    """
    delta = p1 - p0
    neg_inf = torch.full_like(delta[..., 0], -math.inf)
    pos_inf = torch.full_like(delta[..., 0], math.inf)
    lo, hi = neg_inf, pos_inf
    for axis, half in ((0, hx), (1, hy)):
        d_axis, o_axis = delta[..., axis], p0[..., axis]
        parallel = d_axis.abs() < 1e-9
        safe = torch.where(parallel, torch.ones_like(d_axis), d_axis)
        t1, t2 = (-half - o_axis) / safe, (half - o_axis) / safe
        near, far = torch.minimum(t1, t2), torch.maximum(t1, t2)
        within = o_axis.abs() <= half
        near = torch.where(parallel, torch.where(within, neg_inf, pos_inf), near)
        far = torch.where(parallel, torch.where(within, pos_inf, neg_inf), far)
        lo, hi = torch.maximum(lo, near), torch.minimum(hi, far)
    return (hi.clamp(max=1.0) - lo.clamp(min=0.0)) > 1e-4


def payload_hits_boxes(
    pose: Tensor, hx: float, hy: float, center: Tensor, half: Tensor, margin: float = 0.0
) -> Tensor:
    """Return [E, M] true where the payload overlaps a box.

    The payload is a box turned by pose[:, 2]; each obstacle is axis aligned. Separating axis
    test on the four face normals. `margin` grows the obstacle.
    """
    d = center - pose[:, None, :2]
    c = torch.cos(pose[:, 2])[:, None].abs()
    s = torch.sin(pose[:, 2])[:, None].abs()
    cr, sr = torch.cos(pose[:, 2])[:, None], torch.sin(pose[:, 2])[:, None]
    bx, by = half[..., 0] + margin, half[..., 1] + margin
    world_x = d[..., 0].abs() < hx * c + hy * s + bx
    world_y = d[..., 1].abs() < hx * s + hy * c + by
    du = (d[..., 0] * cr + d[..., 1] * sr).abs()
    dv = (-d[..., 0] * sr + d[..., 1] * cr).abs()
    own_x = du < hx + bx * c + by * s
    own_y = dv < hy + bx * s + by * c
    return world_x & world_y & own_x & own_y


def push_out_of_boxes(pos: Tensor, center: Tensor, half: Tensor, active: Tensor, radius: float) -> Tensor:
    """Move discs [E, K, 2] out of axis aligned boxes [E, M, 2]."""
    for m in range(center.shape[1]):
        c, h = center[:, m, None, :], half[:, m, None, :]
        q = torch.maximum(torch.minimum(pos, c + h), c - h)
        gap = pos - q
        dist = torch.linalg.vector_norm(gap, dim=-1, keepdim=True)
        radial = q + gap / dist.clamp(min=1e-9) * radius
        # Inside: leave by the shallow side.
        rel = pos - c
        pen = h - rel.abs()
        use_x = (pen[..., 0] <= pen[..., 1]).unsqueeze(-1)
        exit_x = torch.stack((c[..., 0] + _sign_nz(rel[..., 0]) * (h[..., 0] + radius), pos[..., 1]), -1)
        exit_y = torch.stack((pos[..., 0], c[..., 1] + _sign_nz(rel[..., 1]) * (h[..., 1] + radius)), -1)
        inside = dist < 1e-9
        fixed = torch.where(inside, torch.where(use_x, exit_x, exit_y), radial)
        hit = (dist < radius) & active[:, m, None, None]
        pos = torch.where(hit, fixed, pos)
    return pos


def segment_hits_boxes(p0: Tensor, p1: Tensor, center: Tensor, half: Tensor, active: Tensor) -> Tensor:
    """Return true where segments p0 to p1 cross any active box.

    p0 and p1 are [E, ..., 2]; boxes are [E, M, 2].
    """
    extra = p0.dim() - 2
    blocked = torch.zeros(p0.shape[:-1], dtype=torch.bool, device=p0.device)
    for m in range(center.shape[1]):
        shape = (center.shape[0],) + (1,) * extra
        c = center[:, m].view(*shape, 2)
        hx = half[:, m, 0].view(shape)
        hy = half[:, m, 1].view(shape)
        hit = segment_hits_box(p0 - c, p1 - c, hx, hy)
        blocked = blocked | (hit & active[:, m].view(shape))
    return blocked


def push_out_of_discs(pos: Tensor, center: Tensor, reach: Tensor) -> Tensor:
    """Move points [E, K, 2] out of discs [E, M, 2] to the distance reach [E, M] from each center."""
    for m in range(center.shape[1]):
        c, r = center[:, m, None, :], reach[:, m, None, None]
        gap = pos - c
        dist = torch.linalg.vector_norm(gap, dim=-1, keepdim=True)
        # A point on the center has no direction. It leaves along +x.
        away = torch.zeros_like(gap)
        away[..., 0] = 1.0
        unit = torch.where(dist > 1e-9, gap / dist.clamp(min=1e-9), away)
        pos = torch.where(dist < r, c + unit * r, pos)
    return pos


def segment_hits_discs(
    p0: Tensor, p1: Tensor, center: Tensor, radius: Tensor, skip: Tensor | None = None
) -> Tensor:
    """Return true where segments p0 to p1 pass through any disc.

    p0 and p1 are [E, ..., 2]; discs are [E, M, 2] with radius [E, M]. `skip` [E, ..., M] marks the
    discs that a segment ignores, for example the disc at its own end.
    """
    extra = p0.dim() - 2
    blocked = torch.zeros(p0.shape[:-1], dtype=torch.bool, device=p0.device)
    delta = p1 - p0
    length2 = (delta * delta).sum(-1).clamp(min=1e-12)
    for m in range(center.shape[1]):
        shape = (center.shape[0],) + (1,) * extra
        c = center[:, m].view(*shape, 2)
        along = (((c - p0) * delta).sum(-1) / length2).clamp(0.0, 1.0)
        nearest = p0 + delta * along[..., None]
        hit = torch.linalg.vector_norm(c - nearest, dim=-1) < radius[:, m].view(shape) - 1e-6
        if skip is not None:
            hit = hit & ~skip[..., m]
        blocked = blocked | hit
    return blocked


class TransportEnv:
    """A batch of transport episodes. See docs/design.md section 3.6 for the API."""

    def __init__(
        self,
        num_envs: int,
        team: tuple[int, ...] = DEFAULT_TEAM,
        device: str | torch.device = "cuda",
        cfg: EnvConfig = EnvConfig(),
        seed: int = 0,
    ) -> None:
        if num_envs < 1:
            raise ValueError(f"num_envs must be at least 1, got {num_envs}.")
        if len(team) < 1:
            raise ValueError("team must hold at least one robot type.")
        for entry in team:
            if entry not in (TYPE_PUSHER, TYPE_GRIPPER, TYPE_SCOUT):
                raise ValueError(f"team holds the unknown robot type {entry}.")
        device = torch.device(device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("device 'cuda' is not available. Pass device='cpu' instead.")

        self.num_envs = num_envs
        self.team = tuple(team)
        self.num_robots = len(team)
        self.device = device
        self.cfg = cfg

        self.types = torch.tensor(self.team, dtype=torch.long, device=device)
        self.type_onehot = torch.nn.functional.one_hot(self.types, NUM_TYPES).float()
        self.sense_range = torch.tensor(cfg.sense_range, device=device)[self.types]
        self.is_pusher = self.types == TYPE_PUSHER
        self.is_gripper = self.types == TYPE_GRIPPER
        self.rank = _type_rank(self.types)

        # The payload stays fully inside the arena, so its center stops one circumradius early.
        self.payload_radius = math.hypot(cfg.payload_hx, cfg.payload_hy)
        self.center_limit = cfg.arena_half - self.payload_radius
        self.robot_limit = cfg.arena_half - cfg.robot_radius
        self.spawn_limit = cfg.arena_half - cfg.spawn_margin

        shape = (num_envs, self.num_robots)
        self.payload = torch.zeros(num_envs, 3, device=device)
        self.goal = torch.zeros(num_envs, 3, device=device)
        self.robot_pos = torch.zeros(*shape, 2, device=device)
        self.latched = torch.zeros(*shape, dtype=torch.bool, device=device)
        self.latch_local = torch.zeros(*shape, 2, device=device)
        self.step_count = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.payload_vel = torch.zeros(num_envs, 3, device=device)  # momentum model only

        # Walls first, then rough patches.
        self.num_walls, self.num_rough = cfg.num_walls, cfg.num_rough
        self.num_obstacles = cfg.num_walls + cfg.num_rough
        m = self.num_obstacles
        self.obst_center = torch.full((num_envs, m, 2), FAR, device=device)
        self.obst_half = torch.zeros(num_envs, m, 2, device=device)
        self.obst_active = torch.zeros(num_envs, m, dtype=torch.bool, device=device)
        self.sense_obstacles = cfg.obstacle_sense and m > 0

        self.num_movers = k = cfg.num_movers
        if k < 0:
            raise ValueError(f"num_movers must not be negative, got {k}.")
        if k:
            low, high = cfg.mover_speed
            if not 0.0 <= low <= high:
                raise ValueError(f"mover_speed must be (low, high) with 0 <= low <= high, got {cfg.mover_speed}.")
            if cfg.mover_radius <= 0.0:
                raise ValueError(f"mover_radius must be above 0, got {cfg.mover_radius}.")
            if not 0.0 <= cfg.mover_turn <= 1.0:
                raise ValueError(f"mover_turn is a probability, got {cfg.mover_turn}.")
            if cfg.mover_stun < 0:
                raise ValueError(f"mover_stun must not be negative, got {cfg.mover_stun}.")
            if len(cfg.mover_range) != NUM_TYPES:
                raise ValueError(f"mover_range needs one value for each robot type, got {cfg.mover_range}.")
        self.mover_pos = torch.full((num_envs, k, 2), FAR, device=device)
        self.mover_vel = torch.zeros(num_envs, k, 2, device=device)
        self.mover_radius = torch.full((num_envs, k), cfg.mover_radius, device=device)
        own_range = torch.tensor(cfg.mover_range, device=device)[self.types]
        self.mover_range = torch.where(own_range > 0.0, own_range, self.sense_range)
        self.sense_movers = cfg.mover_sense and k > 0
        self.stun = torch.zeros(*shape, dtype=torch.long, device=device)
        self.mover_hit = torch.zeros(*shape, dtype=torch.bool, device=device)
        self.payload_hit = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.payload_driven = torch.zeros(num_envs, dtype=torch.bool, device=device)
        if cfg.object_record and k and not cfg.mover_sense:
            raise ValueError("object_record needs mover_sense, because the record follows the order of the mover columns.")
        self.object_record = cfg.object_record
        # The velocities of the last step, for the object record.
        self.robot_vel = torch.zeros(*shape, 2, device=device)
        self.payload_step_vel = torch.zeros(num_envs, 2, device=device)

        self.local_dim = (
            LOCAL_DIM + (OBST_DIM if self.sense_obstacles else 0) + (MOVER_DIM if self.sense_movers else 0)
        )
        # The first column of each block, or -1. The message record of the learner reads them.
        self.mover_col = self.local_dim - MOVER_DIM if self.sense_movers else -1
        self.record_col = self.local_dim if self.object_record else -1
        self.local_dim += RECORD_DIM if self.object_record else 0
        self.full_dim = (
            full_dim(len(team)) + (self.local_dim - LOCAL_DIM)
            + (OBST_FULL * m if self.sense_obstacles else 0) + (MOVER_FULL * k if self.sense_movers else 0)
        )

        self._gen = torch.Generator(device=device)
        self.seed(seed)
        self.reset()

    def seed(self, seed: int) -> None:
        """Reseed the sampler so a run replicates."""
        self._gen.manual_seed(int(seed))

    def _rand(self, *shape: int) -> Tensor:
        return torch.rand(*shape, generator=self._gen, device=self.device)

    def reset(self, env_ids: Tensor | None = None) -> dict[str, Tensor]:
        """Reset the named envs, or every env, and return the observation for every env."""
        if env_ids is None:
            mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        else:
            if env_ids.dtype not in (torch.long, torch.int32):
                raise ValueError(f"env_ids must hold integers, got dtype {env_ids.dtype}.")
            env_ids = env_ids.to(self.device, torch.long)
            if env_ids.numel() and (env_ids.min() < 0 or env_ids.max() >= self.num_envs):
                raise ValueError(f"env_ids must lie in [0, {self.num_envs}).")
            mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            mask[env_ids] = True
        self._reset_masked(mask)
        return self._observe()

    def _reset_masked(self, mask: Tensor) -> None:
        """Sample a fresh episode for every env and keep it where the mask is true.

        The sampler runs on the whole batch instead of on an index list. That keeps the auto reset
        in step free of a device to host copy, and the cost of the extra samples is small.
        """
        cfg = self.cfg
        limit = self.spawn_limit
        num = self.num_envs

        angle = (self._rand(num) * 2.0 - 1.0) * math.pi
        direction = self._rand(num) * 2.0 * math.pi
        span = cfg.goal_dist_max - cfg.goal_dist_min
        reach = cfg.goal_dist_min + self._rand(num) * span
        offset = torch.stack((torch.cos(direction), torch.sin(direction)), dim=-1) * reach[:, None]

        # The payload center is drawn from the band that keeps both it and the goal in the arena.
        low = torch.clamp(-limit - offset, min=-limit)
        high = torch.clamp(limit - offset, max=limit)
        center = low + self._rand(num, 2) * (high - low)

        payload = torch.cat((center, angle[:, None]), dim=-1)
        goal_angle = wrap_angle(angle + (self._rand(num) * 2.0 - 1.0) * cfg.goal_angle_max)
        goal = torch.cat((center + offset, goal_angle[:, None]), dim=-1)

        pos = (self._rand(num, self.num_robots, 2) * 2.0 - 1.0) * self.robot_limit
        for _ in range(8):
            clear = rect_contact(pos, payload, cfg.payload_hx, cfg.payload_hy).sdist
            retry = (clear < cfg.start_clear).unsqueeze(-1)
            fresh = (self._rand(num, self.num_robots, 2) * 2.0 - 1.0) * self.robot_limit
            pos = torch.where(retry, fresh, pos)

        # The loop leaves the last draw unmeasured. This step puts any robot that is still too
        # close onto a ring around the payload, so the clearance rule holds for every reset.
        clear = rect_contact(pos, payload, cfg.payload_hx, cfg.payload_hy).sdist
        offset = pos - payload[:, None, :2]
        span = torch.linalg.vector_norm(offset, dim=-1, keepdim=True).clamp(min=1e-6)
        ring = payload[:, None, :2] + offset / span * (self.payload_radius + cfg.start_clear)
        pos = torch.where((clear < cfg.start_clear).unsqueeze(-1), ring, pos)
        pos = pos.clamp(-self.robot_limit, self.robot_limit)

        # Drawn last, so zero obstacles keep the old random stream.
        if self.num_obstacles:
            center, half, active = self._sample_obstacles(payload, goal)
            walls = slice(0, self.num_walls)
            pos = push_out_of_boxes(pos, center[:, walls], half[:, walls], active[:, walls], cfg.robot_radius)
            pos = pos.clamp(-self.robot_limit, self.robot_limit)
            self.obst_center = torch.where(mask[:, None, None], center, self.obst_center)
            self.obst_half = torch.where(mask[:, None, None], half, self.obst_half)
            self.obst_active = torch.where(mask[:, None], active, self.obst_active)

        # Drawn after the obstacles, so zero movers keep the old random stream.
        if self.num_movers:
            mover_pos, mover_vel = self._sample_movers(payload, pos)
            self.mover_pos = torch.where(mask[:, None, None], mover_pos, self.mover_pos)
            self.mover_vel = torch.where(mask[:, None, None], mover_vel, self.mover_vel)

        keep = mask[:, None]
        self.payload = torch.where(keep, payload, self.payload)
        self.goal = torch.where(keep, goal, self.goal)
        self.robot_pos = torch.where(keep[:, :, None], pos, self.robot_pos)
        self.latched = self.latched & ~keep
        self.latch_local = torch.where(keep[:, :, None], torch.zeros_like(pos), self.latch_local)
        self.step_count = torch.where(mask, torch.zeros_like(self.step_count), self.step_count)
        self.stun = torch.where(keep, torch.zeros_like(self.stun), self.stun)
        self.payload_vel = torch.where(mask[:, None], torch.zeros_like(self.payload_vel), self.payload_vel)
        self.robot_vel = torch.where(keep[:, :, None], torch.zeros_like(self.robot_vel), self.robot_vel)
        self.payload_step_vel = torch.where(keep, torch.zeros_like(self.payload_step_vel), self.payload_step_vel)

    def _sample_obstacles(self, payload: Tensor, goal: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Draw boxes for every env. See docs/obstacles.md section 2.

        A wall must keep obstacle_clear from the payload at start and at goal, so every episode
        stays solvable. A wall that finds no spot in 16 tries is parked and inactive.
        """
        cfg, num, m, nw = self.cfg, self.num_envs, self.num_obstacles, self.num_walls
        dev = self.device
        wall = torch.tensor(cfg.wall_half, device=dev)
        turn = self._rand(num, m) < 0.5
        wall_half = torch.where(turn[..., None], wall.flip(0), wall)
        rough_half = torch.full((num, m, 2), cfg.rough_half, device=dev)
        is_wall = (torch.arange(m, device=dev) < nw)[None, :, None]
        half = torch.where(is_wall, wall_half, rough_half)

        path = goal[:, None, :2] - payload[:, None, :2]
        normal = torch.stack((-path[..., 1], path[..., 0]), -1)
        normal = normal / torch.linalg.vector_norm(normal, dim=-1, keepdim=True).clamp(min=1e-9)
        bound = cfg.arena_half - half
        center = torch.full((num, m, 2), FAR, device=dev)
        found = torch.zeros(num, m, dtype=torch.bool, device=dev)
        for _ in range(16):
            along = payload[:, None, :2] + path * (0.2 + 0.6 * self._rand(num, m, 1))
            along = along + normal * (self._rand(num, m, 1) * 2.0 - 1.0) * 0.6
            anywhere = (self._rand(num, m, 2) * 2.0 - 1.0) * bound
            on_path = self._rand(num, m, 1) < cfg.obstacle_on_path
            pick = torch.maximum(torch.minimum(torch.where(on_path, along, anywhere), bound), -bound)
            clear = ~(
                payload_hits_boxes(payload, cfg.payload_hx, cfg.payload_hy, pick, half, cfg.obstacle_clear)
                | payload_hits_boxes(goal, cfg.payload_hx, cfg.payload_hy, pick, half, cfg.obstacle_clear)
            )
            ok = (clear | ~is_wall[..., 0]) & ~found
            center = torch.where(ok[..., None], pick, center)
            found = found | ok
        return center, half, found

    def _sample_movers(self, payload: Tensor, robot_pos: Tensor) -> tuple[Tensor, Tensor]:
        """Draw a place and a velocity for each mover. See jev/e0/MOVERS.md section 3.

        A mover starts clear of the payload and of each robot. A mover that finds no clear place in
        8 tries leaves the payload along the normal, so no mover starts inside the payload.
        """
        cfg, num, k = self.cfg, self.num_envs, self.num_movers
        limit = cfg.arena_half - cfg.mover_radius
        from_payload = cfg.mover_radius + 2.0 * cfg.robot_radius
        from_robot = cfg.mover_radius + 2.0 * cfg.robot_radius
        pos = (self._rand(num, k, 2) * 2.0 - 1.0) * limit
        for _ in range(8):
            near_payload = rect_contact(pos, payload, cfg.payload_hx, cfg.payload_hy).sdist < from_payload
            gap = torch.linalg.vector_norm(pos[:, :, None, :] - robot_pos[:, None, :, :], dim=-1)
            retry = (near_payload | (gap < from_robot).any(-1)).unsqueeze(-1)
            fresh = (self._rand(num, k, 2) * 2.0 - 1.0) * limit
            pos = torch.where(retry, fresh, pos)
        contact = rect_contact(pos, payload, cfg.payload_hx, cfg.payload_hy)
        inside = (contact.sdist < cfg.mover_radius).unsqueeze(-1)
        pos = torch.where(inside, contact.point + contact.normal * cfg.mover_radius, pos).clamp(-limit, limit)
        low, high = cfg.mover_speed
        speed = low + self._rand(num, k) * (high - low)
        heading = self._rand(num, k) * 2.0 * math.pi
        vel = torch.stack((torch.cos(heading), torch.sin(heading)), dim=-1) * speed[..., None]
        return pos, vel

    def _move_movers(self) -> None:
        """Advance each mover one step.

        A mover keeps its speed. It takes a new direction with the chance mover_turn, and it reflects
        at the arena limit and at the payload. The payload does not move from the contact.
        """
        cfg = self.cfg
        vel = self.mover_vel
        if cfg.mover_turn > 0.0:
            turn = self._rand(self.num_envs, self.num_movers) < cfg.mover_turn
            heading = self._rand(self.num_envs, self.num_movers) * 2.0 * math.pi
            speed = torch.linalg.vector_norm(vel, dim=-1, keepdim=True)
            fresh = torch.stack((torch.cos(heading), torch.sin(heading)), dim=-1) * speed
            vel = torch.where(turn[..., None], fresh, vel)
        pos = self.mover_pos + vel * cfg.dt
        limit = cfg.arena_half - cfg.mover_radius
        leaves = (pos.abs() > limit) & (pos * vel > 0.0)
        vel = torch.where(leaves, -vel, vel)
        pos = pos.clamp(-limit, limit)
        contact = rect_contact(pos, self.payload, cfg.payload_hx, cfg.payload_hy)
        hit = (contact.sdist < cfg.mover_radius).unsqueeze(-1)
        self.payload_hit = hit.flatten(1).any(-1)
        inward = (vel * contact.normal).sum(-1, keepdim=True).clamp(max=0.0)
        vel = torch.where(hit, vel - 2.0 * inward * contact.normal, vel)
        pos = torch.where(hit, contact.point + contact.normal * cfg.mover_radius, pos).clamp(-limit, limit)
        self.mover_pos, self.mover_vel = pos, vel

    def _walls(self) -> tuple[Tensor, Tensor, Tensor]:
        w = slice(0, self.num_walls)
        return self.obst_center[:, w], self.obst_half[:, w], self.obst_active[:, w]

    def _rough(self) -> tuple[Tensor, Tensor, Tensor]:
        r = slice(self.num_walls, self.num_obstacles)
        return self.obst_center[:, r], self.obst_half[:, r], self.obst_active[:, r]

    def on_rough(self) -> Tensor:
        """Return [E] true where the payload center is on an active patch."""
        if not self.num_rough:
            return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        c, h, a = self._rough()
        inside = ((self.payload[:, None, :2] - c).abs() <= h).all(-1)
        return (inside & a).any(-1)

    def _block_payload(self, old: Tensor, new: Tensor) -> Tensor:
        """Return the first pose free of walls and movers: full move, then slides, then rest.

        The payload keeps one robot diameter from a wall, so a robot always fits between. It keeps no
        gap from a mover.
        """
        c, h, a = self._walls()
        gap = 2.0 * self.cfg.robot_radius
        delta = torch.cat((new[:, :2] - old[:, :2], wrap_angle(new[:, 2:] - old[:, 2:])), -1)
        chosen, done = old, torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        for keep in ((1, 1, 1), (1, 0, 1), (0, 1, 1), (1, 1, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)):
            step = delta * torch.tensor(keep, dtype=delta.dtype, device=self.device)
            pose = torch.cat((old[:, :2] + step[:, :2], wrap_angle(old[:, 2:] + step[:, 2:])), -1)
            hit = (payload_hits_boxes(pose, self.cfg.payload_hx, self.cfg.payload_hy, c, h, gap) & a).any(-1)
            if self.num_movers:
                reach = rect_contact(self.mover_pos, pose, self.cfg.payload_hx, self.cfg.payload_hy).sdist
                hit = hit | (reach < self.mover_radius).any(-1)
            ok = ~hit & ~done
            chosen = torch.where(ok[:, None], pose, chosen)
            done = done | ok
        return chosen

    def step(
        self, actions: Tensor
    ) -> tuple[dict[str, Tensor], Tensor, Tensor, Tensor, dict[str, Tensor]]:
        """Advance every env one step and auto reset the episodes that ended.

        The caller passes finite actions [E, K, 3] in [-1, 1]. The env clips them. A wrong shape
        raises ValueError, because a silent broadcast hides the bug in the caller.

        info carries the last observation and the last pose error of the ended episode. For an env
        that did not end they equal the values of the returned observation.
        """
        expected = (self.num_envs, self.num_robots, 3)
        if actions.shape != expected:
            raise ValueError(f"actions must have shape {expected}, got {tuple(actions.shape)}.")
        cfg = self.cfg
        actions = actions.to(self.device, torch.float32).clamp(-1.0, 1.0)
        if cfg.mover_stun and self.num_movers:
            # A robot that a mover hit stands still and lets go.
            idle = torch.tensor([0.0, 0.0, -1.0], device=self.device)
            actions = torch.where((self.stun > 0).unsqueeze(-1), idle, actions)
        vel_cmd, control = actions[..., :2], actions[..., 2]

        contact = rect_contact(self.robot_pos, self.payload, cfg.payload_hx, cfg.payload_hy)
        near = contact.sdist <= cfg.contact_dist
        hold = control > 0.0

        # A gripper latches before the force sum so that its own latch lowers the threshold now.
        fresh_latch = self.is_gripper & hold & near & ~self.latched
        self.latch_local = torch.where(fresh_latch.unsqueeze(-1), contact.local, self.latch_local)
        self.latched = (self.latched | fresh_latch) & self.is_gripper & hold

        center = self.payload[:, None, :2]
        pushing = (self.is_pusher & hold & near).unsqueeze(-1)
        push_force = -contact.normal * (control * cfg.push_force).unsqueeze(-1) * pushing
        push_arm = contact.point - center

        latch_world = center + to_world_vec(self.latch_local, self.payload)
        grip_force = vel_cmd * cfg.grip_force * self.latched.unsqueeze(-1)
        grip_arm = latch_world - center

        force = (push_force + grip_force).sum(dim=1)
        torque = (_cross(push_arm, push_force) + _cross(grip_arm, grip_force)).sum(dim=1)

        n_latched = self.latched.sum(dim=1).to(force.dtype)
        slip_force = torch.clamp(
            cfg.friction_f0 - cfg.friction_df * n_latched, min=cfg.friction_fmin
        )
        if self.num_rough:
            slip_force = torch.where(self.on_rough(), slip_force * cfg.rough_mult, slip_force)
        slip_torque = cfg.torque_frac * slip_force * cfg.payload_hx

        if cfg.dynamics == "momentum":
            # Semi implicit Euler with Coulomb friction: the force accelerates the payload, then the
            # friction removes up to slip_force * dt / m of speed. A force below the threshold
            # cannot build speed, so the friction facts of the design hold.
            m = cfg.payload_mass
            inertia = m * (cfg.payload_hx**2 + cfg.payload_hy**2) / 3.0
            v = self.payload_vel[:, :2] + force / m * cfg.dt
            vmag = torch.linalg.vector_norm(v, dim=-1)
            vmag_after = (vmag - slip_force * cfg.dt / m).clamp(min=0.0)
            velocity = v / vmag.clamp(min=1e-9)[:, None] * vmag_after[:, None]
            w = self.payload_vel[:, 2] + torque / inertia * cfg.dt
            spin = (w.abs() - slip_torque * cfg.dt / inertia).clamp(min=0.0) * _sign_nz(w)
            self.payload_vel = torch.cat((velocity, spin[:, None]), dim=-1)
        else:
            magnitude = torch.linalg.vector_norm(force, dim=-1)
            speed = (magnitude - slip_force).clamp(min=0.0) / cfg.drag_lin
            velocity = force / magnitude.clamp(min=1e-9)[:, None] * speed[:, None]
            spin = (torque.abs() - slip_torque).clamp(min=0.0) / cfg.drag_ang * _sign_nz(torque)

        # A rule can count a touch only while the team moves the payload. A block does not clear this.
        self.payload_driven = (torch.linalg.vector_norm(velocity, dim=-1) > 1e-6) | (spin.abs() > 1e-6)

        # The movers go first. They reflect at the payload pose of this step, so the rest pose of
        # the payload is always free of movers.
        if self.num_movers:
            self._move_movers()

        moved = self.payload[:, :2] + velocity * cfg.dt
        old = self.payload
        self.payload = torch.cat(
            (
                moved.clamp(-self.center_limit, self.center_limit),
                wrap_angle(self.payload[:, 2] + spin * cfg.dt)[:, None],
            ),
            dim=-1,
        )
        if self.num_movers:
            # A payload that moves into a mover touches it too. The block below then stops the move.
            reach = rect_contact(self.mover_pos, self.payload, cfg.payload_hx, cfg.payload_hy).sdist
            self.payload_hit = self.payload_hit | (reach < self.mover_radius).any(-1)
        if self.num_walls or self.num_movers:
            self.payload = self._block_payload(old, self.payload)
            if cfg.dynamics == "momentum":
                # A wall or a mover stops the blocked part.
                done = torch.cat(
                    (self.payload[:, :2] - old[:, :2], wrap_angle(self.payload[:, 2:] - old[:, 2:])), -1
                )
                self.payload_vel = done / cfg.dt

        self.payload_step_vel = (self.payload[:, :2] - old[:, :2]) / cfg.dt

        # The arena clamp runs before the projection, never after it. A clamp after the projection
        # pushes a robot back into a payload that stands against a wall. A robot inside the payload
        # breaks the contact model and the occlusion test at the same time, so the projection is
        # the last word. A robot squeezed between the payload and a wall can pass the robot limit
        # by up to one radius.
        pos = self.robot_pos + vel_cmd * cfg.v_max * cfg.dt
        pos = pos.clamp(-self.robot_limit, self.robot_limit)
        if self.num_walls:
            pos = push_out_of_boxes(pos, *self._walls(), cfg.robot_radius)
        if self.num_movers:
            # A robot cannot stop a mover. The projection out of the payload below is the last
            # word, so a robot squeezed between a mover and the payload can stay inside the mover.
            reach = (self.mover_radius + cfg.robot_radius)[:, None, :]
            gap = torch.linalg.vector_norm(pos[:, :, None, :] - self.mover_pos[:, None, :, :], dim=-1)
            hit_free = (gap < reach - 1e-6).any(-1)  # a robot that rests on the rim is not hit again
            pos = push_out_of_discs(pos, self.mover_pos, self.mover_radius + cfg.robot_radius)
        after = rect_contact(pos, self.payload, cfg.payload_hx, cfg.payload_hy)
        overlap = (after.sdist < cfg.robot_radius).unsqueeze(-1)
        pos = torch.where(overlap, after.point + after.normal * cfg.robot_radius, pos)
        latch_world = self.payload[:, None, :2] + to_world_vec(self.latch_local, self.payload)
        moved_to = torch.where(self.latched.unsqueeze(-1), latch_world, pos)
        self.robot_vel = (moved_to - self.robot_pos) / cfg.dt
        self.robot_pos = moved_to
        if self.num_movers:
            # A free robot is hit when a mover pushes it. A latched gripper is hit when a mover
            # reaches its latch point.
            gap = torch.linalg.vector_norm(latch_world[:, :, None, :] - self.mover_pos[:, None, :, :], dim=-1)
            self.mover_hit = torch.where(self.latched, (gap < reach - 1e-6).any(-1), hit_free)
            if cfg.mover_stun:
                count_down = (self.stun - 1).clamp(min=0)
                self.stun = torch.where(self.mover_hit, torch.full_like(self.stun, cfg.mover_stun), count_down)

        self.step_count = self.step_count + 1
        gap = torch.linalg.vector_norm(self.payload[:, :2] - self.goal[:, :2], dim=-1)
        angle_error = wrap_angle(self.payload[:, 2] - self.goal[:, 2]).abs()
        terminated = (gap < cfg.pos_tol) & (angle_error < cfg.ang_tol)
        truncated = (self.step_count >= cfg.horizon) & ~terminated
        reward = terminated.to(torch.float32)

        ended = self._observe()
        info = {
            "success": terminated,
            "final_local": ended["local"],
            "final_full": ended["full"],
            "final_pos_error": gap,
            "final_angle_error": angle_error,
            "final_payload": self.payload.clone(),
            "final_robot_pos": self.robot_pos.clone(),
            "final_latched": self.latched.clone(),
            "mover_hit": self.mover_hit.clone(),
            "payload_hit": self.payload_hit.clone(),
            "payload_driven": self.payload_driven.clone(),
        }
        self._reset_masked(terminated | truncated)
        return self._observe(), reward, terminated, truncated, info

    def _visible(self) -> Tensor:
        """Return the payload visibility flag [E, K] from the range of each robot type."""
        offset = self.payload[:, None, :2] - self.robot_pos
        seen = torch.linalg.vector_norm(offset, dim=-1) <= self.sense_range
        if self.num_walls:
            # Walls block the line of sight.
            target = self.payload[:, None, :2].expand_as(self.robot_pos)
            seen = seen & ~segment_hits_boxes(self.robot_pos, target, *self._walls())
        if self.num_movers:
            target = self.payload[:, None, :2].expand_as(self.robot_pos)
            seen = seen & ~segment_hits_discs(self.robot_pos, target, self.mover_pos, self.mover_radius)
        return seen

    def _seen_robots(self) -> Tensor:
        """Return [E, K, K]: robot i sees robot j, by the range of the type of i.

        The payload, the walls, and the movers block the sight. A robot does not see itself.
        """
        k = self.num_robots
        a = self.robot_pos[:, :, None, :].expand(-1, -1, k, -1)
        b = self.robot_pos[:, None, :, :].expand(-1, k, -1, -1)
        seen = torch.linalg.vector_norm(a - b, dim=-1) <= self.sense_range.view(1, k, 1)
        local = to_local(self.robot_pos, self.payload)
        seen = seen & ~segment_hits_box(
            local[:, :, None, :], local[:, None, :, :], self.cfg.payload_hx, self.cfg.payload_hy
        )
        if self.num_walls:
            seen = seen & ~segment_hits_boxes(a, b, *self._walls())
        if self.num_movers:
            seen = seen & ~segment_hits_discs(a, b, self.mover_pos, self.mover_radius)
        return seen & ~torch.eye(k, dtype=torch.bool, device=self.device)

    def _seen_movers(self) -> Tensor:
        """Return [E, K, M]: robot k sees mover m, by the mover range of the type of k.

        The payload, the walls, and the other movers block the sight.
        """
        k, m = self.num_robots, self.num_movers
        a = self.robot_pos[:, :, None, :].expand(-1, -1, m, -1)
        b = self.mover_pos[:, None, :, :].expand(-1, k, -1, -1)
        seen = torch.linalg.vector_norm(a - b, dim=-1) <= self.mover_range.view(1, k, 1)
        robot_local = to_local(self.robot_pos, self.payload)
        mover_local = to_local(self.mover_pos, self.payload)
        seen = seen & ~segment_hits_box(
            robot_local[:, :, None, :], mover_local[:, None, :, :], self.cfg.payload_hx, self.cfg.payload_hy
        )
        if self.num_walls:
            seen = seen & ~segment_hits_boxes(a, b, *self._walls())
        # The disc at the end of the segment is the target itself, so the segment skips it.
        own = torch.eye(m, dtype=torch.bool, device=self.device).view(1, 1, m, m)
        return seen & ~segment_hits_discs(a, b, self.mover_pos, self.mover_radius, skip=own)

    def _near_movers(self) -> tuple[Tensor, Tensor, Tensor]:
        """Return the vector to each mover [E, K, M, 2], its distance (infinite if not seen), and the order by distance."""
        offset = self.mover_pos[:, None, :, :] - self.robot_pos[:, :, None, :]
        dist = torch.linalg.vector_norm(offset, dim=-1)
        dist = torch.where(self._seen_movers(), dist, torch.full_like(dist, math.inf))
        return offset, dist, dist.argsort(dim=-1)

    def _record_obs(self, near: tuple[Tensor, Tensor, Tensor] | None, visible: Tensor) -> Tensor:
        """Return [E, K, RECORD_DIM]: the relative velocity and the spread of the payload and of each near mover.

        jev/e0/ORACLE.md section 3. The velocity is exact and the spread is zero. An object that the
        robot does not see has zero columns. `visible` [E, K] is 1 where the robot sees the payload.
        """
        v_max = self.cfg.v_max
        zero = torch.zeros(self.num_envs, self.num_robots, 1, device=self.device)
        parts = [(self.payload_step_vel[:, None, :] - self.robot_vel) / v_max * visible.unsqueeze(-1), zero]
        for n in range(MOVER_NEAR):
            if near is None or n >= self.num_movers:
                parts.append(torch.zeros(self.num_envs, self.num_robots, 3, device=self.device))
                continue
            _, dist, order = near
            pick = order[..., n : n + 1]
            seen = torch.isfinite(dist.gather(2, pick)).to(torch.float32)
            vel = self.mover_vel[:, None, :, :].expand(-1, self.num_robots, -1, -1)
            vel = vel.gather(2, pick[..., None].expand(-1, -1, 1, 2)).squeeze(2)
            parts.extend(((vel - self.robot_vel) / v_max * seen, zero))
        return torch.cat(parts, dim=-1)

    def _mover_obs(self, near: tuple[Tensor, Tensor, Tensor]) -> Tensor:
        """Return [E, K, MOVER_DIM]: for each of the nearest seen movers, the vector to it and a flag."""
        offset, dist, order = near
        parts = []
        for n in range(MOVER_NEAR):
            if n >= self.num_movers:
                parts.append(torch.zeros(self.num_envs, self.num_robots, 3, device=self.device))
                continue
            pick = order[..., n : n + 1]
            seen = torch.isfinite(dist.gather(2, pick)).to(torch.float32)
            vec = offset.gather(2, pick[..., None].expand(-1, -1, 1, 2)).squeeze(2)
            parts.append(torch.cat((vec / self.cfg.arena_half * seen, seen), dim=-1))
        return torch.cat(parts, dim=-1)

    def _obstacle_obs(self) -> Tensor:
        """Return [E, K, 6]: vector to the nearest wall and patch, and a seen flag each."""
        parts = []
        for count, (c, h, a) in ((self.num_walls, self._walls()), (self.num_rough, self._rough())):
            if not count:
                parts.append(torch.zeros(self.num_envs, self.num_robots, 3, device=self.device))
                continue
            p = self.robot_pos[:, :, None, :]
            q = torch.maximum(torch.minimum(p, (c + h)[:, None]), (c - h)[:, None])
            dist = torch.linalg.vector_norm(q - p, dim=-1)
            dist = torch.where(a[:, None, :], dist, torch.full_like(dist, math.inf))
            best = dist.argmin(-1, keepdim=True)
            vec = (q - p).gather(2, best[..., None].expand(-1, -1, 1, 2)).squeeze(2)
            seen = (dist.gather(2, best).squeeze(2) <= self.sense_range).to(torch.float32)
            parts.append(torch.cat((vec / self.cfg.arena_half * seen[..., None], seen[..., None]), -1))
        return torch.cat(parts, -1)

    def _local_obs(self) -> Tensor:
        """Build the per robot observation [E, K, 16]. The layout is docs/design.md section 3.5."""
        cfg = self.cfg
        scale = cfg.arena_half
        visible = self._visible().to(torch.float32)
        goal_rel = (self.goal[:, None, :2] - self.robot_pos) / scale
        goal_dir = torch.stack((torch.cos(self.goal[:, 2]), torch.sin(self.goal[:, 2])), dim=-1)
        payload_rel = (self.payload[:, None, :2] - self.robot_pos) / scale
        payload_dir = torch.stack(
            (torch.cos(self.payload[:, 2]), torch.sin(self.payload[:, 2])), dim=-1
        )
        shape = (self.num_envs, self.num_robots, 2)
        payload_block = torch.cat(
            (payload_rel, payload_dir[:, None, :].expand(shape)), dim=-1
        ) * visible.unsqueeze(-1)
        time_frac = (self.step_count.to(torch.float32) / cfg.horizon)[:, None, None]
        extra = (self._obstacle_obs(),) if self.sense_obstacles else ()
        near = self._near_movers() if self.sense_movers else None
        if self.sense_movers:
            extra = (*extra, self._mover_obs(near))
        if self.object_record:
            extra = (*extra, self._record_obs(near, visible))
        return torch.cat(
            (
                self.robot_pos / scale,
                self.type_onehot.expand(self.num_envs, -1, -1),
                goal_rel,
                goal_dir[:, None, :].expand(shape),
                visible.unsqueeze(-1),
                payload_block,
                self.latched.to(torch.float32).unsqueeze(-1),
                time_frac.expand(self.num_envs, self.num_robots, 1),
                *extra,
            ),
            dim=-1,
        )

    def _comm_mask(self) -> Tensor:
        """Return the message mask [E, K, K]. The payload occludes a link that crosses it."""
        offset = self.robot_pos[:, :, None, :] - self.robot_pos[:, None, :, :]
        in_range = torch.linalg.vector_norm(offset, dim=-1) < self.cfg.comm_range
        local = to_local(self.robot_pos, self.payload)
        blocked = segment_hits_box(
            local[:, :, None, :], local[:, None, :, :], self.cfg.payload_hx, self.cfg.payload_hy
        )
        if self.num_walls:
            a = self.robot_pos[:, :, None, :].expand(-1, -1, self.num_robots, -1)
            b = self.robot_pos[:, None, :, :].expand(-1, self.num_robots, -1, -1)
            blocked = blocked | segment_hits_boxes(a, b, *self._walls())
        if self.num_movers:
            a = self.robot_pos[:, :, None, :].expand(-1, -1, self.num_robots, -1)
            b = self.robot_pos[:, None, :, :].expand(-1, self.num_robots, -1, -1)
            blocked = blocked | segment_hits_discs(a, b, self.mover_pos, self.mover_radius)
        self_link = torch.eye(self.num_robots, dtype=torch.bool, device=self.device)
        return in_range & ~blocked & ~self_link

    def _observe(self) -> dict[str, Tensor]:
        local = self._local_obs()
        scale = self.cfg.arena_half
        pose = torch.cat(
            (
                self.payload[:, :2] / scale,
                torch.cos(self.payload[:, 2])[:, None],
                torch.sin(self.payload[:, 2])[:, None],
            ),
            dim=-1,
        )
        team = torch.cat(
            (self.robot_pos / scale, self.latched.to(torch.float32).unsqueeze(-1)), dim=-1
        ).flatten(1)
        blocks = [pose, team]
        if self.sense_obstacles:
            blocks.append(torch.cat(
                (self.obst_center / scale * self.obst_active[..., None],
                 self.obst_half / scale, self.obst_active.to(torch.float32)[..., None]), -1
            ).flatten(1))
        if self.sense_movers:
            blocks.append(torch.cat(
                (self.mover_pos / scale, self.mover_vel / self.cfg.v_max, self.mover_radius[..., None] / scale), -1
            ).flatten(1))
        shared = torch.cat(blocks, dim=-1)[:, None, :]
        full = torch.cat((local, shared.expand(-1, self.num_robots, -1)), dim=-1)
        return {"local": local, "full": full, "comm": self._comm_mask()}

    def state(self) -> dict[str, Tensor]:
        """Return the privileged state and the decoder targets of docs/design.md section 5."""
        scale = self.cfg.arena_half
        rel = (self.payload[:, None, :2] - self.robot_pos) / scale
        pose_dir = torch.stack(
            (torch.cos(self.payload[:, 2]), torch.sin(self.payload[:, 2])), dim=-1
        )
        shape = (self.num_envs, self.num_robots, 2)
        decoder_target = torch.cat(
            (
                rel,
                pose_dir[:, None, :].expand(shape),
                self.latched.to(torch.float32).unsqueeze(-1),
                self._visible().to(torch.float32).unsqueeze(-1),
            ),
            dim=-1,
        )
        return {
            "payload": self.payload,
            "goal": self.goal,
            "robot_pos": self.robot_pos,
            "latched": self.latched,
            "decoder_target": decoder_target,
            "obst_center": self.obst_center,
            "obst_half": self.obst_half,
            "obst_active": self.obst_active,
            # The scene of jev/LOGAN.md section 3.1. The env decides what each robot sees.
            "robot_type": self.types,
            "mover_pos": self.mover_pos,
            "mover_vel": self.mover_vel,
            "mover_radius": self.mover_radius,
            "seen_payload": self._visible(),
            "seen_robot": self._seen_robots(),
            "seen_mover": self._seen_movers(),
        }


def _cross(arm: Tensor, force: Tensor) -> Tensor:
    """Return the 2D cross product used for the torque about the payload center."""
    return arm[..., 0] * force[..., 1] - arm[..., 1] * force[..., 0]


def _type_rank(types: Tensor) -> Tensor:
    """Return the index of each robot inside its own type group.

    The scripted controller gives a different job to the first and the second gripper, so it needs
    a stable order inside a type.
    """
    rank = torch.zeros_like(types)
    for value in (TYPE_PUSHER, TYPE_GRIPPER, TYPE_SCOUT):
        same = types == value
        rank = torch.where(same, torch.cumsum(same.long(), dim=0) - 1, rank)
    return rank
