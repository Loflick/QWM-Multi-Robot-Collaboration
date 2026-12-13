"""Task Route: three rooms in a row, two gates, two pads, one mover (jev/design/ROUTE.md).

Pad A in room 1 opens gate 1 for the rest of the scene. Pad B in the corridor opens gate 2 for
T_B control steps. The robot crosses the track of the mover two times. A touch of the mover ends
the scene as failed. The exit is in room 3.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from qwm.workshop import WorkshopConfig, WorkshopEnv
from qwm.workshop_tasks.base import GO, WAIT, Layout, Sizes, Subgoal, Task

if TYPE_CHECKING:
    from qwm.camera import SceneSpec, Shapes


@dataclass(frozen=True)
class RouteConstants:
    """The constants of the task (ROUTE.md section 10, FD7). A change is a commit."""

    width: float = 2.4  # m, corridor width w between the inner faces of the walls
    wall: float = 0.6  # m, wall thickness
    gate_y: tuple[float, float] = (1.8, 3.4)  # m, the span of each gate along y
    pad_radius: float = 0.4  # m, a pad is on when the robot centre is this near
    exit_radius: float = 0.4  # m, success when the robot centre is this near to the exit
    mover_radius: float = 0.3  # m
    track_inset: float = 0.35  # m, a track end lies this far from the inner face of a wall
    mover_speed: tuple[float, float] = (0.5, 0.9)  # m/s, uniform
    edge_gap: float = 0.8  # m, the regions of the points end this far from the arena edge
    room_gap: float = 0.8  # m, the regions of room 1 and room 3 end this far from the walls
    pad_b_top: float = -1.45  # m, the largest y of pad B: 0.9 m from the widest band edge
    wall_gap: float = 0.8  # m, a point keeps this gap from the walls and the gates
    point_gap: float = 1.1  # m, a point keeps this gap from the other points
    pad_a_gap: float = 1.5  # m, pad A keeps this gap from the start
    exit_gap: float = 1.5  # m, the exit keeps this gap from the centre of gate 2
    past_g1: float = 0.4  # m, the point past gate 1 lies this far inside the corridor
    past_g2: float = 1.0  # m, the point past gate 2 lies this far inside room 3
    room_edge: float = 0.3  # m, room 2 reaches this far past each inner face
    hold_gap: float = 0.35  # m, a hold point lies this far outside the band
    at_hold: float = 0.3  # m, the robot is at a hold point within this distance
    clear_margin: float = 0.1  # m, added to the touch distance in the clear test
    clear_way: float = 1.3  # m, the clear test looks clear_way / v_max + clear_extra ahead
    clear_extra: float = 0.25  # s
    clear_step: float = 0.125  # s, the time step of the clear test
    clear_scan: float = 8.0  # s, the side choice looks this far ahead for a clear side
    t_b_factor: float = 1.25  # T_B = ceil(t_b_factor * p99 + 4), p99 of the steps from pad B to room 3
    # T_B in control steps for each body, from the p99 of the script with no noise, T_B = 200, 1,024
    # scenes, seed 1: omni 36, diff 36, car 37, reach 90.8, fork 44 (ROUTE.md section 14).
    t_b: tuple[tuple[str, int], ...] = (("omni", 49), ("diff", 49), ("car", 51), ("reach", 118), ("fork", 59))


C = RouteConstants()
# A record holds no pad_on, so draw computes it from the robot and the pads.
DRAW_KEYS = ("robot", "pillars", "gate_closed", "movers", "pads", "exit", "timer_share")
TIMER_BAR = 1.2  # m, the length of the full timer bar on the wall north of gate 2


def _on_pads(pads: Tensor, xy: Tensor) -> Tensor:
    """Return [E, 2] bool: the robot centre xy [E, 2] is within the pad radius of pad A, pad B."""
    return torch.linalg.vector_norm(pads - xy[:, None], dim=-1) < C.pad_radius


def _route_walls(cfg: WorkshopConfig) -> Layout:
    """Two walls along y, each with a gate. The corridor between them is C.width wide."""
    a, h, t = cfg.arena_half, C.width / 2, C.wall
    g0, g1 = C.gate_y
    walls = ((-h - t, -a, -h, g0), (-h - t, g1, -h, a), (h, -a, h + t, g0), (h, g1, h + t, a))
    gates = ((-h - t, g0, -h, g1), (h, g0, h + t, g1))
    return walls, (), gates


class Route(Task):
    name = "route"
    fields = frozenset()
    layouts = {"route": _route_walls}

    # ---- setup ------------------------------------------------------------------------------

    def sizes(self, cfg: WorkshopConfig) -> Sizes:
        inner = C.width / 2 + C.wall  # the outer face of a corridor wall
        span = cfg.arena_half - C.edge_gap - (inner + C.room_gap)
        if span < 1.0:
            raise ValueError(
                f"Task 'route': arena_half {cfg.arena_half} leaves {span:.2f} m for the points of a room, "
                f"less than 1.0 m. The constructor stopped. Use arena_half {inner + C.room_gap + C.edge_gap + 1.0} or more."
            )
        if cfg.num_pillars and cfg.arena_half - cfg.edge_margin <= inner + cfg.pillar_gap:
            # The core puts a pillar inside +-(arena_half - edge_margin) and pillar_gap from each wall.
            raise ValueError(
                f"Task 'route': with arena_half {cfg.arena_half} and edge_margin {cfg.edge_margin}, no pillar "
                f"keeps pillar_gap {cfg.pillar_gap} m from the walls. The constructor stopped. "
                f"Set edge_margin below {cfg.arena_half - inner - cfg.pillar_gap:.2f}, for example 0.8."
            )
        # Points: pad A, pad B, a keep-out point at the centre of gate 2, the exit (see regions).
        return Sizes(crates=1, points=4, obs=8, movers=1, mover_radius=C.mover_radius)

    def tensors(self, env: WorkshopEnv) -> dict[str, Tensor]:
        e, d = env.num_envs, env.device
        return {
            "pads": torch.zeros(e, 2, 2, device=d),
            "exit": torch.zeros(e, 2, device=d),
            "timer2": torch.zeros(e, dtype=torch.long, device=d),
            # timer2 / T_B. The rules write it, so that a record holds it with no body name.
            "timer_share": torch.zeros(e, device=d),
            "side": torch.zeros(e, device=d),
        }

    def regions(self, env: WorkshopEnv) -> Tensor:
        lim = env.cfg.arena_half - C.edge_gap
        h = C.width / 2
        room = h + C.wall + C.room_gap
        gate2 = h + C.wall / 2, sum(C.gate_y) / 2
        # The core has no excluded zone, so a keep-out point at the centre of gate 2 stands for it:
        # it takes no random place, and its point gap keeps the exit (placed after it) 1.5 m away.
        return torch.tensor(
            [
                [-lim, -lim, -room, lim],  # robot start S, room 1
                [-lim, -lim, -room, lim],  # pad A, room 1
                [-h + C.room_gap, -lim, h - C.room_gap, C.pad_b_top],  # pad B, south part of the corridor
                [gate2[0], gate2[1], gate2[0], gate2[1]],  # keep-out point, not a place of the task
                [room, -lim, lim, lim],  # exit E, room 3
            ],
            device=env.device,
        )

    def gaps(self, env: WorkshopEnv) -> Tensor:
        g, p = C.wall_gap, C.point_gap
        return torch.tensor([[g, p], [g, C.pad_a_gap], [g, p], [0.0, C.exit_gap], [g, p]], device=env.device)

    def reset(self, env: WorkshopEnv, mask: Tensor, points: Tensor) -> None:
        count, dev = points.shape[0], env.device
        env.pads[mask] = points[:, :2]
        env.exit[mask] = points[:, 3]
        env.timer2[mask] = 0
        env.timer_share[mask] = 0.0
        env.side[mask] = 0.0
        # The core needs one crate. Route has none, so the crate is absent (FD6).
        env.crates[mask] = 0.0
        env.crate_on[mask] = False
        env.gate_closed[mask] = True
        end = C.width / 2 - C.track_inset
        env.mover_track[mask] = torch.tensor([[-end, 0.0, end, 0.0]], device=dev)
        lo, hi = C.mover_speed
        speed = lo + (hi - lo) * torch.rand(count, device=dev, generator=env._gen)
        sign = torch.where(torch.rand(count, device=dev, generator=env._gen) < 0.5, -1.0, 1.0)
        env.mover_v[mask] = (speed * sign)[:, None]
        env.mover_s[mask] = (2 * end * torch.rand(count, device=dev, generator=env._gen))[:, None]

    # ---- helpers ----------------------------------------------------------------------------

    def t_b(self, env: WorkshopEnv) -> int:
        """Return T_B of the body of env, in control steps."""
        return dict(C.t_b)[env.body_name]

    def room(self, env: WorkshopEnv) -> Tensor:
        """Return the room of the robot [E] long: 1, 2, or 3, from its x."""
        x, edge = env.robot[:, 0], C.width / 2 + C.room_edge
        return 2 + (x > edge).to(torch.long) - (x < -edge).to(torch.long)

    def pad_on(self, env: WorkshopEnv) -> Tensor:
        """Return [E, 2] bool: the robot centre is within the pad radius of pad A, pad B."""
        return _on_pads(env.pads, env.robot[:, :2])

    def wish(self, env: WorkshopEnv, on: Tensor) -> Tensor:
        """Return [E, 2] bool: the close wish of gate 0 and gate 1 (ROUTE.md section 4), from pad_on."""
        return torch.stack((env.gate_closed[:, 0] & ~on[:, 0], env.timer2 == 0), dim=1)

    def band(self, env: WorkshopEnv) -> float:
        """Return the half width of the mover band in m: the robot disc touches the track inside it."""
        return C.mover_radius + env.body.radius

    def next_point(self, env: WorkshopEnv) -> Tensor:
        """Return the next target [E, 2] of ROUTE.md section 7."""
        h, gate_y = C.width / 2, sum(C.gate_y) / 2
        room = self.room(env)[:, None]
        closed = env.gate_closed[:, :, None]
        past1 = torch.tensor([-h + C.past_g1, gate_y], device=env.device).expand(env.num_envs, 2)
        past2 = torch.tensor([h + C.past_g2, gate_y], device=env.device).expand(env.num_envs, 2)
        in1 = torch.where(closed[:, 0], env.pads[:, 0], past1)
        in2 = torch.where(closed[:, 1], env.pads[:, 1], past2)
        return torch.where(room == 1, in1, torch.where(room == 2, in2, env.exit))

    def mover_x(self, env: WorkshopEnv, times: Tensor) -> Tensor:
        """Return the closed-form x of the mover [E, K] after times [K] in s (a triangle wave).
        The track of Route lies along x, so x = a_x + s."""
        track = env.mover_track[:, 0]
        length = torch.linalg.vector_norm(track[:, 2:] - track[:, :2], dim=-1)[:, None]
        u = torch.remainder(env.mover_s[:, :1] + env.mover_v[:, :1] * times[None, :], 2 * length)
        return track[:, :1] + torch.where(u <= length, u, 2 * length - u)

    def clear_from(self, env: WorkshopEnv, cross_x: Tensor) -> Tensor:
        """Return [E, K + 1] bool: true at scan step k when the mover keeps clear of the crossing at
        cross_x [E] for the whole look-ahead window that starts at k * clear_step."""
        window = math.ceil((C.clear_way / env.body.v_max + C.clear_extra) / C.clear_step - 1e-9)
        scan = round(C.clear_scan / C.clear_step)
        times = torch.arange(scan + window + 1, device=env.device) * C.clear_step
        gap = (self.mover_x(env, times) - cross_x[:, None]).abs()
        far = gap > C.mover_radius + env.body.radius + C.clear_margin
        return far.unfold(1, window + 1, 1).all(dim=-1)

    # ---- rules and ends ---------------------------------------------------------------------

    def rules(self, env: WorkshopEnv) -> Tensor:
        on = self.pad_on(env)
        env.timer2 = torch.where(on[:, 1], torch.full_like(env.timer2, self.t_b(env)), (env.timer2 - 1).clamp(min=0))
        env.timer_share = env.timer2.to(torch.float32) / self.t_b(env)
        env.set_gates(self.wish(env, on))
        return env.mover_touch.any(dim=1)

    def success(self, env: WorkshopEnv) -> Tensor:
        return torch.linalg.vector_norm(env.exit - env.robot[:, :2], dim=-1) < C.exit_radius

    def progress(self, env: WorkshopEnv) -> tuple[Tensor, Tensor]:
        error = torch.linalg.vector_norm(env.exit - env.robot[:, :2], dim=-1)
        room, opened = self.room(env), ~env.gate_closed
        parts = (opened[:, 0], room >= 2, opened[:, 1] | (room == 3), room == 3)
        share = torch.stack(parts, dim=1).to(torch.float32).mean(dim=1)
        return error, share

    def target(self, env: WorkshopEnv) -> tuple[Tensor, Tensor, Tensor]:
        xy = env.robot[:, :2]
        goal = self.next_point(env) - xy
        return goal, env.movers()[:, 0] - xy, goal.clone()

    def observe(self, env: WorkshopEnv) -> Tensor:
        a, xy = env.cfg.arena_half, env.robot[:, :2]
        timer = env.timer_share[:, None]
        in_band = (env.robot[:, 1].abs() < self.band(env)).to(torch.float32)[:, None]
        return torch.cat(((env.pads - xy[:, None]).flatten(1) / a, (env.exit - xy) / a, timer, in_band), dim=-1)

    def extra_state(self, env: WorkshopEnv) -> dict[str, Tensor]:
        on = self.pad_on(env)
        return {
            "pads": env.pads.clone(),
            "exit": env.exit.clone(),
            "pad_on": on,
            # The wish of gate 0 needs gate 0 closed, so only gate 1 can be held open by a body.
            "gate_held": self.wish(env, on) & ~env.gate_closed,
            "mover_dist": torch.linalg.vector_norm(env.movers()[:, 0] - env.robot[:, :2], dim=-1),
            "timer2": env.timer2.clone(),
            "timer_share": env.timer_share.clone(),
            "room": self.room(env),
            "in_band": env.robot[:, 1].abs() < self.band(env),
        }

    # ---- script -----------------------------------------------------------------------------

    def subgoal(self, env: WorkshopEnv) -> Subgoal:
        """GO and WAIT with the band rule of ROUTE.md section 8. Writes the script memory `side`."""
        e, dev = env.num_envs, env.device
        xy = env.robot[:, :2]
        x, y = xy[:, 0], xy[:, 1]
        point = self.next_point(env)
        band = self.band(env)
        in_band = y.abs() < band
        here = torch.where(y >= 0, 1.0, -1.0)
        there = torch.where(point[:, 1] >= 0, 1.0, -1.0)
        need = (self.room(env) == 2) & (in_band | (here != there))
        x_sign = torch.where(x >= 0, 1.0, -1.0)
        pick = need & (env.side == 0)
        if bool(pick.any()):
            if env.body.drive == "car":
                chosen = x_sign
            else:
                # The side that becomes clear first. A side that is never clear in the scan is last.
                scan = round(C.clear_scan / C.clear_step) + 1
                first = []
                for s in (-1.0, 1.0):
                    ok = self.clear_from(env, torch.full((e,), s * C.width / 4, device=dev))
                    first.append(torch.where(ok.any(dim=1), ok.to(torch.long).argmax(dim=1), torch.full((e,), scan, device=dev)))
                chosen = torch.where(first[1] < first[0], 1.0, torch.where(first[0] < first[1], -1.0, x_sign))
            env.side = torch.where(pick, chosen, env.side)
        env.side = torch.where(need, env.side, torch.zeros_like(env.side))
        cross = env.side * C.width / 4
        hold = band + C.hold_gap
        near = torch.stack((cross, here * hold), dim=-1)
        far = torch.stack((cross, there * hold), dim=-1)
        # At the near hold point: within at_hold of it, or between it and the band edge in line with
        # it. The second part keeps a robot that starts to cross from a turn back to the hold point.
        between = (y.abs() < hold) & ((x - cross).abs() <= C.at_hold)
        at_near = ~in_band & ((torch.linalg.vector_norm(xy - near, dim=-1) <= C.at_hold) | between)
        clear = self.clear_from(env, cross)[:, 0]
        approach = need & ~in_band & ~at_near
        point = torch.where(approach[:, None], near, point)
        point = torch.where((need & ~approach)[:, None], far, point)
        kind = torch.where(need & at_near & ~clear, WAIT, GO)
        return Subgoal(
            kind=kind.to(torch.long),
            crate=torch.zeros(e, dtype=torch.long, device=dev),
            point=point,
            settled=torch.zeros(e, env.num_crates, dtype=torch.bool, device=dev),
            speed=torch.ones(e, device=dev),
        )

    # ---- camera -----------------------------------------------------------------------------

    def draw(self, state: dict[str, Tensor], spec: SceneSpec) -> tuple[Shapes, ...]:
        """Return the draw list of a state for qwm/camera.py (ROUTE.md section 11, CAMERA.md 7.1).

        The state holds robot [E, 3], pillars [E, M, 2], gate_closed [E, 2], movers [E, 1, 2],
        pads [E, 2, 2], exit [E, 2], and timer_share [E], as state() gives them. A record gives the
        task tensors with the prefix "task_", which this method also reads. A state of another task
        or a spec with a gate count other than 2 raises ValueError."""
        from qwm.camera import COLOURS, Shapes

        state = {k: state[f"task_{k}"] if k not in state and f"task_{k}" in state else state.get(k) for k in DRAW_KEYS}
        missing = [k for k, v in state.items() if v is None]
        if missing:
            raise ValueError(f"Route.draw: the state has no keys {missing}. Nothing was drawn. Pass a state of the Route task.")
        if len(spec.gates) != 2:
            raise ValueError(
                f"Route.draw: the spec has {len(spec.gates)} gates, and Route needs 2. Nothing was drawn. "
                "Pass a spec of the Route task."
            )
        robot, pillars, closed, movers, pads, exit_, share = (state[k] for k in DRAW_KEYS)
        pad_on = _on_pads(pads, robot[:, :2])
        e, dev = robot.shape[0], robot.device
        a, h = spec.arena_half, C.width / 2
        xy = robot[:, :2]
        u = torch.stack((torch.cos(robot[:, 2]), torch.sin(robot[:, 2])), dim=-1)

        def colours(names: list[str]) -> Tensor:
            return torch.tensor([COLOURS[k] for k in names], dtype=torch.uint8, device=dev).reshape(-1, 3)

        def col(like: Tensor, value: float) -> Tensor:
            return torch.full((*like.shape[:-1], 1), value, device=dev)

        def fixed(rows: list[list[float]]) -> Tensor:
            return torch.tensor(rows, dtype=torch.float32, device=dev)[None].expand(e, -1, -1).contiguous()

        end, band = h - C.track_inset, spec.body_radius + C.mover_radius
        gates = fixed([list(g) for g in spec.gates])
        bar_x, bar_y = h + C.wall / 2, C.gate_y[1] + 0.2
        bar = torch.cat((col(xy, bar_x), col(xy, bar_y), col(xy, bar_x), bar_y + TIMER_BAR * share[:, None], col(xy, 0.08)), dim=-1)
        return (
            Shapes("floor", "box", fixed([[-a, -a, a, a]]), colours(["floor"])),
            Shapes("walls", "box", fixed([list(w) for w in spec.walls]), colours(["static"] * len(spec.walls))),
            Shapes("gates_closed", "box", gates, colours(["gate"] * 2), closed),
            Shapes("gates_open", "box_ring", torch.cat((gates, col(gates, 0.06)), dim=-1), colours(["gate"] * 2), ~closed),
            Shapes("pillars", "disc", torch.cat((pillars, col(pillars, spec.pillar_radius)), dim=-1), colours(["static"] * pillars.shape[1])),
            Shapes("track", "segment", fixed([[-end, 0.0, end, 0.0, 0.05]]), colours(["mover_track"])),
            Shapes("band", "segment", fixed([[-h, band, h, band, 0.02], [-h, -band, h, -band, 0.02]]), colours(["mover_track"] * 2)),
            Shapes("pads_off", "ring", torch.cat((pads, col(pads, C.pad_radius), col(pads, 0.06)), dim=-1), colours(["pad"] * 2), ~pad_on),
            Shapes("pads_on", "disc", torch.cat((pads, col(pads, C.pad_radius)), dim=-1), colours(["pad"] * 2), pad_on),
            Shapes("exit", "ring", torch.cat((exit_, col(exit_, C.exit_radius), col(exit_, 0.06)), dim=-1)[:, None], colours(["stage_2"])),
            Shapes("mover", "disc", torch.cat((movers, col(movers, C.mover_radius)), dim=-1), colours(["mover"])),
            Shapes("body", "disc", torch.cat((xy, col(xy, spec.body_radius)), dim=-1)[:, None], colours(["robot"])),
            Shapes("nose", "segment", torch.cat((xy, xy + 1.9 * spec.body_radius * u, col(xy, 0.05)), dim=-1)[:, None], colours(["robot"])),
            Shapes("timer_back", "segment", fixed([[bar_x, bar_y, bar_x, bar_y + TIMER_BAR, 0.08]]), colours(["timer_back"])),
            Shapes("timer", "segment", bar[:, None], colours(["timer"]), (share > 0)[:, None]),
        )


TASK = Route()
