"""Task Fetch: a crate on a pad opens a gate, and the robot brings the item home (jev/design/FETCH.md).

The robot puts the wedge (crate 0) on the pad of the store room that holds the item (crate 1). The
wedge on the pad opens the gate of that room. The robot then brings the item through the gate to the
home bay B. The gate closes again when the pad is empty. A robot in a store room behind a closed
gate is trapped, and the scene ends as failed (FD1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from qwm.workshop import WorkshopConfig, WorkshopEnv
from qwm.workshop_tasks.base import CARRY, Layout, Sizes, Subgoal, Task

if TYPE_CHECKING:
    from qwm.camera import SceneSpec, Shapes

WEDGE, ITEM = 0, 1  # the crate indices
ROOM_H, ROOM_S0, ROOM_S1, ROOM_GATE = 0, 1, 2, 3  # the codes of robot_room and item_room_now
STAGE_W, STAGE_I = 0, 1
DRAW_KEYS = ("robot", "crates", "pillars", "held", "gate_closed", "pads", "home_bay")
# Gate k and pad k share a colour. COLOURS has one gate colour, so gate 1 takes the mover colour:
# Fetch has no mover, so the colour names nothing else in this picture.
GATE_COLOURS = ("gate", "mover")


@dataclass(frozen=True)
class FetchConstants:
    """The constants of Fetch (FETCH.md section 3). A change of a value is a commit (FD7)."""

    arena_half: float = 5.0  # m, the run option arena_half must have this value: the wall map is drawn for it
    edge_margin: float = 1.0  # m, the run option edge_margin must have this value: the edge gap of each point
    max_pillars: int = 2  # the room H holds at most this many pillars beside the five points
    wall_half: float = 0.3  # m, half of the thickness of a wall
    gate_half: float = 0.9  # m, half of the width of a gate
    gate_centre: float = 2.5  # m, |y| of the centre of each gate
    pad_radius: float = 0.35  # m, a crate centre this near to a pad turns the pad on
    bay_tol: float = 0.35  # m, the item centre this near to B is home
    pad_gap: float = 2.2  # m, from a pad to each wall and gate box


C = FetchConstants()


def _fetch_walls(cfg: WorkshopConfig) -> Layout:
    """Walls W1, W2, W3 along x = 0 with the gates G0 and G1 between them, and W4 between S0 and S1."""
    a, w = cfg.arena_half, C.wall_half
    top, bottom = C.gate_centre + C.gate_half, C.gate_centre - C.gate_half  # 3.4 and 1.6
    walls = ((-w, top, w, a), (-w, -bottom, w, bottom), (-w, -a, w, -top), (w, -w, a, w))
    gates = ((-w, bottom, w, top), (-w, -top, w, -bottom))
    return walls, (), gates


def room_of(xy: Tensor) -> Tensor:
    """Return the room code [...] of each point [..., 2]: H, S0, S1, or a gate (between the rooms)."""
    x, y = xy[..., 0], xy[..., 1]
    store = torch.where(y > 0, ROOM_S0, ROOM_S1)
    return torch.where(x < -C.wall_half, ROOM_H, torch.where(x > C.wall_half, store, ROOM_GATE))


def pad_on_of(crates: Tensor, crate_on: Tensor, pads: Tensor) -> Tensor:
    """Return [E, 2]: true for a pad with the centre of a present crate within the pad radius."""
    dist = torch.linalg.vector_norm(crates[:, :, None, :] - pads[:, None, :, :], dim=-1)
    return ((dist < C.pad_radius) & crate_on[:, :, None]).any(dim=1)


class Fetch(Task):
    name = "fetch"
    fields: frozenset[str] = frozenset()
    layouts = {"fetch": _fetch_walls}

    def sizes(self, cfg: WorkshopConfig) -> Sizes:
        line = f"task=fetch,layout=fetch,arena_half={C.arena_half},edge_margin={C.edge_margin},horizon=200,num_pillars=1"
        if cfg.arena_half != C.arena_half or cfg.edge_margin != C.edge_margin:
            raise ValueError(
                f"Fetch needs arena_half={C.arena_half} and edge_margin={C.edge_margin}, got {cfg.arena_half} and "
                f"{cfg.edge_margin}. The world was not built. The wall map and the regions are drawn for these values. "
                f"Use the option line {line}."
            )
        if not 0 <= cfg.num_pillars <= C.max_pillars:
            raise ValueError(
                f"Fetch places its pillars in the room H, which holds 0 to {C.max_pillars}, got num_pillars={cfg.num_pillars}. "
                f"The world was not built. Use the option line {line}."
            )
        if cfg.horizon < 1:
            raise ValueError(f"Fetch needs a horizon of 1 or more control steps, got {cfg.horizon}. The world was not built. Use horizon=200.")
        # The points after the robot: P0, P1, the pillars, the wedge, B, and the item. The task places
        # the pillars, so that they stay in H (the core places its own pillars in the whole arena, and
        # reset writes over them). The most crowded points come first, so that a first try finds a place.
        return Sizes(crates=2, points=5 + cfg.num_pillars, obs=12)

    def tensors(self, env: WorkshopEnv) -> dict[str, Tensor]:
        e, d = env.num_envs, env.device
        return {
            "pads": torch.zeros(e, 2, 2, device=d),
            "home_bay": torch.zeros(e, 2, device=d),
            "item_room": torch.zeros(e, dtype=torch.long, device=d),
        }

    def regions(self, env: WorkshopEnv) -> Tensor:
        # Each box holds every place of H (or S0) that keeps the gap of its point from the wall along
        # x = 0. A tighter box does not change where a point lands. It only makes a try hit more often.
        cfg = env.cfg
        far, w = cfg.arena_half - cfg.edge_margin, C.wall_half

        def home(gap: float) -> tuple[float, float, float, float]:
            return (-far, -far, -w - gap, far)

        store = (w + cfg.wall_gap, w + cfg.wall_gap, far, far)  # S0; reset mirrors the item into S1 where item_room is 1
        pad = home(C.pad_gap)
        rows = [home(cfg.wall_gap), pad, pad] + [home(cfg.pillar_gap)] * cfg.num_pillars
        rows += [home(cfg.wall_gap), home(cfg.wall_gap), store]
        return torch.tensor(rows, dtype=torch.float32, device=env.device)

    def gaps(self, env: WorkshopEnv) -> Tensor:
        # The sampler applies one gap to the walls and the gates together. So a pad keeps pad_gap
        # from W2 too, which is more than the specification asks.
        cfg = env.cfg
        wall, pad, pillar, point = cfg.wall_gap, C.pad_gap, cfg.pillar_gap, cfg.min_gap
        rows = [(wall, point), (pad, point), (pad, point)] + [(pillar, point)] * cfg.num_pillars
        rows += [(wall, point), (wall, point), (wall, point)]
        return torch.tensor(rows, dtype=torch.float32, device=env.device)

    def fallback(self, env: WorkshopEnv) -> Tensor:
        """The fixed layout of FETCH.md section 2, with the item in S0. The core uses it only in an
        open arena, so Fetch never gets it. Test 8 checks that it keeps each gap."""
        pillars = [(-3.6, 0.0), (-4.0, 1.6)][: env.cfg.num_pillars]
        rows = [(-1.5, 0.0), (-3.5, 3.0), (-3.5, -3.0), *pillars, (-2.5, 1.0), (-2.5, -1.0), (2.5, 2.5)]
        return torch.tensor(rows, dtype=torch.float32, device=env.device)

    def reset(self, env: WorkshopEnv, mask: Tensor, points: Tensor) -> None:
        room = (torch.rand(points.shape[0], device=env.device, generator=env._gen) < 0.5).long()
        m = env.cfg.num_pillars
        wedge, bay, item = points[:, 2 + m], points[:, 3 + m], points[:, 4 + m].clone()
        # The walls are symmetric about y = 0 on the side of the store rooms, so the mirror keeps the gaps.
        item[:, 1] = torch.where(room == 1, -item[:, 1], item[:, 1])
        env.crates[mask] = torch.stack((wedge, item), dim=1)
        env.pads[mask] = points[:, 0:2]
        env.home_bay[mask] = bay
        env.item_room[mask] = room
        env.pillars[mask] = points[:, 2 : 2 + m]
        env.gate_closed[mask] = True

    # ---- derived values -------------------------------------------------------------------------

    def pad_on(self, env: WorkshopEnv) -> Tensor:
        """Return [E, 2]: true for a pad with a present crate on it. The robot does not turn a pad on."""
        return pad_on_of(env.crates, env.crate_on, env.pads)

    def correct_pad(self, env: WorkshopEnv) -> Tensor:
        return env.pads[env._rows, env.item_room]

    def item_in_home(self, env: WorkshopEnv) -> Tensor:
        return env.crates[:, ITEM, 0] < -C.wall_half

    def item_in_bay(self, env: WorkshopEnv) -> Tensor:
        return torch.linalg.vector_norm(env.crates[:, ITEM] - env.home_bay, dim=-1) < C.bay_tol

    def stage(self, env: WorkshopEnv) -> Tensor:
        """Return [E] long: W while the correct gate is closed, the item is not in H, and the robot
        does not hold the item. Else I."""
        closed = env.gate_closed[env._rows, env.item_room]
        w = closed & ~self.item_in_home(env) & (env.held != ITEM)
        return torch.where(w, STAGE_W, STAGE_I)

    def trapped(self, env: WorkshopEnv) -> Tensor:
        """Return [E] bool: the robot centre is in a store room whose gate is closed."""
        room = room_of(env.robot[:, :2])
        return ((room == ROOM_S0) & env.gate_closed[:, 0]) | ((room == ROOM_S1) & env.gate_closed[:, 1])

    # ---- the step -------------------------------------------------------------------------------

    def rules(self, env: WorkshopEnv) -> Tensor:
        env.set_gates(~self.pad_on(env))
        return self.trapped(env)

    def success(self, env: WorkshopEnv) -> Tensor:
        return self.item_in_bay(env) & (env.held == -1)

    def progress(self, env: WorkshopEnv) -> tuple[Tensor, Tensor]:
        error = torch.linalg.vector_norm(env.crates[:, ITEM] - env.home_bay, dim=-1)
        gate_open = ~env.gate_closed[env._rows, env.item_room]
        done = gate_open.float() + self.item_in_home(env).float() + self.item_in_bay(env).float()
        return error, done / 3

    def target(self, env: WorkshopEnv) -> tuple[Tensor, Tensor, Tensor]:
        """Return vec_a, vec_b, and goal in metres (FETCH.md section 7)."""
        xy = env.robot[:, :2]
        wedge, item, pad, bay = env.crates[:, WEDGE], env.crates[:, ITEM], self.correct_pad(env), env.home_bay
        w = (self.stage(env) == STAGE_W)[:, None]
        vec_a = torch.where(w, wedge - xy, item - xy)
        vec_b = torch.where(w, pad - wedge, bay - item)
        goal_w = torch.where((env.held == WEDGE)[:, None], pad - xy, wedge - xy)
        goal_i = torch.where((env.held == ITEM)[:, None], bay - xy, item - xy)
        return vec_a, vec_b, torch.where(w, goal_w, goal_i)

    def observe(self, env: WorkshopEnv) -> Tensor:
        xy = env.robot[:, :2]
        parts = (env.crates[:, WEDGE], env.crates[:, ITEM], env.home_bay, env.pads[:, 0], env.pads[:, 1])
        rel = torch.cat([p - xy for p in parts], dim=-1) / env.cfg.arena_half
        held = torch.stack((env.held == WEDGE, env.held == ITEM), dim=-1).to(torch.float32)
        return torch.cat((rel, held), dim=-1)

    def extra_state(self, env: WorkshopEnv) -> dict[str, Tensor]:
        return {"pads": env.pads.clone(), "home_bay": env.home_bay.clone(), "item_room": env.item_room.clone()}

    def subgoal(self, env: WorkshopEnv) -> Subgoal:
        """Stage W: CARRY of the wedge to the correct pad. Stage I: CARRY of the item to B.

        The pad turns on before the script lets go of the wedge (the pad radius is larger than the
        release distance). So a robot that still holds the wedge carries it on to the pad, also in
        stage I. Else the script would steer to the item with the wedge in its grip."""
        e, d = env.num_envs, env.device
        wedge = (self.stage(env) == STAGE_W) | (env.held == WEDGE)
        on_pad = torch.linalg.vector_norm(env.crates[:, WEDGE] - self.correct_pad(env), dim=-1) < C.pad_radius
        settled_i = torch.stack((on_pad, self.item_in_bay(env)), dim=-1)
        return Subgoal(
            kind=torch.full((e,), CARRY, dtype=torch.long, device=d),
            crate=torch.where(wedge, WEDGE, ITEM),
            point=torch.where(wedge[:, None], self.correct_pad(env), env.home_bay),
            settled=settled_i & ~wedge[:, None],
            speed=torch.ones(e, device=d),
        )

    # ---- events for a written label test (FETCH.md section 11) ----------------------------------

    def events(self, env: WorkshopEnv, before: dict[str, Tensor], ended: Tensor, failed: Tensor, truncated: Tensor) -> dict[str, Tensor]:
        """Return the event flags of one control step, each [E] or [E, 2].

        `before` is env.state() before the step. env holds the state after the step. In a row that
        ended (ended [E] bool), env already holds the next scene, so the flags that compare two
        states are false there. trapped and timeout come from the step itself.
        """
        go = ~ended
        after = env.state()
        crate_on = after["crate_on"]
        pad_after = pad_on_of(after["crates"], crate_on, after["pads"])
        open_before, open_after = ~before["gate_closed"], ~after["gate_closed"]
        rows = env._rows
        correct = before["item_room"]
        wedge_pad_before = torch.linalg.vector_norm(before["crates"][:, WEDGE] - before["pads"][rows, correct], dim=-1) < C.pad_radius
        wedge_pad_after = torch.linalg.vector_norm(after["crates"][:, WEDGE] - after["pads"][rows, correct], dim=-1) < C.pad_radius
        wedge_left = wedge_pad_before & ~wedge_pad_after & go
        # A contact: the body or the held crate touches the wedge after the step (2 cm of room).
        xy, wedge = after["robot"][:, :2], after["crates"][:, WEDGE]
        held = after["held"]
        touch_body = torch.linalg.vector_norm(wedge - xy, dim=-1) < env.body.radius + env.cfg.crate_radius + 0.02
        load = after["crates"][rows, held.clamp(min=0)]
        touch_load = (held == ITEM) & (torch.linalg.vector_norm(wedge - load, dim=-1) < 2 * env.cfg.crate_radius + 0.02)
        held_before = before["held"]
        robot_room, item_room_now = room_of(xy), room_of(after["crates"][:, ITEM])
        wrong = torch.where(correct == 0, ROOM_S1, ROOM_S0)
        item_moved = torch.linalg.vector_norm(after["crates"][:, ITEM] - before["crates"][:, ITEM], dim=-1) > 1e-4
        none = torch.full_like(held, -1)
        return {
            "pad_on": pad_after & go[:, None],
            "gate_opened": open_after & ~open_before & go[:, None],
            "gate_closed_now": ~open_after & open_before & go[:, None],
            "gate_held": pad_after.logical_not() & open_after & go[:, None],  # want_closed and still open
            "wedge_left_pad": wedge_left,
            "wedge_contact": wedge_left & (touch_body | touch_load),
            "grip_taken": torch.where(go & (held_before < 0) & (held >= 0), held, none),
            "grip_place": load,
            "released": torch.where(go & (held_before >= 0) & (held < 0), held_before, none),
            "release_place": after["crates"][rows, held_before.clamp(min=0)],
            "robot_room": robot_room,
            "item_room_now": item_room_now,
            "wrong_room_entered": go & (robot_room == wrong) & (room_of(before["robot"][:, :2]) != wrong),
            "item_moved_unheld": go & item_moved & (held_before != ITEM) & (held != ITEM),
            "trapped": failed.clone(),
            "timeout": truncated.clone(),
        }

    # ---- picture (FETCH.md section 12) ----------------------------------------------------------

    def draw(self, state: dict[str, Tensor], spec: SceneSpec) -> tuple[Shapes, ...]:
        """Return the draw list of a state for qwm/camera.py (jev/design/CAMERA.md section 7.1).

        The state holds robot, crates, pillars, held, gate_closed, pads, and home_bay, and crate_on
        when present. A state of another task raises ValueError."""
        # The world runs without the camera, so the camera loads only when a draw is asked for.
        from qwm.camera import COLOURS, Shapes

        missing = [k for k in DRAW_KEYS if k not in state]
        if missing:
            raise ValueError(f"Fetch.draw: the state has no keys {missing}. Nothing was drawn. Pass a state of the Fetch task.")
        robot, crates, pillars, held, gate_closed, pads, bay = (state[k] for k in DRAW_KEYS)
        if len(spec.gates) != 2:
            raise ValueError(f"Fetch.draw: the spec has {len(spec.gates)} gates, Fetch has 2. Nothing was drawn. Pass the spec of a Fetch world.")
        e, dev = crates.shape[0], crates.device
        crate_on = state.get("crate_on", torch.ones(crates.shape[:2], dtype=torch.bool, device=dev))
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
        gates = torch.tensor(spec.gates, dtype=torch.float32, device=dev).reshape(1, 2, 4).expand(e, 2, 4)
        pad_on = pad_on_of(crates, crate_on, pads)
        return (
            Shapes("floor", "box", floor.contiguous(), colours(["floor"])),
            Shapes("walls", "box", walls.contiguous(), colours(["static"] * len(spec.walls))),
            Shapes("gates_closed", "box", gates.contiguous(), colours(GATE_COLOURS), gate_closed),
            Shapes("gates_open", "box_ring", torch.cat((gates, col(gates, 0.06)), dim=-1), colours(GATE_COLOURS), ~gate_closed),
            Shapes("pillars", "disc", torch.cat((pillars, col(pillars, spec.pillar_radius)), dim=-1), colours(["static"] * pillars.shape[1])),
            Shapes("bay", "ring", torch.cat((bay, col(bay, C.bay_tol), col(bay, 0.06)), dim=-1)[:, None], colours(["crate_1"])),
            Shapes("pads", "ring", torch.cat((pads, col(pads, C.pad_radius), col(pads, 0.06)), dim=-1), colours(GATE_COLOURS)),
            Shapes("pads_on", "disc", torch.cat((pads, col(pads, C.pad_radius)), dim=-1), colours(GATE_COLOURS), pad_on),
            Shapes("arm", "segment", torch.cat((arm, col(xy, 0.04)), dim=-1)[:, None], colours(["arm"]), arm_show),
            Shapes(
                "held_rim", "ring", torch.cat((crates, col(crates, spec.crate_radius), col(crates, 0.3)), dim=-1),
                colours(["held_rim"] * 2), held[:, None] == torch.arange(2, device=dev)[None, :],
            ),
            Shapes("crates", "disc", torch.cat((crates, col(crates, spec.crate_radius)), dim=-1), colours(["crate_0", "crate_1"]), crate_on),
            Shapes("body", "disc", torch.cat((xy, col(xy, spec.body_radius)), dim=-1)[:, None], colours(["robot"])),
            Shapes("nose", "segment", torch.cat((xy, xy + 1.9 * spec.body_radius * u, col(xy, 0.05)), dim=-1)[:, None], colours(["robot"])),
        )


TASK = Fetch()
