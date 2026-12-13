"""Task Cook: ingredient A to the pot, then B, wait until the dish is done and not longer, then the
dish to the counter (jev/design/COOK.md).

Crate 0 is ingredient A, crate 1 is ingredient B, crate 2 is the dish. The dish is absent until B
goes into the pot. A wrong order, a raw dish, and a burnt dish end the scene as failed (FD1).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from qwm.workshop import WorkshopConfig, WorkshopEnv
from qwm.workshop_tasks.base import CARRY, TAKE, Layout, Sizes, Subgoal, Task

if TYPE_CHECKING:
    from qwm.camera import SceneSpec, Shapes


@dataclass(frozen=True)
class CookConstants:
    """The constants of COOK.md section 3. A change is a commit, not a run option (FD7)."""

    POT_IN: float = 0.35  # m: an ingredient this near to the pot centre is in the pot
    POT_OUT: float = 0.8  # m: a dish farther than this from the pot centre is out
    T_COOK: int = 20  # control steps from the dish spawn to done
    T_BURN: int = 16  # control steps from done to burnt
    COUNTER_TOL: float = 0.35  # m: the dish is on the counter within this distance
    POT_WALL_GAP: float = 1.2  # m: gap of the pot from the walls and the door
    POT_GAP: float = 1.6  # m: gap of the pot from each other point, pillars included
    TAKE_SPEED: float = 0.5  # speed cap of the subgoal TAKE of the dish
    WALL_HALF: float = 0.3  # m: half of the thickness of the wall of the map "door"
    DOOR_HALF: float = 1.2  # m: half of the width of the door of the map "door"


C = CookConstants()
A, B, DISH = 0, 1, 2
STAGES = 5  # 0 empty, 1 A in, 2 cooking, 3 done, 4 dish out of the pot
NO_FAULT, WRONG_ORDER, RAW, BURNT = 0, 1, 2, 3
OBS = 29
# The event flags of COOK.md section 11, in the column order of the task tensor `events`.
EVENTS = (
    "a_in", "b_in", "wrong_order", "raw_out", "burnt", "entered_by_push", "dish_spawn",
    "cook_done", "dish_out", "success", "latch_on", "latch_off", "drop_miss",
)
DRAW_KEYS = ("robot", "crates", "crate_on", "pillars", "held", "stage", "timer", "fault", "pot", "counter")
CLOCK_RADIUS = 0.6  # m: the ring of the clock round the pot
CLOCK_SEGMENTS = 24
# The colours of the Cook picture (COOK.md section 12). The palette check of qwm/camera.py does not
# cover them (CAMERA.md section 14, question 7).
PAINT = {
    "pot_ring": "#5a5a5a", "fill_0": "#c2c2c2", "fill_1": "#e0b000", "fill_2": "#f08c00",
    "fill_3": "#2e9e44", "fill_wrong": "#7a4a1f", "black": "#191919", "a": "#f2c200", "b": "#d62828",
    "dish_raw": "#ffffff", "dish_done": "#c9a227", "counter": "#257de0", "cook_arc": "#f08c00",
    "burn_arc": "#d62828", "cross": "#d62828",
}


def _door_walls(cfg: WorkshopConfig) -> Layout:
    """The map "door" of WORKSHOP.md section 12.2, a copy of the boxes of Deliver (FD7)."""
    a, w, d = cfg.arena_half, C.WALL_HALF, C.DOOR_HALF
    return ((-w, d, w, a), (-w, -a, w, -d)), ((-w, -d, w, d),), ()


def _dist(p: Tensor, q: Tensor) -> Tensor:
    return torch.linalg.vector_norm(p - q, dim=-1)


class Cook(Task):
    name = "cook"
    layouts = {"door": _door_walls}

    def sizes(self, cfg: WorkshopConfig) -> Sizes:
        # The points: pot, A, B, counter. The dish has no point: it spawns in the pot.
        return Sizes(crates=3, points=4, obs=OBS)

    def tensors(self, env: WorkshopEnv) -> dict[str, Tensor]:
        e, d = env.num_envs, env.device
        long = torch.zeros(e, dtype=torch.long, device=d)
        return {
            "pot": torch.zeros(e, 2, device=d),
            "counter": torch.zeros(e, 2, device=d),
            "stage": long,
            "timer": long.clone(),
            "fault": long.clone(),
            "prev_held": long.clone() - 1,
            "events": torch.zeros(e, len(EVENTS), dtype=torch.bool, device=d),
            "event_crate": long.clone() - 1,  # the crate of latch_on, latch_off, and drop_miss, else -1
            "event_place": torch.zeros(e, 2, device=d),  # the place of event_crate before the rules move it
        }

    def gaps(self, env: WorkshopEnv) -> Tensor:
        cfg = env.cfg
        rest = [cfg.wall_gap, cfg.min_gap]
        return torch.tensor([rest, [C.POT_WALL_GAP, C.POT_GAP], rest, rest, rest])

    def reset(self, env: WorkshopEnv, mask: Tensor, points: Tensor) -> None:
        pot = points[:, 0]
        env.pot[mask] = pot
        env.counter[mask] = points[:, 3]
        env.crates[mask] = torch.stack((points[:, 1], points[:, 2], pot), dim=1)
        env.crate_on[mask, DISH] = False
        for name in ("stage", "timer", "fault", "events", "event_place"):
            getattr(env, name)[mask] = 0
        env.prev_held[mask] = -1
        env.event_crate[mask] = -1

    # ---- rules ------------------------------------------------------------------------------

    def rules(self, env: WorkshopEnv) -> Tensor:
        """The steps of COOK.md section 4, in their order. Each step reads the stage of the step before."""
        held, prev = env.held, env.prev_held
        index = torch.arange(env.num_crates, device=env.device)
        free = env.crate_on & (index[None, :] != held[:, None])
        near = _dist(env.crates, env.pot[:, None, :]) <= C.POT_IN
        stage, timer = env.stage, env.timer + 1

        a_in = (stage == 0) & free[:, A] & near[:, A]
        stage, timer = torch.where(a_in, 1, stage), torch.where(a_in, 0, timer)
        wrong = (stage == 0) & free[:, B] & near[:, B]
        b_in = (stage == 1) & free[:, B] & near[:, B]
        stage, timer = torch.where(b_in, 2, stage), torch.where(b_in, 0, timer)

        # latch_off and drop_miss fire for each loss of the hold, also for a tow link that breaks.
        # The core gives no flag for a link break yet, so drop_miss also holds a link break of the car.
        latch_on = (held >= 0) & (prev < 0)
        latch_off = (prev >= 0) & (held != prev)
        event_crate = torch.where(latch_on, held, torch.where(latch_off, prev, torch.full_like(prev, -1)))
        # The place comes before the move below, because an absorbed ingredient moves to the pot centre.
        place = env.crates[env._rows, event_crate.clamp(min=0)]
        env.event_place = torch.where((event_crate >= 0)[:, None], place, torch.zeros_like(place))

        # An ingredient that goes off rests at the pot centre. The dish spawns there.
        moved = torch.stack((a_in, b_in, b_in), dim=1)
        env.crates = torch.where(moved[..., None], env.pot[:, None, :], env.crates)
        on = env.crate_on & ~torch.stack((a_in, b_in, torch.zeros_like(b_in)), dim=1)
        on[:, DISH] |= b_in
        env.set_crates_on(on)

        out = _dist(env.crates[:, DISH], env.pot) > C.POT_OUT
        raw = (stage == 2) & out
        done = (stage == 2) & ~out & (timer >= C.T_COOK)
        stage, timer = torch.where(done, 3, stage), torch.where(done, 0, timer)
        dish_out = (stage == 3) & out
        burnt = (stage == 3) & ~out & (timer >= C.T_BURN)
        stage, timer = torch.where(dish_out, 4, stage), torch.where(dish_out, 0, timer)

        env.stage, env.timer = stage, timer
        env.fault = torch.where(wrong, WRONG_ORDER, torch.where(raw, RAW, torch.where(burnt, BURNT, NO_FAULT)))

        let_go = prev.clamp(min=0)
        ingredient_miss = (prev < DISH) & ~near[env._rows, let_go]
        counter_miss = (prev == DISH) & (stage == 4) & (_dist(env.crates[:, DISH], env.counter) > C.COUNTER_TOL)
        pushed = (a_in & (prev != A)) | ((b_in | wrong) & (prev != B))
        flags = {
            "a_in": a_in, "b_in": b_in, "wrong_order": wrong, "raw_out": raw, "burnt": burnt,
            "entered_by_push": pushed, "dish_spawn": b_in, "cook_done": done, "dish_out": dish_out,
            "success": self.success(env), "latch_on": latch_on, "latch_off": latch_off,
            "drop_miss": latch_off & (ingredient_miss | counter_miss),
        }
        env.events = torch.stack([flags[k] for k in EVENTS], dim=1)
        env.event_crate = event_crate
        env.prev_held = held.clone()
        return env.fault > NO_FAULT

    def success(self, env: WorkshopEnv) -> Tensor:
        dish_free = env.crate_on[:, DISH] & (env.held != DISH)
        return (env.stage == 4) & dish_free & (_dist(env.crates[:, DISH], env.counter) <= C.COUNTER_TOL)

    # ---- target and observation ---------------------------------------------------------------

    def _goals(self, env: WorkshopEnv) -> Tensor:
        """Return [E, 3, 2]: the goal of each crate. The dish goes to the counter after done."""
        dish_goal = torch.where((env.stage == 2)[:, None], env.pot, env.counter)
        return torch.stack((env.pot, env.pot, dish_goal), dim=1)

    def _target(self, env: WorkshopEnv) -> Tensor:
        """Return [E]: the crate of the stage, A in stage 0, B in stage 1, else the dish."""
        return env.stage.clamp(max=DISH)

    def progress(self, env: WorkshopEnv) -> tuple[Tensor, Tensor]:
        index = self._target(env)
        crate = env.crates[env._rows, index]
        goal = self._goals(env)[env._rows, index]
        return _dist(crate, goal), env.stage.to(torch.float32) / (STAGES - 1)

    def target(self, env: WorkshopEnv) -> tuple[Tensor, Tensor, Tensor]:
        index = self._target(env)
        crate = env.crates[env._rows, index]
        goal = self._goals(env)[env._rows, index]
        xy = env.robot[:, :2]
        towards = torch.where((env.held == index)[:, None], goal - xy, crate - xy)
        return crate - xy, goal - crate, towards

    def observe(self, env: WorkshopEnv) -> Tensor:
        scale = env.cfg.arena_half
        xy = env.robot[:, :2]
        on = env.crate_on.to(torch.float32)[..., None]
        per_crate = torch.cat(((env.crates - xy[:, None]) / scale, (self._goals(env) - env.crates) / scale, on), dim=-1) * on
        held = (env.held[:, None] == torch.arange(env.num_crates, device=env.device)[None, :]).to(torch.float32)
        stage = torch.nn.functional.one_hot(env.stage, STAGES).to(torch.float32)
        timer = env.timer.to(torch.float32)
        cook = torch.where(env.stage == 2, timer / C.T_COOK, (env.stage >= 3).to(torch.float32))
        burn = torch.where(env.stage == 3, timer / C.T_BURN, torch.zeros_like(timer))
        parts = (per_crate.flatten(1), held, (env.pot - xy) / scale, (env.counter - xy) / scale, stage, cook[:, None], burn[:, None])
        return torch.cat(parts, dim=-1)

    def extra_state(self, env: WorkshopEnv) -> dict[str, Tensor]:
        state = {name: getattr(env, name).clone() for name in ("stage", "timer", "fault", "pot", "counter")}
        for k, name in enumerate(EVENTS):
            state[name] = env.events[:, k].clone()
        state["event_crate"] = env.event_crate.clone()
        state["event_place"] = env.event_place.clone()
        return state

    def final(self, env: WorkshopEnv) -> dict[str, Tensor]:
        return {"fault": env.fault}

    # ---- script ------------------------------------------------------------------------------

    def subgoal(self, env: WorkshopEnv) -> Subgoal:
        cooking = env.stage == 2
        index = self._target(env)
        e, d = env.num_envs, env.device
        return Subgoal(
            kind=torch.where(cooking, TAKE, CARRY),
            crate=index,
            point=self._goals(env)[env._rows, index],
            settled=torch.zeros(e, env.num_crates, dtype=torch.bool, device=d),
            speed=torch.where(cooking, C.TAKE_SPEED, 1.0).to(torch.float32),
        )

    # ---- picture -----------------------------------------------------------------------------

    def draw(self, state: dict[str, Tensor], spec: SceneSpec) -> tuple[Shapes, ...]:
        """Return the draw list of a state for qwm/camera.py (COOK.md section 12, CAMERA.md 7.1).

        The state holds the keys of DRAW_KEYS, as state() gives them. A record gives the task
        tensors with the prefix "task_", which this method also reads. A state of another task
        raises ValueError."""
        # The world runs without the camera, so the camera loads only when a draw is asked for.
        from qwm.camera import COLOURS, Shapes

        state = {k: state[f"task_{k}"] if k not in state and f"task_{k}" in state else state.get(k) for k in DRAW_KEYS}
        missing = [k for k, v in state.items() if v is None]
        if missing:
            raise ValueError(f"Cook.draw: the state has no keys {missing}. Nothing was drawn. Pass a state of the Cook task.")
        robot, crates, crate_on, pillars, held, stage, timer, fault, pot, counter = (state[k] for k in DRAW_KEYS)
        e, n, dev = crates.shape[0], crates.shape[1], crates.device
        a = spec.arena_half
        xy, u = robot[:, :2], torch.stack((torch.cos(robot[:, 2]), torch.sin(robot[:, 2])), dim=-1)
        rows = torch.arange(e, device=dev)

        def rgb(name: str) -> Tensor:
            code = PAINT[name]
            return torch.tensor([int(code[i : i + 2], 16) for i in (1, 3, 5)], dtype=torch.uint8, device=dev)

        def table(names) -> Tensor:
            return torch.tensor([COLOURS[k] for k in names], dtype=torch.uint8, device=dev).reshape(-1, 3)

        def col(like: Tensor, value: float) -> Tensor:
            return torch.full((*like.shape[:-1], 1), value, device=dev)

        def pick(mask: Tensor, yes: Tensor, no: Tensor) -> Tensor:
            return torch.where(mask[..., None], yes, no)

        # The pot fill: the stage colour, brown after a wrong order, black after a burn.
        fills = torch.stack([rgb(f"fill_{k}") for k in range(4)] + [rgb("fill_0")])
        fill = pick(fault == BURNT, rgb("black"), pick(fault == WRONG_ORDER, rgb("fill_wrong"), fills[stage]))
        fill_show = ((stage != 4) | (fault > 0))[:, None]

        # The clock: an orange arc grows in stage 2, a red arc shrinks in stage 3.
        k = torch.arange(CLOCK_SEGMENTS, device=dev, dtype=torch.float32)
        step = 2 * math.pi / CLOCK_SEGMENTS
        ends = torch.stack((torch.cos(k * step), torch.sin(k * step), torch.cos((k + 1) * step), torch.sin((k + 1) * step)), dim=-1)
        clock = pot.repeat(1, 2)[:, None, :] + CLOCK_RADIUS * ends[None]
        share = torch.where(stage == 2, timer / C.T_COOK, torch.where(stage == 3, 1 - timer / C.T_BURN, torch.zeros_like(timer, dtype=torch.float32)))
        clock_show = k[None, :] < (share * CLOCK_SEGMENTS).round()[:, None]
        clock_colour = pick(stage == 2, rgb("cook_arc"), rgb("burn_arc"))[:, None, :].expand(e, CLOCK_SEGMENTS, 3)

        # The crates: A yellow, B red, the dish white while raw, gold when done, black when burnt.
        dish = pick(fault == BURNT, rgb("black"), pick(stage >= 3, rgb("dish_done"), rgb("dish_raw")))
        crate_colour = torch.stack((rgb("a").expand(e, 3), rgb("b").expand(e, 3), dish), dim=1)
        rim = torch.cat((crates[:, DISH], col(pot, spec.crate_radius), col(pot, 0.04)), dim=-1)[:, None]

        # A raw end: a red cross of two segments on the dish.
        c = crates[:, DISH]
        r = spec.crate_radius
        cross = torch.stack((torch.cat((c - r, c + r), -1), torch.cat((c + torch.tensor([-r, r], device=dev), c + torch.tensor([r, -r], device=dev)), -1)), 1)
        cross = torch.cat((cross, torch.full((e, 2, 1), 0.05, device=dev)), dim=-1)

        if spec.body_handle == "grip":
            arm, arm_show = torch.cat((xy, xy + spec.body_reach * u), dim=-1), None
        else:
            arm = torch.cat((xy - spec.body_reach * u, crates[rows, held.clamp(min=0)]), dim=-1)
            arm_show = (held >= 0)[:, None]
        floor = torch.tensor([[-a, -a, a, a]], dtype=torch.float32, device=dev).expand(e, 1, 4)
        walls = torch.tensor(spec.walls, dtype=torch.float32, device=dev).reshape(1, -1, 4).expand(e, -1, 4)
        return (
            Shapes("floor", "box", floor.contiguous(), table(["floor"])),
            Shapes("walls", "box", walls.contiguous(), table(["static"] * len(spec.walls))),
            Shapes("pillars", "disc", torch.cat((pillars, col(pillars, spec.pillar_radius)), dim=-1), table(["static"] * pillars.shape[1])),
            Shapes("pot_fill", "disc", torch.cat((pot, col(pot, C.POT_IN)), dim=-1)[:, None], fill[:, None], fill_show),
            Shapes("pot_in", "ring", torch.cat((pot, col(pot, C.POT_IN), col(pot, 0.04)), dim=-1)[:, None], rgb("pot_ring")[None]),
            Shapes("pot_out", "ring", torch.cat((pot, col(pot, C.POT_OUT), col(pot, 0.06)), dim=-1)[:, None], rgb("pot_ring")[None]),
            Shapes("clock", "segment", torch.cat((clock, torch.full((e, CLOCK_SEGMENTS, 1), 0.05, device=dev)), dim=-1), clock_colour.contiguous(), clock_show),
            Shapes("counter", "ring", torch.cat((counter, col(counter, C.COUNTER_TOL), col(counter, 0.06)), dim=-1)[:, None], rgb("counter")[None]),
            Shapes("arm", "segment", torch.cat((arm, col(xy, 0.04)), dim=-1)[:, None], table(["arm"]), arm_show),
            Shapes(
                "held_rim", "ring", torch.cat((crates, col(crates, spec.crate_radius), col(crates, 0.3)), dim=-1),
                table(["held_rim"] * n), held[:, None] == torch.arange(n, device=dev)[None, :],
            ),
            Shapes("crates", "disc", torch.cat((crates, col(crates, spec.crate_radius)), dim=-1), crate_colour, crate_on),
            Shapes("dish_rim", "ring", rim, rgb("black")[None], crate_on[:, DISH : DISH + 1]),
            Shapes("raw_cross", "segment", cross, rgb("cross")[None].expand(2, 3).contiguous(), (fault == RAW)[:, None].expand(e, 2)),
            Shapes("body", "disc", torch.cat((xy, col(xy, spec.body_radius)), dim=-1)[:, None], table(["robot"])),
            Shapes("nose", "segment", torch.cat((xy, xy + 1.9 * spec.body_radius * u, col(xy, 0.05)), dim=-1)[:, None], table(["robot"])),
        )


TASK = Cook()
