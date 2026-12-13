"""Tests of the task Fetch (jev/design/FETCH.md section 13). Each test runs on the CPU in under 60 s.

The number in the comment above a test is the number of the test in FETCH.md section 13.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import pytest
import torch

from qwm.workshop import BODIES, WorkshopConfig, WorkshopEnv
from qwm.workshop_script import WorkshopScript
from qwm.workshop_tasks.fetch import ITEM, ROOM_GATE, ROOM_H, ROOM_S0, ROOM_S1, TASK, WEDGE, C, room_of

DEV = "cpu"
ALL = sorted(BODIES)
# The option line of FETCH.md section 15.
FETCH = dataclasses.replace(WorkshopConfig(), task="fetch", layout="fetch", arena_half=5.0, edge_margin=1.0, horizon=200, num_pillars=1)
P0, P1 = (-2.6, 2.5), (-3.5, -3.0)  # pads of the aimed cases: P0 is 2.3 m from G0
BAY = (-2.5, -1.0)
FLOOR = 0.9
PRESSED_FLOOR = 100  # test 2: row steps with a disc at a closed gate; measured 237 (omni) to 4,610 (fork)


def make(body: str = "omni", n: int = 1, seed: int = 0, **opts: object) -> WorkshopEnv:
    return WorkshopEnv(n, body, DEV, dataclasses.replace(FETCH, **opts), seed=seed)


def place(env: WorkshopEnv, robot, wedge, item, heading: float = 0.0, room: int = 0) -> None:
    """Write one aimed scene into every row. The gates follow the pads, as after a step."""
    env.robot[:] = torch.tensor([robot[0], robot[1], heading])
    env.crates[:, WEDGE] = torch.tensor(wedge)
    env.crates[:, ITEM] = torch.tensor(item)
    env.pads[:] = torch.tensor([P0, P1])
    env.home_bay[:] = torch.tensor(BAY)
    env.item_room[:] = room
    env.held[:] = -1
    env.step_count[:] = 0
    env.gate_closed = ~TASK.pad_on(env)


def act(env: WorkshopEnv, a0: float, a1: float, hold: float) -> torch.Tensor:
    return torch.tensor([a0, a1, hold]).expand(env.num_envs, 1, 3).clone()


def penetration(env: WorkshopEnv, centres: torch.Tensor, radius: float) -> torch.Tensor:
    """Return [E, D]: the depth of each disc in the walls and the closed gates (0 when outside)."""
    depth = torch.zeros(centres.shape[:2])
    for box in env.walls:
        depth = torch.maximum(depth, radius - env._box_distance(centres, box))
    for g in range(env.num_gates):
        pen = radius - env._box_distance(centres, env.gates[g])
        depth = torch.maximum(depth, torch.where(env.gate_closed[:, g, None], pen, torch.zeros_like(pen)))
    return depth.clamp(min=0.0)


def box_free(env: WorkshopEnv, g: int) -> torch.Tensor:
    """Return [E]: the box of gate g is free of the robot, each crate, and a tow link (KIT.md 5.2)."""
    box, room = env.gates[g], 0.02
    robot_in = env._box_distance(env.robot[:, :2], box) < env.body.radius + room
    crate_in = (env._box_distance(env.crates, box) < env.cfg.crate_radius + room).any(dim=1)
    return ~(robot_in | crate_in | link_in_box(env, box, room))


def link_in_box(env: WorkshopEnv, box: torch.Tensor, room: float) -> torch.Tensor:
    """Return [E]: a tow link has a point within `room` of the box."""
    if env.body.handle != "tow":
        return torch.zeros(env.num_envs, dtype=torch.bool)
    hitch, crate = env.handle_point(), env.crates[env._rows, env.held.clamp(min=0)]
    share = torch.linspace(0.0, 1.0, 41)[None, :, None]
    points = hitch[:, None, :] + share * (crate - hitch)[:, None, :]
    return (env.held >= 0) & (env._box_distance(points, box) < room).any(dim=1)


def noisy_run(env: WorkshopEnv, steps: int, noise: float, check) -> None:
    """Step the script with noise and call check(env, ended) after each step."""
    script = WorkshopScript(env, noise=noise, seed=5)
    for _ in range(steps):
        _, _, terminated, truncated, _ = env.step(script.act())
        check(env, terminated | truncated)


# ---- 1. contract ----------------------------------------------------------------------------


def test_the_contract_of_the_task():
    for pillars in (0, 1, 2):
        env = make(n=2, num_pillars=pillars)
        assert env.local_dim == 24 + 2 * pillars
        obs, _, _, _, info = env.step(act(env, 0.0, 0.0, -1.0))
        assert obs["local"].shape == (2, 1, 24 + 2 * pillars)
        assert info["failed"].dtype == torch.bool and info["failed"].shape == (2,)
    state = env.state()
    for name in ("pads", "home_bay", "item_room"):
        assert torch.equal(state[name], getattr(env, name)) and name in env._SAVED
    for bad in ({"arena_half": 4.5}, {"edge_margin": 1.8}, {"num_pillars": 3}, {"horizon": 0}):
        with pytest.raises(ValueError, match="Fetch"):
            make(**bad)
    with pytest.raises(ValueError, match="num_crates"):
        make(num_crates=2)  # a field of Deliver


# ---- 2. a closed gate is a wall ---------------------------------------------------------------


@pytest.mark.parametrize("body", ALL)
def test_a_closed_gate_stops_bodies_and_crates(body):
    # The noisy script makes the gates open and close, and it drives the robot to the gates.
    env = make(body, 64, seed=2, num_pillars=2)
    worst, pressed = [0.0], [0]

    def check(env, ended):
        robot = penetration(env, env.robot[:, None, :2], env.body.radius)
        crates = penetration(env, env.crates, env.cfg.crate_radius)
        worst[0] = max(worst[0], float(robot.max()), float(crates.max()))
        # A closed gate is always present (the wrong gate), so count only a closed gate that a disc touches.
        for g in range(2):
            box = env.gates[g]
            near = env._box_distance(env.robot[:, :2], box) < env.body.radius + 0.05
            near |= (env._box_distance(env.crates, box) < env.cfg.crate_radius + 0.05).any(dim=1)
            pressed[0] += int((near & env.gate_closed[:, g] & ~ended).sum())

    noisy_run(env, 2000, 1.0, check)
    assert worst[0] <= 0.07, worst[0]
    assert pressed[0] >= PRESSED_FLOOR, pressed[0]


@pytest.mark.parametrize("body", ALL)
def test_an_open_gate_lets_a_body_and_a_crate_pass(body):
    env = make(body, num_pillars=0)
    place(env, (-2.5, 2.5), P0, (-1.6, 2.5))  # the wedge on P0 opens G0; the item is ahead of the robot
    for _ in range(40):
        env.step(act(env, 1.0, 0.0, -1.0))
    assert not bool(env.gate_closed[0, 0])
    assert float(env.crates[0, ITEM, 0]) > 0.3 + env.cfg.crate_radius
    assert float(env.robot[0, 0]) > 0.3 + env.body.radius


# ---- 3. a crate on a pad opens its gate ------------------------------------------------------


def test_a_crate_on_a_pad_opens_its_gate_and_the_robot_does_not():
    env = make("omni", num_pillars=0)
    place(env, P1, (-2.0, 0.0), (2.5, 2.5))  # the robot centre on P1, no crate on a pad
    env.gate_closed[:] = True
    env.step(act(env, 0.0, 0.0, -1.0))
    assert env.gate_closed[0].tolist() == [True, True]
    env.crates[0, WEDGE] = torch.tensor(P0)
    env.step(act(env, 0.0, 0.0, -1.0))
    assert env.gate_closed[0].tolist() == [False, True]  # in the same step
    env.robot[0, :2] = torch.tensor([-1.5, 0.0])
    env.crates[0, ITEM] = torch.tensor(P1)  # the item opens a gate too: any crate turns a pad on
    env.step(act(env, 0.0, 0.0, -1.0))
    assert env.gate_closed[0].tolist() == [False, False]


# ---- 4. a gate closes only on a free box -----------------------------------------------------


def test_a_gate_waits_for_a_free_box_and_then_closes_at_once():
    env = make("omni", num_pillars=0)
    place(env, (0.0, 2.5), P0, (2.5, -2.5))  # the robot in the box of G0, the wedge on P0
    env.crates[0, WEDGE] = torch.tensor([-2.0, 0.0])  # the wedge leaves the pad
    env.step(act(env, 0.0, 0.0, -1.0))
    assert not bool(env.gate_closed[0, 0])
    env.robot[0, :2] = torch.tensor([-1.5, 2.5])
    env.crates[0, ITEM] = torch.tensor([0.0, 2.0])  # now a crate holds the box
    env.step(act(env, 0.0, 0.0, -1.0))
    assert not bool(env.gate_closed[0, 0])
    env.crates[0, ITEM] = torch.tensor([2.5, 2.5])
    env.step(act(env, 0.0, 0.0, -1.0))
    assert bool(env.gate_closed[0, 0])  # the first step with a free box
    # A tow link across the box, with the car and the crate both outside it.
    car = make("car", num_pillars=0)
    place(car, (1.2, 2.5), (-3.0, 0.0), (-1.0, 2.5), heading=0.0)
    car.gate_closed[:] = False
    car.held[:] = ITEM
    TASK.rules(car)
    assert not bool(car.gate_closed[0, 0])
    car.held[:] = -1
    TASK.rules(car)
    assert bool(car.gate_closed[0, 0])


@pytest.mark.parametrize("body", ["omni", "car", "reach"])
def test_in_script_runs_each_free_box_closes_and_no_gate_closes_on_a_part(body):
    env = make(body, 64, seed=3, num_pillars=2)
    late, changes = [0], [0]
    previous = [env.gate_closed.clone()]

    def check(env, ended):
        want = ~TASK.pad_on(env)
        for g in range(2):
            free = box_free(env, g)
            late[0] += int((want[:, g] & free & ~env.gate_closed[:, g] & ~ended).sum())
        changes[0] += int((env.gate_closed != previous[0])[~ended].sum())
        previous[0] = env.gate_closed.clone()

    noisy_run(env, 300, 0.3, check)
    assert late[0] == 0
    assert changes[0] > 0


@pytest.mark.parametrize("body", ["omni", "car"])
def test_under_random_actions_no_gate_closes_on_a_part(body):
    # Random actions near G0 at each step. Every 6 steps the test puts the wedge on P0 or takes it off,
    # so G0 opens and wants to close many times while the robot, the crates, or a tow link are near it.
    n = 64
    env = make(body, n, seed=9, num_pillars=0, horizon=1000)
    gen = torch.Generator().manual_seed(9)
    place(env, (-0.9, 2.5), P0, (0.9, 2.5))
    env.robot[:, :2] += (torch.rand(n, 2, generator=gen) - 0.5) * torch.tensor([1.0, 1.2])
    env.robot[:, 2] = (torch.rand(n, generator=gen) * 2 - 1) * math.pi
    count = {"closed_on_part": 0, "late": 0, "closes": 0, "held": 0}
    action = torch.zeros(n, 1, 3)
    for t in range(300):
        if t % 6 == 0:
            env.held[env.held == WEDGE] = -1  # a held wedge follows the grip, so let go of it first
            env.crates[:, WEDGE] = env.pads[:, 0] if (t // 6) % 2 == 0 else env.home_bay
        if t % 3 == 0:
            action = torch.rand(n, 1, 3, generator=gen) * 2 - 1
        before = env.gate_closed.clone()
        _, _, terminated, truncated, _ = env.step(action)
        go = ~(terminated | truncated)
        want = ~TASK.pad_on(env)
        for g in range(2):
            free, closed = box_free(env, g), env.gate_closed[:, g]
            count["closed_on_part"] += int((closed & ~before[:, g] & ~free & go).sum())
            count["late"] += int((want[:, g] & free & ~closed & go).sum())
            count["closes"] += int((closed & ~before[:, g] & go).sum())
            count["held"] += int((want[:, g] & ~free & ~closed & go).sum())
    assert count["closed_on_part"] == 0 and count["late"] == 0, count
    assert count["closes"] >= 50 and count["held"] >= 50, count


# ---- 5. a tow link cannot span a closed gate --------------------------------------------------


def test_a_tow_link_cannot_span_a_closed_gate():
    car = make("car", num_pillars=0)
    # The car faces away from S0, so its hitch is near the box. The item is in S0, across G0.
    place(car, (-0.9, 2.5), (-2.0, 0.0), (0.65, 2.5), heading=math.pi)
    assert bool(car.gate_closed[0, 0])
    car.held[:] = ITEM
    car.step(act(car, 0.5, 0.0, 1.0))
    assert int(car.held[0]) == -1  # the link of 1.3 m broke
    assert float(car.crates[0, ITEM, 0]) > 0.3


def test_in_car_runs_no_link_spans_a_closed_gate():
    env = make("car", 64, seed=4, num_pillars=2)
    spans, towed = [0], [0]

    def check(env, ended):
        towed[0] += int((env.held == ITEM).sum())
        for g in range(2):
            span = link_in_box(env, env.gates[g], 0.0) & env.gate_closed[:, g]
            spans[0] += int(span.sum())

    noisy_run(env, 300, 0.2, check)
    assert spans[0] == 0
    assert towed[0] > 0


# ---- 6. the arm of reach across a closed gate -------------------------------------------------


def test_reach_grips_across_a_gate_but_cannot_pull_the_item_through():
    env = make("reach", num_pillars=0)
    place(env, (-0.6, 2.5), P0, (0.65, 2.5))  # the wedge on P0: G0 is open
    assert not bool(env.gate_closed[0, 0])
    env.crates[0, WEDGE] = torch.tensor([-2.0, 0.0])  # the wedge leaves the pad
    env.step(act(env, 0.0, 0.0, 1.0))
    assert int(env.held[0]) == ITEM
    assert bool(env.gate_closed[0, 0])  # the gate closes under the arm
    for _ in range(20):
        env.step(act(env, -1.0, 0.0, 1.0))
    assert float(env.crates[0, ITEM, 0]) > 0.3 + env.cfg.crate_radius - 0.07


def test_reach_cannot_turn_or_sweep_the_item_through_a_closed_gate():
    env = make("reach", num_pillars=0)
    place(env, (-0.6, 2.5), (-2.0, 0.0), (0.65, 2.5))  # the wedge off its pad: G0 is closed
    env.step(act(env, 0.0, 0.0, 1.0))
    assert int(env.held[0]) == ITEM and bool(env.gate_closed[0, 0])
    # Turns on the spot, then arcs: each one swings the arm and moves the item along the gate.
    moves = [(0.0, 1.0)] * 8 + [(0.0, -1.0)] * 16 + [(0.6, 1.0)] * 8 + [(-0.6, -1.0)] * 8 + [(1.0, 0.5)] * 6
    for a0, a1 in moves:
        _, _, terminated, _, _ = env.step(act(env, a0, a1, 1.0))
        assert not bool(terminated[0]) and bool(env.gate_closed[0, 0])
        assert float(env.crates[0, ITEM, 0]) > 0.3 + env.cfg.crate_radius - 0.07, (a0, a1)
        assert float(env.robot[0, 0]) < -0.3


# ---- 7. trapped -----------------------------------------------------------------------------


def omni_to(env: WorkshopEnv, target, hold: float, crate: int | None = None) -> None:
    """Drive the omni robot, or the crate that it holds, straight to target. The scene must not end."""
    for _ in range(60):
        point = env.robot[0, :2] if crate is None else env.crates[0, crate]
        gap = torch.tensor(target) - point
        if float(gap.norm()) < 0.05:
            return
        step = env.body.v_max * env.cfg.dt  # the distance of one step at full speed
        _, _, terminated, truncated, _ = env.step(act(env, *(gap / step).tolist(), hold))
        assert not bool(terminated[0] | truncated[0]), f"the scene ended on the way to {target}"
    raise AssertionError(f"the robot did not reach {target}: {point.tolist()}")


def omni_grip(env: WorkshopEnv, crate: int) -> None:
    """Go to the near side of a crate and grip it."""
    c = env.crates[0, crate]
    side = env.robot[0, :2] - c
    omni_to(env, (c + 0.52 * side / side.norm()).tolist(), -1.0)
    env.step(act(env, 0.0, 0.0, 1.0))
    assert int(env.held[0]) == crate


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_robot_from_a_reset_can_become_trapped(seed):
    # The route of FETCH.md section 4: a crate holds the gate open while the wedge leaves its pad.
    env = make("omni", seed=seed)
    k = int(env.item_room[0])
    gy = 2.5 if k == 0 else -2.5  # the y of the centre of the correct gate
    pad = env.pads[0, k].clone()
    omni_grip(env, WEDGE)  # (1) the wedge onto the correct pad
    omni_to(env, pad.tolist(), 1.0, crate=WEDGE)
    env.step(act(env, 0.0, 0.0, -1.0))
    assert not bool(env.gate_closed[0, k])
    for point in ((-1.0, gy), (1.0, gy)):  # (2) through the gate to the item
        omni_to(env, point, -1.0)
    omni_grip(env, ITEM)
    for point in ((1.0, gy), (0.0, gy)):  # the item to the centre of the gate box
        omni_to(env, point, 1.0, crate=ITEM)
    env.step(act(env, 0.0, 0.0, -1.0))
    omni_to(env, (-1.2, gy + math.copysign(0.62, gy)), -1.0)  # (3) beside the item into H
    omni_grip(env, WEDGE)  # (4) the wedge 1.2 m off the pad, away from the gate
    away = pad - torch.tensor([0.0, gy])
    omni_to(env, (pad + 1.2 * away / away.norm()).clamp(-4.3, 4.3).tolist(), 1.0, crate=WEDGE)
    env.step(act(env, 0.0, 0.0, -1.0))
    assert not bool(TASK.pad_on(env)[0, k]) and not bool(env.gate_closed[0, k])  # the item holds the box
    omni_to(env, (-1.2, gy), -1.0)  # (5) push the item east into the store room and follow it
    for _ in range(20):
        _, reward, terminated, _, info = env.step(act(env, 1.0, 0.0, -1.0))
        if bool(terminated[0]):
            break
    assert bool(terminated[0]) and bool(info["failed"][0]) and not bool(info["success"][0])
    assert float(reward[0]) == 0.0
    assert int(env.step_count[0]) == 0  # the next scene started


def test_a_failure_wins_over_a_success_in_the_same_step():
    # The task can make this state. reach holds the item in B from the box of G0 while the wedge is
    # off its pad (the route above gives such a state). In one step it lets go and reverses into S0:
    # the item is in B and free, and G0 closes behind the robot.
    def end(a0: float):
        env = make("reach", num_pillars=0)
        place(env, (0.45, 2.5), (-2.0, 0.0), (-0.85, 2.5), heading=math.pi)
        env.home_bay[:] = torch.tensor([-1.15, 2.5])
        env.gate_closed[:, 0] = False  # the robot holds the box
        _, reward, terminated, _, info = env.step(act(env, a0, 0.0, -1.0))
        return bool(terminated[0]), float(reward[0]), bool(info["failed"][0]), bool(info["success"][0])

    assert end(0.0) == (True, 1.0, False, True)  # the robot stays in the box: a success
    assert end(-1.0) == (True, 0.0, True, False)  # the robot leaves the box: trapped, and no success


# ---- 8. layout ------------------------------------------------------------------------------


def check_gaps(env: WorkshopEnv, robot: torch.Tensor, points: torch.Tensor, pillars: torch.Tensor) -> None:
    """robot [E, 2], points [E, 5, 2] (wedge, P0, P1, B, item), pillars [E, M, 2]."""
    every = torch.cat((robot[:, None], points, pillars), dim=1)
    eps = 1e-5
    assert float(every.abs().max()) <= C.arena_half - C.edge_margin + eps
    wall = env._wall_distance(every, doors=True)
    need = torch.tensor([0.8, 0.8, C.pad_gap, C.pad_gap, 0.8, 0.8] + [1.6] * pillars.shape[1])
    assert bool((wall >= need - eps).all()), float((wall - need).min())
    dist = torch.linalg.vector_norm(every[:, :, None] - every[:, None, :], dim=-1)
    dist = dist + torch.eye(every.shape[1]) * 99
    assert float(dist.min()) >= 1.1 - eps
    home = room_of(torch.cat((robot[:, None], points[:, :4], pillars), dim=1))
    assert bool((home == ROOM_H).all())


def test_the_layout_keeps_each_gap(monkeypatch):
    env = make("diff", 1024, seed=7)

    def no_fixed_layout(env):
        raise AssertionError("The core asked for a fixed layout. With walls it must sample the scene again.")

    monkeypatch.setattr(env.task, "fallback", no_fixed_layout)
    env.fallback_layouts = 0
    rooms, items = [], []
    for _ in range(4):
        env.reset()
        points = torch.cat((env.crates[:, WEDGE, None], env.pads, env.home_bay[:, None], env.crates[:, ITEM, None]), dim=1)
        check_gaps(env, env.robot[:, :2], points, env.pillars)
        rooms.append(env.item_room.clone())
        items.append(room_of(env.crates[:, ITEM]))
        assert env.gate_closed.all()
    room, item = torch.cat(rooms), torch.cat(items)
    assert abs(float(room.float().mean()) - 0.5) <= 0.03
    assert bool((item == torch.where(room == 0, ROOM_S0, ROOM_S1)).all())
    # No scene got a fixed layout (fallback raises above). The counter holds the scenes that the core
    # sampled again: the pillars of the core, which reset discards, found no place (FETCH.md section 15).
    assert env.fallback_layouts / 4096 < 0.03, env.fallback_layouts
    monkeypatch.undo()
    for pillars in (0, 1, 2):
        fixed = TASK.fallback(make(num_pillars=pillars))
        m = pillars
        for mirror in (1.0, -1.0):
            rows = fixed.clone()
            rows[-1, 1] *= mirror
            points = rows[[3 + m, 1, 2, 4 + m, 5 + m]]  # wedge, P0, P1, B, item
            check_gaps(env, rows[None, 0], points[None], rows[None, 3 : 3 + m])


# ---- 9. restore -----------------------------------------------------------------------------


def test_a_restore_replays_bit_for_bit_across_a_gate_close_and_a_reset():
    env = make("diff", 16, seed=8, horizon=60, num_pillars=2)
    script = WorkshopScript(env, noise=0.3, seed=1)
    for _ in range(40):
        env.step(script.act())
    saved = env.snapshot()
    actions, closes, resets = [], 0, 0

    def play(record: bool) -> list[dict[str, torch.Tensor]]:
        nonlocal closes, resets
        trace = []
        for k in range(50):
            if record:
                actions.append(script.act())
            before = env.gate_closed.clone()
            _, _, terminated, truncated, _ = env.step(actions[k])
            closes += int((env.gate_closed & ~before).sum())
            resets += int((terminated | truncated).sum())
            trace.append({name: getattr(env, name).clone() for name in env._SAVED})
        return trace

    first = play(True)
    assert closes > 0 and resets > 0
    env.restore(saved)
    second = play(False)
    for a, b in zip(first, second):
        for name in env._SAVED:
            assert torch.equal(a[name], b[name]), name


# ---- 10. observation and target -------------------------------------------------------------


def test_the_observation_and_the_target_follow_the_tables():
    env = make("omni", 4, num_pillars=1)
    place(env, (-1.5, 0.0), (-2.0, 1.5), (2.5, -2.5), room=1)
    env.robot[:, 2] = torch.tensor([0.0, 1.0, -2.0, 3.0])
    env.step_count[:] = torch.tensor([0, 37, 100, 199])
    env.pillars[:, 0] = torch.tensor([-3.6, 0.5])
    a = env.cfg.arena_half
    env.held[1] = WEDGE  # stage W with the wedge
    env.held[2] = ITEM  # stage I with the item (the robot holds it across the open gate)
    env.gate_closed[2:, 1] = False  # rows 2 and 3: the correct gate G1 is open
    obs, state = env._observe()["local"][:, 0], env.state()
    xy = env.robot[:, :2]
    wedge, item, pad, bay = env.crates[:, WEDGE], env.crates[:, ITEM], env.pads[:, 1], env.home_bay
    goals = (wedge - xy, pad - xy, bay - xy, item - xy)
    vec_a = (wedge - xy, wedge - xy, item - xy, item - xy)
    vec_b = (pad - wedge, pad - wedge, bay - item, bay - item)
    share = torch.tensor([0.0, 0.0, 1 / 3, 1 / 3])
    assert obs.shape == (4, 26)
    for r in range(4):
        # The core columns: place, heading, held flag, goal, time, pillar, and gates.
        theta = float(env.robot[r, 2])
        assert torch.allclose(obs[r, 0:2], xy[r] / a)
        assert torch.allclose(obs[r, 2:4], torch.tensor([math.cos(theta), math.sin(theta)]))
        assert float(obs[r, 4]) == float(env.held[r] >= 0)
        assert math.isclose(float(obs[r, 21]), int(env.step_count[r]) / env.cfg.horizon, rel_tol=1e-6)
        assert torch.allclose(obs[r, 22:24], (env.pillars[r, 0] - xy[r]) / a)
        assert torch.equal(obs[r, 24:26], env.gate_closed[r].float())
        assert torch.allclose(obs[r, 5:7], goals[r][r] / a)
        assert torch.allclose(obs[r, 7:9], goals[r][r] / torch.linalg.vector_norm(goals[r][r]))
        task = torch.cat([(p[r] - xy[r]) / a for p in (wedge, item, bay, env.pads[:, 0], env.pads[:, 1])])
        held = torch.tensor([float(env.held[r] == WEDGE), float(env.held[r] == ITEM)])
        assert torch.allclose(obs[r, 9:21], torch.cat((task, held)))
        target = torch.cat((vec_a[r][r] / a, vec_b[r][r] / a, torch.tensor([float(env.held[r] >= 0), float(share[r])])))
        assert torch.allclose(state["decoder_target"][r, 0], target), r
    assert TASK.stage(env).tolist() == [0, 0, 1, 1]


# ---- 11. script floor -----------------------------------------------------------------------


def script_success(body: str, noise: float, n: int = 256) -> tuple[float, int]:
    env = make(body, n, seed=1)
    script = WorkshopScript(env, noise=noise, seed=1)
    done = torch.zeros(n, dtype=torch.bool)
    solved, trapped = done.clone(), done.clone()
    for _ in range(env.cfg.horizon):
        action = script.act()
        assert torch.isfinite(action).all() and float(action.abs().max()) <= 1.0
        _, _, terminated, truncated, info = env.step(action)
        solved |= ~done & terminated & ~info["failed"]
        trapped |= ~done & info["failed"]
        done |= terminated | truncated
    assert bool(done.all())
    return float(solved.float().mean()), int(trapped.sum())


@pytest.mark.parametrize("body", ALL)
def test_the_script_solves_fetch(body):
    success, trapped = script_success(body, 0.0)
    assert success >= FLOOR, success
    assert trapped == 0


# ---- 12. learner ----------------------------------------------------------------------------


@pytest.mark.parametrize("body", ALL)
def test_the_learner_updates_on_fetch(body):
    from qwm.belief import BeliefConfig
    from qwm.buffer import Buffer
    from qwm.rlpd import Agent, RLPDConfig
    from qwm.rollout import Runner
    from qwm.search import SearchConfig

    torch.manual_seed(0)
    env = make(body, 4)
    agent = Agent(env.types, RLPDConfig(local_dim=env.local_dim), DEV)
    prior = Buffer(4, 64, env.types, DEV, 0, env.local_dim)
    scripted = Runner(env, prior, BeliefConfig(lag=1))
    script = WorkshopScript(env, noise=0.2)
    for _ in range(20):
        scripted.step("scripted", scripted=script)
    online = Buffer(4, 64, env.types, DEV, 0, env.local_dim)
    runner = Runner(env, online, BeliefConfig(lag=1), agent.nets, "belief")
    for _ in range(20):
        runner.step("sample")
    for _ in range(5):
        out = agent.update(prior, online)
    assert all(math.isfinite(float(v)) for v in out.values())
    runner.step("search", search_cfg=SearchConfig())


# ---- 13. Deliver does not change ------------------------------------------------------------


def test_deliver_gives_the_states_of_the_baseline(tmp_path: Path):
    # The golden test runs the layouts "open" and "door" of Deliver against the baseline code.
    import test_workshop_golden as golden

    golden.test_deliver_gives_the_tensors_of_the_baseline(tmp_path)


# ---- 14. events -----------------------------------------------------------------------------


def run_events(env: WorkshopEnv, actions, seen: dict[str, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
    """Step the actions and return the flags of each event, combined over the steps with or."""
    seen = {} if seen is None else seen
    for a in actions:
        before = env.state()
        _, _, terminated, truncated, info = env.step(act(env, *a))
        flags = TASK.events(env, before, terminated | truncated, info["failed"], truncated)
        for name, value in flags.items():
            if name in ("robot_room", "item_room_now"):
                seen.setdefault(name, set()).update(value.tolist())
            elif name in ("grip_place", "release_place"):
                continue
            elif value.dtype == torch.long:
                seen[name] = seen.get(name, torch.zeros_like(value, dtype=torch.bool)) | (value >= 0)
            else:
                seen[name] = seen.get(name, torch.zeros_like(value)) | value
    return seen


def test_each_event_flag_is_true_in_an_aimed_case():
    seen: dict = {}
    env = make("omni", num_pillars=0)
    # The robot stands in G0 while the wedge leaves P0: the gate is held, then it closes.
    place(env, (0.0, 2.5), P0, (2.5, 2.5))
    env.gate_closed[:] = True  # the step opens G0
    run_events(env, [(0, 0, -1)], seen)
    env.crates[0, WEDGE] = torch.tensor([-1.0, 1.5])
    run_events(env, [(0, 0, -1)], seen)
    env.robot[0, :2] = torch.tensor([-1.5, 2.5])
    run_events(env, [(0, 0, -1)], seen)
    # The robot pushes the wedge off P0, then grips it and lets it go.
    place(env, (-3.4, 2.5), P0, (2.5, 2.5))
    run_events(env, [(1, 0, -1)] * 4 + [(0, 0, 1), (0, 0, -1)], seen)
    # The wedge is on P0 and opens the wrong gate (the item room is S1). The robot pushes the item through G0.
    place(env, (-1.5, 2.5), P0, (-1.0, 2.5), room=1)
    run_events(env, [(1, 0, -1)] * 12, seen)
    # The robot and the wedge in the open box of G0: the robot goes into S0 and is trapped.
    place(env, (-0.2, 2.5), (0.3, 2.5), (2.5, -2.5))
    env.gate_closed[:, 0] = False
    run_events(env, [(1, 0, 1)] * 12, seen)
    short = make("omni", num_pillars=0, horizon=3)
    run_events(short, [(0, 0, -1)] * 3, seen)
    flags = ("pad_on", "gate_opened", "gate_closed_now", "gate_held", "wedge_left_pad", "wedge_contact", "grip_taken",
             "released", "wrong_room_entered", "item_moved_unheld", "trapped", "timeout")
    missing = [f for f in flags if not bool(seen[f].any())]
    assert not missing, missing
    assert {ROOM_H, ROOM_GATE, ROOM_S0} <= seen["robot_room"]
    assert {ROOM_H, ROOM_S0, ROOM_S1} <= seen["item_room_now"]


def test_each_event_flag_stays_false_in_a_near_case():
    env = make("omni", num_pillars=0)

    def off(seen: dict, *names: str) -> None:
        for name in names:
            assert not bool(seen[name].any()), name

    # The robot centre on P1 tries to grip with no crate in range: no pad, gate, grip, or release event.
    place(env, P1, (-2.6, 1.6), (2.5, 2.5))
    seen = run_events(env, [(0, 0, 1)] * 3)
    off(seen, "pad_on", "gate_opened", "gate_closed_now", "gate_held", "grip_taken", "released", "item_moved_unheld",
        "trapped", "timeout")
    # The wedge stays on P0: G0 is open from the start, so it does not open again and is not held.
    place(env, (-1.5, 0.0), P0, (2.5, 2.5))
    seen = run_events(env, [(0, 0, -1)] * 3)
    assert bool(seen["pad_on"][0, 0])
    off(seen, "gate_opened", "gate_held", "wedge_left_pad")
    # The robot holds the box of G0 with the pad off: G0 is held, and it does not close.
    place(env, (0.0, 2.5), (-2.0, 0.0), (2.5, -2.5))
    env.gate_closed[:, 0] = False
    seen = run_events(env, [(0, 0, -1)] * 3)
    assert bool(seen["gate_held"][0, 0])
    off(seen, "gate_closed_now")
    # The robot touches the wedge on P0 with a short push, and the wedge stays on the pad.
    place(env, (-3.12, 2.5), P0, (2.5, 2.5))
    seen = run_events(env, [(0.3, 0, -1)])
    assert float(env.crates[0, WEDGE, 0]) > P0[0] + 0.01  # the push moved it
    off(seen, "wedge_left_pad", "wedge_contact")
    # The robot pushes the wedge off the wrong pad P1 (the item room is S0): G1 closes, no wedge event.
    place(env, (-4.1, -3.0), P1, (2.5, 2.5))
    seen = run_events(env, [(1, 0, -1)] * 4)
    assert bool(seen["gate_closed_now"][0, 1])
    off(seen, "wedge_left_pad", "wedge_contact")
    # The robot grips the item in S0 and carries it: the grip holds, and the item never moves unheld.
    place(env, (1.9, 2.5), P0, (2.5, 2.5))
    seen = run_events(env, [(0, 0, 1)] + [(0, 1, 1)] * 3)
    assert bool(seen["grip_taken"].any()) and float(env.crates[0, ITEM, 1]) > 2.7
    off(seen, "released", "item_moved_unheld", "wrong_room_entered", "trapped")
    # The robot enters the correct room S0 through the open gate: no wrong room, and no trap.
    place(env, (-1.0, 2.5), P0, (2.5, -2.5))
    seen = run_events(env, [(1, 0, -1)] * 6)
    assert ROOM_S0 in seen["robot_room"]
    off(seen, "wrong_room_entered", "trapped")
    # The step before the horizon is not a timeout.
    short = make("omni", num_pillars=0, horizon=3)
    seen = run_events(short, [(0, 0, -1)] * 2)
    off(seen, "timeout")


# ---- the picture ----------------------------------------------------------------------------


def test_the_picture_shows_the_gates_and_the_pads():
    from qwm.camera import Camera, SceneSpec, render

    env = make("car", 2, num_pillars=1)
    place(env, (-1.5, 0.0), P0, (2.5, 2.5))
    env.gate_closed[1] = True
    spec = SceneSpec.from_env(env)
    draw = TASK.draw(env.state(), spec)
    names = [s.name for s in draw]
    assert names.index("gates_closed") < names.index("crates") < names.index("body")
    show = {s.name: s.show for s in draw}
    assert show["gates_closed"].tolist() == [[False, True], [True, True]]
    assert show["pads_on"].tolist() == [[True, False], [True, False]]
    image = render(draw, Camera(pixels=64, half_view=spec.arena_half + 0.25))
    assert image.shape[0] == 2 and not torch.equal(image[0], image[1])
    with pytest.raises(ValueError, match="pads"):
        TASK.draw({k: v for k, v in env.state().items() if k != "pads"}, spec)


def test_the_picture_of_a_record_frame_equals_the_picture_of_the_live_state():
    """A record frame holds each value that Fetch.draw needs, so the two pictures are equal pixel for pixel."""
    import os
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "jev", "workshop"))
    import record_scenes

    from qwm.camera import Camera, SceneSpec, gather_frames, render
    from qwm.workshop_tasks.fetch import DRAW_KEYS

    horizon, frame, n = 8, 5, 2
    env = record_scenes.RecordingEnv(n, "reach", DEV, dataclasses.replace(FETCH, horizon=horizon), seed=0)
    # Row 0 has the wedge on P0, so G0 is open. In row 1 the wedge is off its pad. Each robot grips the item.
    place(env, (-1.6, 2.5), P0, (-0.4, 2.5))
    env.crates[1, WEDGE] = torch.tensor([-2.0, 0.0])
    env.gate_closed = ~TASK.pad_on(env)
    live = None
    for t in range(horizon):
        if t == frame:
            live = env.state()
        env.step(act(env, -0.3, 0.2, 1.0))  # the record keeps the action as a float
    assert live["gate_closed"].tolist() == [[False, True], [True, True]] and live["held"].tolist() == [ITEM, ITEM]
    data = record_scenes.collect(env, torch.zeros(n, dtype=torch.bool), seed=0)

    # The record keeps the pillars once for each scene, and each task tensor as task_<name>.
    frame_keys = [k if k in data else f"task_{k}" for k in DRAW_KEYS if k != "pillars"]

    def picture(index: int) -> torch.Tensor:
        frames = gather_frames(data, frame_keys, ["pillars"], torch.arange(n), torch.full((n, 1), index), DEV)
        state = {k.removeprefix("task_"): v[:, 0] for k, v in frames.items()}
        return render(TASK.draw(state, SceneSpec.from_env(env)), cam)

    cam = Camera(64, 5.25)
    assert torch.equal(picture(frame), render(TASK.draw(live, SceneSpec.from_env(env)), cam))
    assert not torch.equal(picture(frame - 1), picture(frame))  # the robot moves, so the frame number counts
