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
    worst, closed = [0.0], [0]

    def check(env, ended):
        robot = penetration(env, env.robot[:, None, :2], env.body.radius)
        crates = penetration(env, env.crates, env.cfg.crate_radius)
        worst[0] = max(worst[0], float(robot.max()), float(crates.max()))
        closed[0] += int(env.gate_closed.sum())

    noisy_run(env, 2000, 1.0, check)
    assert worst[0] <= 0.07, worst[0]
    assert closed[0] > 0


@pytest.mark.parametrize("body", ["omni", "diff"])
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


# ---- 7. trapped -----------------------------------------------------------------------------


def test_a_robot_in_a_store_room_behind_a_closed_gate_is_trapped():
    # The pad is 2.2 m or more from the gate, so the gate closes as soon as the wedge leaves the pad.
    # A robot can carry the wedge through the gate only when a crate holds the box open. So the case
    # starts with the robot and the wedge in the open box of G0.
    env = make("diff", num_pillars=0)
    place(env, (-0.2, 2.5), (0.3, 2.5), (2.5, -2.5))
    env.gate_closed[:, 0] = False
    env.step(act(env, 0.0, 0.0, 1.0))
    assert int(env.held[0]) == WEDGE
    for k in range(20):
        _, reward, terminated, _, info = env.step(act(env, 1.0, 0.0, 1.0))
        if bool(terminated[0]):
            break
    assert bool(terminated[0]) and bool(info["failed"][0]) and not bool(info["success"][0])
    assert float(reward[0]) == 0.0
    assert int(env.step_count[0]) == 0  # the next scene started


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
    env = make("omni", 4, num_pillars=0)
    place(env, (-1.5, 0.0), (-2.0, 1.5), (2.5, -2.5), room=1)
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
    for r in range(4):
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
