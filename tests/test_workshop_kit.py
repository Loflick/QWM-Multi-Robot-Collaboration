"""Tests of the kit of the workshop world with a probe task (jev/design/KIT.md section 8)."""

from __future__ import annotations

import dataclasses
import itertools
import math
import sys

import pytest
import torch

import qwm.workshop_tasks as tasks_pkg
from qwm.workshop import BODIES, WorkshopConfig, WorkshopEnv, rotate
from qwm.workshop_script import WorkshopScript
from qwm.workshop_tasks import load_task, task_names
from qwm.workshop_tasks.base import CARRY, CUSTOM, GO, TAKE, WAIT, Sizes, Subgoal, Task

DEV = "cpu"
FIXED = (0.25, -0.5, -1.0)  # the action of the script of the probe
TRACK = (-3.0, 2.5, 3.0, 2.5)  # the track of the mover of the probe


def _gate_layout(cfg: WorkshopConfig):
    """One wall along x = 0 from edge to edge, with a gate box as its door."""
    a = cfg.arena_half
    return ((-0.3, 1.2, 0.3, a), (-0.3, -a, 0.3, -1.2)), (), ((-0.3, -1.2, 0.3, 1.2),)


class Probe(Task):
    """2 crates, 1 gate, 1 mover, a stage, and flags that the tests write.

    The rule sets the gates to `want` and the crates to `present`, and fails a scene on `flag`.
    `win` is the success. `kind`, `point`, and `speed` are the subgoal, and `custom` gives CUSTOM."""

    name = "probe"
    layouts = {
        "gate": _gate_layout,
        "open": lambda cfg: ((), (), ()),
        "thin": lambda cfg: ((), (), ((-0.1, -1.0, 0.1, 1.0),)),
    }

    def sizes(self, cfg: WorkshopConfig) -> Sizes:
        return Sizes(crates=2, points=2, obs=2, movers=1, mover_radius=0.3)

    def tensors(self, env: WorkshopEnv) -> dict[str, torch.Tensor]:
        e, d = env.num_envs, env.device
        flag = torch.zeros(e, dtype=torch.bool, device=d)
        return {
            "stage": torch.zeros(e, dtype=torch.long, device=d),
            "flag": flag,
            "win": flag.clone(),
            "custom": flag.clone(),
            "kind": torch.zeros(e, dtype=torch.long, device=d),
            "point": torch.zeros(e, 2, device=d),
            "speed": torch.zeros(e, device=d),
            "want": torch.zeros(e, env.num_gates, dtype=torch.bool, device=d),
            "present": torch.zeros(e, 2, dtype=torch.bool, device=d),
        }

    def reset(self, env: WorkshopEnv, mask: torch.Tensor, points: torch.Tensor) -> None:
        env.crates[mask] = points
        for name in ("stage", "flag", "win", "custom", "kind", "point", "want"):
            getattr(env, name)[mask] = 0
        env.speed[mask] = 1.0
        env.present[mask] = True
        env.mover_track[mask] = torch.tensor([TRACK], device=env.device)
        env.mover_v[mask] = 1.0

    def rules(self, env: WorkshopEnv) -> torch.Tensor:
        env.stage = env.stage + 1
        env.set_gates(env.want)
        env.set_crates_on(env.present)
        return env.flag.clone()

    def success(self, env: WorkshopEnv) -> torch.Tensor:
        return env.win.clone()

    def progress(self, env: WorkshopEnv) -> tuple[torch.Tensor, torch.Tensor]:
        zero = torch.zeros(env.num_envs, device=env.device)
        return zero, zero.clone()

    def target(self, env: WorkshopEnv) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xy = env.robot[:, :2]
        return env.crates[:, 0] - xy, env.crates[:, 1] - env.crates[:, 0], env.point - xy

    def observe(self, env: WorkshopEnv) -> torch.Tensor:
        return torch.stack((env.stage.to(torch.float32) / 100, env.flag.to(torch.float32)), dim=-1)

    def extra_state(self, env: WorkshopEnv) -> dict[str, torch.Tensor]:
        return {"stage": env.stage.clone()}

    def subgoal(self, env: WorkshopEnv) -> Subgoal:
        e = env.num_envs
        return Subgoal(
            kind=torch.where(env.custom, CUSTOM, env.kind),
            crate=torch.zeros(e, dtype=torch.long, device=env.device),
            point=env.point.clone(),
            settled=torch.zeros(e, 2, dtype=torch.bool, device=env.device),
            speed=env.speed.clone(),
        )

    def script(self, env: WorkshopEnv, tools: object) -> torch.Tensor:
        return torch.tensor(FIXED, device=env.device).expand(env.num_envs, 3).clone()


PROBE = Probe()


def make(body: str = "omni", n: int = 1, layout: str = "gate", task: Task = PROBE, **opts: object) -> WorkshopEnv:
    cfg = dataclasses.replace(WorkshopConfig(), task=task.name, layout=layout, **opts)
    return WorkshopEnv(n, body, DEV, cfg, seed=0, task=task)


def put(env: WorkshopEnv, robot, crate0, crate1, heading: float = 0.0) -> None:
    """Write the robot pose and the crates of every scene."""
    env.robot[:] = torch.tensor([robot[0], robot[1], heading])
    env.crates[:, 0] = torch.tensor(crate0)
    env.crates[:, 1] = torch.tensor(crate1)
    env.held[:] = -1


def act(env: WorkshopEnv, a0: float, a1: float, hold: float) -> torch.Tensor:
    return torch.tensor([a0, a1, hold]).expand(env.num_envs, 1, 3).clone()


def run(env: WorkshopEnv, action: torch.Tensor, steps: int):
    for _ in range(steps):
        out = env.step(action)
    return out


def penetration(env: WorkshopEnv, centres: torch.Tensor, radius: float) -> torch.Tensor:
    """Return [E, D]: the depth of each disc in the walls and the closed gates (0 when outside)."""
    depth = torch.zeros(centres.shape[:2])
    for box in env.walls:
        depth = torch.maximum(depth, radius - env._box_distance(centres, box))
    for g in range(env.num_gates):
        pen = radius - env._box_distance(centres, env.gates[g])
        depth = torch.maximum(depth, torch.where(env.gate_closed[:, g, None], pen, torch.zeros_like(pen)))
    return depth.clamp(min=0.0)


# ---- 1. frame -------------------------------------------------------------------------------


def test_the_frame_has_the_columns_of_the_kit():
    env = make("diff", 2, num_pillars=1)
    t, m, g, v = 2, 1, 1, 1
    assert env.local_dim == env.full_dim == 10 + t + 2 * m + g + 4 * v
    put(env, (-2.0, 0.5), (-1.0, -2.0), (2.0, -2.5), heading=0.3)
    env.held[1] = 0
    env.point[:] = torch.tensor([1.0, 3.0])
    env.stage[:] = torch.tensor([7, 40])
    env.flag[:] = torch.tensor([True, False])
    env.step_count[:] = torch.tensor([3, 11])
    env.pillars[:, 0] = torch.tensor([2.0, 2.0])
    env.gate_closed[:] = torch.tensor([[True], [False]])
    env.mover_s[:, 0] = torch.tensor([1.5, 4.0])
    env.mover_v[:, 0] = torch.tensor([1.0, -1.0])
    local = env._observe()["local"][:, 0]
    a = env.cfg.arena_half
    xy = env.robot[:, :2]
    goal = env.point - xy
    mover = torch.tensor(TRACK[:2]) + env.mover_s * torch.tensor([1.0, 0.0])
    expected = torch.cat(
        (
            xy / a, torch.cos(env.robot[:, 2:]), torch.sin(env.robot[:, 2:]), (env.held >= 0).float()[:, None],
            goal / a, goal / goal.norm(dim=-1, keepdim=True),
            env.stage[:, None] / 100, env.flag.float()[:, None], env.step_count[:, None] / env.cfg.horizon,
            (env.pillars[:, 0] - xy) / a, env.gate_closed.float(),
            (mover - xy) / a, env.mover_v * torch.tensor([1.0, 0.0]) / a,
        ),
        dim=-1,
    )
    assert torch.allclose(local, expected, atol=1e-6)
    state = env.state()
    decoder = torch.cat(
        ((env.crates[:, 0] - xy) / a, (env.crates[:, 1] - env.crates[:, 0]) / a, (env.held >= 0).float()[:, None], torch.zeros(2, 1)),
        dim=-1,
    )
    assert torch.allclose(state["decoder_target"][:, 0], decoder, atol=1e-6)
    for key in ("crate_on", "gates", "gate_closed", "movers", "mover_touch", "stage"):
        assert key in state


# ---- 2. and 3. gates ------------------------------------------------------------------------


@pytest.mark.parametrize("body", sorted(BODIES))
def test_a_closed_gate_stops_a_body_and_an_open_gate_lets_it_pass(body):
    env = make(body)
    radius = env.body.radius
    put(env, (-1.5, 0.0), (-3.0, 3.0), (3.0, -3.0))
    env.want[:], env.gate_closed[:] = True, True
    run(env, act(env, 1.0, 0.0, -1.0), 30)
    x = float(env.robot[0, 0])
    assert -0.3 - radius - 0.2 < x < -0.3 - radius + 0.07, x
    env.want[:] = False
    run(env, act(env, 1.0, 0.0, -1.0), 30)
    assert float(env.robot[0, 0]) > 0.3 + radius


def test_a_closed_gate_stops_a_pushed_crate():
    env = make("omni")
    put(env, (-2.5, 0.0), (-1.6, 0.0), (3.0, -3.0))
    env.want[:], env.gate_closed[:] = True, True
    run(env, act(env, 1.0, 0.0, -1.0), 30)
    assert float(env.crates[0, 0, 0]) < -0.3 - 0.3 + 0.07
    env.want[:] = False
    run(env, act(env, 1.0, 0.0, -1.0), 30)
    assert float(env.crates[0, 0, 0]) > 0.3 + 0.3


def test_reach_takes_a_crate_across_a_closed_gate_with_its_arm():
    env = make("reach")
    put(env, (-0.6, 0.0), (0.65, 0.0), (3.0, -3.0))
    env.want[:], env.gate_closed[:] = True, True
    run(env, act(env, 0.0, 0.0, 1.0), 5)
    assert int(env.held[0]) == 0 and bool(env.gate_closed[0, 0])
    assert float(env.crates[0, 0, 0]) > 0.3 + 0.3 - 0.07


def test_set_gates_waits_for_a_free_box_and_opens_at_once():
    env = make("omni")
    put(env, (0.0, 0.0), (-3.0, 3.0), (3.0, -3.0))  # the robot stands in the gate box
    env.want[:] = True
    run(env, act(env, 0.0, 0.0, -1.0), 2)
    assert not bool(env.gate_closed[0, 0])
    env.robot[0, :2] = torch.tensor([-2.0, 0.0])
    run(env, act(env, 0.0, 0.0, -1.0), 1)
    assert bool(env.gate_closed[0, 0])  # the first step after the box is free
    env.set_gates(torch.zeros(1, 1, dtype=torch.bool))
    assert not bool(env.gate_closed[0, 0])  # it opens at the call
    env.crates[0, 0] = torch.tensor([0.0, 0.5])  # a crate in the box
    run(env, act(env, 0.0, 0.0, -1.0), 2)
    assert not bool(env.gate_closed[0, 0])
    env.crates[0, 0] = torch.tensor([-2.0, 2.0])
    run(env, act(env, 0.0, 0.0, -1.0), 1)
    assert bool(env.gate_closed[0, 0])
    # A tow link that crosses the box, with the car and the crate both away from it.
    car = make("car")
    put(car, (1.5, 0.0), (-1.5, 0.0), (3.0, -3.0))
    car.held[:] = 0
    car.set_gates(torch.ones(1, 1, dtype=torch.bool))
    assert not bool(car.gate_closed[0, 0])
    car.held[:] = -1
    car.set_gates(torch.ones(1, 1, dtype=torch.bool))
    assert bool(car.gate_closed[0, 0])


# ---- 4. mover -------------------------------------------------------------------------------


def test_a_mover_follows_its_track_and_touches_without_contact():
    env = make("omni", layout="open")
    put(env, (0.06, 2.5), (3.5, -3.5), (-3.5, -3.5))  # the robot stands in the path of the mover
    h = env.cfg.dt / env.cfg.substeps
    length = TRACK[2] - TRACK[0]
    s, v = 0.0, 1.0
    seen_v, touches, expect_touch = set(), [], []
    for _ in range(60):
        hit = False
        for _ in range(env.cfg.substeps):
            s = s + v * h
            if s > length:
                s, v = 2 * length - s, -v
            if s < 0:
                s, v = -s, -v
            hit = hit or abs(TRACK[0] + s - 0.06) < env.body.radius + 0.3
        env.step(act(env, 0.0, 0.0, -1.0))
        seen_v.add(v)
        touches.append(bool(env.mover_touch[0, 0]))
        expect_touch.append(hit)
        assert abs(float(env.movers()[0, 0, 0]) - (TRACK[0] + s)) < 1e-4
    assert seen_v == {1.0, -1.0} and s < length  # it turned at both ends: 15 m on a 6 m track
    assert touches == expect_touch and any(a and not b for a, b in zip(touches, touches[1:]))
    assert torch.allclose(env.robot[0, :2], torch.tensor([0.06, 2.5]))  # the robot keeps its place


# ---- 5. absent crate ------------------------------------------------------------------------


def test_an_absent_crate_takes_no_part():
    env = make("omni", layout="open")
    put(env, (-1.5, 0.0), (0.0, 0.0), (0.0, 0.3))
    env.present[0, 0] = False
    env.set_crates_on(env.present)
    run(env, act(env, 1.0, 0.0, -1.0), 8)
    assert float(env.robot[0, 0]) > 1.0  # the robot passed through it
    assert torch.equal(env.crates[0, 0], torch.tensor([0.0, 0.0]))  # no push of the robot or of crate 1
    env.robot[0, :2] = torch.tensor([0.0, 0.0])
    env.crates[0, 1] = torch.tensor([3.0, 3.0])
    env.step(act(env, 0.0, 0.0, 1.0))
    assert int(env.held[0]) == -1  # the latch does not take it
    env.present[0, 0] = True
    env.set_crates_on(env.present)
    env.crates[0, 0] = torch.tensor([0.1, 0.0])  # present inside the robot
    env.step(act(env, 0.0, 0.0, -1.0))
    assert float(torch.dist(env.crates[0, 0], env.robot[0, :2])) >= env.body.radius + env.cfg.crate_radius - 1e-4
    env.step(act(env, 0.0, 0.0, 1.0))
    assert int(env.held[0]) == 0
    env.present[0, 0] = False
    env.set_crates_on(env.present)
    assert int(env.held[0]) == -1


# ---- 6. failed end --------------------------------------------------------------------------


def test_a_failed_end_wins_over_a_success():
    env = make("omni", 4, layout="open")
    env.flag[:] = torch.tensor([True, False, True, False])
    env.win[:] = torch.tensor([False, True, True, False])
    _, reward, terminated, truncated, info = env.step(act(env, 0.0, 0.0, -1.0))
    assert reward.tolist() == [0.0, 1.0, 0.0, 0.0]
    assert terminated.tolist() == [True, True, True, False] and not bool(truncated.any())
    assert info["failed"].tolist() == [True, False, True, False]
    assert info["success"].tolist() == [False, True, False, False]
    assert env.step_count.tolist() == [0, 0, 0, 1]  # the ended scenes reset
    assert not bool(env.flag.any())


# ---- 7. snapshot ----------------------------------------------------------------------------


def test_a_restore_repeats_the_kit_and_the_task_tensors():
    env = make("diff", 8, horizon=30)
    gen = torch.Generator().manual_seed(3)
    actions = [torch.rand(8, 1, 3, generator=gen) * 2 - 1 for _ in range(50)]
    wants = [torch.rand(8, 1, generator=gen) < 0.5 for _ in range(50)]
    presents = [torch.rand(8, 2, generator=gen) < 0.8 for _ in range(50)]
    saved = env.snapshot()

    def play() -> dict[str, torch.Tensor]:
        closed = 0
        for k in range(50):
            env.want, env.present = wants[k].clone(), presents[k].clone()
            env.step(actions[k])
            closed += int(env.gate_closed.sum())
        assert closed > 0
        return {name: getattr(env, name).clone() for name in env._SAVED}

    first = play()
    env.restore(saved)
    second = play()
    assert {"stage", "want", "crate_on", "gate_closed", "mover_s", "mover_touch"} <= set(env._SAVED)
    for name in env._SAVED:
        assert torch.equal(first[name], second[name]), name
    with pytest.raises(ValueError, match="task"):
        env.restore(WorkshopEnv(8, "diff", DEV).snapshot())
    broken = env.snapshot()
    del broken["stage"]
    with pytest.raises(ValueError, match="stage"):
        env.restore(broken)


# ---- 8. errors at the edge ------------------------------------------------------------------


class Clash(Probe):
    def tensors(self, env):
        return {**super().tensors(env), "robot": torch.zeros(env.num_envs)}


class Wide(Probe):
    def observe(self, env):
        return torch.zeros(env.num_envs, 5)


class BadRule(Probe):
    def rules(self, env):
        return torch.zeros(env.num_envs, 2)


class Bare(Probe):
    script = None


def test_errors_at_the_edge_name_the_valid_values():
    with pytest.raises(ValueError, match="deliver"):
        WorkshopEnv(1, "omni", DEV, WorkshopConfig(task="nope"))
    with pytest.raises(ValueError, match="'gate', 'open', 'thin'"):
        make(layout="door")
    with pytest.raises(ValueError, match="'door', 'open'"):
        WorkshopEnv(1, "omni", DEV, WorkshopConfig(layout="gate"))
    with pytest.raises(ValueError, match="num_crates.*Valid fields"):
        make(num_crates=2)
    with pytest.raises(ValueError, match="num_crates must be 1 to 3"):
        WorkshopEnv(1, "omni", DEV, WorkshopConfig(num_crates=4))
    with pytest.raises(ValueError, match="num_pillars must be 0 to 4"):
        make(num_pillars=5)
    with pytest.raises(ValueError, match="thick"):
        make(layout="thin")
    with pytest.raises(ValueError, match="Set cfg.task to 'probe'"):
        WorkshopEnv(1, "omni", DEV, WorkshopConfig(layout="gate"), task=PROBE)
    with pytest.raises(ValueError, match="robot"):
        make(task=Clash())
    with pytest.raises(ValueError, match="obs = 2"):
        make(task=Wide())
    env = make(task=BadRule())
    with pytest.raises(RuntimeError, match="rules"):
        env.step(act(env, 0.0, 0.0, -1.0))
    bare = make(task=Bare())
    bare.custom[:] = True
    with pytest.raises(RuntimeError, match="'probe'.*CUSTOM"):
        WorkshopScript(bare).act()


def test_load_task_finds_a_task_file_with_no_registry(tmp_path, monkeypatch):
    assert "deliver" in task_names() and "base" not in task_names()
    assert load_task("deliver").name == "deliver"
    (tmp_path / "extra.py").write_text(
        "from qwm.workshop_tasks.deliver import Deliver\n\n\nclass Extra(Deliver):\n    name = 'extra'\n\n\nTASK = Extra()\n"
    )
    monkeypatch.setattr(tasks_pkg, "__path__", [*tasks_pkg.__path__, str(tmp_path)])
    monkeypatch.delitem(sys.modules, "qwm.workshop_tasks.extra", raising=False)
    assert "extra" in task_names()
    env = WorkshopEnv(2, "omni", DEV, WorkshopConfig(task="extra"))
    assert env.task.name == "extra" and env.local_dim == 28


# ---- 9. bounds ------------------------------------------------------------------------------


@pytest.mark.parametrize("body", sorted(BODIES))
def test_bodies_and_crates_stay_out_of_walls_and_closed_gates(body):
    env = make(body, 64)
    gen = torch.Generator().manual_seed(11)
    worst = 0.0
    for _ in range(1000):
        flip = torch.rand(64, 1, generator=gen) < 0.1
        env.want = env.want ^ flip
        env.step(torch.rand(64, 1, 3, generator=gen) * 2 - 1)
        robot = penetration(env, env.robot[:, None, :2], env.body.radius)
        crates = penetration(env, env.crates, env.cfg.crate_radius) * env.crate_on
        worst = max(worst, float(robot.max()), float(crates.max()))
    assert worst <= 0.07, worst


# ---- 10. script -----------------------------------------------------------------------------


def script_env(body: str, n: int = 8) -> WorkshopEnv:
    env = make(body, n, layout="open")
    env.crates[:, 0] = torch.tensor([3.8, -3.8])
    env.crates[:, 1] = torch.tensor([-3.8, -3.8])
    return env


@pytest.mark.parametrize("body", sorted(BODIES))
def test_go_reaches_the_point(body):
    env = script_env(body)
    env.kind[:] = GO
    env.point[:] = torch.tensor([1.5, 1.5])
    script = WorkshopScript(env)
    for _ in range(60):
        env.step(script.act())
    gap = torch.linalg.vector_norm(env.robot[:, :2] - env.point, dim=-1)
    assert float(gap.max()) <= 0.5, gap.tolist()


@pytest.mark.parametrize("body", sorted(BODIES))
def test_go_with_a_speed_cap_moves_slowly(body):
    env = script_env(body)
    env.kind[:] = GO
    env.point[:] = torch.tensor([1.5, 1.5])
    env.speed[:] = 0.3
    script = WorkshopScript(env)
    limit = 0.3 * env.body.v_max * env.cfg.dt + 0.01
    for _ in range(30):
        before = env.robot[:, :2].clone()
        env.step(script.act())
        assert float(torch.linalg.vector_norm(env.robot[:, :2] - before, dim=-1).max()) <= limit


@pytest.mark.parametrize("body", sorted(BODIES))
def test_wait_moves_nothing_and_take_holds_then_stands_still(body):
    env = script_env(body, 4)
    env.kind[:] = WAIT
    script = WorkshopScript(env)
    start = env.robot.clone()
    for _ in range(5):
        env.step(script.act())
    assert torch.allclose(env.robot, start, atol=1e-6)
    put(env, (-1.5, 0.0), (0.5, 0.0), (-3.8, -3.8))
    env.kind[:] = TAKE
    for _ in range(150):
        env.step(script.act())
        if bool((env.held == 0).all()):
            break
    assert (env.held == 0).all(), env.held.tolist()
    still = env.robot.clone()
    for _ in range(10):
        env.step(script.act())
    assert torch.allclose(env.robot, still, atol=1e-6) and bool((env.held == 0).all())


def test_custom_rows_get_the_action_of_the_task_script():
    env = script_env("diff", 2)
    env.kind[:] = WAIT
    env.custom[0] = True
    action = WorkshopScript(env).act()[:, 0]
    assert action[0].tolist() == list(FIXED)
    assert action[1].tolist() == [0.0, 0.0, -1.0]


# ---- 11. review fixes -----------------------------------------------------------------------

EDGE = 4.5  # the arena half size of WorkshopConfig
GO_LAYOUTS = {
    **Probe.layouts,
    "lone": lambda cfg: ((), (), ((-0.3, -1.2, 0.3, 1.2),)),  # a gate with no wall
    "u": lambda cfg: (((-0.3, -EDGE, 0.3, 2.1),), (), ()),  # a U-turn in a corridor of 2.4 m
    "two": lambda cfg: (  # two walls, each with a gate, at the two ends
        ((-1.8, -EDGE, -1.2, 0.5), (-1.8, 2.9, -1.2, EDGE), (1.2, -EDGE, 1.8, -2.9), (1.2, -0.5, 1.8, EDGE)),
        (),
        ((-1.8, 0.5, -1.2, 2.9), (1.2, -2.9, 1.8, -0.5)),
    ),
}
# The robot and the GO point start on the two sides of the walls of the layout.
GO_REGIONS = {
    "gate": ((-2.7, -2.7, -0.8, 2.7), (0.8, -2.7, 2.7, 2.7)),
    "u": ((-3.6, -3.6, -0.8, 0.0), (0.8, -3.6, 3.6, 0.0)),
    "two": ((-3.7, -3.7, -2.6, 3.7), (2.6, -3.7, 3.7, 3.7)),
}


class GoProbe(Probe):
    """GO from a random start to the first sampled point. The crates are absent."""

    layouts = GO_LAYOUTS

    def __init__(self, layout: str = "open") -> None:
        self.layout = layout

    def regions(self, env):
        if self.layout not in GO_REGIONS:
            return None
        return torch.tensor((*GO_REGIONS[self.layout], (-2.7, -2.7, 2.7, 2.7)))

    def reset(self, env, mask, points):
        super().reset(env, mask, points)
        env.kind[mask] = GO
        env.point[mask] = points[:, 0]
        env.present[mask] = False
        env.crate_on[mask] = False


def go_env(body: str, layout: str, n: int, **opts: object) -> WorkshopEnv:
    return make(body, n, layout=layout, task=GoProbe(layout), horizon=400, **opts)


def go_gap(env: WorkshopEnv) -> torch.Tensor:
    return torch.linalg.vector_norm(env.robot[:, :2] - env.point, dim=-1)


@pytest.mark.parametrize("body", sorted(BODIES))
def test_go_stays_at_its_point_with_the_jam_rule_on(body):
    # Finding 1: a robot that stands at its GO point is not in a jam.
    env = go_env(body, "open", 16, num_pillars=2)
    assert env._static
    env.point[:] = env.robot[:, :2]
    script = WorkshopScript(env)
    for _ in range(200):
        env.step(script.act())
        assert float(go_gap(env).max()) <= 0.5, go_gap(env).tolist()


@pytest.mark.parametrize("body", sorted(BODIES))
def test_go_arrives_from_random_starts(body):
    # Finding 4: 256 scenes, 200 steps, the share within 0.5 m of the point at the end.
    floor = 0.95 if BODIES[body].drive == "car" else 0.99
    for layout, opts in (("open", {"num_pillars": 2}), ("gate", {}), ("u", {}), ("two", {})):
        env = go_env(body, layout, 256, **opts)
        script = WorkshopScript(env)
        for _ in range(200):
            env.step(script.act())
        share = float((go_gap(env) <= 0.5).float().mean())
        assert share >= floor, (layout, share)


def test_the_car_runs_with_pillars_or_a_gate_and_no_wall():
    # Finding 3: the distance to no wall is +inf, not an error of amin over zero boxes.
    cfg = dataclasses.replace(WorkshopConfig(), layout="open", num_pillars=2)
    deliver = WorkshopEnv(8, "car", DEV, cfg, seed=0)
    script = WorkshopScript(deliver)
    for _ in range(30):
        deliver.step(script.act())
    for layout, opts in (("open", {"num_pillars": 2}), ("lone", {})):
        env = go_env("car", layout, 8, **opts)
        env.present[:], env.crate_on[:] = True, True
        script = WorkshopScript(env)
        for kind in (CARRY, GO):
            env.kind[:] = kind
            for _ in range(30):
                env.step(script.act())
    assert bool(torch.isfinite(env.robot).all())


class Leak(Probe):
    """A task that returns its own tensors from rules, progress, and final, with no copy."""

    def rules(self, env):
        env.stage = env.stage + 1
        return env.flag

    def progress(self, env):
        return env.point[:, 0], env.point[:, 1]

    def final(self, env):
        return {"stage": env.stage}


def test_a_failed_end_reports_the_values_of_the_ended_scene():
    # Finding 2: the core copies the values before the reset writes over them.
    env = make("omni", 2, layout="open", task=Leak())
    run(env, act(env, 0.0, 0.0, -1.0), 3)
    env.flag[:] = torch.tensor([True, False])
    env.point[:] = torch.tensor([0.7, 0.4])
    _, reward, terminated, _, info = env.step(act(env, 0.0, 0.0, -1.0))
    assert terminated.tolist() == [True, False] and reward.tolist() == [0.0, 0.0]
    assert info["failed"].tolist() == [True, False]
    assert info["final_stage"].tolist() == [4, 4]
    assert info["final_pos_error"].tolist() == pytest.approx([0.7, 0.7])
    assert info["final_in_bay"].tolist() == pytest.approx([0.4, 0.4])
    assert env.stage.tolist() == [0, 4] and not bool(env.flag.any())


class FinalClash(Probe):
    def final(self, env):
        return {"local": env.stage}


class BadRegions(Probe):
    def regions(self, env):
        return torch.zeros(3, 2)


class BadGaps(Probe):
    def gaps(self, env):
        return torch.ones(3), torch.ones(3)


class StillTrack(Probe):
    def reset(self, env, mask, points):
        super().reset(env, mask, points)
        env.mover_track[mask] = 1.0  # length 0, speed 1


def test_a_final_name_that_takes_a_core_key_is_refused():
    # Finding 2: "local" would replace final_local.
    with pytest.raises(ValueError, match="'probe'.*final.*local"):
        make(task=FinalClash())


def test_regions_and_gaps_of_a_wrong_shape_are_refused():
    # Finding 5.
    with pytest.raises(ValueError, match=r"'probe'.*regions\(\).*\(3, 4\)"):
        make(task=BadRegions())
    with pytest.raises(ValueError, match=r"'probe'.*gaps\(\).*tuple.*\(3, 2\)"):
        make(task=BadGaps())


def test_a_track_that_a_mover_can_leave_is_refused():
    # Finding 6: a track of length 0 with a speed of 1 m/s, physics step 0.125 s.
    with pytest.raises(ValueError, match="'probe'.*track of length 0.0000 m.*0.1250 m"):
        make(task=StillTrack())


def test_a_snapshot_with_no_task_key_is_refused():
    # Finding 7.
    env = make()
    old = env.snapshot()
    del old["task"]
    with pytest.raises(ValueError, match="no key 'task'.*before the task seam"):
        env.restore(old)


class Spaced(Probe):
    """A region for each point, and a larger gap for the second point."""

    def regions(self, env):
        return torch.tensor([[-2.7, -2.7, -0.8, 2.7], [0.8, -2.7, 2.7, 0.0], [0.8, -2.7, 2.7, 2.7]])

    def gaps(self, env):
        return torch.tensor([[0.8, 1.1], [0.8, 1.1], [1.4, 2.5]])


def test_resets_keep_the_regions_and_the_gaps():
    task = Spaced()
    env = make("omni", 256, task=task)
    regions, gaps = task.regions(env), task.gaps(env)
    for _ in range(16):
        env.reset()
        points = torch.cat((env.robot[:, None, :2], env.crates), dim=1)
        assert bool((points >= regions[:, :2]).all() and (points <= regions[:, 2:]).all())
        assert bool((env._wall_distance(points, doors=True) >= gaps[:, 0]).all())
        dist = torch.linalg.vector_norm(points[:, :, None] - points[:, None, :], dim=-1)
        need = torch.maximum(gaps[:, None, 1], gaps[None, :, 1]).fill_diagonal_(0.0)
        assert bool((dist >= need).all())


@pytest.mark.parametrize("body", sorted(BODIES))
def test_no_body_or_crate_crosses_a_closed_gate(body):
    # KIT.md section 8 item 10, with a held or towed crate: the side of each centre changes only
    # in a step in which the gate was open.
    env = make(body, 64, horizon=1100)
    spec = env.body
    sign = -1.0 if spec.handle == "tow" else 1.0
    lead = max(spec.reach, spec.radius + env.cfg.crate_radius + 0.02)
    put(env, (-2.0, 0.0), (-2.0 + sign * lead, 0.0), (3.5, -3.5))
    env.step(act(env, 0.0, 0.0, 1.0))
    assert bool((env.held == 0).all())
    gen = torch.Generator().manual_seed(12)
    crossings, passes, worst = 0, 0, 0.0
    for _ in range(1000):
        env.want = env.want ^ (torch.rand(64, 1, generator=gen) < 0.1)
        closed = env.gate_closed[:, 0].clone()
        before = torch.cat((env.robot[:, None, :2], env.crates), dim=1)[..., 0] > 0
        on = env.crate_on.clone()
        drive = torch.rand(64, 2, generator=gen) * 2 - 1
        env.step(torch.cat((drive, torch.ones(64, 1)), dim=-1)[:, None])
        after = torch.cat((env.robot[:, None, :2], env.crates), dim=1)[..., 0] > 0
        moved = (before != after) & torch.cat((torch.ones(64, 1, dtype=torch.bool), on), dim=1)
        crossings += int((moved & closed[:, None]).sum())
        passes += int((moved & ~closed[:, None]).sum())
        robot = penetration(env, env.robot[:, None, :2], spec.radius)
        crates = penetration(env, env.crates, env.cfg.crate_radius) * env.crate_on
        worst = max(worst, float(robot.max()), float(crates.max()))
    # passes > 0: the random drive does take bodies and crates through the open gate.
    assert crossings == 0 and passes > 0 and worst <= 0.07, (crossings, passes, worst)


# ---- 9. strict contact (KIT.md section 5.9) -------------------------------------------------

# A channel of inner width 0.9 m between two wall boxes. The arena edge at x = 5 is its dead end.
# Two crates of radius 0.3 m cannot pass each other in it, and a robot cannot pass a crate.
CHANNEL = ((2.0, 0.45, 5.0, 1.05), (2.0, -1.05, 5.0, -0.45))
MOUTH, INNER = 2.0, 0.45
FAR = ((-3.0, 3.0), (-3.0, -3.0))
YS = (-0.25, -0.2, 0.0, 0.2, 0.25)
# The distance from the robot centre to a held crate. The crate does not overlap the body disc.
LEADS = {"omni": 0.55, "diff": 0.5, "reach": 1.2, "fork": 0.55, "car": 0.85}
TOL = 0.01 + 1e-5  # STRICT_ROOM and the float error


class Channel(Probe):
    """The probe with 3 crates, the channel layout, and the strict contact rule on or off."""

    name = "channel"
    layouts = {"channel": lambda cfg: (CHANNEL, (), ())}

    def __init__(self, strict: bool = True) -> None:
        self.strict = strict

    def sizes(self, cfg: WorkshopConfig) -> Sizes:
        return Sizes(crates=3, points=3, obs=2, movers=1, mover_radius=0.3, strict_contact=self.strict)

    def tensors(self, env: WorkshopEnv) -> dict[str, torch.Tensor]:
        out = super().tensors(env)
        out["present"] = torch.zeros(env.num_envs, env.num_crates, dtype=torch.bool, device=env.device)
        return out


def channel_env(body: str, n: int, strict: bool = True) -> WorkshopEnv:
    return make(body, n, layout="channel", task=Channel(strict), arena_half=5.0, edge_margin=1.3, horizon=100_000)


def place(env: WorkshopEnv, robot, heading: float, crates, held=-1) -> None:
    """Write the robot [E, 2] or [2], the heading, the crates [E, 3, 2] or [3, 2], and the held crate."""
    n = env.num_envs
    env.robot[:, :2] = torch.as_tensor(robot, dtype=torch.float32).expand(n, 2)
    env.robot[:, 2] = heading
    env.crates[:] = torch.as_tensor(crates, dtype=torch.float32).expand(n, 3, 2)
    env.held[:] = torch.as_tensor(held).expand(n)
    rows = torch.arange(n)
    offset = rotate(env.crates[rows, env.held.clamp(min=0)] - env.robot[:, :2], -env.robot[:, 2])
    env.hold_offset[:] = torch.where((env.held >= 0)[:, None], offset, torch.zeros_like(offset))


def contact_overlap(env: WorkshopEnv) -> torch.Tensor:
    """Return [E]: the largest overlap of the robot disc with a present crate that it does not
    grip, and of two present crates. The test has its own formula, not the one of the env."""
    r = env.cfg.crate_radius
    index = torch.arange(env.num_crates)
    gripped = (index[None, :] == env.held[:, None]) & (env.body.handle == "grip")
    robot = env.body.radius + r - torch.linalg.vector_norm(env.crates - env.robot[:, None, :2], dim=-1)
    robot = torch.where(env.crate_on & ~gripped, robot, torch.full_like(robot, -1.0))
    pair = 2 * r - torch.linalg.vector_norm(env.crates[:, :, None] - env.crates[:, None, :], dim=-1)
    both = env.crate_on[:, :, None] & env.crate_on[:, None, :] & (index[:, None] != index[None, :])
    pair = torch.where(both, pair, torch.full_like(pair, -1.0))
    return torch.maximum(robot.amax(dim=1), pair.flatten(1).amax(dim=1))


def in_channel(xy: torch.Tensor) -> torch.Tensor:
    return (xy[..., 0] > MOUTH) & (xy[..., 1].abs() < INNER)


class Order:
    """Count the changes of the x order of two crates while both are in the channel."""

    def __init__(self, env: WorkshopEnv) -> None:
        self.env = env
        self.order = torch.zeros(env.num_envs, env.num_crates, env.num_crates)
        self.swaps = 0
        self.update()

    def update(self) -> None:
        crates = self.env.crates
        inside = in_channel(crates)
        both = inside[:, :, None] & inside[:, None, :]
        sign = torch.sign(crates[:, None, :, 0] - crates[:, :, None, 0])
        self.swaps += int((both & (sign * self.order < 0)).sum())
        kept = torch.where(self.order == 0, sign, self.order)
        self.order = torch.where(both, kept, torch.zeros_like(self.order))


def drive_along(body: str, strict: bool) -> torch.Tensor:
    """Drive the robot along a free crate in the channel with y held at each value of YS.
    Return the largest lead [E] of the robot over the crate while the crate is in the channel."""
    env = channel_env(body, len(YS), strict)
    ys = torch.tensor(YS)
    place(env, torch.stack((torch.full_like(ys, 2.6), ys), dim=-1), 0.0, ((3.4, 0.0), *FAR))
    lead = torch.full_like(ys, -math.inf)
    for _ in range(40):
        _, y, theta = env.robot.unbind(dim=-1)
        turn = 2.0 * (ys - y) if body == "omni" else (3.0 * (ys - y) - 2.0 * theta).clamp(-1.0, 1.0)
        env.step(torch.stack((torch.ones_like(ys), turn, -torch.ones_like(ys)), dim=-1)[:, None])
        crate = env.crates[:, 0]
        lead = torch.where(in_channel(crate), torch.maximum(lead, env.robot[:, 0] - crate[:, 0]), lead)
    return lead


@pytest.mark.parametrize("body", sorted(BODIES))
def test_strict_a_robot_does_not_pass_a_crate_in_the_channel(body):
    lead = drive_along(body, strict=True)
    assert bool((lead < 0.0).all()), lead


@pytest.mark.parametrize("body", sorted(BODIES))
def test_strict_off_lets_a_robot_pass_a_crate_in_the_channel(body):
    # The proof that the rule does the work: the same drive with the rule off passes the crate.
    lead = drive_along(body, strict=False)
    assert float(lead.max()) > 0.0, lead


def test_strict_a_held_crate_does_not_swing_past_a_free_crate():
    # The case of the review of Build: diff holds crate 1 behind crate 2 and swings it past.
    env = channel_env("diff", 1)
    place(env, (3.42, 0.24), -2.61, ((4.62, 0.0), (3.11, -0.15), (3.8, -0.15)), held=1)
    order = Order(env)
    for _ in range(10):
        env.step(act(env, -0.91, -0.56, 1.0))
        order.update()
        assert float(contact_overlap(env).max()) <= TOL
    assert order.swaps == 0 and bool((env.crates[:, 1, 0] < env.crates[:, 2, 0]).all())


@pytest.mark.parametrize("body", sorted(BODIES))
def test_strict_a_held_or_towed_crate_keeps_the_order_in_the_channel(body):
    # 16 constant actions push and swing crate 1 (held or towed) against free crate 2 ahead of it.
    grid = torch.tensor([(a, b) for a in (1.0, 0.5, -0.5, -1.0) for b in (-1.0, -0.5, 0.5, 1.0)])
    env = channel_env(body, len(grid))
    tow = BODIES[body].handle == "tow"
    x = 2.4 if tow else 2.8 - LEADS[body]
    near = x + LEADS[body]
    place(env, (x, 0.0), math.pi if tow else 0.0, (FAR[0], (near, 0.0), (near + 0.7, -0.05)), held=1)
    order = Order(env)
    for _ in range(40):
        env.step(torch.cat((grid, torch.ones(len(grid), 1)), dim=-1)[:, None])
        order.update()
        assert float(contact_overlap(env).max()) <= TOL
    assert order.swaps == 0


def random_drive(env: WorkshopEnv, gen: torch.Generator, action: torch.Tensor, left: torch.Tensor):
    """Return the next persistent strong random action [E, 1, 3] and the steps left [E]."""
    n = env.num_envs
    fresh = torch.rand(n, 1, 3, generator=gen) * 2 - 1
    fresh = torch.sign(fresh) * fresh.abs() ** 0.3
    forward = -1.0 if env.body.handle == "tow" else 1.0  # the car drives into the channel in reverse
    if env.body.drive == "omni":
        fresh[..., 0] = fresh[..., 0].abs()
    else:
        fresh[..., 0] = torch.where(torch.rand(n, 1, generator=gen) < 0.65, forward, fresh[..., 0])
    fresh[..., 2] = torch.where(torch.rand(n, 1, generator=gen) < 0.8, 1.0, -1.0)
    new = left <= 0
    action = torch.where(new[:, None, None], fresh, action)
    left = torch.where(new, torch.randint(3, 25, (n,), generator=gen), left - 1)
    return action, left


@pytest.mark.parametrize("body", sorted(BODIES))
def test_strict_stress_keeps_contact_and_order(body):
    # 64 scenes of 600 steps. Half start at the mouth, half hold or tow crate 0 at the mouth.
    n = 64
    env = channel_env(body, n)
    tow = BODIES[body].handle == "tow"
    crates = torch.tensor([[2.7, 0.0], [3.5, 0.05], [4.5, -0.05]]).expand(n, 3, 2).clone()
    robot = torch.tensor([1.3, 0.0]).expand(n, 2).clone()
    held = torch.full((n,), -1)
    half = torch.arange(n) >= n // 2
    x = 1.0 if body == "reach" else 1.6
    robot[half] = torch.tensor([x, 0.0])
    crates[half, 0] = torch.tensor([x + LEADS[body], 0.0])
    held[half] = 0
    place(env, robot, math.pi if tow else 0.0, crates, held=held)
    start = env.crates.clone()
    order = Order(env)
    gen = torch.Generator().manual_seed(2)
    action, left = torch.zeros(n, 1, 3), torch.zeros(n, dtype=torch.long)
    worst = -1.0
    for _ in range(600):
        action, left = random_drive(env, gen, action, left)
        env.step(action)
        order.update()
        worst = max(worst, float(contact_overlap(env).max()))
    moved = float(torch.linalg.vector_norm(env.crates - start, dim=-1).max())
    assert worst <= TOL and order.swaps == 0 and moved > 0.5, (worst, order.swaps, moved)


@pytest.mark.parametrize("body", sorted(BODIES))
def test_strict_a_robot_that_pushes_at_the_dead_end_can_drive_away(body):
    # 6 scenes push into crates at the dead end for 100 steps, then reverse for 20 steps.
    ys = torch.tensor([-0.2, -0.1, 0.0, 0.0, 0.1, 0.2])
    turns = torch.tensor([0.0, 0.5, -0.5, 0.0, 1.0, -1.0])
    env = channel_env(body, len(ys))
    place(env, torch.stack((torch.full_like(ys, 3.6), ys), dim=-1), 0.0, ((4.7, 0.1), (4.1, -0.1), FAR[0]))
    push = torch.stack((torch.ones_like(ys), turns, -torch.ones_like(ys)), dim=-1)[:, None]
    for _ in range(100):
        env.step(push)
    gap = torch.linalg.vector_norm(env.crates[:, :2] - env.robot[:, None, :2], dim=-1).amin(dim=1)
    # Each robot is in contact. A robot that the rule sends back stops up to one physics step of
    # motion (0.19 m) short of the crate.
    assert bool((gap < env.body.radius + 0.3 + 0.2).all()), gap
    squeezed = env.robot[:, :2].clone()
    back = torch.stack((-torch.ones_like(ys), torch.zeros_like(ys), -torch.ones_like(ys)), dim=-1)[:, None]
    for _ in range(20):
        env.step(back)
    moved = torch.linalg.vector_norm(env.robot[:, :2] - squeezed, dim=-1)
    assert bool((moved >= 0.5).all()), moved


# A train of touching crates: 6 label orders of 3 crates, 6 of 2 crates, and 1 crate alone. Each
# row is (the labels from the front to the back, the crate count).
TRAINS = [(p, 3) for p in itertools.permutations(range(3))] + [(p, 2) for p in itertools.permutations(range(3))] + [((0, 1, 2), 1)]
SPEEDS = (1.0, 0.5, 0.2, 0.1)


def push_trains(body: str) -> tuple[torch.Tensor, float]:
    """A robot pushes each train of TRAINS along the channel and in open space, at each speed of
    SPEEDS, for a drive of 0.6 m. Return the gain of the front crate [place, speed, train] and the
    largest contact overlap."""
    env = channel_env(body, 2 * len(SPEEDS) * len(TRAINS))
    places = torch.tensor([(2.75, 0.0), (-1.0, -2.5)])  # the back crate: in the channel, in open space
    labels = torch.tensor([p for p, _ in TRAINS])
    count = torch.tensor([m for _, m in TRAINS])
    rank = torch.argsort(labels, dim=1)  # rank[t, c]: the place of crate c in train t, 0 at the front
    ahead = (count[:, None] - 1 - rank).clamp(min=0).float()  # the crates ahead of the back crate
    used = rank < count[:, None]
    far = torch.tensor(FAR[0]) + 0.7 * torch.arange(3.0)[:, None] * torch.tensor([1.0, 0.0])
    train = places[:, None, None, :] + 0.6 * ahead[None, :, :, None] * torch.tensor([1.0, 0.0])
    crates = torch.where(used[None, :, :, None], train, far)  # [place, train, crate, 2]
    crates = crates[:, None].expand(2, len(SPEEDS), len(TRAINS), 3, 2).reshape(-1, 3, 2)
    robot = (places - torch.tensor([env.body.radius + 0.3, 0.0]))[:, None, None].expand(2, len(SPEEDS), len(TRAINS), 2)
    place(env, robot.reshape(-1, 2), 0.0, crates)
    front = labels[:, 0].repeat(2 * len(SPEEDS))
    rows = torch.arange(env.num_envs)
    x0 = env.crates[rows, front, 0].clone()
    speed = torch.tensor(SPEEDS)[None, :, None].expand(2, len(SPEEDS), len(TRAINS)).reshape(-1)
    steps = (0.6 / (env.body.v_max * env.cfg.dt * speed)).round()
    worst = 0.0
    for t in range(int(steps.max())):
        drive = torch.where(t < steps, speed, 0.0)
        env.step(torch.stack((drive, torch.zeros_like(drive), -torch.ones_like(drive)), dim=-1)[:, None])
        worst = max(worst, float(contact_overlap(env).max()))
    return (env.crates[rows, front, 0] - x0).view(2, len(SPEEDS), len(TRAINS)), worst


@pytest.mark.parametrize("body", sorted(BODIES))
def test_strict_a_train_moves_the_same_in_each_label_order(body):
    # The review of Build: with one round of crate contact, 3 of the 6 orders of a train of 3 did not move.
    gain, worst = push_trains(body)
    alone = gain[..., -1:]
    for trains in (gain[..., :6], gain[..., 6:12]):
        spread = trains.amax(dim=-1) - trains.amin(dim=-1)
        assert float(spread.max()) <= 0.02, spread
        assert bool((trains >= 0.8 * alone).all()), (trains, alone)
    assert worst <= TOL, worst


@pytest.mark.parametrize("on_robot", [False, True])
def test_strict_set_crates_on_refuses_a_crate_on_a_body(on_robot):
    # A crate that becomes present with an overlap of 0.3 m could pass the other body. The core refuses it.
    env = channel_env("omni", 2)
    place(env, (2.4, 0.0), 0.0, ((3.0, 0.0), (3.3, 0.0), FAR[1]))
    if on_robot:
        env.crates[1, 1] = torch.tensor([2.6, 0.0])  # 0.2 m from the robot centre: an overlap of 0.3 m
    else:
        env.crates[1, 1] = torch.tensor([3.3, 0.0])
    env.crates[0, 1] = torch.tensor([3.8, 0.0])  # row 0: a free place
    on = torch.ones(2, 3, dtype=torch.bool)
    env.set_crates_on(on.clone())
    off = on.clone()
    off[:, 1] = False
    env.set_crates_on(off)
    saved = env.crate_on.clone()
    with pytest.raises(ValueError, match="crate 1 of env 1 present with an overlap of 0.300 m"):
        env.set_crates_on(on)
    assert torch.equal(env.crate_on, saved)
    with_rule_off = channel_env("omni", 2, strict=False)
    with_rule_off.robot[:] = env.robot
    with_rule_off.crates[:] = env.crates
    with_rule_off.set_crates_on(off)
    with_rule_off.set_crates_on(on)  # with the rule off, the core does not check
