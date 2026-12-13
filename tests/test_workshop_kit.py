"""Tests of the kit of the workshop world with a probe task (jev/design/KIT.md section 8)."""

from __future__ import annotations

import dataclasses
import sys

import pytest
import torch

import qwm.workshop_tasks as tasks_pkg
from qwm.workshop import BODIES, WorkshopConfig, WorkshopEnv
from qwm.workshop_script import WorkshopScript
from qwm.workshop_tasks import load_task, task_names
from qwm.workshop_tasks.base import CUSTOM, GO, TAKE, WAIT, Sizes, Subgoal, Task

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
