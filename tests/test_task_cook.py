"""Tests of the task Cook (jev/design/COOK.md section 13). CPU only."""

from __future__ import annotations

import dataclasses
import functools
import math

import pytest
import torch

from qwm.belief import BeliefConfig
from qwm.buffer import Buffer
from qwm.rlpd import Agent, RLPDConfig
from qwm.rollout import Runner
from qwm.search import SearchConfig
from qwm.workshop import BODIES, TARGET_DIM, WorkshopConfig, WorkshopEnv
from qwm.workshop_script import WorkshopScript
from qwm.workshop_tasks.cook import A, B, DISH, EVENTS, C

DEV = "cpu"
ALL = sorted(BODIES)
# The run options of COOK.md section 2.
COOK = dataclasses.replace(WorkshopConfig(), task="cook", layout="door", arena_half=5.0, horizon=300, num_pillars=2)
LOCAL = 43  # 9 + 1 + 29 + 1 + 2 * 2
P = (2.5, 2.5)  # the pot of the aimed cases
K = (2.5, -2.5)  # the counter of the aimed cases
FAR_A, FAR_B = (-2.5, 2.5), (-2.5, -2.5)
PILLARS = ((-3.8, 0.0), (-1.5, -4.0))


class CaptureEnv(WorkshopEnv):
    """Keeps the state at the end of each step before the reset of the ended scenes, as the recorder does."""

    def _reset_masked(self, mask):
        self.ended = self.state()
        super()._reset_masked(mask)


def make(body: str = "omni", n: int = 1, seed: int = 0, **opts: object) -> CaptureEnv:
    return CaptureEnv(n, body, DEV, dataclasses.replace(COOK, **opts), seed=seed)


def add(p, dx: float, dy: float = 0.0) -> tuple[float, float]:
    return (p[0] + dx, p[1] + dy)


def put(env, robot, a=FAR_A, b=FAR_B, dish=P, stage=0, timer=0, held=-1) -> None:
    """Write one aimed scene in each row. The crates that the stage has used up are absent."""
    env.robot[:] = torch.tensor([robot[0], robot[1], 0.0])
    env.pot[:], env.counter[:] = torch.tensor(P), torch.tensor(K)
    env.pillars[:] = torch.tensor(PILLARS)
    crates = torch.tensor([a, b, dish])
    env.crates[:] = crates
    env.aimed = crates  # the places where the test put the crates, for the place check of test 11
    env.crate_on[:] = torch.tensor([stage == 0, stage <= 1, stage >= 2])
    env.stage[:], env.timer[:], env.fault[:], env.step_count[:] = stage, timer, 0, 0
    env.held[:], env.prev_held[:] = held, held
    if held >= 0:
        env.hold_offset[:] = crates[held] - torch.tensor(robot)


def act(env, a0: float, a1: float, hold: float) -> torch.Tensor:
    return torch.tensor([a0, a1, hold]).expand(env.num_envs, 1, 3).clone()


def fired(env) -> set[str]:
    return {k for k in EVENTS if bool(env.ended[k][0])}


# ---- the aimed cases of section 4. Each returns the env, the info of the last step, and the
# flags of each step before the last one.


def case_a_in():
    env = make()
    put(env, add(P, 0.85), a=add(P, 0.3), held=A)
    return env, env.step(act(env, 0, 0, -1))[4], []


def case_wrong_order():
    env = make()
    put(env, add(P, 0.55), b=P, held=B)
    return env, env.step(act(env, 0, 0, -1)), []


def case_b_in():
    env = make()
    put(env, add(P, 0.85), a=P, b=add(P, 0.3), stage=1, held=B)
    return env, env.step(act(env, 0, 0, -1))[4], []


def case_held_over_pot():
    env = make()
    put(env, add(P, 0.55), a=P, held=A)
    return env, env.step(act(env, 0, 0, 1))[4], []


def case_push_in():
    env = make()
    put(env, add(P, -1.0), a=add(P, -0.55))
    return env, env.step(act(env, 1, 0, -1))[4], []


def case_push_in_b():
    env = make()
    put(env, add(P, -1.0), a=P, b=add(P, -0.55), stage=1)
    return env, env.step(act(env, 1, 0, -1))[4], []


def case_knock_in_b_first():
    env = make()
    put(env, add(P, -1.0), b=add(P, -0.55))
    return env, env.step(act(env, 1, 0, -1)), []


def case_a_and_b():
    env = make()
    put(env, K, a=add(P, -0.05), b=add(P, 0.05))
    return env, env.step(act(env, 0, 0, -1))[4], []


def case_raw_at_done():
    env = make()
    put(env, add(P, 0.2), dish=add(P, 0.72), stage=2, timer=C.T_COOK - 1)
    return env, env.step(act(env, 1, 0, -1)), []


def _wait(env, steps):
    before = []
    for _ in range(steps - 1):
        env.step(act(env, 0, 0, -1))
        before.append((fired(env), int(env.stage[0]), bool(env.ended["stage"][0] == env.stage[0])))
    return env.step(act(env, 0, 0, -1)), before


def case_cook_done():
    env = make()
    put(env, add(P, 0.55), stage=2)
    out, before = _wait(env, C.T_COOK)
    return env, out[4], before


def case_burnt():
    env = make()
    put(env, add(P, 0.55), stage=3)
    out, before = _wait(env, C.T_BURN)
    return env, out, before


def case_dish_out():
    env = make()
    put(env, add(P, 1.2), dish=add(P, 0.6), stage=3, held=DISH)
    return env, env.step(act(env, 1, 0, 1))[4], []


def case_success():
    env = make()
    put(env, add(K, 0.55), dish=K, stage=4, held=DISH)
    return env, env.step(act(env, 0, 0, -1)), []


def case_latch_on():
    env = make()
    put(env, add(FAR_A, 0.55))
    return env, env.step(act(env, 0, 0, 1))[4], []


def case_drop_miss_a():
    env = make()
    put(env, add(FAR_A, 0.55), held=A)
    return env, env.step(act(env, 0, 0, -1))[4], []


def case_drop_miss_dish():
    env = make()
    put(env, add(K, 1.55), dish=add(K, 1.0), stage=4, held=DISH)
    return env, env.step(act(env, 0, 0, -1))[4], []


# The flags that each aimed case must fire, and no other flag (test 11).
FLAGS = {
    case_a_in: {"a_in", "latch_off"},
    case_wrong_order: {"wrong_order", "latch_off"},
    case_b_in: {"b_in", "dish_spawn", "latch_off"},
    case_held_over_pot: set(),
    case_push_in: {"a_in", "entered_by_push"},
    case_push_in_b: {"b_in", "dish_spawn", "entered_by_push"},
    case_knock_in_b_first: {"wrong_order", "entered_by_push"},
    case_a_and_b: {"a_in", "b_in", "dish_spawn", "entered_by_push"},
    case_raw_at_done: {"raw_out"},
    case_cook_done: {"cook_done"},
    case_burnt: {"burnt"},
    case_dish_out: {"dish_out"},
    case_success: {"success", "latch_off"},
    case_latch_on: {"latch_on"},
    case_drop_miss_a: {"latch_off", "drop_miss"},
    case_drop_miss_dish: {"latch_off", "drop_miss"},
}


# ---- 1. contract ------------------------------------------------------------------------------


@pytest.mark.parametrize("body", ALL)
def test_1_contract(body):
    env = WorkshopEnv(4, body, DEV, COOK, seed=0)
    obs = env.reset()
    assert env.local_dim == env.full_dim == LOCAL and env.types.tolist() == [0]
    assert obs["local"].shape == obs["full"].shape == (4, 1, LOCAL) and obs["comm"].shape == (4, 1, 1)
    obs, reward, terminated, truncated, info = env.step(act(env, 0.3, 0.1, -1))
    assert reward.shape == terminated.shape == truncated.shape == (4,)
    for key in ("success", "failed", "final_local", "final_full", "final_pos_error", "final_angle_error", "final_in_bay", "final_fault"):
        assert key in info, key
    assert info["final_fault"].shape == (4,)
    assert env.state()["decoder_target"].shape == (4, 1, TARGET_DIM)
    assert bool(torch.isfinite(obs["local"]).all())


def test_cook_refuses_a_layout_and_a_field_that_it_does_not_have():
    with pytest.raises(ValueError, match="door"):
        WorkshopEnv(1, "omni", DEV, dataclasses.replace(COOK, layout="open"))
    with pytest.raises(ValueError, match="door_half"):
        WorkshopEnv(1, "omni", DEV, dataclasses.replace(COOK, door_half=1.0))


# ---- 2. absent crates ------------------------------------------------------------------------


@pytest.mark.parametrize("body", ALL)
def test_2_absent_crates_take_no_part(body):
    env = make(body)
    assert env.crate_on[0].tolist() == [True, True, False]
    put(env, add(P, -1.2))
    for _ in range(8):  # a drive with the hold on over the absent dish at the pot centre
        env.step(act(env, 1, 0, 1))
        assert int(env.held[0]) == -1 and int(env.stage[0]) == 0
    assert torch.equal(env.crates[0, DISH], torch.tensor(P))
    assert float(env.robot[0, 0]) > P[0] + 0.3  # nothing stopped the robot
    script = WorkshopScript(env)
    script.act()
    others = script._scene()[4]
    assert not bool(others[:, DISH].any())  # no detour round the absent dish
    sub = env.task.subgoal(env)
    assert int(sub.crate[0]) == A and not bool(sub.settled.any())
    # A and B after they went into the pot: absent at the pot centre. The dish is away from the drive.
    put(env, add(P, -1.2), a=P, b=P, dish=FAR_B, stage=4)
    for _ in range(8):
        env.step(act(env, 1, 0, 1))
        assert int(env.held[0]) == -1 and int(env.stage[0]) == 4
    assert torch.equal(env.crates[0, :DISH], torch.tensor([P, P]))
    assert float(env.robot[0, 0]) > P[0] + 0.3
    script = WorkshopScript(env)
    script.act()
    assert not bool(script._scene()[4][:, :DISH].any())


# ---- 3. rules ---------------------------------------------------------------------------------


def test_3_rules_in_aimed_cases():
    env, _, _ = case_a_in()
    assert int(env.stage[0]) == 1 and env.crate_on[0].tolist() == [False, True, False]

    env, (_, reward, terminated, _, info), _ = case_wrong_order()
    assert bool(terminated[0]) and bool(info["failed"][0]) and int(info["final_fault"][0]) == 1

    env, _, _ = case_b_in()
    assert int(env.stage[0]) == 2 and int(env.timer[0]) == 0
    assert env.crate_on[0].tolist() == [False, False, True]
    assert torch.equal(env.crates[0, DISH], torch.tensor(P))

    env, _, _ = case_held_over_pot()
    assert int(env.stage[0]) == 0 and int(env.held[0]) == A and bool(env.crate_on[0, A])

    env, _, _ = case_push_in()
    assert int(env.stage[0]) == 1

    env, _, _ = case_push_in_b()
    assert int(env.stage[0]) == 2 and env.crate_on[0].tolist() == [False, False, True]
    assert bool(env.ended["entered_by_push"][0]) and torch.equal(env.crates[0, DISH], torch.tensor(P))

    env, _, _ = case_a_and_b()
    assert int(env.stage[0]) == 2 and env.crate_on[0].tolist() == [False, False, True]

    env, (_, _, terminated, _, info), _ = case_raw_at_done()
    assert bool(terminated[0]) and int(info["final_fault"][0]) == 2

    env, _, before = case_cook_done()
    assert [s for _, s, _ in before] == [2] * (C.T_COOK - 1)
    assert int(env.stage[0]) == 3 and int(env.timer[0]) == 0

    env, (_, _, terminated, _, info), before = case_burnt()
    assert [s for _, s, _ in before] == [3] * (C.T_BURN - 1)
    assert bool(terminated[0]) and int(info["final_fault"][0]) == 3

    env, _, _ = case_dish_out()
    assert int(env.stage[0]) == 4 and int(env.timer[0]) == 0

    env, (_, reward, terminated, _, info), _ = case_success()
    assert bool(info["success"][0]) and float(reward[0]) == 1.0 and not bool(info["failed"][0])


# ---- 4. failed end ----------------------------------------------------------------------------


@pytest.mark.parametrize("case,fault", [(case_wrong_order, 1), (case_raw_at_done, 2), (case_burnt, 3)])
def test_4_a_failed_end(case, fault):
    env, (_, reward, terminated, truncated, info), _ = case()
    assert bool(terminated[0]) and not bool(truncated[0]) and float(reward[0]) == 0.0
    assert bool(info["failed"][0]) and not bool(info["success"][0])
    assert int(info["final_fault"][0]) == fault and int(env.ended["fault"][0]) == fault
    # The scene reset: a new scene in stage 0 with no fault.
    assert int(env.stage[0]) == 0 and int(env.fault[0]) == 0 and int(env.step_count[0]) == 0


# ---- 5. the appearance of the dish ------------------------------------------------------------


@pytest.mark.parametrize("body", ALL)
def test_5_the_dish_appears_under_the_robot_and_stays_in_the_pot(body):
    env = make(body)
    put(env, add(P, -1.5), a=P, b=P, stage=1)
    env.robot[:, :2] = torch.tensor(P)  # the robot centre on the pot centre
    env.task.rules(env)  # B in: the dish spawns at the pot centre, under the robot
    assert int(env.stage[0]) == 2 and torch.equal(env.crates[0, DISH], torch.tensor(P))
    for _ in range(2):
        _, _, terminated, _, _ = env.step(act(env, 0, 0, -1))
        assert not bool(terminated[0])
    gap = float(torch.dist(env.crates[0, DISH], torch.tensor(P)))
    assert gap <= 0.55 + 1e-4 and int(env.stage[0]) == 2, gap


# ---- 6. restore --------------------------------------------------------------------------------


def test_6_a_restore_replays_bit_for_bit():
    env = make("diff", 16, seed=4, horizon=40)
    # Row 0 has B in the empty pot: a failed end. Row 1 has A in the pot: a stage change. Row 2 is
    # near done. The other rows run the script.
    env.crates[0, B] = env.pot[0]
    env.crates[1, A] = env.pot[1]
    env.crates[2, DISH] = env.pot[2]
    env.crate_on[2] = torch.tensor([False, False, True])
    env.stage[2], env.timer[2] = 2, C.T_COOK - 5
    script = WorkshopScript(env, noise=0.2, seed=5)
    saved = env.snapshot()
    names = ("crate_on", "stage", "timer", "fault", "prev_held", "pot", "counter", "events", "event_crate")
    assert set(names) <= set(env._SAVED)

    def play(actions):
        seen = {"stage change": 0, "failed": 0, "reset": 0}
        out = []
        for k in range(50):
            stage = env.stage.clone()
            action = script.act() if actions is None else actions[k]
            out.append(action)
            _, _, terminated, truncated, info = env.step(action)
            seen["stage change"] += int((env.ended["stage"] != stage).sum())
            seen["failed"] += int(info["failed"].sum())
            seen["reset"] += int((terminated | truncated).sum())
        return out, seen, {name: getattr(env, name).clone() for name in env._SAVED}, env.state()

    actions, seen, first, first_state = play(None)
    assert all(v > 0 for v in seen.values()), seen
    env.restore(saved)
    _, _, second, second_state = play(actions)
    for name in env._SAVED:
        assert torch.equal(first[name], second[name]), name
    for name in first_state:
        assert torch.equal(first_state[name], second_state[name]), name


# ---- 7. layout ----------------------------------------------------------------------------------


def test_7_resets_keep_the_gaps_of_the_layout():
    env = make("omni", 256, seed=7)
    cfg, gaps = env.cfg, env.task.gaps(env)
    limit = cfg.arena_half - cfg.edge_margin
    for _ in range(16):  # 4,096 resets
        env.reset()
        points = torch.stack((env.robot[:, :2], env.pot, env.crates[:, A], env.crates[:, B], env.counter), dim=1)
        assert bool((points.abs() <= limit).all()) and bool((env.pillars.abs() <= limit).all())
        assert bool((env._wall_distance(points, doors=True) >= gaps[:, 0]).all())
        assert bool((env._wall_distance(env.pillars, doors=True) >= cfg.pillar_gap).all())
        assert bool((env.pot[:, 0].abs() >= 0.3 + C.POT_WALL_GAP).all())
        dist = torch.linalg.vector_norm(points[:, :, None] - points[:, None, :], dim=-1)
        need = torch.maximum(gaps[:, None, 1], gaps[None, :, 1]).fill_diagonal_(0.0)
        assert bool((dist >= need).all())
        to_pillar = torch.linalg.vector_norm(points[:, :, None] - env.pillars[:, None, :], dim=-1)
        assert bool((to_pillar >= torch.maximum(gaps[:, 1], torch.tensor(cfg.min_gap))[None, :, None]).all())
        assert bool((to_pillar[:, 1] >= C.POT_GAP).all())
        assert torch.equal(env.crates[:, DISH], env.pot) and not bool(env.crate_on[:, DISH].any())


# ---- 8 and 9. the script ------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def scripted(body: str, noise: float = 0.0, n: int = 256) -> dict[str, float]:
    """Run the script on n scenes to the first end of each. Return the shares and the mean steps."""
    env = WorkshopEnv(n, body, DEV, COOK, seed=1)
    script = WorkshopScript(env, noise=noise, seed=1)
    done = torch.zeros(n, dtype=torch.bool)
    solved = torch.zeros(n, dtype=torch.bool)
    fault = torch.zeros(n, dtype=torch.long)
    steps = torch.zeros(n)
    for t in range(env.cfg.horizon):
        _, _, terminated, truncated, info = env.step(script.act())
        new = (terminated | truncated) & ~done
        solved |= new & info["success"]
        fault = torch.where(new, info["final_fault"], fault)
        steps = torch.where(new, float(t + 1), steps)
        done |= terminated | truncated
    assert bool(done.all())
    out = {"success": float(solved.float().mean()), "steps": float(steps[solved].mean())}
    for k, name in enumerate(("wrong", "raw", "burnt"), start=1):
        out[name] = float((fault == k).float().mean())
    return out


@pytest.mark.parametrize("body", ALL)
def test_8_the_script_solves_cook(body):
    result = scripted(body)
    assert result["success"] >= 0.9, result


@pytest.mark.parametrize("body", ALL)
def test_9_the_script_makes_few_faults(body):
    result = scripted(body)
    assert result["wrong"] + result["raw"] + result["burnt"] < 0.02, result


def test_9_the_car_makes_no_raw_dish_without_noise():
    """Section 8: TAKE has no reverse rule for the car. The shares with noise 0.2 are values of section 15."""
    result = scripted("car")
    assert result["raw"] < 0.02, result


# ---- 10. observation ----------------------------------------------------------------------------


def test_10_the_observation_follows_section_7():
    env = make("diff", 64, seed=10)
    script = WorkshopScript(env, noise=0.2, seed=10)
    for _ in range(40):
        env.step(script.act())
    # Rows 0 to 4 get each stage, with the crates of that stage and timers inside the windows.
    for s in range(5):
        env.stage[s], env.timer[s] = s, 3 + s
        env.crate_on[s] = torch.tensor([s == 0, s <= 1, s >= 2])
    env.held[5] = B  # B held in stage 0: the target is still A
    env.stage[5] = 0
    env.crate_on[5] = torch.tensor([True, True, False])
    obs, state = env._observe()["local"][:, 0], env.state()
    a, xy = env.cfg.arena_half, env.robot[:, :2]
    pot, counter, stage, timer = env.pot, env.counter, env.stage, env.timer.float()
    for r in range(env.num_envs):
        cols = []
        dish_goal = pot[r] if stage[r] == 2 else counter[r]
        for c, goal in ((A, pot[r]), (B, pot[r]), (DISH, dish_goal)):
            on = float(env.crate_on[r, c])
            cols += [*((env.crates[r, c] - xy[r]) / a * on), *((goal - env.crates[r, c]) / a * on), on]
        cols += [float(env.held[r] == c) for c in range(3)]
        cols += [*((pot[r] - xy[r]) / a), *((counter[r] - xy[r]) / a)]
        cols += [float(stage[r] == s) for s in range(5)]
        cols.append(float(timer[r] / C.T_COOK) if stage[r] == 2 else float(stage[r] >= 3))
        cols.append(float(timer[r] / C.T_BURN) if stage[r] == 3 else 0.0)
        assert torch.allclose(obs[r, 9:38], torch.tensor([float(v) for v in cols]), atol=1e-6), r
        index = min(int(stage[r]), DISH)
        crate = env.crates[r, index]
        goal = (pot[r] if index < DISH else dish_goal)
        towards = goal - xy[r] if int(env.held[r]) == index else crate - xy[r]
        assert torch.allclose(obs[r, 5:7], towards / a, atol=1e-6)
        assert torch.allclose(obs[r, 7:9], towards / towards.norm().clamp(min=1e-6), atol=1e-5)
        want = torch.cat(((crate - xy[r]) / a, (goal - crate) / a, (env.held[r:r + 1] >= 0).float(), stage[r:r + 1] / 4))
        assert torch.allclose(state["decoder_target"][r, 0], want, atol=1e-6), r


# ---- 11. event flags ----------------------------------------------------------------------------


@pytest.mark.parametrize("case", list(FLAGS), ids=[f.__name__ for f in FLAGS])
def test_11_each_flag_fires_in_its_aimed_case_only(case):
    env, _, before = case()
    assert fired(env) == FLAGS[case]
    assert all(flags == set() for flags, _, _ in before)
    if FLAGS[case] & {"latch_on", "latch_off"}:
        crate = int(env.ended["event_crate"][0])
        assert crate >= 0 and torch.allclose(env.ended["event_place"][0], env.aimed[crate], atol=1e-5)


def test_11_every_flag_has_an_aimed_case():
    assert set().union(*FLAGS.values()) == set(EVENTS)


# ---- the picture of section 12 ------------------------------------------------------------------


@pytest.mark.parametrize(
    "case,fill,dish,cross",
    [
        (case_a_in, "fill_1", None, False),
        (case_b_in, "fill_2", "dish_raw", False),
        (case_cook_done, "fill_3", "dish_done", False),
        (case_wrong_order, "fill_wrong", None, False),
        (case_raw_at_done, "fill_2", "dish_raw", True),
        (case_burnt, "black", "black", False),
    ],
    ids=["stage_1", "stage_2", "stage_3", "wrong_order", "raw", "burnt"],
)
def test_the_picture_shows_the_stage_and_the_fault(case, fill, dish, cross):
    from qwm.camera import Camera, SceneSpec, render
    from qwm.workshop_tasks.cook import PAINT, TASK

    env, _, _ = case()
    shapes = {s.name: s for s in TASK.draw(env.ended, SceneSpec.from_env(env))}

    def rgb(name: str) -> list[int]:
        return [int(PAINT[name][i : i + 2], 16) for i in (1, 3, 5)]

    assert shapes["pot_fill"].colour[0, 0].tolist() == rgb(fill) and bool(shapes["pot_fill"].show[0, 0])
    assert shapes["crates"].show[0].tolist() == env.ended["crate_on"][0].tolist()
    if dish is not None:
        assert shapes["crates"].colour[0, DISH].tolist() == rgb(dish)
    assert bool(shapes["raw_cross"].show[0].all()) == cross
    image = render(TASK.draw(env.ended, SceneSpec.from_env(env)), Camera(64, 5.25))
    assert image.shape[0] == 1 and image.dtype == torch.uint8


def test_the_picture_of_a_record_frame_equals_the_picture_of_the_live_state():
    """A record frame holds each value that Cook.draw needs, so the two pictures are equal pixel for pixel."""
    import os
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "jev", "workshop"))
    import record_scenes

    from qwm.camera import Camera, SceneSpec, gather_frames, render
    from qwm.workshop_tasks.cook import DRAW_KEYS, TASK

    horizon, frame, n = 8, 5, 2
    env = record_scenes.RecordingEnv(n, "omni", DEV, dataclasses.replace(COOK, horizon=horizon), seed=0)
    # Row 0 cooks, row 1 is done and burns. Each robot holds the dish, so the arm and the rim show.
    put(env, add(P, 0.55), dish=P, stage=2, timer=5, held=DISH)
    env.stage[1], env.timer[1] = 3, 2
    live = None
    for t in range(horizon):
        if t == frame:
            live = env.state()
        env.step(act(env, 0.0, 0.0, 1.0))  # the record keeps the action as a float
    data = record_scenes.collect(env, torch.zeros(n, dtype=torch.bool), seed=0)

    # The record keeps the pillars once for each scene, and each task tensor as task_<name>.
    frame_keys = [k if k in data else f"task_{k}" for k in DRAW_KEYS if k != "pillars"]

    def picture(index: int) -> torch.Tensor:
        frames = gather_frames(data, frame_keys, ["pillars"], torch.arange(n), torch.full((n, 1), index), DEV)
        return render(TASK.draw({k: v[:, 0] for k, v in frames.items()}, SceneSpec.from_env(env)), cam)

    cam = Camera(64, 5.25)
    assert torch.equal(picture(frame), render(TASK.draw(live, SceneSpec.from_env(env)), cam))
    assert not torch.equal(picture(frame - 1), picture(frame))  # the clock moves, so the frame number counts


# ---- 12. Deliver --------------------------------------------------------------------------------


DELIVER_HASH = """
import hashlib, sys, torch
from qwm.workshop import BODIES, WorkshopEnv
from qwm.workshop_script import WorkshopScript
digest = hashlib.sha256()
for body in sorted(BODIES):
    env = WorkshopEnv(16, body, "cpu", seed=3)
    script = WorkshopScript(env, noise=0.2, seed=3)
    for _ in range(60):
        env.step(script.act())
    for name in env._SAVED:
        digest.update(getattr(env, name).numpy().tobytes())
print("cook loaded:", "qwm.workshop_tasks.cook" in sys.modules)
print(digest.hexdigest())
"""


def test_12_deliver_does_not_change():
    # The check against the code of the baseline runs is tests/test_workshop_golden.py (53 s).
    # This test compares Deliver in a process that never loads Cook with Deliver in this process,
    # after a Cook world ran, so that a side effect of the Cook module on Deliver shows.
    env = WorkshopEnv(4, "car", DEV, COOK, seed=0)
    env.step(WorkshopScript(env).act())
    import os
    import subprocess
    import sys

    here: dict[str, object] = {}
    exec(DELIVER_HASH.replace("print(digest.hexdigest())", "here['hash'] = digest.hexdigest()"), {"here": here})
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    child = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=root)
    out = subprocess.run([sys.executable, "-c", DELIVER_HASH], env=child, capture_output=True, text=True, timeout=120, check=True)
    lines = out.stdout.split()
    assert "cook loaded: False" in out.stdout and lines[-1] == here["hash"]


# ---- 13. learner --------------------------------------------------------------------------------


@pytest.mark.parametrize("body", ALL)
def test_13_the_learner_updates_on_cook(body):
    torch.manual_seed(0)
    env = WorkshopEnv(4, body, DEV, COOK, seed=0)
    agent = Agent(env.types, RLPDConfig(local_dim=env.local_dim), DEV)
    prior = Buffer(4, 64, env.types, DEV, 0, env.local_dim)
    scripted_runner = Runner(env, prior, BeliefConfig(lag=1))
    script = WorkshopScript(env, noise=0.2)
    for _ in range(20):
        scripted_runner.step("scripted", scripted=script)
    online = Buffer(4, 64, env.types, DEV, 0, env.local_dim)
    runner = Runner(env, online, BeliefConfig(lag=1), agent.nets, "belief")
    for _ in range(20):
        runner.step("sample")
    for _ in range(5):
        out = agent.update(prior, online)
    assert all(math.isfinite(float(v)) for v in out.values())
    runner.step("search", search_cfg=SearchConfig())
