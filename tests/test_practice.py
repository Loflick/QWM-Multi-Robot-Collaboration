"""Retries during the training (jev/design/FASTER_TRAINING.md): the world, the motion model, and the wiring."""
import dataclasses

import pytest
import torch

import jev.workshop.practice as practice
from jev.workshop.practice import OnlineMotion, Practice, RetryWorld
from qwm.belief import BeliefConfig
from qwm.buffer import Buffer
from qwm.rlpd import Agent, RLPDConfig
from qwm.rollout import Runner
from qwm.workshop import WorkshopConfig, WorkshopEnv

E, HORIZON = 5, 7
CFG = dataclasses.replace(WorkshopConfig(), layout="door", num_pillars=2, arena_half=5.0, horizon=HORIZON)


def world(retries=2, body="omni", cfg=CFG, envs=E):
    env = RetryWorld(envs, body, "cpu", cfg, seed=3)
    env.begin(retries, ("stuck",))
    env.reset()
    return env


def scene(env, row):
    return {name: getattr(env, name)[row].clone() for name in env._SAVED}


def equal(a, b):
    return all(torch.equal(a[name], b[name]) for name in a)


def run_episode(env, actions):
    for t in range(HORIZON):
        out = env.step(actions[t])
    return out


def moves(seed=0, envs=E):
    return torch.rand(HORIZON, envs, 1, 3, generator=torch.Generator().manual_seed(seed)) * 2 - 1


def test_a_failed_scene_comes_back_and_then_a_new_scene_starts(monkeypatch):
    monkeypatch.setattr(practice, "label_scene", lambda record, i: {"stuck": 1} if i % 2 == 0 else {"fumbles": 2})
    env = world(retries=2)
    first = [scene(env, row) for row in range(E)]
    for attempt in (1, 2):
        out = run_episode(env, moves(attempt))
        assert bool(out[3].all())  # each episode ends by the time
        assert all(equal(scene(env, row), first[row]) for row in range(E))
        assert torch.equal(out[0]["local"], env._observe()["local"])  # the robot sees the start of the retry
        assert env.attempt.tolist() == [attempt] * E
        # The row of a scene with the label stuck has the penalty on; the label fumbles has no penalty.
        assert env.active["stuck"].tolist() == [True, False, True, False, True]
    run_episode(env, moves(3))
    assert not any(equal(scene(env, row), first[row]) for row in range(E))
    assert env.attempt.tolist() == [0] * E and not env.active["stuck"].any()
    assert env.ended == [E, E, E] and env.solved == [0, 0, 0]
    assert env.label_counts == {"stuck": 9, "knocks_out": 0, "fumbles": 6, "none": 0}


def test_a_label_of_an_earlier_retry_stays_on(monkeypatch):
    answers = iter([{"stuck": 1}] * E + [{}] * E)
    monkeypatch.setattr(practice, "label_scene", lambda record, i: next(answers))
    env = world(retries=3)
    run_episode(env, moves(1))
    run_episode(env, moves(2))
    assert env.active["stuck"].all()  # the second failure has no label, and the penalties add up (decision 33)


def test_a_solved_scene_gets_a_new_scene(monkeypatch):
    monkeypatch.setattr(practice, "label_scene", lambda record, i: {"stuck": 1})
    env = world()
    first = [scene(env, row) for row in range(E)]
    env.crates[1] = env.bays[1]  # row 1 is solved in the next step, the other rows go on
    out = env.step(torch.tensor([0.0, 0.0, -1.0]).expand(E, 1, 3))
    assert out[2].tolist() == [False, True, False, False, False]
    assert env.attempt.tolist() == [0] * E and not env.active["stuck"].any()
    assert not equal(scene(env, 1), first[1]) and env.solved == [1, 0, 0]


def test_the_tests_read_the_frames_of_the_episode_and_the_first_scenes_are_those_of_a_plain_world(monkeypatch):
    seen = []
    monkeypatch.setattr(practice, "label_scene", lambda record, i: seen.append((record, i)) or {})
    env, plain = world(), WorkshopEnv(E, "omni", "cpu", CFG, seed=3)
    plain.reset()
    actions = moves(5)
    states = []
    for t in range(HORIZON):
        states.append({name: getattr(plain, name).clone() for name in practice.FRAMES})
        a, b = env.step(actions[t]), plain.step(actions[t])
        if t < HORIZON - 1:
            assert torch.equal(a[0]["local"], b[0]["local"])
    record = seen[0][0]
    assert [i for _, i in seen] == list(range(E)) and record["length"].tolist() == [HORIZON] * E
    for name in practice.FRAMES:
        want = torch.stack([s[name] for s in states], dim=1)
        assert torch.equal(torch.from_numpy(record[name][:, :HORIZON]), want), name
    last = b[4]["final_local"][:, 0, :2] * CFG.arena_half
    assert torch.allclose(torch.from_numpy(record["robot"][:, HORIZON, :2]), last, atol=1e-5)


def test_the_written_test_finds_a_robot_that_pushes_the_wall():
    env = world(cfg=dataclasses.replace(CFG, horizon=90))
    for _ in range(90):
        env.step(torch.tensor([1.0, 0.0, -1.0]).expand(E, 1, 3))  # each robot drives to the right, into a wall or the edge
    assert env.label_counts["stuck"] == E and env.active["stuck"].all()
    assert env.label_seconds > 0


def learner(mode, envs=8):
    torch.manual_seed(0)
    env = RetryWorld(envs, "omni", "cpu", CFG, seed=3)
    run = Practice(mode, 3, env)
    agent = Agent(env.types, RLPDConfig(local_dim=env.local_dim), "cpu")
    buf = Buffer(envs, 300, env.types, "cpu", 0, env.local_dim)
    runner = Runner(env, buf, BeliefConfig(lag=1), agent.nets)
    run.attach(agent.nets, buf, BeliefConfig(lag=1), seed=0)
    return run, runner, buf, agent


def actions_of(mode, steps, ready=None):
    run, runner, buf, agent = learner(mode)
    if ready is not None:
        type(run.motion).ready = property(lambda self: ready)
    for _ in range(steps):
        runner.step("sample", hook=run.hook)
        run.after_step()
    return run, buf.action[:, :steps].clone(), torch.rand(3)


def test_the_label_mode_is_the_retry_mode_until_a_penalty_is_on(monkeypatch):
    monkeypatch.setattr(practice, "label_scene", lambda record, i: {"stuck": 1})
    monkeypatch.setattr(OnlineMotion, "ready", OnlineMotion.ready)
    _, plain, draw = actions_of("retry", 4 * HORIZON)
    run, off, draw_off = actions_of("label", 4 * HORIZON, ready=False)
    assert torch.equal(plain, off) and torch.equal(draw, draw_off)  # the motion model makes no draw of the robot
    assert run.report()["practice"]["penalty_active_steps"] == 0
    run, on, _ = actions_of("label", 4 * HORIZON, ready=True)
    assert torch.equal(plain[:, :HORIZON], on[:, :HORIZON]) and not torch.equal(plain, on)
    row = run.report()["practice"]
    assert row["penalty_active_steps"] == 8 * 3 * HORIZON  # each retry, and not a first attempt
    assert row["attempts_ended"] == [8, 8, 8, 8] and row["labels"]["stuck"] == 32
    assert run.report()["practice"]["penalty_active_steps"] == 0  # a report holds the counts since the last one


def test_without_retries_the_world_is_the_plain_world(monkeypatch):
    monkeypatch.setattr(practice, "label_scene", lambda record, i: {"stuck": 1})
    env, plain = world(retries=0), WorkshopEnv(E, "omni", "cpu", CFG, seed=3)
    plain.reset()
    for attempt in range(3):
        for action in moves(attempt):
            a, b = env.step(action), plain.step(action)
            assert all(torch.equal(x, y) for x, y in zip(a[1:4], b[1:4])) and torch.equal(a[0]["local"], b[0]["local"])
    assert env.ended == [3 * E] and not env.active["stuck"].any()


def test_the_always_mode_has_the_penalty_on_in_each_step_when_the_motion_model_is_ready(monkeypatch):
    monkeypatch.setattr(practice, "label_scene", lambda record, i: {})
    monkeypatch.setattr(OnlineMotion, "ready", OnlineMotion.ready)
    run, off, _ = actions_of("always", 2 * HORIZON, ready=False)
    assert run.report()["practice"]["penalty_active_steps"] == 0
    run, on, _ = actions_of("always", 2 * HORIZON, ready=True)
    row = run.report()["practice"]
    assert row["penalty_active_steps"] == 8 * (2 * HORIZON - 1)  # the first step comes before the first check
    assert row["attempts_ended"] == [16] and not torch.equal(off, on)


def test_the_learn_mode_gives_the_value_0_from_the_label_on(monkeypatch):
    # Row 0 is stuck from step 3 on, row 1 fumbles, and the other rows have no label.
    monkeypatch.setattr(practice, "label_scene", lambda record, i: [{"stuck": 3, "fumbles": 1}, {"fumbles": 2}, {}][min(i, 2)])
    run, runner, buf, agent = learner("learn")
    for _ in range(2 * HORIZON + 2):  # two episodes, and two steps of the third
        runner.step("sample", hook=run.hook)
        run.after_step()
    want = torch.zeros(8, 2 * HORIZON + 2, dtype=torch.bool)
    for start in (0, HORIZON):
        want[0, start + 3:start + HORIZON] = True
    assert torch.equal(buf.terminated[:, :2 * HORIZON + 2], want)
    assert run.report()["practice"]["marked_steps"] == 2 * (HORIZON - 3)
    # The target of the learner is 0 at each marked step, and at a step whose window of 5 steps reaches a mark.
    rows = torch.arange(HORIZON)
    monkeypatch.setattr(buf, "sample_rows", lambda n: (torch.zeros_like(rows), rows))
    batch = agent._batch(buf, HORIZON)
    assert batch["term"].tolist() == [True] * HORIZON and batch["r"].abs().sum() == 0


@pytest.mark.parametrize("mode, first", [("learnall", [1, 2, None]), ("end", [HORIZON - 1] * 3)])
def test_the_other_marking_modes(monkeypatch, mode, first):
    monkeypatch.setattr(practice, "label_scene", lambda record, i: [{"stuck": 3, "fumbles": 1}, {"fumbles": 2}, {}][min(i, 2)])
    run, _, _ = actions_of(mode, HORIZON)
    want = torch.zeros(8, HORIZON, dtype=torch.bool)
    for row in range(8):
        if first[min(row, 2)] is not None:
            want[row, first[min(row, 2)]:] = True
    assert torch.equal(run.buf.terminated[:, :HORIZON], want)
    assert run.report()["practice"]["marked_steps"] == int(want.sum())


def test_the_learn_mode_collects_the_data_of_a_plain_training(monkeypatch):
    monkeypatch.setattr(practice, "label_scene", lambda record, i: {"stuck": 1})
    run, actions, draw = actions_of("learn", 3 * HORIZON)
    torch.manual_seed(0)
    env = WorkshopEnv(8, "omni", "cpu", CFG, seed=3)
    agent = Agent(env.types, RLPDConfig(local_dim=env.local_dim), "cpu")
    buf = Buffer(8, 300, env.types, "cpu", 0, env.local_dim)
    runner = Runner(env, buf, BeliefConfig(lag=1), agent.nets)
    for _ in range(3 * HORIZON):
        runner.step("sample")
    assert torch.equal(buf.action[:, :3 * HORIZON], actions) and torch.equal(torch.rand(3), draw)


def test_the_motion_model_learns_the_move_of_the_robot(monkeypatch):
    monkeypatch.setattr(practice, "label_scene", lambda record, i: {})
    run, runner, _, agent = learner("label", envs=32)
    before = {k: v.clone() for k, v in agent.nets.state_dict().items()}
    start = None
    for t in range(250):
        runner.step("sample", hook=run.hook)
        run.after_step()
        start = start or (run.motion.error and list(run.motion.error))
    assert run.motion.error[0] < 0.5 * start[0] and run.motion.error[1] < 0.5 * start[1]
    assert all(torch.equal(v, before[k]) for k, v in agent.nets.state_dict().items())


def test_bad_settings_are_refused():
    env = RetryWorld(E, "omni", "cpu", CFG, seed=3)
    with pytest.raises(ValueError, match="count of retries is 0"):
        Practice("retry", 0, env)
    with pytest.raises(ValueError, match="practice mode"):
        Practice("shuffle", 3, env)
    cook = dataclasses.replace(CFG, task="cook")
    with pytest.raises(ValueError, match="no written tests"):
        RetryWorld(E, "omni", "cpu", cook, seed=3).begin(3, ("stuck",))
