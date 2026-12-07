"""Replay buffer and collector tests. PLAN.md sections 5.5, 6 and 8.

The synthetic buffer writes rows the way lgt.task.Collector does: the transitions of an episode,
then one row without `valid` for its last observation, then the next episode. Each row encodes
(episode id, step index) in its features, so a test can find the true row of every sample.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import pytest
import torch

from lgt.buffer import Buffer
from lgt.nets import ACT, CHANNELS, PROPRIO
from lgt.sim import Scripted, SimConfig
from lgt.task import Collector, GoalTask

G, GAMMA, NSTEP = 2, 0.99, 5


@dataclass(frozen=True)
class Row:
    ep: int
    step: int
    valid: bool
    term: bool
    trunc: bool


def fill(buf: Buffer, episodes: list[list[tuple[int, str]]], ticks: int) -> tuple[dict, dict]:
    """`episodes[e]` lists (transitions, "term" or "trunc") for env e.

    Returns truth[(tick, env)] -> Row and where[(episode, step)] -> (tick, env).
    """
    queues = [iter(x) for x in episodes]
    state: list[list | None] = [None] * buf.E
    next_id, truth, where = 0, {}, {}
    for tick in range(ticks):
        feat = torch.zeros(buf.E, G, G, CHANNELS, dtype=torch.float16)
        goal = torch.zeros_like(feat)
        prop, action = torch.zeros(buf.E, PROPRIO), torch.zeros(buf.E, ACT)
        flags = {k: torch.zeros(buf.E, dtype=torch.bool) for k in ("term", "trunc", "valid", "new")}
        for e in range(buf.E):
            if state[e] is None:
                length, kind = next(queues[e])
                state[e] = [next_id, 0, length, kind]
                next_id += 1
                flags["new"][e] = True
            ep, step, length, kind = state[e]
            valid, end = step < length, step == length - 1
            row = Row(ep, step, valid, end and kind == "term", end and kind == "trunc")
            feat[e, ..., 0], feat[e, ..., 1] = ep, step
            goal[e, ..., 0], goal[e, ..., 1] = ep, -1
            prop[e, 0], prop[e, 1] = ep, step
            action[e, 0], action[e, 1] = ep / 1000, step / 1000
            for k in ("term", "trunc", "valid"):
                flags[k][e] = getattr(row, k)
            truth[(tick, e)], where[(ep, step)] = row, (tick, e)
            if step == length:
                state[e] = None
            else:
                state[e][1] += 1
        buf.add(feat, prop, action, flags["term"].float(), flags["term"], flags["trunc"], flags["valid"],
                flags["new"], goal)
    return truth, where


def schedule(envs: int, seed: int, lo: int = 20, hi: int = 30) -> list[list[tuple[int, str]]]:
    """Random lengths. The end kinds alternate, with a different phase for each env."""
    rng = random.Random(seed)
    return [[(rng.randint(lo, hi), ("term", "trunc")[(i + e) % 2]) for i in range(60)] for e in range(envs)]


def reference(truth: dict, tick: int, e: int, head: int) -> tuple[float, float, bool, int | None]:
    """Slow n-step target: (ret, disc, has_target, boot offset). The reward is 1 at success only."""
    for k in range(NSTEP):
        if tick + k >= head:
            break
        row = truth[(tick + k, e)]
        assert row.valid, "a window met a row without an action before an episode end"
        if row.term:
            return GAMMA ** k, 0.0, True, None
        if row.trunc:                           # bootstrap on the row of the truncated transition
            return 0.0, GAMMA ** k, k >= 1, k
    else:
        k = NSTEP
    boot = k if tick + k < head else k - 1     # the boot row needs a recorded action
    return 0.0, GAMMA ** boot, boot >= 1, boot


def decode(x: torch.Tensor) -> list[tuple[int, int]]:
    return [(int(a), int(b)) for a, b in zip(x[:, 0, 0, 0].tolist(), x[:, 0, 0, 1].tolist())]


@pytest.fixture(scope="module")
def wrapped() -> tuple[Buffer, dict, dict]:
    buf = Buffer(ticks=64, envs=3, g=G)
    truth, where = fill(buf, schedule(3, seed=0), ticks=200)
    assert buf.head > buf.T
    return buf, truth, where


@pytest.fixture(scope="module")
def sampled(wrapped) -> dict:
    buf, _, _ = wrapped
    return buf.sample(4000, torch.Generator().manual_seed(1), nstep=NSTEP, gamma=GAMMA)


def test_buffer_next_row(wrapped, sampled) -> None:
    buf, truth, where = wrapped
    last = 0
    for (ep, step), (nep, nstep_) in zip(decode(sampled["feat"]), decode(sampled["next_feat"])):
        assert (nep, nstep_) == (ep, step + 1)
        row = truth[where[(ep, step)]]
        assert row.valid
        last += row.term or row.trunc
    assert last > 0, "no sampled row was the last transition of an episode"
    assert torch.equal(sampled["next_proprio"][:, :2], sampled["next_feat"][:, 0, 0, :2].float())


def test_nstep_target_matches_reference(wrapped, sampled) -> None:
    buf, truth, where = wrapped
    seen = {"success": 0, "time_limit": 0, "newest": 0, "full": 0}
    for i, (ep, step) in enumerate(decode(sampled["feat"])):
        tick, e = where[(ep, step)]
        ret, disc, has_target, boot = reference(truth, tick, e, buf.head)
        assert bool(sampled["has_target"][i]) == has_target, (tick, e)
        if not has_target:
            continue
        assert abs(float(sampled["ret"][i]) - ret) < 1e-5, (tick, e)
        assert abs(float(sampled["disc"][i]) - disc) < 1e-5, (tick, e)
        if boot is None:
            seen["success"] += 1
            continue
        assert decode(sampled["boot_feat"][i:i + 1]) == [(ep, step + boot)], (tick, e)
        assert torch.allclose(sampled["boot_action"][i, :2], torch.tensor([ep, step + boot]) / 1000)
        assert sampled["boot_proprio"][i, :2].tolist() == [ep, step + boot]
        if tick + NSTEP >= buf.head:
            seen["newest"] += 1
        elif truth[(tick + boot, e)].trunc:
            seen["time_limit"] += 1
        else:
            seen["full"] += 1
    assert all(v > 0 for v in seen.values()), seen


def test_nstep_target_stops_at_episode_end(wrapped, sampled) -> None:
    eps = [ep for ep, _ in decode(sampled["feat"])]
    boot_eps = [ep for ep, _ in decode(sampled["boot_feat"])]
    for i, (ep, boot_ep) in enumerate(zip(eps, boot_eps)):
        if float(sampled["disc"][i]) > 0:
            assert ep == boot_ep
    # After a success the target has no bootstrap and holds the discounted reward only.
    success = (sampled["disc"] == 0) & sampled["has_target"]
    assert bool(success.any()) and bool((sampled["ret"][success] > 0.9).all())


def test_goal_rows_follow_their_episode(wrapped, sampled) -> None:
    buf, _, _ = wrapped
    eps = sampled["feat"][:, 0, 0, 0]
    assert torch.equal(sampled["goal"][:, 0, 0, 0], eps)
    assert bool((sampled["goal"][:, 0, 0, 1] == -1).all())
    # Every stored row, not only the sampled ones.
    for tick in range(buf.head - buf.T, buf.head):
        s = tick % buf.T
        assert torch.equal(buf.goal[buf.ep[s], 0, 0, 0], buf.feat[s, :, 0, 0, 0]), tick


def test_windows_stay_in_one_episode(wrapped) -> None:
    buf, truth, where = wrapped
    length = 5
    out = buf.windows(1000, length, torch.Generator().manual_seed(2))
    assert out["feat"].shape == (1000, length + 1, G, G, CHANNELS) and out["action"].shape == (1000, length, ACT)
    for i in range(1000):
        rows = decode(out["feat"][i])
        tick, e = where[rows[0]]
        ref_ok = all(truth[(tick + k, e)].valid for k in range(length)) and not any(
            truth[(tick + k, e)].term or truth[(tick + k, e)].trunc for k in range(length - 1))
        assert bool(out["ok"][i]) == ref_ok, (tick, e)
        if ref_ok:
            assert rows == [(rows[0][0], rows[0][1] + k) for k in range(length + 1)]
            assert torch.allclose(out["action"][i, :, 1], torch.tensor([r[1] for r in rows[:length]]) / 1000)
    assert 0 < int(out["ok"].sum()) < 1000


def test_goal_ring_survives_long_episode() -> None:
    buf = Buffer(ticks=60, envs=8, g=G)
    episodes = [[(200, "trunc")] * 3] + [[(14, "term")] * 40 for _ in range(7)]
    fill(buf, episodes, ticks=200)
    for tick in range(buf.head - buf.T, buf.head):
        s = tick % buf.T
        assert torch.equal(buf.goal[buf.ep[s], 0, 0, 0], buf.feat[s, :, 0, 0, 0]), tick


def test_collector_last_observation_and_new_episode(stub_backbone) -> None:
    task = GoalTask(4, "pusher", stub_backbone, SimConfig(horizon=20), seed=0)
    buf = Buffer(ticks=64, envs=4, g=stub_backbone.g)
    col = Collector(task, buf)
    ctrl = Scripted(task.sim, noise=0.3, seed=0)
    policy = lambda feat, prop: ctrl.act()
    checked = 0
    for _ in range(40):
        col.tick(policy, on_reset=ctrl.reset)
        if not bool(col.ended.any()):
            continue
        ended, k = col.ended.clone(), buf.head - 1
        last_feat, last_prop, old_goal = task.features(), task.proprio(), task.goal_feat.clone()
        col.tick(policy, on_reset=ctrl.reset)                           # writes the last observation
        col.tick(policy, on_reset=ctrl.reset)                           # starts the new episode
        for e in ended.nonzero().squeeze(-1).tolist():
            assert bool(buf.valid[k, e]) and bool(buf.term[k, e] | buf.trunc[k, e])
            assert not bool(buf.valid[k + 1, e])
            assert torch.equal(buf.feat[k + 1, e], last_feat[e]) and torch.equal(buf.proprio[k + 1, e], last_prop[e])
            assert buf.ep[k + 1, e] == buf.ep[k, e]
            assert bool(buf.valid[k + 2, e]) and buf.ep[k + 2, e] != buf.ep[k, e]
            assert torch.equal(buf.goal[buf.ep[k + 2, e]], task.goal_feat[e])
            assert not torch.equal(buf.goal[buf.ep[k + 2, e]], old_goal[e])
            checked += 1
        break
    assert checked > 0, "no episode ended in 40 ticks"
