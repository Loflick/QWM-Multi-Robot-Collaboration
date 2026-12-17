"""Checks of the 2D test of talking against showing (humanoid/talk_test.py)."""
import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from humanoid.talk_test import BASE, DROP, DT, OBS, SPOT, TASKS, Arm, World, pretrain, teach  # noqa: E402


@pytest.mark.parametrize("name", ["base", "swap", "routine3", "routine12"])
def test_exact_words_solve_the_task(name):
    world = World(128, {"base": BASE, **TASKS}[name], "cpu", 3)
    world.reset()
    solved, live = torch.zeros(128, dtype=torch.bool), torch.ones(128, dtype=torch.bool)
    for _ in range(world.cfg.horizon):
        _, _, term, trunc, info = world.step(world.word_action(world.right_word()[0])[:, None])
        solved |= live & info["success"]
        live &= ~(term | trunc)
    assert solved.float().mean() > 0.9


def test_a_full_round_moves_the_light_and_the_places():
    world = World(8, TASKS["routine6"], "cpu", 4)
    world.reset()
    first = world.bays.clone()
    world.crates = world.bays.clone()
    _, _, term, _, _ = world.step(torch.tensor([0.0, 0.0, -1.0]).expand(8, 1, 3))
    assert (world.round == 1).all() and not term.any()
    assert (torch.linalg.vector_norm(world.bays - first, dim=2) > world.cfg.bay_tol).all()
    world.crates = world.bays.clone()
    _, _, term, _, info = world.step(torch.tensor([0.0, 0.0, -1.0]).expand(8, 1, 3))
    assert term.all() and info["success"].all() and (world.round == 0).all()


def test_restore_brings_back_the_round():
    world = World(4, TASKS["routine6"], "cpu", 4)
    world.reset()
    saved = world.snapshot()
    world.crates = world.bays.clone()
    world.step(torch.tensor([0.0, 0.0, -1.0]).expand(4, 1, 3))
    world.restore(saved, torch.tensor([0, 2]))
    assert world.round.tolist() == [0, 1, 0, 1]


def test_the_word_for_a_held_crate_names_its_own_spot():
    world = World(64, TASKS["swap"], "cpu", 5)
    world.reset()
    world.held[:] = torch.arange(64) % 3
    word = world.right_word()[0]
    go = (word >= SPOT) & (word < DROP)
    place = world.spots()[torch.arange(64), (word - SPOT).clamp(0, 5)]
    assert go.any() and torch.allclose(place[go], world.bays[torch.arange(64), world.held][go])


def test_lessons_change_the_habit_and_not_the_words():
    robot = pretrain(1, "cpu", 0, steps=5, per=4)
    body, habit = [p.clone() for p in robot.body.p], [p.clone() for p in robot.habit.p]
    robot.train(torch.randn(1, 8, OBS), torch.rand(1, 8, 3), torch.ones(1, dtype=torch.bool))
    assert all(torch.equal(a, b) for a, b in zip(body, robot.body.p))
    assert not torch.equal(habit[0], robot.habit.p[0])


def test_teach_counts_human_time_and_stops_at_the_budget():
    base = pretrain(1, "cpu", 0, steps=20, per=4)
    arms = (Arm("live", "live", 2), Arm("after", "after"), Arm("show", "show", 1))
    runs = {r["arm"]: r for r in teach(TASKS["swap"], base, 1, 30.0, "cpu", 0, arms)}
    assert all(abs(r["watch"][-1] - 30.0) <= DT for r in runs.values())
    assert runs["live"]["speech"][-1] == 0 and runs["live"]["control"][-1] == 0
    assert 0 < runs["show"]["control"][-1] <= 30.0
    assert runs["live"]["helped"][-1] > 0 and runs["after"]["helped"][-1] == 0
