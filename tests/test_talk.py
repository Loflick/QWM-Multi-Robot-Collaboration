"""Checks of the 2D test of talking against showing (humanoid/talk_test.py)."""
import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from humanoid.talk_test import BASE, DROP, DT, HORIZON, NONE, SPOT, TASKS, Arm, World, pretrain, teach  # noqa: E402


@pytest.mark.parametrize("name", ["base", "swap", "routine1", "routine3"])
def test_exact_words_solve_the_task(name):
    world = World(128, {"base": BASE, **TASKS}[name], "cpu", 3)
    world.reset()
    solved, live = torch.zeros(128, dtype=torch.bool), torch.ones(128, dtype=torch.bool)
    for _ in range(HORIZON):
        _, _, term, trunc, info = world.step(world.word_action(world.right_word()[0])[:, None])
        solved |= live & info["success"]
        live &= ~(term | trunc)
    assert solved.float().mean() > 0.9


def test_a_short_routine_starts_with_the_other_crates_in_place():
    world = World(64, TASKS["routine1"], "cpu", 4)
    world.reset()
    gap = torch.linalg.vector_norm(world.crates - world.bays, dim=2)
    assert (gap[:, 1:] == 0).all() and (gap[:, 0] > world.cfg.bay_tol).all()


def test_the_word_for_a_held_crate_names_its_own_spot():
    world = World(64, TASKS["swap"], "cpu", 5)
    world.reset()
    world.held[:] = torch.arange(64) % 3
    word = world.right_word()[0]
    go = (word >= SPOT) & (word < DROP)
    place = world.spots()[torch.arange(64), (word - SPOT).clamp(0, 2)]
    assert go.any() and torch.allclose(place[go], world.bays[torch.arange(64), world.held][go])


def test_the_practice_has_a_word_in_each_changed_world():
    _, words = pretrain(1, "cpu", 0, steps=600, per=4)
    assert (words[1] != NONE).all()


def test_teach_counts_human_time_and_stops_at_the_budget():
    base, words = pretrain(1, "cpu", 0, steps=20, per=4)
    arms = (Arm("live", "live", 2), Arm("after", "after"), Arm("show", "show", 1))
    runs = {r["arm"]: r for r in teach(TASKS["swap"], base, words, 1, 30.0, "cpu", 0, arms)}
    assert all(abs(r["watch"][-1] - 30.0) <= DT for r in runs.values())
    assert runs["live"]["speech"][-1] == 0 and runs["live"]["control"][-1] == 0
    assert 0 < runs["show"]["control"][-1] <= 30.0
    assert runs["live"]["helped"][-1] > 0 and runs["after"]["helped"][-1] == 0
