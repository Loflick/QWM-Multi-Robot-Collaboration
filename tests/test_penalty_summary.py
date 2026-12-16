"""Tests of jev/workshop/penalty_summary.py: the table of a penalty against plain second tries."""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "jev", "workshop"))

import penalty_summary  # noqa: E402
from penalty_summary import GROUPS, SummaryError  # noqa: E402


def control(folder, name, with_label, other, solved, sizes=(4, 2, 10), off=0, label="stuck"):
    os.makedirs(os.path.join(folder, "results"), exist_ok=True)
    groups = {group: {"scenes": size, "changed": changed} for group, size, changed in zip(GROUPS, sizes, (with_label, other, solved))}
    with open(os.path.join(folder, "results", f"control_{name}.json"), "w") as f:
        json.dump({"groups": groups, "off": off, "label": label}, f)


def test_the_outcomes_hold_one_row_for_each_scene_of_a_group(tmp_path):
    folder = str(tmp_path / "car_s0")
    control(folder, "pen", ["0:1", "0:2", "1:0"], ["0:3"], [])
    control(folder, "plain", ["0:1"], ["0:3", "1:1"], ["1:2"])
    out = penalty_summary.outcomes(folder, ["pen", "plain"])
    assert out[GROUPS[0]].shape == (4, 2) and out[GROUPS[0]].sum(axis=0).tolist() == [3, 1]  # one scene that no control fixes
    assert out[GROUPS[1]].sum(axis=0).tolist() == [1, 2] and out[GROUPS[2]].shape == (10, 2) and out[GROUPS[2]].sum() == 1


def test_the_exchange_test_sees_a_penalty_that_fixes_more_and_not_one_that_fixes_the_same():
    rng = np.random.default_rng(1)
    same = rng.random((200, 4)) < 0.7
    stat, p = penalty_summary.exchange_test(same, draws=20_000)
    assert abs(stat) < 15 and p > 0.05
    better = same.copy()
    better[:, 0] = rng.random(200) < 0.95
    stat, p = penalty_summary.exchange_test(better, draws=20_000)
    assert stat > 30 and p < 0.001
    assert penalty_summary.exchange_test(np.zeros((0, 4), dtype=bool)) == (0.0, 1.0)
    assert penalty_summary.exchange_test(np.ones((5, 4), dtype=bool), draws=1000) == (0.0, 1.0)  # no scene differs
    one = np.zeros((40, 2), dtype=bool)
    one[:, 0] = True  # the penalty fixes each scene and the one plain try none: no draw is as large, and p is above 0
    assert penalty_summary.exchange_test(one, draws=1000) == (40.0, 1 / 1001)


def test_main_prints_the_table_and_refuses_controls_that_do_not_fit(tmp_path, capsys):
    folder = str(tmp_path / "car_s0")
    control(folder, "pen", ["0:1", "0:2", "1:0"], ["0:3"], [])
    control(folder, "plain", ["0:1"], ["0:3", "1:1"], ["1:2"])
    assert penalty_summary.main([folder, "--penalty", "pen", "--plain", "plain"]) == 0
    text = capsys.readouterr().out
    assert "failed with the label, fixed: 4 scenes; penalty 3; plain tries [1]; penalty minus the mean of the plain tries +2.0" in text
    assert "solved, broken: 10 scenes; penalty 0; plain tries [1]" in text and text.count("car_s0") == 1 and "\nall\n" in text
    assert "3 scenes that 0 plain tries fix, penalty 2; 1 scenes that 1 plain tries fix, penalty 1" in text
    control(folder, "wide", [], [], [], sizes=(5, 1, 10))
    assert penalty_summary.main([folder, "--penalty", "pen", "--plain", "wide"]) == 2
    assert "do not hold the same scenes in the group 'failed, with the label': the labels are ['stuck'], the sizes [4, 5]" in capsys.readouterr().err
    control(folder, "other", ["0:1"], [], [], label="fumbles")  # the failed scenes are split by another label
    control(folder, "many", ["0:5", "0:6", "0:7"], [], [])  # with pen, 6 changed scenes in a group of 4: other scenes
    for name in ("other", "many"):
        with pytest.raises(SummaryError, match="do not hold the same scenes"):
            penalty_summary.outcomes(folder, ["pen", name])
    control(folder, "part", ["0:1"], [], [], off=3)  # a control of a rule file, not of each scene
    control(folder, "plainrules", ["0:1"], [], [], label=None)
    for name in ("part", "plainrules", "none"):
        with pytest.raises(SummaryError, match="No table was made"):
            penalty_summary.read_control(folder, name)
