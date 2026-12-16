"""Tests of the draft written tests of the Deliver failure labels (jev/workshop/deliver_labels.py)."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "jev", "workshop"))

import deliver_labels as dl  # noqa: E402
import deliver_notes_check  # noqa: E402

T = 121
BAYS = np.array([[-3.0, 3.0], [3.0, 3.0], [3.0, -3.0]])
FREE = (2.0, 0.0)  # a place of the robot with no obstacle near it
AWAY = np.array([[-2.0, -2.0], [1.5, -2.0], [2.0, -1.0]])  # crates outside their bays and off each obstacle
AT_WALL = (0.36, 2.0)  # the robot disc is 0.01 m from the upper wall bar
AT_PILLAR = (2.89, 0.5)  # a crate disc here is 0.01 m from the pillar at (3.5, 0.5)


def make_record(scenes: int) -> dict[str, np.ndarray]:
    """Return a record of failed scenes in which no label holds: the robot rests at FREE, the crates at AWAY."""
    robot = np.zeros((scenes, T, 3))
    robot[:, :, :2] = FREE
    return {
        "robot": robot, "crates": np.tile(AWAY, (scenes, T, 1, 1)), "held": np.full((scenes, T), -1, dtype=np.int8),
        "bays": np.tile(BAYS, (scenes, 1, 1)), "pillars": np.tile(np.array([[-3.5, -0.5], [3.5, 0.5]]), (scenes, 1, 1)),
        "length": np.full(scenes, T - 1), "success": np.zeros(scenes, dtype=bool),
        "walls": np.array([[-0.1, 0.8, 0.1, 4.5], [-0.1, -4.5, 0.1, -0.8]]),
        "arena_half": np.float64(4.5), "crate_radius": np.float64(0.3), "bay_tol": np.float64(0.35),
        "pillar_radius": np.float64(0.3), "body_radius": np.float64(0.25), "body": np.array("omni"),
    }


def test_no_fault_gives_none():
    record = make_record(1)
    assert dl.label_scene(record, 0) == {} and dl.first_label({}) == "none"


def test_stuck_by_the_robot_and_by_the_held_crate():
    record = make_record(4)
    record["robot"][0, 30:, :2] = AT_WALL  # the robot stays at the wall from step 30
    record["crates"][1, :, 0] = AT_PILLAR  # crate 0 lies at a pillar, and the robot holds it from step 10
    record["held"][1, 10:] = 0
    record["crates"][2, :, 0] = AT_PILLAR  # the same crate with no grip does not count
    record["robot"][3, 30:60, :2] = AT_WALL  # 30 steps at the wall are too short
    assert dl.label_scene(record, 0) == {"stuck": 30}
    assert dl.label_scene(record, 1) == {"stuck": 10}
    assert dl.label_scene(record, 2) == {} and dl.label_scene(record, 3) == {}


def test_stuck_needs_the_share_of_the_span():
    record = make_record(2)
    need = int(dl.STUCK_SHARE * dl.STUCK_STEPS)
    record["robot"][0, 20:20 + need, :2] = AT_WALL  # exactly the share of one span
    record["robot"][1, 20:20 + need - 1, :2] = AT_WALL  # one step less
    assert dl.stuck_step(record, 0) == 20 and dl.stuck_step(record, 1) is None


def test_knocks_out():
    record = make_record(5)
    record["crates"][0, :50, 1] = BAYS[1]  # crate 1 lies in its bay and is outside from step 50 to the end
    record["crates"][1, :50, 1] = BAYS[1]  # outside for a time, and in its bay again at the end
    record["crates"][1, 80:, 1] = BAYS[1]
    record["crates"][2, 20:50, 1] = BAYS[1]  # in its bay only while the robot holds it: not delivered
    record["held"][2, 10:60] = 1
    record["crates"][3, 40:, 1] = BAYS[1]  # delivered and still in its bay at the end
    record["crates"][4, :20, 1] = BAYS[1]  # two exits: the last one counts
    record["crates"][4, 40:60, 1] = BAYS[1]
    assert dl.label_scene(record, 0) == {"knocks_out": 50}
    assert dl.knocks_out_step(record, 1) is None
    assert dl.knocks_out_step(record, 2) is None
    assert dl.label_scene(record, 3) == {}
    assert dl.knocks_out_step(record, 4) == 60


def test_fumbles_counts_the_grips_that_end_outside_the_bay():
    record = make_record(3)
    for k in range(dl.FUMBLE_GRIPS):
        record["held"][0, 10 + 10 * k:15 + 10 * k] = 2
    for k in range(dl.FUMBLE_GRIPS - 1):
        record["held"][1, 10 + 10 * k:15 + 10 * k] = 2
    for k in range(dl.FUMBLE_GRIPS):  # each grip ends in the bay
        record["held"][2, 10 + 10 * k:15 + 10 * k] = 2
    record["crates"][2, :, 2] = BAYS[2]
    assert dl.label_scene(record, 0) == {"fumbles": 15}
    assert dl.fumbles_step(record, 1) is None
    assert dl.fumbles_step(record, 2) is None


def test_first_label_is_the_earliest_fault():
    record = make_record(1)
    record["robot"][0, 30:, :2] = AT_WALL
    record["crates"][0, :20, 1] = BAYS[1]
    labels = dl.label_scene(record, 0)
    assert labels == {"stuck": 30, "knocks_out": 20} and dl.first_label(labels) == "knocks_out"
    assert dl.first_label({"fumbles": 5, "stuck": 5}) == "stuck"  # equal steps: the order of LABELS


def test_the_tests_read_the_scene_only_up_to_its_length():
    record = make_record(1)
    record["length"][0] = 70
    record["robot"][0, 71:, :2] = AT_WALL  # after the end of the scene
    assert dl.label_scene(record, 0) == {}


def test_bad_input_is_refused(tmp_path):
    with pytest.raises(dl.LabelError, match="Cannot read the record"):
        dl.load_record(str(tmp_path / "missing.npz"))
    record = make_record(1)
    del record["pillars"]
    np.savez(tmp_path / "short.npz", **record)
    with pytest.raises(dl.LabelError, match="has no keys"):
        dl.load_record(str(tmp_path / "short.npz"))
    with pytest.raises(dl.LabelError, match="has no scene 5"):
        dl.label_scene(make_record(1), 5)


def test_main_prints_the_counts(tmp_path, capsys):
    record = make_record(3)
    record["robot"][0, 30:, :2] = AT_WALL
    record["success"][2] = True
    np.savez(tmp_path / "record.npz", **record)
    assert dl.main([str(tmp_path / "record.npz")]) == 0
    out = capsys.readouterr().out
    assert "omni: 2 failed scenes of 3" in out and "scene 0: stuck from step 30" in out and "scene 1: none" in out
    assert dl.main([]) == 2
    assert dl.main([str(tmp_path / "missing.npz")]) == 2 and "No label was made" in capsys.readouterr().err


def test_agreement_and_the_coded_notes():
    observed, kappa = deliver_notes_check.agreement([True, True, False, False], [True, False, False, False])
    assert observed == pytest.approx(0.75) and kappa == pytest.approx(0.5)
    codes = {deliver_notes_check.S, deliver_notes_check.K, deliver_notes_check.C, deliver_notes_check.T}
    first, second = deliver_notes_check.PERSONS
    for person in (first, second):
        assert set(deliver_notes_check.CODED[person]) == set(deliver_notes_check.BODIES)
        for clips in deliver_notes_check.CODED[person].values():
            assert len(clips) == deliver_notes_check.CLIPS and all(set(clip) <= codes for clip in clips)
    assert deliver_notes_check.line("x", [True, False], [True, True]).startswith("x: first 1, second 2, both 1,")


def test_the_notes_table_and_a_missing_run_folder(tmp_path, capsys):
    first, second = deliver_notes_check.PERSONS
    text = deliver_notes_check.table([("omni-01", {first: ["stuck"], second: []}, {"fumbles": 172, "stuck": 31})])
    assert "| omni-01 | stuck | no theme | stuck 31, fumbles 172 |" in text
    assert deliver_notes_check.main([]) == 2
    capsys.readouterr()
    assert deliver_notes_check.main([str(tmp_path)]) == 2
    assert "deliver_notes_check.py:" in capsys.readouterr().err
