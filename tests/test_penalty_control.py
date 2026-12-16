"""Tests of jev/workshop/penalty_control.py: the counts of a control against the baseline.

A stand-in makes the evaluation, so the tests need no simulator.
"""
from __future__ import annotations

import json
import os
import sys
import types

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "jev", "workshop"))
sys.path.insert(0, HERE)

import penalty_control  # noqa: E402
import retry_loop  # noqa: E402
from retry_loop import LoopError  # noqa: E402

ROWS, BATCHES, FIRST = 4, 2, 4000
KEYS = [f"{b}:{row}" for b in range(BATCHES) for row in range(ROWS)]
LABELS = {"0:1": ["stuck"], "0:2": ["fumbles"], "1:3": []}  # the failed scenes of the baseline and their labels
WITH_PENALTY = {"0:1": True, "0:2": False, "1:3": True, "1:0": False}  # the outcome with the penalty on, where it differs
NUMBERS = {"lookahead": int, "extra_candidates": int, "tol": float, "weight": float, "reject": float}


class Stand:
    """The stand-in for run_rule: it writes the evaluation that the command asks for."""

    def __init__(self, change=None):
        self.commands, self.change = [], change

    def __call__(self, folder, settings, rule, name, args, seed, python, stop, extra=()):
        path = os.path.join(folder, "results", name)
        if os.path.exists(path):
            return path
        self.commands.append(list(extra))
        held = {**args, "wm": "trained", "hook": True, "motion": None, "extra_candidates": None}
        flags = iter(extra[1:])
        for flag in flags:
            key, value = flag[2:].replace("-", "_"), next(flags)
            held[key] = NUMBERS.get(key, str)(value)
        with open(os.path.join(folder, held["rules"])) as f:
            on = {f"{e['batch']}:{e['row']}" for e in json.load(f)["active"]}
        solved = {key: WITH_PENALTY.get(key, key not in LABELS) if key in on else key not in LABELS for key in KEYS}
        if self.change:
            self.change(solved)
        grid = lambda value: [[value(f"{b}:{row}") for row in range(ROWS)] for b in range(BATCHES)]  # noqa: E731
        result = {"args": held, "per_batch_success": grid(lambda key: int(solved[key])),
                  "per_batch_hook_counters": [{"active_steps": row, "changed_steps": row, "all_rejected": [0] * ROWS}
                                              for row in grid(lambda key: int(key in on))],
                  "rules_sha256": retry_loop.sha256(os.path.join(folder, held["rules"]))}
        with open(path, "w") as f:
            json.dump(result, f)
        return path


@pytest.fixture
def folder(tmp_path, monkeypatch):
    path = tmp_path / "car_s0"
    (path / "results").mkdir(parents=True)
    (path / "run.env").write_text("QWM_SIM=workshop QWM_BODY=car SEED=0\n")
    (path / "ckpt.pt").write_text("weights")
    (path / "results" / "motion.pt").write_text("")
    base = {"ckpt": "ckpt.pt", "envs": ROWS, "batches": BATCHES, "seed": FIRST, "depth": 2, "scorer": "random", "policy": "mean",
            "candidates": 8, "beam": 4, "beta": 0.5, "mode": "independent", "gate": 0.0, "gate_fallback": "sample",
            "gate_shuffle": False, "lcb": 2.0, "lag": 1, "dropout": 0.0, "no_messages": False, "no_roll": False}
    (path / "results" / "eval_development.json").write_text(json.dumps({"args": base}))
    np.savez(path / "results" / "scenes_development.npz", success=np.array([key not in LABELS for key in KEYS]),
             length=np.full(len(KEYS), 10), seed=np.repeat(np.arange(BATCHES) + FIRST, ROWS),
             row=np.tile(np.arange(ROWS), BATCHES), first_seed=FIRST)
    monkeypatch.setenv("QWM_PYTHON", "python")
    monkeypatch.setattr(penalty_control, "tests_source", lambda task: lambda file, indices: {i: LABELS[KEYS[i]] for i in indices})
    return str(path)


def cli(folder, **changes):
    values = {"folder": folder, "name": "c", "all": "stuck", "rules": None, "source": "model", "motion": "results/motion.pt",
              "lookahead": 2, "weight_form": "rank", "weight": None, "reject": None, "tol": 0.0, "extra_candidates": None,
              "split": None}
    return types.SimpleNamespace(**{**values, **changes})


def test_the_penalty_in_each_scene_counts_the_fixed_and_the_broken_scenes(folder, monkeypatch):
    stand = Stand()
    monkeypatch.setattr(penalty_control, "run_rule", stand)
    out = penalty_control.control(cli(folder))
    groups = out["groups"]
    assert groups["failed, with the label"] == {"scenes": 1, "changed": ["0:1"]}
    assert groups["failed, with another label or none"] == {"scenes": 2, "changed": ["1:3"]}
    assert groups["solved"] == {"scenes": 5, "changed": ["1:0"]}
    assert out["off"] == 0 and out["counters"] == {"active_steps": 8, "changed_steps": 8, "all_rejected": 0}
    assert out["label"] == "stuck"
    with open(os.path.join(folder, "results", "control_c_rules.json")) as f:
        assert len(json.load(f)["active"]) == ROWS * BATCHES
    with open(os.path.join(folder, "results", "control_c.json")) as f:
        assert json.load(f) == out
    assert "--motion" in stand.commands[0] and stand.commands[0][:3] == ["--hook", "--source", "model"]
    assert "solved: 5 scenes, 1 broken" in penalty_control.report(out)
    penalty_control.control(cli(folder))  # a run again makes no evaluation
    assert len(stand.commands) == 1
    with pytest.raises(LoopError, match="is not the rule file of this run"):  # another penalty under the same name
        penalty_control.control(cli(folder, all="reroll"))


def test_a_control_penalty_splits_the_failed_scenes_by_the_named_label(folder, monkeypatch):
    monkeypatch.setattr(penalty_control, "run_rule", Stand())
    out = penalty_control.control(cli(folder, all="reroll"))  # no scene has a label reroll
    assert out["groups"]["failed, with the label"]["scenes"] == 0 and out["groups"]["failed, with another label or none"]["scenes"] == 3
    out = penalty_control.control(cli(folder, name="d", all="reroll", split="stuck"))
    assert out["groups"]["failed, with the label"] == {"scenes": 1, "changed": ["0:1"]} and out["label"] == "stuck"
    assert out["groups"]["failed, with another label or none"] == {"scenes": 2, "changed": ["1:3"]}


def test_a_rule_file_and_the_true_poses(folder, monkeypatch):
    stand = Stand()
    monkeypatch.setattr(penalty_control, "run_rule", stand)
    with open(os.path.join(folder, "results", "r.json"), "w") as f:
        json.dump({"active": [{"penalty": "stuck", "batch": 0, "row": 1}]}, f)
    out = penalty_control.control(cli(folder, all=None, rules="results/r.json", source="sim", motion=None))
    assert out["groups"]["failed, with the label"] == {"scenes": 1, "changed": ["0:1"]}
    assert out["groups"]["solved"]["scenes"] == 0 and out["off"] == 7 and out["off_changed"] == [] and out["label"] is None
    assert stand.commands[0][:3] == ["--hook", "--source", "sim"] and "--motion" not in stand.commands[0]
    assert not os.path.exists(os.path.join(folder, "results", "control_c_rules.json"))


def test_a_scene_with_no_penalty_that_changes_stops_the_control(folder, monkeypatch):
    monkeypatch.setattr(penalty_control, "run_rule", Stand(change=lambda solved: solved.update({"1:1": False})))
    with open(os.path.join(folder, "results", "r.json"), "w") as f:
        json.dump({"active": [{"penalty": "stuck", "batch": 0, "row": 1}]}, f)
    with pytest.raises(LoopError, match="1 scenes with no penalty have another outcome than in the baseline"):
        penalty_control.control(cli(folder, all=None, rules="results/r.json"))
    assert not os.path.exists(os.path.join(folder, "results", "control_c.json"))


def test_the_control_refuses_a_bad_argument(folder, monkeypatch, capsys):
    monkeypatch.setattr(penalty_control, "run_rule", Stand())
    for changes, words in [
        ({"name": "A b"}, "The control name is"),
        ({"source": "sim"}, "--motion is for the source model"),
        ({"motion": None}, "The source model needs --motion"),
        ({"all": "jams"}, "--all names jams"),
        ({"all": None, "rules": "results/none.json"}, "is not a file below the body folder"),
        ({"tol": None}, "The weight form rank needs --tol"),
        ({"split": "stcuk"}, "--split names stcuk, and the written tests have the labels stuck, knocks_out, fumbles"),
    ]:
        with pytest.raises(LoopError, match=words):
            penalty_control.control(cli(folder, **changes))
    for name, content in [("no_batch", {"active": [{"penalty": "stuck", "row": 1}]}), ("no_list", {"active": 5}),
                          ("far", {"active": [{"penalty": "stuck", "batch": 9, "row": 1}]}), ("cut", None)]:
        with open(os.path.join(folder, "results", name + ".json"), "w") as f:
            f.write("{" if content is None else json.dumps(content))
        with pytest.raises(LoopError, match="Cannot use the rule file"):
            penalty_control.control(cli(folder, all=None, rules=f"results/{name}.json"))
    code = penalty_control.main([folder, "A b", "--all", "stuck", "--source", "sim", "--lookahead", "2", "--weight-form", "rank",
                                 "--tol", "0"])
    assert code == 2 and "penalty_control.py: The control name is" in capsys.readouterr().err
