"""Tests of jev/workshop/second_try.py: the counts of plain second tries against the baseline.

A stand-in makes the evaluations, so the tests need no simulator.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "jev", "workshop"))
sys.path.insert(0, ROOT)

import record_scenes  # noqa: E402
import second_try  # noqa: E402
from action_rules import RULES  # noqa: E402

FIRST = 4000
BASE = [[1, 0, 0, 1], [1, 1, 0, 1]]
TRIES = {0: BASE, 1: [[1, 1, 0, 1], [0, 1, 0, 1]], 2: [[1, 0, 0, 1], [1, 1, 1, 1]], 3: [[1, 1, 0, 1], [1, 1, 1, 1]]}
COMMON = {"ckpt": "ckpt.pt", "envs": 4, "batches": 2, "seed": FIRST, "candidates": 8, "beam": 4, "beta": 0.5,
          "mode": "independent", "gate": 0.0, "gate_fallback": "sample", "gate_shuffle": False, "lcb": 2.0, "lag": 1,
          "dropout": 0.0, "no_messages": False, "no_roll": False}
DEFAULTS = {"depth": -1, "policy": "mean", "scorer": "q"}


def make_folder(tmp_path, rule="search_critic", base=BASE, **args):
    folder = tmp_path / "car_s0"
    (folder / "results").mkdir(parents=True)
    (folder / "run.env").write_text("QWM_SIM=workshop QWM_BODY=car QWM_WS_OPTS=task=cook SEED=0\n")
    (folder / "ckpt.pt").write_text("weights")
    held = {**COMMON, **DEFAULTS, **RULES[rule][2], **args}
    (folder / "results" / "eval_development.json").write_text(json.dumps({"args": held, "per_batch_success": base}))
    return str(folder)


@pytest.fixture
def ran(monkeypatch):
    """Stand in for the evaluation. Return the list of (rule, action seed) that ran."""
    calls = []

    def run_rule(folder, settings, rule, name, args, seed, python, stop, extra=()):
        path = os.path.join(folder, "results", name)
        if os.path.exists(path):
            return path
        action_seed = int(extra[extra.index("--action-seed") + 1])
        calls.append((rule, action_seed))
        held = {**COMMON, **DEFAULTS, "wm": "trained", **RULES[rule][2], "seed": seed, "action_seed": action_seed}
        with open(path, "w") as f:
            json.dump({"args": held, "per_batch_success": TRIES[(action_seed - FIRST) // second_try.SEED_STEP]}, f)
        return path

    monkeypatch.setattr(second_try, "run_rule", run_rule)
    monkeypatch.setenv("QWM_PYTHON", "python")
    return calls


def test_the_counts_of_three_tries(tmp_path, ran, capsys):
    folder = make_folder(tmp_path)
    assert second_try.main([folder]) == 0
    assert ran == [("search_critic", s) for s in (4000, 14000, 24000, 34000)]
    with open(os.path.join(folder, "results", "second_try_search_critic.json")) as f:
        out = json.load(f)
    assert (out["scenes"], out["failed"], out["fixed"], out["broken"], out["stay_failed"]) == (8, 3, [1, 1, 2], [1, 0, 0], 1)
    # One scene fails each of the four attempts, two scenes fail two attempts, and one scene fails one.
    assert out["scenes_by_failed_attempts"] == [4, 1, 2, 0, 1]
    assert "stay failed 1; room after one try 0.2083, after 3 0.1250" in capsys.readouterr().out
    assert second_try.main([folder]) == 0 and len(ran) == 4  # a second call runs nothing


def test_a_body_with_the_mean_action_needs_another_rule(tmp_path, ran, capsys):
    folder = make_folder(tmp_path, rule="mean")
    assert second_try.main([folder]) == 2
    assert "Give --rule sample" in capsys.readouterr().err and not ran
    assert second_try.main(["--rule", "sample", folder]) == 0
    assert ran == [("mean", 4000), ("sample", 14000), ("sample", 24000), ("sample", 34000)]


def test_a_body_with_no_failed_scene_runs_nothing(tmp_path, ran, capsys):
    assert second_try.main([make_folder(tmp_path, rule="mean", base=[[1] * 4] * 2)]) == 0
    assert "failed   0 of 8; no try ran" in capsys.readouterr().out and not ran


def test_a_baseline_that_does_not_repeat_stops_the_script(tmp_path, ran, capsys):
    folder = make_folder(tmp_path, base=[[1, 0, 0, 1], [1, 1, 1, 1]])
    assert second_try.main([folder]) == 2
    assert "1 scenes have another outcome" in capsys.readouterr().err
    assert len(ran) == 1 and not os.path.exists(os.path.join(folder, "results", "second_try_search_critic.json"))


def test_a_file_of_another_try_and_a_try_as_baseline_are_refused(tmp_path, ran, capsys):
    folder = make_folder(tmp_path)
    second_try.main([folder])
    results = os.path.join(folder, "results")
    os.replace(os.path.join(results, "eval_second_search_critic_2.json"), os.path.join(results, "eval_second_search_critic_1.json"))
    assert second_try.main([folder]) == 2
    assert "action_seed is 24000 and not 14000" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="plain second try"):
        record_scenes.load_inputs(folder, "eval_second_search_critic_3")
    assert second_try.main([make_folder(tmp_path / "b", action_seed=14000)]) == 2
    assert "not a baseline evaluation" in capsys.readouterr().err


def test_the_evaluation_refuses_an_action_seed_with_the_hook():
    done = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "evaluate.py"), "--hook", "--action-seed", "1"],
                          capture_output=True, text=True, env={**os.environ, "PYTHONPATH": ROOT, "CUDA_VISIBLE_DEVICES": ""})
    assert done.returncode == 2 and "does not go with --hook" in done.stderr
