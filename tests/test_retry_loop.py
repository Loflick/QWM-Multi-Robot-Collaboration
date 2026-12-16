"""Tests of jev/workshop/retry_loop.py: the chain of labels, penalties, and retries of one body.

A stand-in makes the evaluation and the record of a retry: a scene is solved when its active
penalties hold each penalty that the scene needs. So the tests need no simulator.
"""
from __future__ import annotations

import json
import os
import re
import sys
import types

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "jev", "workshop"))
sys.path.insert(0, HERE)

import action_rules  # noqa: E402
import record_scenes  # noqa: E402
import retry_loop  # noqa: E402
from retry_loop import LoopError  # noqa: E402

ORDER = ["a", "b", "c"]
ROWS, BATCHES, FIRST = 4, 2, 4000
EVAL_ARGS = {"seed": FIRST, "ckpt": "ckpt.pt", "hook": True, "tol": 0.0}
SETTING = {"body": "car", "task": "deliver", "first_seed": FIRST, "retries": 3, "eval_args": EVAL_ARGS}
# The penalties that each failed scene needs, and the labels that the source gives for each attempt.
NEEDS = {"0:1": {"a"}, "0:2": {"a", "b"}, "1:0": {"a", "c"}, "1:1": {"b", "c"}, "1:3": {"c"}}
SCRIPT = {"0:1": [["a"]], "0:2": [["a"], ["b"]], "1:0": [["a"], ["a"]], "1:1": [["a"], ["b"], ["c"]], "1:3": [[]]}
KEYS = [f"{b}:{row}" for b in range(BATCHES) for row in range(ROWS)]


class World:
    """The stand-in for the label source and for the evaluation with its record."""

    def __init__(self, folder, name="t"):
        self.folder, self.name, self.asked, self.made = folder, name, [], []
        os.makedirs(os.path.join(folder, "results"))
        self.save("scenes_development.npz", {key: False for key in NEEDS}, {key: 10 for key in KEYS}, hook=None)

    def save(self, file, solved, length, hook=1):
        # The baseline record is in the form of a record from before the task seam: no key hook and no key task.
        extra = {} if hook is None else {"hook": hook, "task": "deliver"}
        np.savez(os.path.join(self.folder, "results", file), success=np.array([solved.get(key, True) for key in KEYS]),
                 length=np.array([length[key] for key in KEYS]), seed=np.repeat(np.arange(BATCHES) + FIRST, ROWS),
                 row=np.tile(np.arange(ROWS), BATCHES), first_seed=FIRST, **extra)

    def labels(self, path, indices):
        found = re.search(r"_r(\d+)\.npz$", path)
        attempt = int(found.group(1)) if found else 0
        self.asked.append((attempt, sorted(KEYS[i] for i in indices)))
        return {i: SCRIPT[KEYS[i]][attempt] for i in indices}

    def attempt(self, retry, rules_file, eval_name, change=None):
        with open(os.path.join(self.folder, rules_file)) as f:
            entries = json.load(f)["active"]
        on = {key: {e["penalty"] for e in entries if f"{e['batch']}:{e['row']}" == key} for key in KEYS}
        solved = {key: NEEDS[key] <= on[key] for key in NEEDS}
        length = {key: 10 + len(on[key]) for key in KEYS}
        steps = [[len(on[f"{b}:{row}"]) for row in range(ROWS)] for b in range(BATCHES)]
        result = {"args": {**EVAL_ARGS, "rules": rules_file}, "per_batch_hook_counters": [{"active_steps": s} for s in steps],
                  "rules_sha256": retry_loop.sha256(os.path.join(self.folder, rules_file))}
        if change:
            change(result, solved, length)
        result.setdefault("per_batch_success", [[int(solved.get(f"{b}:{row}", True)) for row in range(ROWS)] for b in range(BATCHES)])
        with open(os.path.join(self.folder, "results", eval_name + ".json"), "w") as f:
            json.dump(result, f)
        self.save(f"scenes_{eval_name[len('eval_'):]}.npz", solved, length)
        self.made.append(retry)

    def run(self, attempt=None, setting=SETTING):
        return retry_loop.run_loop(self.folder, self.name, setting, ORDER, self.labels, attempt or self.attempt, log=lambda _: None)


def test_the_chain_of_one_scene():
    scene = {"labels": [["a"], ["c"], ["a"]], "outcome": [False, False]}
    assert retry_loop.carried(scene, 1, ORDER) == ["a"] and retry_loop.carried(scene, 2, ORDER) == ["a", "c"]
    assert not retry_loop.is_copy(scene, 1, ORDER) and not retry_loop.is_copy(scene, 2, ORDER)
    assert retry_loop.is_copy(scene, 3, ORDER)  # the label of attempt 2 adds no penalty
    assert retry_loop.status(scene, 3) == "open" and retry_loop.status(scene, 2) == "practice"
    assert retry_loop.status({"labels": [["a"]], "outcome": [False, True]}, 3) == "fixed"
    assert retry_loop.status({"labels": [[]], "outcome": []}, 3) == "no_label"
    assert retry_loop.status({"labels": [], "outcome": []}, 3) == "open"
    rules = retry_loop.rule_entries({"1:2": scene}, ["1:2"], 2, ORDER)
    assert rules == {"active": [{"penalty": "a", "batch": 1, "row": 2}, {"penalty": "c", "batch": 1, "row": 2}]}


def test_the_loop_labels_again_and_carries_each_penalty(tmp_path):
    world = World(str(tmp_path))
    state = world.run()
    scenes = state["scenes"]
    assert sorted(scenes) == sorted(NEEDS)
    assert scenes["0:1"] == {"labels": [["a"]], "outcome": [True]}
    assert scenes["0:2"] == {"labels": [["a"], ["b"]], "outcome": [False, True]}
    assert scenes["1:1"] == {"labels": [["a"], ["b"], ["c"]], "outcome": [False, False, True]}
    # 1:0 gets the label a two times. Retry 2 and retry 3 are copies of retry 1, and the scene fails each.
    assert scenes["1:0"] == {"labels": [["a"], ["a"], ["a"]], "outcome": [False, False, False]}
    assert scenes["1:3"] == {"labels": [[]], "outcome": []}  # no label: no penalty, so no retry
    assert state["summary"] == {
        "failed": 5, "fixed": 3, "practice": 1, "no_label": 1, "open": 0, "fixed_at_retry": {"1": 1, "2": 1, "3": 1},
        "first_labels": {"a": {"scenes": 4, "fixed": 3, "practice": 1, "open": 0},
                         "b": {"scenes": 0, "fixed": 0, "practice": 0, "open": 0},
                         "c": {"scenes": 0, "fixed": 0, "practice": 0, "open": 0}}}
    assert [(r["active"], r["copies"], r["fixed"]) for r in state["retries"]] == [(4, 0, 1), (3, 1, 1), (2, 1, 1)]
    assert state["retries"][1]["steps_of_active"] == 12 + 11 + 12  # the lengths of 0:2, 1:0, and 1:1 in retry 2
    # The source labels attempt 0 of each failed scene, then each new failed retry. It does not see a copy.
    assert world.asked == [(0, sorted(NEEDS)), (1, ["0:2", "1:0", "1:1"]), (2, ["1:1"])]
    assert state["label_calls"] == {"0": 5, "1": 3, "2": 1}
    with open(tmp_path / "results" / "loop_t_rules2.json") as f:
        assert json.load(f) == {"active": [
            {"penalty": "a", "batch": 0, "row": 2}, {"penalty": "b", "batch": 0, "row": 2},
            {"penalty": "a", "batch": 1, "row": 0}, {"penalty": "a", "batch": 1, "row": 1}, {"penalty": "b", "batch": 1, "row": 1}]}
    assert not os.path.exists(tmp_path / "results" / "loop_t.lock")
    assert "fixed 3, practice 1, no label 1" in retry_loop.report(state)


def test_the_lock_names_the_process_of_the_run(tmp_path):
    world, seen = World(str(tmp_path)), []

    def looks(retry, rules_file, eval_name):
        seen.append((tmp_path / "results" / "loop_t.lock").read_text())
        world.attempt(retry, rules_file, eval_name)

    world.run(looks)
    assert seen == [str(os.getpid())] * 3


def test_a_loop_that_stopped_continues_and_makes_no_file_again(tmp_path):
    whole = World(str(tmp_path / "whole")).run()
    world = World(str(tmp_path / "cut"))

    def fails_at_2(retry, rules_file, eval_name):
        if retry == 2:
            raise LoopError("The evaluation failed.")
        world.attempt(retry, rules_file, eval_name)

    with pytest.raises(LoopError, match="evaluation failed"):
        world.run(fails_at_2)
    assert world.made == [1] and not os.path.exists(tmp_path / "cut" / "results" / "loop_t.lock")
    state = world.run()
    assert world.made == [1, 2, 3]  # retry 1 is not made again
    assert world.asked.count((0, sorted(NEEDS))) == 1 and world.asked.count((1, ["0:2", "1:0", "1:1"])) == 1
    assert state == whole
    assert world.run() == whole and world.made == [1, 2, 3]  # a run after the end changes nothing


def change_plain(result, solved, length):
    solved["1:3"] = True  # a scene with no penalty gets another outcome than in the baseline


def change_args(result, solved, length):
    result["args"]["tol"] = 0.5


def change_counters(result, solved, length):
    result["per_batch_hook_counters"][0]["active_steps"][0] = 3  # a penalty was on in a scene outside the rule file


def no_counters(result, solved, length):
    del result["per_batch_hook_counters"]


def change_rules(result, solved, length):
    result["rules_sha256"] = "0" * 64  # the evaluation ran with another content of the rule file


def change_plain_length(result, solved, length):
    length["0:0"] = 11  # a solved scene with no penalty ends at another step than in the baseline


def other_evaluation(result, solved, length):
    # The evaluation says that 0:2 failed, and the record that the stand-in writes next says that it is solved.
    result["per_batch_success"] = [[1, 1, 0, 1], [0, 0, 1, 0]]
    solved["0:2"] = True


@pytest.mark.parametrize("change, words", [
    (change_plain, "1 scenes with no penalty have another outcome"),
    (change_args, "is not the evaluation of retry 1: tol is 0.5 and not 0.0"),
    (change_counters, "had a penalty on in 5 scenes, and the rule file of retry 1 names 4"),
    (no_counters, "has no counter active_steps of the hook"),
    (change_rules, "it did not run with the rule file that is on the disk now"),
    (change_plain_length, "1 scenes with no penalty have another outcome or length"),
    (other_evaluation, r"does not show the evaluation of retry 1: 1 scenes have another outcome \(the first is 0:2\)"),
])
def test_a_retry_that_does_not_show_the_loop_stops_it(tmp_path, change, words):
    world = World(str(tmp_path))
    with pytest.raises(LoopError, match=words):
        world.run(lambda retry, rules_file, eval_name: world.attempt(retry, rules_file, eval_name, change))
    with open(tmp_path / "results" / "loop_t.json") as f:
        assert all(scene["outcome"] == [] for scene in json.load(f)["scenes"].values())  # no outcome was taken


def test_a_copy_with_another_length_stops_the_loop(tmp_path):
    world = World(str(tmp_path))

    def drifts(retry, rules_file, eval_name):
        change = (lambda result, solved, length: length.update({"1:0": 99})) if retry == 2 else None
        world.attempt(retry, rules_file, eval_name, change)

    with pytest.raises(LoopError, match=r"and 1 scenes with the penalties of the attempt before have another outcome or length "
                                        r"than in that attempt \(the first is 1:0\)"):
        world.run(drifts)


def test_a_record_of_a_run_with_no_hook_is_not_a_retry(tmp_path):
    world = World(str(tmp_path))

    def baseline_record(retry, rules_file, eval_name):
        world.attempt(retry, rules_file, eval_name)
        world.save(f"scenes_{eval_name[len('eval_'):]}.npz", {key: False for key in NEEDS}, {key: 10 for key in KEYS}, hook=0)

    with pytest.raises(LoopError, match="is not a record of retry 1"):
        world.run(baseline_record)


def test_another_loop_a_second_run_and_bad_files_are_refused(tmp_path):
    world = World(str(tmp_path))
    world.run()
    with pytest.raises(LoopError, match="holds another loop: retries differs"):
        world.run(setting={**SETTING, "retries": 2})
    results = tmp_path / "results"
    (results / "loop_t.lock").write_text("123")
    with pytest.raises(LoopError, match=r"lock file .* exists \(process 123\)"):
        world.run()
    (results / "loop_t.lock").unlink()
    saved = json.loads((results / "loop_t.json").read_text())
    for change, words in [(lambda s: s.pop("label_calls"), "has no label_calls"),
                          (lambda s: s["scenes"]["0:1"].update(outcome=[True, True]), "does not have the form that the loop writes"),
                          (lambda s: s["scenes"].update({"0:1": "fixed"}), "does not have the form that the loop writes"),
                          (lambda s: s.update(retries={}), "does not have the form that the loop writes")]:
        edited = json.loads(json.dumps(saved))
        change(edited)
        (results / "loop_t.json").write_text(json.dumps(edited))
        with pytest.raises(LoopError, match=words):
            world.run()
    (results / "loop_t.json").write_text("{cut")
    with pytest.raises(LoopError, match="Cannot read"):
        world.run()
    (results / "loop_t_rules1.json").write_text(json.dumps({"active": []}))
    os.remove(results / "loop_t.json")
    with pytest.raises(LoopError, match="differs from the labels of the loop file"):
        world.run()
    other = World(str(tmp_path / "other"))
    with pytest.raises(LoopError, match="not the baseline record"):
        other.run(setting={**SETTING, "first_seed": 5000})
    with pytest.raises(LoopError, match="not the baseline record of the development scenes of the task cook"):
        other.run(setting={**SETTING, "task": "cook"})
    (tmp_path / "other" / "results" / "scenes_development.npz").write_bytes(b"cut")
    with pytest.raises(LoopError, match="Cannot read the record"):
        other.run()


def test_a_label_outside_the_list_is_refused(tmp_path):
    world = World(str(tmp_path))
    with pytest.raises(LoopError, match=r"gave \['z'\] for the scene 0:1"):
        retry_loop.run_loop(str(tmp_path), "t", SETTING, ORDER, lambda path, indices: {i: ["z"] for i in indices}, world.attempt)


def test_the_written_tests_are_a_label_source(monkeypatch):
    monkeypatch.setattr(retry_loop.deliver_labels, "load_record", lambda path: {"path": path})
    monkeypatch.setattr(retry_loop.deliver_labels, "label_scene", lambda record, scene: {"stuck": 7} if scene == 2 else {})
    assert retry_loop.tests_source("deliver")("x.npz", [1, 2]) == {1: [], 2: ["stuck"]}

    def broken(path):
        raise retry_loop.deliver_labels.LabelError("Cannot read the record.")

    monkeypatch.setattr(retry_loop.deliver_labels, "load_record", broken)
    with pytest.raises(LoopError, match="Cannot read the record. Nothing more ran."):
        retry_loop.tests_source("deliver")("x.npz", [1])
    with pytest.raises(LoopError, match="The task cook has no written tests"):
        retry_loop.tests_source("cook")


def body_folder(tmp_path, args=None):
    folder = tmp_path / "car_s0"
    (folder / "results").mkdir(parents=True)
    (folder / "run.env").write_text("QWM_SIM=workshop QWM_BODY=car SEED=0\n")
    (folder / "ckpt.pt").write_text("weights")
    (folder / "results" / "motion.pt").write_text("")
    base = {"ckpt": "ckpt.pt", "envs": 4, "batches": 2, "seed": FIRST, "depth": 2, "scorer": "random", "policy": "mean",
            "candidates": 8, "beam": 4, "beta": 0.5, "mode": "independent", "gate": 0.0, "gate_fallback": "sample",
            "gate_shuffle": False, "lcb": 2.0, "lag": 1, "dropout": 0.0, "no_messages": False, "no_roll": False}
    (folder / "results" / "eval_development.json").write_text(json.dumps({"args": {**base, **(args or {})}}))
    return str(folder)


def cli(folder, **changes):
    values = {"folder": folder, "name": "t", "motion": "results/motion.pt", "lookahead": 2, "weight_form": "rank",
              "weight": None, "reject": None, "tol": 0.0, "extra_candidates": None, "retries": 3, "labels": "tests", "only": None}
    return types.SimpleNamespace(**{**values, **changes})


def test_prepare_gives_the_setting_of_the_loop(tmp_path, monkeypatch):
    import jev.workshop.hook as hook

    monkeypatch.setenv("QWM_PYTHON", "python")
    monkeypatch.setattr(hook, "penalties_of", lambda task: {"stuck": None, "knocks_out": None, "fumbles": None})
    setting, order, label_fn, attempt_fn = retry_loop.prepare(cli(body_folder(tmp_path)))
    assert order == ["stuck", "knocks_out", "fumbles"] and callable(label_fn) and callable(attempt_fn)
    assert setting["rule"] == "search_random" and setting["body"] == "car" and setting["first_seed"] == FIRST
    assert len(setting["ckpt_sha256"]) == 64 and len(setting["motion_sha256"]) == 64
    want = {"hook": True, "source": "model", "motion": "results/motion.pt", "lookahead": 2, "weight_form": "rank",
            "tol": 0.0, "extra_candidates": None, "seed": FIRST, "ckpt": "ckpt.pt", "wm": "trained", "depth": 2}
    assert {key: setting["eval_args"][key] for key in want} == want
    assert json.loads(json.dumps(setting)) == setting  # the loop file gives the same setting back


def test_prepare_limits_the_loop_to_a_part_of_the_list(tmp_path, monkeypatch):
    import jev.workshop.hook as hook

    folder = body_folder(tmp_path)
    monkeypatch.setenv("QWM_PYTHON", "python")
    monkeypatch.setattr(hook, "penalties_of", lambda task: {"stuck": None})
    monkeypatch.setattr(retry_loop.deliver_labels, "load_record", lambda path: {})
    found = {1: {"fumbles": 3, "stuck": 9}, 2: {"knocks_out": 4}, 3: {}}
    monkeypatch.setattr(retry_loop.deliver_labels, "label_scene", lambda record, scene: found[scene])
    setting, order, label_fn, _ = retry_loop.prepare(cli(folder, only=["stuck"]))
    assert order == ["stuck"] and setting["label_order"] == ["stuck"]
    assert label_fn("x.npz", [1, 2, 3]) == {1: ["stuck"], 2: [], 3: []}  # a scene with no label of the part has no label
    with pytest.raises(LoopError, match="--only names jams, and the label source tests has stuck, knocks_out, fumbles"):
        retry_loop.prepare(cli(folder, only=["stuck", "jams"]))
    with pytest.raises(LoopError, match="The labels knocks_out have no penalty"):
        retry_loop.prepare(cli(folder, only=["stuck", "knocks_out"]))


def test_prepare_refuses_a_bad_argument_or_folder(tmp_path, monkeypatch):
    import jev.workshop.hook as hook

    folder = body_folder(tmp_path)
    monkeypatch.setenv("QWM_PYTHON", "python")
    monkeypatch.setattr(hook, "penalties_of", lambda task: {})
    with pytest.raises(LoopError, match="The labels stuck, knocks_out, fumbles have no penalty"):
        retry_loop.prepare(cli(folder))
    for changes, words in [
        ({"name": "A b"}, "The loop name is"),
        ({"retries": 0}, "--retries is 0"),
        ({"tol": None}, "The weight form rank needs --tol"),
        ({"tol": float("nan")}, "needs --tol with a finite value of 0 or more, got nan"),
        ({"tol": -0.1}, "needs --tol with a finite value of 0 or more, got -0.1"),
        ({"weight": 3.0}, "The weight form rank does not read --weight"),
        ({"motion": "results/none.pt"}, "is not a file below the body folder"),
        ({"motion": os.path.join(folder, "results", "motion.pt")}, "is not a file below the body folder"),
        ({"extra_candidates": 8}, "--extra-candidates is for the rules sample and mean"),
        ({"folder": str(tmp_path / "none"), "motion": "x"}, "is not a file below the body folder"),
    ]:
        with pytest.raises(LoopError, match=words):
            retry_loop.prepare(cli(**{"folder": folder, **changes}))
    monkeypatch.delenv("QWM_PYTHON")
    with pytest.raises(LoopError, match="Set QWM_PYTHON"):
        retry_loop.prepare(cli(folder))
    monkeypatch.setenv("QWM_PYTHON", "python")
    with pytest.raises(LoopError, match="needs --extra-candidates"):
        retry_loop.prepare(cli(body_folder(tmp_path / "sample", {"depth": -1, "policy": "sample"})))
    with pytest.raises(LoopError, match="is not a baseline evaluation of the development scenes"):
        retry_loop.prepare(cli(body_folder(tmp_path / "hook", {"hook": True})))
    with pytest.raises(LoopError, match="is not a baseline evaluation of the development scenes"):
        retry_loop.prepare(cli(body_folder(tmp_path / "report", {"seed": 1000})))
    with pytest.raises(LoopError, match="They name no rule"):
        retry_loop.prepare(cli(body_folder(tmp_path / "depth", {"depth": 1})))
    with pytest.raises(LoopError, match="has a gate of 0.5, and the hook refuses a gate above 0"):
        retry_loop.prepare(cli(body_folder(tmp_path / "gate", {"gate": 0.5})))
    old = body_folder(tmp_path / "old")
    args = json.loads((tmp_path / "old" / "car_s0" / "results" / "eval_development.json").read_text())["args"]
    del args["lcb"]
    (tmp_path / "old" / "car_s0" / "results" / "eval_development.json").write_text(json.dumps({"args": args}))
    with pytest.raises(LoopError, match="it has no lcb"):
        retry_loop.prepare(cli(old))
    lost = body_folder(tmp_path / "lost")
    os.remove(os.path.join(lost, "ckpt.pt"))
    with pytest.raises(LoopError, match="The checkpoint ckpt.pt of .* is not in the body folder"):
        retry_loop.prepare(cli(lost))


def test_main_prints_the_cause_and_returns_2(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("QWM_PYTHON", raising=False)
    code = retry_loop.main([body_folder(tmp_path), "t", "--motion", "results/motion.pt", "--lookahead", "2",
                            "--weight-form", "rank", "--tol", "0"])
    assert code == 2 and "retry_loop.py: Set QWM_PYTHON" in capsys.readouterr().err


def test_the_real_retry_runs_the_evaluation_with_the_hook_and_then_the_record(tmp_path, monkeypatch):
    folder, calls = body_folder(tmp_path), []

    def fake_run(command, **kwargs):
        calls.append(command)
        return types.SimpleNamespace(returncode=0 if len(calls) < 4 else 1)  # the record of retry 2 fails

    monkeypatch.setattr(action_rules.subprocess, "run", fake_run)
    hook = {"motion": "results/motion.pt", "lookahead": 2, "weight_form": "rank", "tol": 0.0, "extra_candidates": None}
    args = {"ckpt": "ckpt.pt", "envs": 4, "batches": 2, "seed": FIRST}
    attempt = retry_loop.real_attempt(folder, {"QWM_BODY": "car"}, args, "search_random", hook, "python")
    attempt(1, "results/loop_t_rules1.json", "eval_loop_t_r1")
    evaluate, record = calls
    assert evaluate[-13:] == ["--hook", "--source", "model", "--motion", "results/motion.pt", "--lookahead", "2",
                              "--weight-form", "rank", "--tol", "0.0", "--rules", "results/loop_t_rules1.json"]
    assert evaluate[evaluate.index("--out") + 1] == os.path.join("results", "eval_loop_t_r1.json")
    assert ["--depth", "2", "--scorer", "random"] == evaluate[evaluate.index("--depth"):evaluate.index("--depth") + 4]
    assert record[1].endswith("record_scenes.py") and record[2:] == [folder, "--eval", "eval_loop_t_r1", "--hook-run"]
    with pytest.raises(LoopError, match="record_scenes.py failed for retry 2"):
        attempt(2, "results/loop_t_rules2.json", "eval_loop_t_r2")
    assert retry_loop.hook_flags({**hook, "extra_candidates": 8})[-2:] == ["--extra-candidates", "8"]


def saved_folder(tmp_path, args):
    folder = tmp_path / "car_s1"
    (folder / "results").mkdir(parents=True)
    (folder / "run.env").write_text("QWM_SIM=workshop QWM_BODY=car SEED=1\n")
    (folder / "checkpoint.pt").write_text("")
    (folder / "results" / "eval_x.json").write_text(json.dumps({"args": {"wm": "trained", "ckpt": "checkpoint.pt", **args}}))
    return str(folder)


def test_record_scenes_records_a_retry_only_with_the_flag(tmp_path):
    retry = saved_folder(tmp_path / "a", {"hook": True, "source": "model"})
    assert record_scenes.load_inputs(retry, "eval_x", hook_run=True)[2].endswith("checkpoint.pt")
    with pytest.raises(SystemExit, match="ran with the planner hook, so it is not a baseline"):
        record_scenes.load_inputs(retry, "eval_x")
    with pytest.raises(SystemExit, match="ran with no planner hook"):
        record_scenes.load_inputs(saved_folder(tmp_path / "b", {}), "eval_x", hook_run=True)
    with pytest.raises(SystemExit, match="records a retry with --source model only"):
        record_scenes.load_inputs(saved_folder(tmp_path / "c", {"hook": True, "source": "sim"}), "eval_x", hook_run=True)
