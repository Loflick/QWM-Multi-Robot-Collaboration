"""The record tool with the kit, and the Deliver refusal of the pages (jev/design/KIT.md section 9)."""

from __future__ import annotations

import dataclasses
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "jev", "workshop"))

import failure_page  # noqa: E402
import notes_page  # noqa: E402
import record_scenes  # noqa: E402
from test_workshop_kit import PROBE  # noqa: E402

from qwm.workshop import WorkshopConfig  # noqa: E402

HORIZON = 6


def record(task: str, steps, n: int = 4, **opts):
    """Run one batch of HORIZON steps. `steps(env, t)` writes the state before step t and returns the action.

    Return the env and the success of the first episode of each scene, as qwm.evaluate.run_batch gives it."""
    cfg = dataclasses.replace(WorkshopConfig(), task=task, horizon=HORIZON, **opts)
    env = record_scenes.RecordingEnv(n, "omni", "cpu", cfg, seed=0, task=PROBE if task == "probe" else None)
    success, ended = torch.zeros(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool)
    for t in range(HORIZON):
        _, _, term, trunc, info = env.step(steps(env, t))
        success |= ~ended & info["success"]
        ended |= term | trunc
    return env, success


def probe_steps(env, t):
    if t == 2:
        env.win[0] = True  # scene 0 succeeds at step 3
        env.flag[1] = True  # scene 1 fails at step 3
        env.present[3, 1] = False  # crate 1 of scene 3 becomes absent
    return torch.zeros(env.num_envs, 1, 3)


def test_a_probe_record_holds_the_kit_and_the_task_tensors():
    env, success = record("probe", probe_steps, layout="gate")
    data = record_scenes.collect(env, success, seed=7)
    frames = HORIZON + 1
    shapes = {
        "robot": (4, frames, 3), "crates": (4, frames, 2, 2), "held": (4, frames), "action": (4, frames, 3),
        "crate_on": (4, frames, 2), "gate_closed": (4, frames, 1), "movers": (4, frames, 1, 2),
        "mover_touch": (4, frames, 1), "task_stage": (4, frames), "task_point": (4, frames, 2),
        "success": (4,), "failed": (4,), "final_in_bay": (4,), "length": (4,), "pillars": (4, 0, 2),
    }
    assert {k: data[k].shape for k in shapes} == shapes
    assert "bays" not in data and "final_local" not in data
    assert data["success"].tolist() == [True, False, False, False]
    assert data["failed"].tolist() == [False, True, False, False]
    assert data["length"].tolist() == [3, 3, HORIZON, HORIZON]
    # The stage counts the steps from the reset. A scene repeats its last frame after its end.
    assert data["task_stage"][2].tolist() == list(range(frames))
    assert data["task_stage"][0].tolist() == [0, 1, 2, 3, 3, 3, 3]
    assert data["crate_on"][3, :3, 1].all() and not data["crate_on"][3, 3:, 1].any()
    assert data["movers"][2, 0, 0, 0] != data["movers"][2, 1, 0, 0]  # the mover moves along its track
    keys = record_scenes.world_keys(env)
    assert keys["task"] == "probe" and keys["gates"].shape == (1, 4) and keys["mover_radius"] == 0.3
    with pytest.raises(RuntimeError, match="differs from the success of the evaluation"):
        record_scenes.collect(env, ~success, seed=7)


def test_a_deliver_record_keeps_its_keys_and_its_check():
    gen = torch.Generator().manual_seed(0)
    env, success = record("deliver", lambda env, t: torch.rand(env.num_envs, 1, 3, generator=gen) * 2 - 1, num_crates=2)
    data = record_scenes.collect(env, success, seed=3)
    frames = HORIZON + 1
    shapes = {
        "robot": (4, frames, 3), "crates": (4, frames, 2, 2), "held": (4, frames), "action": (4, frames, 3),
        "bays": (4, 2, 2), "pillars": (4, 0, 2), "length": (4,), "success": (4,), "seed": (4,), "row": (4,),
        "task_bays": (4, frames, 2, 2), "crate_on": (4, frames, 2), "failed": (4,),
    }
    assert {k: data[k].shape for k in shapes} == shapes
    assert data["held"].dtype == np.int8 and "gate_closed" not in data and "movers" not in data
    assert record_scenes.world_keys(env)["task"] == "deliver"
    # A success that the last frame does not show is a defect of the record.
    env.outcome["success"][0] = True
    with pytest.raises(RuntimeError):
        record_scenes.collect(env, env.outcome["success"].clone(), seed=3)


def write_record(path, task: str | None) -> str:
    d = {k: np.zeros((1, 2, 1, 2)) for k in failure_page.KEYS}
    if task is not None:
        d["task"] = task
    np.savez(path, **d)
    return str(path)


def test_the_pages_read_deliver_records_and_refuse_another_task(tmp_path, monkeypatch):
    assert "task" not in failure_page.load_record(write_record(tmp_path / "old.npz", None), "failure_page.py")
    assert str(failure_page.load_record(write_record(tmp_path / "new.npz", "deliver"), "failure_page.py")["task"]) == "deliver"
    probe = write_record(tmp_path / "probe.npz", "probe")
    with pytest.raises(SystemExit, match=r"failure_page.py: .* task 'probe'.*'deliver' only. No page is written"):
        failure_page.load_record(probe, "failure_page.py")
    monkeypatch.setattr(sys, "argv", ["failure_page.py", probe, str(tmp_path / "page")])
    with pytest.raises(SystemExit, match="task 'probe'"):
        failure_page.main()
    monkeypatch.setattr(sys, "argv", ["notes_page.py", str(tmp_path / "notes"), "1", probe])
    with pytest.raises(SystemExit, match=r"notes_page.py: .* task 'probe'"):
        notes_page.main()
