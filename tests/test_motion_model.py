"""The saved motion model (jev/design/PLANNER_HOOK.md section 3; section 14, criteria 6 and 7)."""

import copy

import pytest
import torch

from jev.workshop.hook import MotionSource, SceneView, to_metres
from jev.workshop.motion import IN_DIM, MotionModel, Refusal, save
from qwm.nets import mlp
from qwm.workshop import BODIES

E, N = 6, 4
EXPECT = {"body": "car", "task": "deliver", "QWM_WS_OPTS": "layout=door", "sha256": "abc", "arena_half": 4.5,
          "dt": 0.25, "eval_args": {"depth": 2, "lcb": 2.0}}
META = {
    "arena_half": 4.5, "dt": 0.25, "body": "car", "task": "deliver", "QWM_WS_OPTS": "layout=door",
    "checkpoint": {"path": "checkpoints/belief.pt", "sha256": "abc"}, "eval": {"name": "eval_depth2", "args": {"depth": 2, "lcb": 2.0, "seed": 1000}},
    "commit": "0000000", "train_seed": 6000, "test_seed": 7000, "envs": 256, "steps": 600,
    "train_rows": 100, "test_rows": 100,
    "error": {"taken": {"1_steps": {"median": 0.02, "p90": 0.05}, "2_steps": {"median": 0.03, "p90": 0.07}},
              "pick": {"1_steps": {"median": 0.032, "p90": 0.06}, "2_steps": {"median": 0.052, "p90": 0.09}},
              "pick_regret": {"1_steps": {"median": 0.0, "mean": 0.01, "p90": 0.02},
                              "2_steps": {"median": 0.0, "mean": 0.02, "p90": 0.03}}},
}


def net(in_dim=IN_DIM, seed=0):
    torch.manual_seed(seed)
    return mlp(in_dim, 4)


def inputs(lead=(E,)):
    gen = torch.Generator().manual_seed(1)
    draw = lambda d: torch.rand(*lead, d, generator=gen) * 2 - 1  # noqa: E731
    return draw(64), draw(4), draw(3), draw(3)


def readout_move_action(move_action, b0, start, a0, a1, k):
    """The formula of jev/workshop/readout.py before this build: pose + move_action(input)."""
    second = a1 if k == 2 else torch.zeros_like(a1)
    steps = torch.full_like(a0[..., :1], float(k))
    return start + move_action(torch.cat((b0, start, a0, second, steps), dim=-1))


@pytest.mark.parametrize("k", (1, 2))
def test_predict_equals_the_formula_of_readout(k):
    move_action = net().eval()
    b0, start, a0, a1 = inputs()
    with torch.no_grad():
        want = readout_move_action(move_action, b0, start, a0, a1, k)
    assert torch.equal(MotionModel(move_action).predict(b0, start, a0, a1, k), want)


def test_the_batched_call_of_source_b_equals_one_call_for_each_step():
    model = MotionModel(net())
    b0, start, a0, _ = inputs()
    local = torch.cat((start, torch.zeros(E, 24)), dim=-1)
    view = SceneView(to_metres(start, 4.5), torch.zeros(E, dtype=torch.bool), local, 4.5, torch.zeros(0, 4), torch.zeros(0, 4),
                     BODIES["car"], 0.3, 0.3)
    actions = torch.rand(E, N, 3) * 2 - 1
    poses, valid = MotionSource(model).poses(view, b0, actions.unsqueeze(2).expand(E, N, 2, 3))
    wide = lambda t: t[:, None].expand(E, N, t.shape[-1])  # noqa: E731
    for k in (1, 2):  # the 2-step form holds the action: a1 = a0
        want = to_metres(model.predict(wide(b0), wide(start), actions, actions, k), 4.5)
        assert torch.allclose(poses[:, :, k - 1], want, atol=1e-5)
    assert valid.all() and poses.shape == (E, N, 2, 3)


def test_a_saved_file_loads_and_predicts_the_same(tmp_path):
    path = str(tmp_path / "motion_eval_depth2.pt")
    move_action = net()
    save(path, move_action, META)
    model = MotionModel.load(path, EXPECT, 0.05, 0.08)
    b0, start, a0, a1 = inputs()
    for k in (1, 2):  # criterion 7 on the loaded file
        with torch.no_grad():
            want = readout_move_action(move_action.eval(), b0, start, a0, a1, k)
        assert torch.equal(model.predict(b0, start, a0, a1, k), want)
    saved = torch.load(path, weights_only=False)
    assert saved["format"] == 1 and saved["norm"] == "none" and saved["hidden"] == 256 and saved["layers"] == 2


def changed(**over):
    meta = copy.deepcopy(META)
    for key, value in over.items():
        if key == "sha256":
            meta["checkpoint"]["sha256"] = value
        elif key == "lcb":
            meta["eval"]["args"]["lcb"] = value
        elif key in ("error_1", "error_2"):
            meta["error"]["pick"][f"{key[-1]}_steps"]["median"] = value
        else:
            meta[key] = value
    return meta


def dropped(*keys):
    meta = copy.deepcopy(META)
    inner = meta
    for key in keys[:-1]:
        inner = inner[key]
    del inner[keys[-1]]
    return meta


@pytest.mark.parametrize("meta, in_dim, words", [
    (changed(body="omni"), IN_DIM, "body 'omni'"),
    (changed(task="cook"), IN_DIM, "task 'cook'"),
    (changed(QWM_WS_OPTS=""), IN_DIM, "QWM_WS_OPTS ''"),
    (changed(sha256="def"), IN_DIM, "sha256 'def'"),
    (changed(error_1=0.051), IN_DIM, "after 1 step"),
    (changed(error_2=0.081), IN_DIM, "after 2 step"),
    (changed(error_2=float("nan")), IN_DIM, "after 2 step"),
    (META, IN_DIM - 1, "dimension 74"),
    (changed(arena_half=5.0), IN_DIM, "arena_half 5.0"),
    (changed(dt=0.2), IN_DIM, "dt 0.2"),
    (changed(lcb=0.0), IN_DIM, "lcb 0.0"),
    (dropped("dt"), IN_DIM, "no key dt"),
    (dropped("eval", "args", "lcb"), IN_DIM, "no key eval.args.lcb"),
    (dropped("checkpoint"), IN_DIM, "no key checkpoint.sha256"),
    (dropped("error", "pick"), IN_DIM, "no key error.pick.1_steps.median"),
])
def test_the_load_refuses_a_file_of_another_robot_or_a_bad_model(tmp_path, meta, in_dim, words):
    path = str(tmp_path / "motion.pt")
    save(path, net(in_dim), meta)
    with pytest.raises(Refusal, match=words):
        MotionModel.load(path, EXPECT, 0.05, 0.08)


def test_the_load_refuses_a_missing_file_and_an_old_readout_file(tmp_path):
    with pytest.raises(Refusal, match="does not exist.*readout.py"):
        MotionModel.load(str(tmp_path / "none.pt"), EXPECT, 0.05, 0.08)
    old = str(tmp_path / "readout_depth2.pt")
    torch.save({"move_action": net().state_dict(), "eval": "eval_depth2", "train_seed": 6000}, old)
    with pytest.raises(Refusal, match="has no format"):
        MotionModel.load(old, EXPECT, 0.05, 0.08)
