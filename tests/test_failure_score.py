"""Tests of jev/workshop/failure_score.py: the scores of a failure label round."""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "jev", "workshop"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import failure_score  # noqa: E402
from test_deliver_labels import AT_WALL, make_record  # noqa: E402


def test_auc_balanced_and_the_fitted_cut():
    p, y = np.array([0.9, 0.8, 0.3, 0.2]), np.array([True, True, False, False])
    assert failure_score.auc(p, y) == 1.0 and failure_score.auc(p, ~y) == 0.0
    assert failure_score.auc(np.array([0.5, 0.5]), np.array([True, False])) == 0.5
    assert np.isnan(failure_score.auc(p, np.ones(4, dtype=bool)))
    assert failure_score.balanced(np.array(["a", "a", "b", "a"]), np.array(["a", "a", "b", "b"])) == 0.75
    # The cut for a clip comes from the other clips. The clip at 0.3 gets the cut 0.3 and counts as wrong.
    assert failure_score.fitted_cut_balanced(p, y) == 0.75


def save_clip(folder, scene: int, pick: str, p_stuck: float, answers: bool = True) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    probs = {name: (0.7 if name == pick else 0.1) for name in ("stuck", "knocks_out", "fumbles", "none")}
    response = {"answers": {"label": {"type": "choice", "choice": pick, "probabilities": probs},
                            "is_stuck": {"type": "noul", "noul": p_stuck}, "is_knocks_out": {"type": "noul", "noul": 0.1},
                            "is_fumbles": {"type": "noul", "noul": 0.2}}} if answers else {"error": {"code": "safety"}}
    (folder / f"clip{scene:05d}.json").write_text(json.dumps({"setting_name": "f4", "scene": scene, "response": response}))


def test_main_scores_a_round_and_names_a_bad_file(tmp_path, capsys):
    record = make_record(4)
    record["robot"][0, 30:, :2] = AT_WALL  # scene 0: stuck from step 30; scenes 1 to 3: no label
    results = tmp_path / "run" / "omni_s0" / "results"
    results.mkdir(parents=True)
    np.savez(results / "scenes_development.npz", **record)
    clips = tmp_path / "probe" / "omni" / "f4"
    save_clip(clips, 0, "stuck", 0.9)
    save_clip(clips, 1, "none", 0.2)
    save_clip(clips, 2, "stuck", 0.6)
    save_clip(clips, 3, "none", 0.1, answers=False)
    assert failure_score.main([str(tmp_path / "probe"), str(tmp_path / "run")]) == 0
    out = capsys.readouterr().out
    assert "no usable answer, not scored:" in out and "clip00003.json" in out
    assert "=== f4: 3 clips" in out and "label: accuracy 0.667, balanced 0.750" in out
    assert "is_stuck: yes in 1 of 3; model says yes in 2; accuracy 0.667, balanced 0.750, AUC 1.000" in out
    assert "the choice is none in 1 scenes, 1 of them with no label" in out
    second = tmp_path / "probe2" / "omni" / "f4"
    save_clip(second, 0, "stuck", 0.9)
    save_clip(second, 1, "none", 0.1)
    save_clip(second, 2, "none", 0.3)
    assert failure_score.main([str(tmp_path / "probe"), str(tmp_path / "run"), str(tmp_path / "probe2")]) == 0
    out = capsys.readouterr().out
    assert "=== f4: second minus first on 3 clips of both rounds" in out and "label accuracy: +0.333" in out
    assert "AUC of is_stuck: +0.000" in out
    assert failure_score.main([str(tmp_path / "probe"), str(tmp_path / "run"), str(tmp_path / "missing")]) == 2


def test_main_refuses_bad_input(tmp_path, capsys):
    assert failure_score.main([]) == 2
    capsys.readouterr()
    assert failure_score.main([str(tmp_path), str(tmp_path)]) == 2
    assert "Nothing was scored" in capsys.readouterr().err
    (tmp_path / "omni" / "f4").mkdir(parents=True)
    (tmp_path / "omni" / "f4" / "clip00000.json").write_text("{}")
    assert failure_score.main([str(tmp_path), str(tmp_path / "missing")]) == 2
    assert "failure_score.py:" in capsys.readouterr().err
