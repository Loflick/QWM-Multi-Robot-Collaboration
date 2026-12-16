"""Tests of jev/workshop/practice_summary.py."""
import json

import pytest

from jev.workshop.practice_summary import main, read, summary


def log(tmp_path, curve):
    path = tmp_path / "train.jsonl"
    path.write_text("".join(json.dumps({"step": 500 * (i + 1), "eval_success": s, "wall_min": i + 1.0}) + "\n" for i, s in enumerate(curve)))
    return str(path)


def test_one_high_evaluation_does_not_reach_the_level(tmp_path):
    rows = read(log(tmp_path, [0.0, 1.0, 0.5, 0.9, 0.9, 0.9, 0.9, 0.1]), 4000)
    out = summary(rows, 0.9)
    assert (out["steps"], out["minutes"]) == (3500, 7.0) and out["mean_success"] == 0.65
    assert summary(rows, 0.95)["steps"] is None


def test_a_log_that_is_too_short_is_refused(tmp_path, capsys):
    path = log(tmp_path, [0.0, 1.0])
    with pytest.raises(ValueError, match="ends at step 1000"):
        read(path, 2000)
    assert main([f"a={path}"]) == 2 and "ends at step 1000" in capsys.readouterr().err
