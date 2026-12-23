"""The plain parts of `humanoid/weights.py`: the change of a weight matrix, the step of a moment, and the split."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mujoco")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "humanoid"))

from weights import noted, solve, split, step_of  # noqa: E402


def test_the_change_maps_each_key_to_its_value():
    torch.manual_seed(0)
    keys, values = torch.randn(5, 40), torch.randn(5, 7)
    change = solve(keys, values, None, 1e-6)
    assert change.shape == (7, 40)
    assert torch.allclose(keys @ change.T, values, atol=1e-2)


def test_the_change_is_small_for_the_keys_that_it_must_keep():
    torch.manual_seed(0)
    keys, values, other = torch.randn(5, 40), torch.randn(5, 7), torch.randn(200, 40)
    other[:, 20:] = 0                    # the other inputs use only the first 20 directions
    cov = other.T @ other / len(other)
    free, kept = solve(keys, values, None, 1.0), solve(keys, values, cov + 1e-6 * torch.eye(40), 1.0)
    assert (other @ kept.T).norm() < 0.2 * (other @ free.T).norm()
    assert torch.allclose(keys @ kept.T, values, atol=0.05)  # the directions that the others do not use hold the values


def test_the_step_of_a_moment_comes_from_its_text():
    assert step_of("Note: go to the red board. push. Step 3. Touched: red, blue. Heard: nothing.") == 2
    with pytest.raises(ValueError, match="no step"):
        step_of("Heard: nothing.")


def test_the_last_attempts_test_what_the_others_fit():
    moment = lambda step: (b"", f"Step {step}. Touched: nothing. Heard: nothing.", None, None)
    attempts = [dict(moments=[moment(1), moment(1), moment(2), moment(2)]) for _ in range(3)]
    rows, steps, test = split(attempts, 1, 2)
    assert len(rows) == 6 and list(steps) == [0, 1] * 3 and list(test) == [False] * 4 + [True] * 2
    with pytest.raises(ValueError, match="more than 0 and less than all"):
        split(attempts, 3, 1)


def test_a_quiet_text_gets_the_note_of_its_step():
    from words import Word
    notes = [[], [Word("go", "red", text="go to the red board"), Word("push", text="push")]]
    assert noted("Step 2. Touched: blue. Heard: nothing.", notes) == "Note: go to the red board. push. Step 2. Touched: blue. Heard: nothing."
    assert noted("Step 1. Touched: nothing. Heard: nothing.", notes) == "Step 1. Touched: nothing. Heard: nothing."
    assert noted("Step 9. Touched: nothing. Heard: nothing.", notes) == "Step 9. Touched: nothing. Heard: nothing."

