"""The plain parts of `humanoid/weights.py`: the change of a weight matrix, the step of a moment, and the split."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mujoco")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "humanoid"))

from weights import CHOOSE, FIT, REPORT, changed, detail, noted, pictures, save, solve, split, step_of  # noqa: E402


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
    attempts = [dict(moments=[moment(1), moment(1), moment(2), moment(2)]) for _ in range(4)]
    rows, steps, parts = split(attempts, 2, 2)
    assert len(rows) == 8 and list(steps) == [0, 1] * 4
    assert list(parts) == [FIT] * 4 + [CHOOSE] * 2 + [REPORT] * 2  # the moments that choose a setting do not report it
    for held in (1, 4):
        with pytest.raises(ValueError, match="2 or more and less than all"):
            split(attempts, held, 1)


def test_a_file_is_whole_or_absent(tmp_path):
    save(tmp_path / "a.json", b"{}")
    assert (tmp_path / "a.json").read_bytes() == b"{}" and not (tmp_path / "a.json.part").exists()


def test_too_many_pictures_stop_before_the_decode(monkeypatch):
    import weights
    from torchvision.io import encode_jpeg
    jpeg = bytes(encode_jpeg(torch.zeros(3, 8, 8, dtype=torch.uint8)).numpy())
    monkeypatch.setattr(weights, "available", lambda: weights.SPARE + 1)   # not the real memory of the machine of the test
    assert pictures([(jpeg,)] * 2).shape == (2, 3, 8, 8)
    monkeypatch.setattr(weights, "available", lambda: weights.SPARE)
    with pytest.raises(MemoryError, match="Nothing is decoded"):
        pictures([(jpeg,)] * 2)


def test_a_change_that_is_not_finite_stops():
    with pytest.raises(FloatingPointError, match="not finite"):
        solve(torch.full((3, 4), float("nan")), torch.zeros(3, 2), None, 1.0)


def test_a_quiet_text_gets_the_note_of_its_step():
    from words import Word
    notes = [[], [Word("go", "red", text="go to the red board"), Word("push", text="push")]]
    assert noted("Step 2. Touched: blue. Heard: nothing.", notes) == "Note: go to the red board. push. Step 2. Touched: blue. Heard: nothing."
    assert noted("Step 1. Touched: nothing. Heard: nothing.", notes) == "Step 1. Touched: nothing. Heard: nothing."
    assert noted("Step 9. Touched: nothing. Heard: nothing.", notes) == "Step 9. Touched: nothing. Heard: nothing."


def test_the_weights_come_back_after_a_change_also_after_an_error():
    from types import SimpleNamespace as Part
    layers = [Part(mlp=Part(down_proj=torch.nn.Linear(4, 3))) for _ in range(2)]
    brain = Part(body=Part(language_model=Part(layers=layers)))
    first = [layer.mlp.down_proj.weight.data.clone() for layer in layers]
    with pytest.raises(RuntimeError, match="stop"):
        with changed(brain, {1: torch.ones(3, 4)}):
            assert torch.equal(layers[1].mlp.down_proj.weight.data, first[1] + 1)
            assert torch.equal(layers[0].mlp.down_proj.weight.data, first[0])
            raise RuntimeError("stop")
    assert all(torch.equal(layer.mlp.down_proj.weight.data, w) for layer, w in zip(layers, first))



def test_the_detail_names_the_part_that_differs():
    teacher = torch.zeros(4, 10)
    teacher[:, 0], teacher[:, 4] = 5.0, 1.0                 # the teacher moves and looks ahead
    ours = teacher.clone()
    ours[:2, 0], ours[:, 2] = -5.0, 0.3                     # the student stands in two of four moments, 0.3 beside the place
    found = detail(ours, teacher)
    assert found["move_same"] == 0.5 and found["move_teacher"] == 1.0 and found["hand_same"] == 1.0
    assert abs(found["place"] - 0.3) < 1e-6 and found["face"] == 0.0 and found["reach"] is None
