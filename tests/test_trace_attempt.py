"""The parts of trace_attempt.py that need no GPU: the rows of a record and the comparison."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "humanoid"))
from trace_attempt import compare, look_of, moment_row, read, step_of  # noqa: E402


def look(step: int = 3):
    rng = np.random.default_rng(step)
    picture = rng.integers(0, 256, (8, 6, 3), dtype=np.uint8)
    return picture, f"Note: purple. Step {step}. Touch the board.", rng.normal(size=5).astype(np.float32), rng.normal(size=4).astype(np.float32)


def test_a_row_keeps_each_pixel_and_each_number():
    one = look()
    out = np.array([0.1, -2.5, 3.25], dtype=np.float32)
    row = json.loads(json.dumps(moment_row(2000001, one, out)))
    picture, text, state = look_of(row)
    assert np.array_equal(picture, one[0]) and text == one[1]
    assert np.array_equal(state, one[2]) and state.dtype == np.float32
    assert np.array_equal(np.asarray(row["out"], dtype=np.float32), out)
    assert np.array_equal(np.asarray(row["program"], dtype=np.float32), one[3])


def test_a_row_without_the_command_of_the_program():
    assert "program" not in moment_row(1, look()[:3], np.zeros(2, dtype=np.float32))


def test_step_of():
    assert step_of("Note: red. Step 9. Go.") == 9
    assert step_of("no step here") == 0


def test_compare_groups_by_start_and_step():
    rows = [moment_row(7, look(s), np.zeros(3, dtype=np.float32)) for s in (1, 1, 2)]
    outs = [np.zeros(3, dtype=np.float32), np.array([0, 0.5, 0], dtype=np.float32), np.array([-0.25, 0, 0], dtype=np.float32)]
    table = compare(rows, outs)
    assert [(g["step"], g["moments"]) for g in table] == [(1, 2), (2, 1)]
    assert table[0]["largest"] == pytest.approx(0.5) and table[0]["mean"] == pytest.approx(0.25)
    assert table[1]["largest"] == pytest.approx(0.25)


def test_read_refuses_a_file_of_another_kind(tmp_path):
    file = tmp_path / "x.jsonl"
    file.write_text('{"kind": "room"}\n', encoding="utf-8")
    with pytest.raises(SystemExit, match="not a record"):
        read(file)
    file.write_text('{"kind": "run"}\nnot a row\n', encoding="utf-8")
    with pytest.raises(SystemExit, match="line 2"):
        read(file)
