"""The option checks and the result rows of `elsewhere.py`. They need no GPU, no robot and no model."""
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "humanoid"))
from elsewhere import problems, write  # noqa: E402


def options(tmp_path: Path, **change) -> SimpleNamespace:
    for name in ("sonic", "model"):
        (tmp_path / name).mkdir(exist_ok=True)
    (tmp_path / "load.pt").write_bytes(b"")
    a = dict(sonic=tmp_path / "sonic", model=tmp_path / "model", load=tmp_path / "load.pt", weights=None, rooms=[901, 902],
             steps=12, tests=3, starts=10**6, workers=2, robots=6, shift=0.15, blind=False, out=tmp_path / "result.jsonl")
    return SimpleNamespace(**{**a, **change})


def test_good_options_have_no_problem(tmp_path):
    assert problems(options(tmp_path)) == []


def test_a_missing_student_file_is_a_problem(tmp_path):
    assert any("no file" in x for x in problems(options(tmp_path, weights=tmp_path / "student.pt")))


def test_a_room_named_twice_is_a_problem(tmp_path):
    assert any("twice" in x for x in problems(options(tmp_path, rooms=[901, 902, 901])))


def test_numbers_below_one_are_problems(tmp_path):
    bad = problems(options(tmp_path, steps=0, tests=0))
    assert any("--steps" in x for x in bad) and any("--tests" in x for x in bad)


def test_a_start_too_far_from_the_middle_is_a_problem(tmp_path):
    assert any("--shift" in x for x in problems(options(tmp_path, shift=1.5)))
    assert any("--shift" in x for x in problems(options(tmp_path, shift=-0.1)))
    assert problems(options(tmp_path, shift=0.5)) == []


def test_too_few_robots_for_one_test_is_a_problem(tmp_path):
    assert any("--robots" in x for x in problems(options(tmp_path, workers=1, robots=6)))


def test_a_result_file_that_exists_is_a_problem(tmp_path):
    a = options(tmp_path)
    a.out.write_text("")
    assert any("exists" in x for x in problems(a))


def test_a_result_file_in_a_missing_folder_is_a_problem(tmp_path):
    assert any("no folder" in x for x in problems(options(tmp_path, out=tmp_path / "none" / "result.jsonl")))


def test_each_row_is_one_json_line_and_the_print_is_short(capsys):
    file = io.StringIO()
    rows = [dict(kind="run", steps=12), dict(kind="room", seed=901, quiet=dict(done=0, of=36, touches=[0] * 36),
                                             with_notes=dict(done=30, of=36, reasons=["done " * 40] * 36))]
    for row in rows:
        write(file, row)
    assert [json.loads(x) for x in file.getvalue().splitlines()] == rows
    assert all(len(x) <= 400 for x in capsys.readouterr().out.splitlines())
