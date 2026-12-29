"""Checks of the rules of HELD_OUT.md section 5 for the lessons. They need no simulator."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "humanoid"))

import held_out_lessons as h  # noqa: E402


def write(folder: Path, arm: str, number: int, done: list[int]) -> None:
    folder.mkdir(exist_ok=True)
    rows = [{"kind": "lesson", "steps": 12}] + [{"kind": "alone", "done": d, "of": 12} for d in done]
    (folder / f"{arm}_{number}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def test_a_lesson_counts_the_six_tests_after_the_first():
    rows = [{"kind": "alone", "done": d, "of": 12} for d in (3, 6, 6, 12, 12, 12, 12)] + [{"kind": "attempt"}]
    assert h.lesson(rows) == (60, 72, 0.25)


def test_a_lesson_with_a_missing_test_takes_no_part():
    assert h.lesson([{"kind": "alone", "done": 1, "of": 12}] * 6) is None


def test_a_room_adds_its_complete_lessons_and_names_the_others(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    write(a, "notes", 910, [0, 12, 12, 12, 12, 12, 12])
    write(b, "notes", 910, [0, 6, 6, 6, 6, 6, 6])
    write(a, "show", 910, [0, 0, 0, 0, 0, 0, 3])
    write(b, "show", 910, [0, 0, 0])
    write(a, "live", 910, [9, 0, 0, 0, 0, 0, 0])
    total, notes = h.room([a, b], 910)
    assert total == {"notes": (108, 144, 2), "show": (3, 72, 1), "live": (0, 72, 1)}
    assert h.ahead(total, "show") == 100 * (108 / 144 - 3 / 72)
    assert len(notes) == 3 and "takes no part" in notes[0] and "check before the comparison fails" in notes[1]
    assert "missing" in notes[2]


def test_no_number_without_a_complete_lesson_of_both_arms():
    assert h.ahead({"notes": (10, 72, 1), "show": (0, 0, 0), "live": (0, 72, 1)}, "show") is None


def test_the_verdict_follows_the_count_of_rooms():
    assert h.verdict([30, 45, 31, 60, 29.9]).startswith("holds (4 of 5")
    assert h.verdict([30, 45, 31, 0, 29.9]).startswith("is not decided (3 of 5")
    assert h.verdict([30, 45, 3, 0, 29.9]).startswith("fails (2 of 5")
    assert h.verdict([30, 45, 31, 60, None]) == "not complete"
    assert h.verdict([30, 45]).startswith("no verdict")
