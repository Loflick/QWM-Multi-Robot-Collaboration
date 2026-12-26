"""The judge of the routine: which presses count, what ends an attempt, and when an attempt is whole.

The world here has no MuJoCo model. The judge reads only the travel of the boards, the place of the base, and the palm."""
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "humanoid"))
pytest.importorskip("mujoco")
from routine import BOARDS, MAT, PRESSED, TOUCH, World  # noqa: E402

ORDER = ["red", "yellow", "green", "yellow", "white", "blue", "yellow", "purple", "yellow", "blue", "white", "green"]


def world() -> tuple[World, SimpleNamespace]:
    w = object.__new__(World)
    w.names = list(BOARDS)
    w.travel = np.arange(2, 2 + len(w.names))
    w.out = {c: np.array([np.cos(i), np.sin(i)]) for i, c in enumerate(w.names)}
    w.centre = {c: np.array([*(2.0 * w.out[c]), 0.9]) for c in w.names}
    w.spot = {c: np.array([0.09, -0.03]) for c in w.names}
    w.order, w.at, w.last, w.failed = list(ORDER), 0, "", ""
    return w, SimpleNamespace(qpos=np.zeros(2 + len(w.names)))


def press(w: World, d: SimpleNamespace, color: str, beside: float = 0.0) -> None:
    """The robot stands at the board and presses it once, `beside` metres from the spot."""
    d.qpos[:2] = w.centre[color][:2] - 0.4 * w.out[color]
    left, up = w.spot[color] + np.array([beside, 0.0])
    d.qpos[w.travel[w.names.index(color)]] = PRESSED + 0.005
    w.update(d, w.off_board(color, left, up, 0.0))
    w.update(d, w.off_board(color, left, up, 0.0))   # the board stays in: one press is one touch
    d.qpos[w.travel] = 0.0


def test_twelve_right_touches_on_the_mat_are_a_whole_routine():
    w, d = world()
    for step, color in enumerate(ORDER):
        assert not w.done(d)
        press(w, d, color, beside=TOUCH - 0.01)
        assert (w.at, w.failed) == (step + 1, "")
    assert not w.done(d)                 # the robot still stands at the last board, off the mat
    d.qpos[:2] = (MAT - 0.01, 0.0)
    assert w.done(d)


def test_a_board_that_is_not_due_ends_the_attempt():
    w, d = world()
    press(w, d, ORDER[0])
    press(w, d, ORDER[2])
    assert w.at == 1 and w.failed.startswith(f"touched {ORDER[2]}") and w.failed.endswith("at step 2")
    for color in ORDER[1:]:              # right touches after the failure do not count
        press(w, d, color)
    d.qpos[:2] = 0.0
    assert w.at == 1 and not w.done(d)


def test_a_touch_beside_the_spot_ends_the_attempt():
    w, d = world()
    press(w, d, ORDER[0], beside=TOUCH + 0.01)
    assert w.at == 0 and re.fullmatch(rf"touched {ORDER[0]} at [+-]\d+ [+-]\d+, 7 cm beside its spot at step 1", w.failed)
    left, up = (int(x) for x in re.findall(r"[+-]\d+", w.failed)[:2])   # the place of the palm, cm from the middle
    assert abs(np.hypot(left - 100 * w.spot[ORDER[0]][0], up - 100 * w.spot[ORDER[0]][1]) - 7) < 1.5


def test_a_thirteenth_touch_ends_the_attempt():
    w, d = world()
    for color in ORDER:
        press(w, d, color)
    press(w, d, "red")
    d.qpos[:2] = 0.0
    assert w.at == 12 and w.failed.endswith("at step 13") and not w.done(d)


def test_eleven_touches_are_not_a_whole_routine():
    w, d = world()
    for color in ORDER[:-1]:
        press(w, d, color)
    d.qpos[:2] = 0.0
    assert w.at == 11 and not w.failed and not w.done(d)


def test_the_robot_must_stand_on_the_mat_at_the_end():
    w, d = world()
    for color in ORDER:
        press(w, d, color)
    d.qpos[:2] = (MAT + 0.01, 0.0)
    assert not w.failed and not w.done(d)
