"""The start of an attempt and the state with no pose, in `humanoid/practice.py`. They need no GPU, no robot and no model."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "humanoid"))
pytest.importorskip("mujoco")
from practice import POSE, SHIFT, first_place, without_pose  # noqa: E402


def test_the_usual_start_is_the_start_of_the_earlier_code():
    """The earlier code draws the heading, then the place. The results of the record depend on these draws."""
    rng = np.random.default_rng([902, 1, 2000000])
    old = rng.uniform(-np.pi, np.pi), rng.uniform(-SHIFT, SHIFT, 2)
    yaw, place = first_place(np.random.default_rng([902, 1, 2000000]))
    assert yaw == old[0] and np.array_equal(place, old[1])


def test_a_wider_start_has_the_same_heading_and_direction_and_is_farther():
    near, far = (first_place(np.random.default_rng([902, 1, 7]), s) for s in (SHIFT, 0.5))
    assert near[0] == far[0]
    assert np.allclose(far[1], near[1] * 0.5 / SHIFT) and np.all(np.abs(far[1]) <= 0.5)


def test_a_start_out_of_range_is_refused():
    for shift in (-0.1, 1.5, float("nan")):
        with pytest.raises(ValueError, match="0 to 1 m"):
            first_place(np.random.default_rng(0), shift)


def test_the_state_with_no_pose_keeps_the_other_values():
    state = np.arange(1, 12, dtype=np.float32)
    hidden = without_pose(state)
    assert hidden.dtype == np.float32 and hidden.shape == state.shape
    assert np.all(hidden[:POSE] == 0) and np.array_equal(hidden[POSE:], state[POSE:])
    assert state[0] == 1, "the input stays as it was"
