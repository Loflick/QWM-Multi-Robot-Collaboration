"""Tests of humanoid/sonic.py that need no model files. humanoid/check_sonic.py tests the whole controller."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("mujoco")
sys.path.insert(0, str(Path(__file__).parent.parent / "humanoid"))
import sonic  # noqa: E402
from sonic import AHEAD, BLEND, Command, Motion, Sonic  # noqa: E402


def flat(value: float, frames: int) -> Motion:
    quat = np.tile([1.0, 0, 0, 0], (frames, 1))
    return Motion(np.full((frames, 3), value), quat, np.full((frames, 29), value), np.zeros((frames, 29)))


def test_joint_orders_are_inverse():
    assert (sonic.TO_POLICY[sonic.TO_ROBOT] == np.arange(29)).all()
    # The original gives this list for the robot order: gear_sonic_deploy, policy_parameters.hpp.
    assert list(sonic.TO_ROBOT[:12]) == [0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18]


def test_motor_values_match_the_original():
    w = 10 * 2 * np.pi
    assert sonic.KP[0] == pytest.approx(0.025101925 * w * w)            # hip pitch
    assert sonic.KP[4] == pytest.approx(2 * 0.003609725 * w * w)        # ankle: double
    assert sonic.KD[20] == pytest.approx(4 * 0.00425 * w)               # wrist pitch
    assert sonic.SCALE[13] == pytest.approx(0.25 * 25 / (0.003609725 * w * w))  # waist roll: not double


@pytest.mark.parametrize("bad", [dict(mode="fly"), dict(move=(np.nan, 0.0)), dict(face=(0.0, 0.0))])
def test_bad_command_is_refused(bad):
    with pytest.raises(ValueError):
        Command(**bad)


def test_blend_keeps_the_old_motion_first_and_ends_in_the_new_one():
    s = Sonic.__new__(Sonic)
    s.motion, s.frame = flat(0.0, 30), 10
    s._blend(flat(1.0, 40))
    assert s.frame == 0 and len(s.motion.place) == AHEAD + 40
    assert s.motion.joints[AHEAD, 0] == 0 and s.motion.joints[AHEAD + BLEND // 2, 0] == 0.5
    assert s.motion.joints[AHEAD + BLEND, 0] == 1


def test_sample_holds_the_last_pose():
    place, quat, joints = sonic.sample(flat(2.0, 5), np.array([3.5, 99.0]))
    assert (place == 2).all() and (joints == 2).all() and np.allclose(quat, [1, 0, 0, 0])


def test_slerp_takes_the_short_way():
    a, b = np.array([[1.0, 0, 0, 0]]), -np.array([[np.cos(0.5), 0, 0, np.sin(0.5)]])
    assert np.allclose(sonic.slerp(a, b, np.array([0.5])), [[np.cos(0.25), 0, 0, np.sin(0.25)]])


def test_arm_targets_move_at_a_limited_speed_and_go_back():
    s = Sonic.__new__(Sonic)
    s.arm_now = None
    step = sonic.ARM_SPEED / sonic.HZ
    joints, speeds = np.zeros((10, 29)), np.zeros((10, 29))
    s._put_arms(np.ones(14), joints, speeds)
    assert joints.max() == pytest.approx(step) and np.count_nonzero(joints[0]) == 14
    s._put_arms(None, np.zeros((10, 29)), speeds)
    s._put_arms(None, np.zeros((10, 29)), speeds)
    assert s.arm_now is None
