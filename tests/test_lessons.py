"""Checks of the lessons for the humanoid. Run with the environment of `humanoid/STACK.md`."""
import sys
from pathlib import Path

import pytest

pytest.importorskip("onnxruntime")
HUMANOID = Path(__file__).parents[1] / "humanoid"
sys.path.insert(0, str(HUMANOID))

import numpy as np  # noqa: E402

from lessons import STAND, Learner, label, quiet, strike  # noqa: E402
from person import SLOW, WAIT, Person  # noqa: E402
from routine import World  # noqa: E402
from sonic import HZ  # noqa: E402
from table import points, reached, read  # noqa: E402
from words import TICK  # noqa: E402


def test_the_quiet_text_has_no_note_and_no_words():
    text = "Note: go to the read board, behind you. a bit left. push. Step 3. Touched: red, blue. Heard: no, a bit higher."
    assert quiet(text) == "Step 3. Touched: red, blue. Heard: nothing."
    assert quiet("Step 1. Touched: nothing. Heard: nothing.") == "Step 1. Touched: nothing. Heard: nothing."


def test_a_label_has_whole_flags_and_a_heading_of_length_one():
    y = label(np.array([-2.0, 3.0, 0.4, -0.2, 3.0, 4.0, 0.3, 0.1, 0.2, 2.5]))
    assert list(y[[0, 1, 9]]) == [0, 1, 1] and np.allclose(y[4:6], (0.6, 0.8)) and np.allclose(y[2:4], (0.4, -0.2))


def test_a_label_has_no_press_without_a_hand_and_a_heading_for_a_zero_output():
    y = label(np.array([1.0, -1.0, 0, 0, 0, 0, 0, 0, 0, 2.0]))
    assert list(y[[0, 1, 9]]) == [1, 0, 0] and list(y[4:6]) == [1, 0]


class Robot:
    """The numbers of a robot that the person reads: place, heading, time."""

    def __init__(self, here=(0.0, 0.0), yaw=0.0, time=10.0):
        self.qpos, self.time = np.array([*here, 0.78, np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]), time


def room() -> World:
    w = World.__new__(World)
    w.names, w.order, w.at = ["red", "blue", "green"], ["red", "blue"], 0
    w.centre = {"red": np.array([2.0, 0.0, 0.9]), "blue": np.array([0.0, 2.0, 0.9]), "green": np.array([-2.0, 0.0, 0.9])}
    return w


def watch(person: Person, robot: Robot, seconds: float) -> None:
    for _ in range(int(seconds * HZ / TICK)):
        person.look(robot, np.array([0.2, -0.2, 0.8]), [])


def test_a_patient_person_waits_until_the_robot_stands_for_some_seconds():
    person = Person(room(), 0.5, np.random.default_rng(0), patient=True)
    watch(person, Robot(), WAIT - 0.4)
    assert not person.on_the_way
    watch(person, Robot(), 0.4)
    assert [w.color for _, w in person.on_the_way] == ["red"] and person.spoke


def test_a_patient_person_waits_again_after_a_touch():
    person = Person(room(), 0.5, np.random.default_rng(0), patient=True)
    watch(person, Robot(), WAIT - 0.2)
    person.touched(10.0)
    watch(person, Robot(), WAIT - 0.2)
    assert not person.on_the_way
    watch(person, Robot(), 0.2)
    assert person.on_the_way


def test_a_patient_person_is_silent_while_the_robot_walks_to_the_right_board():
    person = Person(room(), 0.5, np.random.default_rng(0), patient=True)
    for k in range(20):
        person.look(Robot(here=(0.05 * k, 0.0)), np.array([0.2 + 0.05 * k, -0.2, 0.8]), [])
    assert not person.on_the_way


def test_a_patient_person_speaks_when_the_robot_faces_a_wrong_board_from_near():
    person = Person(room(), 0.5, np.random.default_rng(0), patient=True)
    person.look(Robot(here=(0.0, 0.5), yaw=np.pi / 2), np.array([0.2, 0.3, 0.8]), [])   # 1.5 m from blue
    assert not person.on_the_way
    person.look(Robot(here=(0.0, 1.0), yaw=np.pi / 2), np.array([0.2, 0.8, 0.8]), [])   # 1.0 m from blue
    assert [w.color for _, w in person.on_the_way] == ["red"]


def test_the_board_of_the_last_touch_is_not_a_wrong_board():
    w = room()
    w.at = 1                             # red is done, blue is next
    person = Person(w, 0.5, np.random.default_rng(0), patient=True)
    person.look(Robot(here=(1.4, 0.0)), np.array([1.6, -0.2, 0.8]), [])  # 0.6 m from red, and the robot faces it
    assert not person.on_the_way


def test_an_eager_person_speaks_at_once():
    person = Person(room(), 0.5, np.random.default_rng(0))
    person.look(Robot(), np.array([0.2, -0.2, 0.8]), [])
    assert [w.color for _, w in person.on_the_way] == ["red"]


def test_the_table_counts_a_second_of_control_at_its_cost(tmp_path):
    record = tmp_path / "show_900.jsonl"
    record.write_text('{"kind": "alone", "done": 3, "of": 12, "human": 300.0, "shown": 120.0}\n'
                      '{"kind": "attempt", "words": 0}\n'
                      '{"kind": "alone", "done": 10, "of": 12, "human": 600.0, "shown": 300.0}\n{"kind": "alo')
    rows, cut = read(record)
    assert (len(rows), cut) == (3, 1)                # a job that stops can cut the last line
    assert points(rows, 1.0) == [(5.0, 0.25), (10.0, 10 / 12)]
    assert points(rows, 2.0) == [(7.0, 0.25), (15.0, 10 / 12)]
    assert reached(points(rows, 2.0), 0.8) == 15.0
    assert reached(points(rows, 1.0), 0.9) is None


def test_the_table_counts_right_touches_when_asked():
    rows = [{"kind": "lesson", "steps": 12},
            {"kind": "alone", "done": 0, "of": 2, "touches": [9, 3], "human": 300.0}]
    assert points(rows, 1.0, touches=True) == [(5.0, 0.5)]
    with pytest.raises(SystemExit):                  # a record with no first row gives no share of touches
        points(rows[1:], 1.0, touches=True)


def test_a_press_that_is_not_sure_is_no_press():
    y = label(np.array([-2.0, 3.0, 0.4, -0.2, 3.0, 4.0, 0.3, 0.1, 0.2, 1.5]))
    assert list(y[[0, 1, 9]]) == [0, 1, 0]


def test_a_patient_person_steps_in_when_a_step_takes_too_long():
    person = Person(room(), 0.5, np.random.default_rng(0), patient=True)
    person.look(Robot(here=(0.3, 0.0), time=SLOW - 1), np.array([0.5, -0.2, 0.8]), [])  # the robot moves: it does not stand
    assert not person.on_the_way
    person.look(Robot(here=(0.6, 0.0), time=SLOW + 1), np.array([0.8, -0.2, 0.8]), [])
    assert [w.color for _, w in person.on_the_way] == ["red"]


def test_the_time_of_a_step_starts_again_at_a_touch():
    person = Person(room(), 0.5, np.random.default_rng(0), patient=True)
    person.touched(SLOW)
    person.look(Robot(here=(0.6, 0.0), time=SLOW + 1), np.array([0.8, -0.2, 0.8]), [])
    assert not person.on_the_way


def test_a_step_that_the_robot_does_again_drops_its_stand_labels():
    learner = Learner.__new__(Learner)
    learner.kept, learner.fresh, learner.stands = [[], []], [], set()
    out = np.array([-2.0, 3.0, 0.4, -0.2, 3.0, 4.0, 0.3, 0.1, 0.2, 2.5])
    moment = (np.zeros((8, 8, 3), np.uint8), "Step 1. Touched: nothing. Heard: nothing.", np.zeros(11, np.float32), out, False, None)
    learner.forget(0, [moment, moment])
    assert all((x[3] == STAND).all() for x in learner.kept[0])
    learner.keep(0, [moment], None)
    assert len(learner.kept[0]) == 1 and learner.kept[0][0][3][1] == 1 and not learner.stands


def test_the_robot_forgets_a_step_at_the_second_wrong_touch_in_a_row():
    missed = [0, 0, 0]
    assert not strike(missed, 1, 2)
    assert strike(missed, 1, 2)
    assert missed == [0, 0, 0]           # the count starts again after the robot forgets the step


def test_a_limit_of_one_forgets_at_the_first_wrong_touch():
    assert strike([0, 0], 0, 1)

