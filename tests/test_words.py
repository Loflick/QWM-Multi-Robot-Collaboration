"""Checks of the words for the humanoid. Run with the environment of `humanoid/STACK.md`."""
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("onnxruntime")
HUMANOID = Path(__file__).parents[1] / "humanoid"
sys.path.insert(0, str(HUMANOID))

import numpy as np  # noqa: E402

from heard import sentences  # noqa: E402
from routine import BOARDS, World  # noqa: E402
from words import Act, Legs, Wish, Word, meaning, speak  # noqa: E402


def test_corrections_add_up_and_a_new_goal_clears_them():
    words = [Word("go", "red"), Word("move", way="higher", amount="much"), Word("move", way="left"), Word("push")]
    assert meaning(words) == Wish("red", left=0.05, up=0.10, push=True)
    assert meaning([*words, Word("move", way="lower", amount="a bit")]).push is False
    assert meaning([*words, Word("go", "blue")]) == Wish("blue")
    assert meaning([*words, Word("back")]) == Wish()


def test_stop_keeps_the_goal():
    words = [Word("go", "red"), Word("stop")]
    assert meaning(words).stop and meaning(words).goal == "red"
    assert not meaning([*words, Word("on")]).stop


def test_unknown_word_is_an_error():
    with pytest.raises(ValueError):
        meaning([Word("dance")])


def test_each_sentence_has_a_heard_text():
    heard, rng = json.loads((HUMANOID / "heard.json").read_text()), np.random.default_rng(0)
    assert set(sentences()) == set(heard) and all(heard.values())
    for _ in range(300):
        word = Word("go", str(rng.choice(list(BOARDS)))) if rng.random() < 0.5 else Word("move", way="left", amount="much")
        assert speak(word, rng, rng.uniform(-4, 4)).text in heard


def test_a_place_on_a_board_and_back():
    w = World.__new__(World)
    w.centre, w.out = {"red": np.array([1.0, 2.0, 0.9])}, {"red": np.array([0.6, 0.8])}
    place = np.array([0.1, -0.05, 0.14])  # left, up, in front
    assert np.allclose(w.on_board("red", w.off_board("red", *place)), place)


class Body:
    """The numbers of a robot that `Legs` reads: place and heading, speed."""

    def __init__(self, here=(0.0, 0.0), height=0.78, speed=(0.0, 0.0)):
        self.qpos, self.qvel = np.array([*here, height, 1.0, 0.0, 0.0, 0.0]), np.array([*speed, 0.0])


def test_the_hand_of_a_standing_robot_is_slow():
    _, (_, hand) = Legs()(Act(hand=(1.0, 0.0, 0.0)), Body(), np.zeros(3))
    assert np.linalg.norm(hand) == pytest.approx(0.2 / 50)


def test_a_press_moves_the_hand_ahead_and_the_end_of_the_press_takes_it_back():
    legs, palm, act = Legs(), np.array([1.0, 0.0, 0.9]), Act(face=(0.0, 2.0), hand=(1.0, 0.0, 0.9), press=True)
    for _ in range(50):
        _, (_, hand) = legs(act, Body(), palm)
    assert hand == pytest.approx((1.0, 0.1, 0.9))  # one second at the speed of a press, in the direction of the face
    _, (_, hand) = legs(Act(hand=(1.0, 0.0, 0.9)), Body(), palm)
    assert hand[1] < 0.1


def test_a_push_waits_for_a_palm_on_its_line_and_for_a_body_that_is_still():
    act = Act(face=(0.0, 2.0), hand=(1.0, 0.0, 0.9), press=True)
    for palm, body in ((np.array([1.05, 0.0, 0.9]), Body()), (np.array([1.0, 0.0, 0.9]), Body(speed=(0.4, 0.0)))):
        legs = Legs()
        for _ in range(50):
            _, (_, hand) = legs(act, body, palm)
        assert hand == pytest.approx((1.0, 0.0, 0.9))


def test_a_push_keeps_its_line_when_the_command_changes_for_a_moment():
    legs, palm = Legs(), np.array([1.0, 0.0, 0.9])
    for _ in range(25):
        legs(Act(face=(0.0, 1.0), hand=(1.0, 0.0, 0.9), press=True), Body(), palm)
    _, (_, hand) = legs(Act(face=(0.0, 1.0), hand=(1.07, 0.0, 0.85)), Body(), palm)     # no press, and another place
    assert hand[[0, 2]] == pytest.approx((1.0, 0.9)) and 0.03 < hand[1] < 0.05           # back on the line, not sideways
    _, (_, hand) = legs(Act(face=(0.0, 1.0), hand=(1.07, 0.0, 0.85), press=True), Body(), palm)
    assert hand[[0, 2]] == pytest.approx((1.0, 0.9)) and hand[1] > 0.045                 # the same push goes on


def test_a_palm_that_leaves_the_line_of_a_push_goes_back():
    legs, act = Legs(), Act(face=(0.0, 1.0), hand=(1.0, 0.0, 0.9), press=True)
    for _ in range(25):
        _, (_, before) = legs(act, Body(), np.array([1.0, 0.0, 0.9]))
    _, (_, after) = legs(act, Body(), np.array([1.05, 0.04, 0.9]))
    assert after[1] < before[1]


def test_a_push_that_does_not_land_gets_a_step_back_and_a_new_start():
    legs, palm = Legs(), np.array([0.2, 0.3, 0.9])
    act = Act(place=(0.0, 0.0), face=(0.0, 1.0), hand=(0.2, 0.3, 0.9), press=True)
    for _ in range(10 * 50):
        command, _ = legs(act, Body(), palm)
    assert command.mode == "idle"                                   # ten seconds of pushes: the robot still stands
    for _ in range(3 * 50):                                         # then the hand goes back, and the robot steps back
        command, (_, hand) = legs(act, Body(), palm)
    assert command.mode == "slow_walk" and command.move[1] < -0.9   # away from the board
    assert hand[1] < 0.3                                            # the hand is in front of the body, not at the board
    command, hand = legs(Act(place=(0.0, 0.0), face=(0.0, 1.0)), Body(), palm)  # a command with no hand: the arm hangs
    assert command.mode == "slow_walk" and hand is None
    for _ in range(50):
        command, (_, hand) = legs(act, Body(here=(0.0, -0.5)), palm)  # at the place of the step back: the command counts again
    assert command.move[1] > 0.9 or command.mode == "idle"


def test_a_new_place_starts_the_count_of_the_pushes_again():
    legs, palm = Legs(), np.array([0.2, 0.3, 0.9])
    for place in ((0.0, 0.0), (1.0, 0.0), (0.0, 0.0)):
        for _ in range(8 * 50):
            command, _ = legs(Act(place=place, face=(0.0, 1.0), hand=(0.2, 0.3, 0.9), press=True), Body(here=place), palm)
        assert command.mode == "idle"                               # no place had ten seconds of pushes in one piece


def test_the_legs_walk_to_a_far_place_step_to_a_near_place_and_stand_at_the_place():
    legs = Legs()
    assert [legs(Act(place), Body(), np.zeros(3))[0].mode for place in ((2.0, 0.0), (0.3, 0.0), (0.03, 0.0), None)] == \
        ["walk", "slow_walk", "idle", "idle"]
    assert legs(Act((0.0, 2.0)), Body(), np.zeros(3))[0].move == pytest.approx((0.0, 1.0))


def test_a_robot_that_stands_starts_later_than_a_robot_that_walks_stops():
    legs, place = Legs(), Act((0.08, 0.0))
    assert legs(place, Body(), np.zeros(3))[0].mode == "idle"
    legs(Act((0.5, 0.0)), Body(), np.zeros(3))
    assert legs(place, Body(), np.zeros(3))[0].mode == "slow_walk"


def test_the_legs_squat_at_the_place_only_and_stand_up_from_a_bad_place():
    legs, low = Legs(), Act((0.4, 0.0), low=True)
    assert legs(low, Body(), np.zeros(3))[0].mode == "slow_walk"
    assert legs(low, Body((0.39, 0.0)), np.zeros(3))[0].mode == "squat"
    assert legs(low, Body((0.25, 0.0), 0.65), np.zeros(3))[0].mode == "squat"  # the pelvis sways on the way down
    assert legs(low, Body((0.25, 0.0), 0.56), np.zeros(3))[0].mode == "idle"
    assert legs(low, Body((0.25, 0.0), 0.60), np.zeros(3))[0].mode == "idle"   # not down again before it stands
    assert legs(low, Body((0.25, 0.0), 0.78), np.zeros(3))[0].mode == "slow_walk"


def test_a_fast_robot_at_its_place_stops_and_does_not_turn_back():
    legs = Legs()
    legs(Act((0.5, 0.0)), Body(), np.zeros(3))
    assert legs(Act((0.5, 0.0)), Body((0.49, 0.0), speed=(0.4, 0.0)), np.zeros(3))[0].mode == "idle"


def test_a_command_in_the_frame_of_the_body_and_back():
    pytest.importorskip("transformers")
    from brain import command, numbers
    act = Act((0.9, 0.1), True, (0.0, 1.0), (1.0, 2.0, 1.1), True)
    here, yaw = np.array([0.5, -0.3]), 0.7
    out = numbers(act, here, yaw)
    out[[0, 1, 9]] = 20 * out[[0, 1, 9]] - 10    # a label is 0 or 1, and the brain gives a sure yes as a large number
    back = command(out, here, yaw)
    assert back.low and back.press and np.allclose([*back.place, *back.face, *back.hand], [*act.place, *act.face, *act.hand], atol=1e-5)
    far = numbers(Act((30.5, -0.3)), here, 0.0)
    assert np.allclose(far[2:4], (1.0, 0.0)) and not numbers(Act(), here, yaw)[:4].any()
