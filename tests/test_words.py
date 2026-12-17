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
from words import Act, Limiter, Wish, Word, meaning, speak  # noqa: E402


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


def test_the_hand_of_a_standing_robot_is_slow():
    limiter, palm = Limiter(), np.zeros(3)
    _, (_, hand) = limiter(Act(hand=(1.0, 0.0, 0.0)), palm)
    assert np.linalg.norm(hand) == pytest.approx(0.2 / 50)


def test_a_command_in_the_frame_of_the_body_and_back():
    pytest.importorskip("transformers")
    from brain import command, numbers
    act = Act("step", (0.6, 0.8), (0.0, 1.0), (1.0, 2.0, 1.1))
    here, yaw = np.array([0.5, -0.3]), 0.7
    back = command(np.where(np.arange(12) == 4, 1.0, numbers(act, here, yaw)), here, yaw)
    assert back.gait == "step" and np.allclose([*back.move, *back.face, *back.hand], [*act.move, *act.face, *act.hand], atol=1e-5)
