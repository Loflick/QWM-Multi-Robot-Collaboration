"""What a person says to the robot, and the exact motion that obeys it.

`Wish` is the meaning of the words since the last touch. `obey` turns a wish into one command for the next 0.2 s. It uses
the exact places of the scene, so it is the teacher of the robot that sees only pictures. Its choice depends only on the
state, the words, and the last command. It has no clock, because the robot that learns from it cannot see a clock.
"""
from dataclasses import dataclass, replace

import mujoco
import numpy as np

from routine import MAT, World
from sonic import HZ, Command

TICK = 10                                # control steps (50 Hz) for one command
AMOUNT = {"a bit": 0.025, "": 0.05, "much": 0.10}                          # metres for a correction
WAYS = {"left": (1, 0), "right": (-1, 0), "higher": (0, 1), "lower": (0, -1)}  # as the robot sees the board
GAITS = {"stand": ("idle", -1.0, -1.0), "step": ("slow_walk", 0.4, -1.0), "walk": ("walk", 0.8, -1.0),
         "squat": ("squat", -1.0, 0.55)}  # mode, speed, height for SONIC. Below 0.3 m/s the robot can step in place for ever
OFF, SIDE = {"low": 0.38, "middle": 0.40, "high": 0.40}, 0.14              # metres from the board to the pelvis, to the left
COAST = 0.30                             # seconds: after a stop the robot walks on for about this long
LINE = 0.90                              # metres from the board: here the robot turns to it and lifts the hand
LIFT = 0.62                              # metres from the board: closer than this, a hand that goes up hits the board
HOVER, AHEAD, FORCE, THROUGH = 0.14, 0.04, 0.10, 0.10  # metres: hand in front of the board; lead of a push before and
#                                          after the contact; farthest aim of a push

HAND_SPEED = 0.2                         # metres for each second


@dataclass(frozen=True)
class Word:
    kind: str                            # go, home, move, push, back, stop, on
    color: str = ""
    way: str = ""
    amount: str = ""
    text: str = ""                       # the sentence of the person


SAYINGS = {"go": ("go to the {color} board{side}", "{color}{side}", "now the {color} one{side}", "walk to the {color} board{side}",
                  "no, the {color} one{side}"),
           "home": ("go back to the mat{side}", "back to the mat{side}", "go home{side}"),
           "move": ("{amount} {way}", "{amount} more to the {way}", "no, {amount} {way}"),
           "push": ("push", "now push", "yes, push it", "press it now"),
           "back": ("step back", "go back a step", "no, step back"),
           "stop": ("stop", "wait"), "on": ("go on", "continue")}
LITTLE = {"a bit": ("a bit", "a little"), "": ("",), "much": ("much", "a lot")}
SIDES = ("ahead", "ahead on your left", "on your left", "behind you on your left", "behind you", "behind you on your right",
         "on your right", "ahead on your right")


def speak(word: Word, rng: np.random.Generator, angle: float = 0.0) -> Word:
    """Give the word a sentence. `angle` is the direction of the goal from the heading of the robot, to the left."""
    choices = [c for c in SAYINGS[word.kind] if not ("to the {way}" in c and word.way in ("higher", "lower"))]
    text = str(rng.choice(choices))
    side = ", " + SIDES[round(angle / (np.pi / 4)) % 8]
    text = text.format(color=word.color, way=word.way, side=side, amount=rng.choice(LITTLE[word.amount] if word.way else [""]))
    return replace(word, text=" ".join(text.split()))


@dataclass(frozen=True)
class Wish:
    goal: str = ""                       # a color, "mat", or nothing
    left: float = 0.0                    # metres from the middle of the board
    up: float = 0.0
    push: bool = False
    stop: bool = False


def meaning(words: list[Word]) -> Wish:
    wish = Wish()
    for w in words:
        if w.kind == "go":
            wish = Wish(w.color)
        elif w.kind == "home":
            wish = Wish("mat")
        elif w.kind == "back":
            wish = Wish()                # with no goal, the robot leaves the board that is near
        elif w.kind == "move":
            left, up = np.array(WAYS[w.way]) * AMOUNT[w.amount]
            wish = replace(wish, left=wish.left + left, up=wish.up + up, push=False, stop=False)
        elif w.kind == "push":
            wish = replace(wish, push=True, stop=False)
        elif w.kind in ("stop", "on"):
            wish = replace(wish, stop=w.kind == "stop")
        else:
            raise ValueError(f"no meaning for the word {w}")
    return wish


@dataclass(frozen=True)
class Act:
    """One command in the frame of the world. The hand is the right hand; None lets the arm hang."""
    gait: str = "stand"
    move: tuple[float, float] = (0.0, 0.0)
    face: tuple[float, float] = (1.0, 0.0)
    hand: tuple[float, float, float] | None = None


def heading(d: mujoco.MjData) -> float:
    w, x, y, z = d.qpos[3:7]
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


class Limiter:
    """Every robot and every person moves the body through this, at each control step.

    A new direction each 0.1 s changes the walking speed, so a small change of direction or heading waits. A fast hand
    swings into the board, so the aim of the hand of a standing robot has a speed limit.
    """

    def __init__(self):
        self.move, self.face, self.hand = None, None, None

    def __call__(self, act: Act, palm: np.ndarray) -> tuple[Command, tuple | None]:
        mode, speed, height = GAITS[act.gait]
        if act.gait not in ("step", "walk"):
            self.move = None
        elif self.move is None or np.dot(act.move, self.move) < np.cos(0.17 if act.gait == "walk" else 0.5):
            self.move = act.move
        if self.face is None or np.dot(act.face, self.face) < np.cos(0.1):
            self.face = act.face
        command = Command(mode, self.move or (0.0, 0.0), self.face, speed, height)
        if act.hand is None:
            self.hand = None
            return command, None
        way = np.array(act.hand) - (palm if self.hand is None else self.hand)
        limit = np.inf if self.move else HAND_SPEED / HZ
        self.hand = np.array(act.hand) - way * max(0.0, 1 - limit / max(np.linalg.norm(way), 1e-9))
        return command, (None, self.hand)


def obey(wish: Wish, w: World, d: mujoco.MjData, palm: np.ndarray, last: Act) -> Act:
    """Return the next command of a robot that does what the person said."""
    here, tall = d.qpos[:2], d.qpos[2] > 0.70
    ahead = (float(np.cos(heading(d))), float(np.sin(heading(d))))
    if wish.stop:
        return Act("stand" if tall else "squat", face=ahead, hand=last.hand)
    near = min(w.names, key=lambda c: np.linalg.norm(w.centre[c][:2] - here))
    if near != wish.goal and np.linalg.norm(w.centre[near][:2] - here) < LINE - 0.1:
        return _leave(near, w, here, palm, tall)
    if not wish.goal:
        return Act(face=ahead)
    if wish.goal == "mat":
        return _walk(np.zeros(2), here) if np.linalg.norm(here) > MAT / 2 else Act(face=ahead)
    return _touch(wish, w, d, palm, last)


def _walk(goal: np.ndarray, here: np.ndarray) -> Act:
    gap = np.linalg.norm(goal - here)
    way = tuple((goal - here) / gap)
    return Act("step" if gap < 0.6 else "walk", way, way)


def _leave(color: str, w: World, here: np.ndarray, palm: np.ndarray, tall: bool) -> Act:
    out = w.out[color]
    left, up, front = w.on_board(color, palm)
    if front < HOVER and abs(left) < 0.3 and abs(up) < 0.3:  # first take the hand away from the board
        return Act("stand" if tall else "squat", face=tuple(out), hand=tuple(w.off_board(color, left, up, front + AHEAD + 0.05)))
    side, _, away = w.on_board(color, np.array([*here, 0]))
    return Act("step" if tall else "stand", tuple(-out), tuple(out), tuple(w.off_board(color, side - 0.20, 0, max(away - 0.25, HOVER + 0.04))))


def _touch(wish: Wish, w: World, d: mujoco.MjData, palm: np.ndarray, last: Act) -> Act:
    color, here, out = wish.goal, d.qpos[:2], w.out[wish.goal]
    level, face, low = w.centre[color][2], tuple(out), w.height[color] == "low"
    left, _, front = w.on_board(color, np.array([*here, level]))
    if front > LINE + 0.25 or abs(left - SIDE) > 0.30:  # not in front of the board yet
        return _walk(w.off_board(color, SIDE, 0, LINE)[:2], here)
    yaw = heading(d)
    # The waiting hand stays in front of the body and never comes near the board.
    ready = tuple(w.off_board(color, left - 0.20, 0, max(front - 0.25, HOVER + 0.04)))
    if np.cos(yaw) * out[0] + np.sin(yaw) * out[1] < np.cos(0.25):
        return Act(face=face)
    # Lift the hand before the last steps, away from the board. It sways by 0.2 m during a step.
    if last.gait != "squat" and abs(palm[2] - level) > (0.15 if front > LIFT else 0.30):
        return Act(face=face, hand=ready) if front > LIFT else Act("step", tuple(-out), face)
    if last.gait == "squat":  # a squat moves the pelvis by up to 0.2 m; from a bad place the robot stands up and steps
        if d.qpos[2] < 0.60 and not (0.33 < front < 0.51 and abs(left - SIDE) < 0.12):
            way = w.off_board(color, SIDE, 0, 0.42)[:2] - here
            return Act("step", tuple(way / np.linalg.norm(way)), face, ready)
    else:
        gap = w.off_board(color, SIDE, 0, OFF[w.height[color]])[:2] - here - COAST * d.qvel[:2]
        if front < 0.42 and np.dot(d.qvel[:2], out) > 0.2:  # too fast and too near: a stop is faster than a turn back
            return Act(face=face, hand=ready)
        if np.linalg.norm(gap) > (0.06 if last.gait in ("step", "walk") else 0.10):
            return Act("step", tuple(gap / np.linalg.norm(gap)), face, ready)
    if low and d.qpos[2] > 0.63:  # the hand swings forward by 0.2 m while the robot goes down
        return Act("squat", face=face, hand=tuple(w.off_board(color, left - 0.20, 0.05, max(front - 0.10, 0.25))))
    side, up, gap = w.on_board(color, palm)
    pushing = wish.push and np.hypot(side - wish.left, up - wish.up) < 0.06 and gap < HOVER + 0.05
    # The fist touches the board at 0.06 to 0.08 m. From there the push needs force.
    aim = max(gap - (AHEAD if gap > 0.09 else FORCE), -THROUGH) if pushing else HOVER
    return Act("squat" if low else "stand", face=face, hand=tuple(w.off_board(color, wish.left, wish.up, aim)))
