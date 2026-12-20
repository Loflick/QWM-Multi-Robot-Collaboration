"""What a person says to the robot, and the exact motion that obeys it.

`Wish` is the meaning of the words since the last touch. `obey` turns a wish into one command for the next 0.2 s. It uses
the exact places of the scene, so it is the teacher of the robot that sees only pictures. Its choice depends only on the
state and the words. It has no clock and no memory, because the robot that learns from it cannot see them.

A command names the place to stand, not a gait. `Legs` turns the place into steps, and it holds the memory that a gait
needs. A robot that learns to name a gait learns to say "stand" where it stands, and then it stands for ever.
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
HOVER, AHEAD, THROUGH = 0.14, 0.04, 0.10  # metres: hand in front of the board; step of the hand away from a board;
#                                          farthest reach of a press behind the front of the board

HAND_SPEED = 0.2                         # metres for each second
PRESS_SPEED = 0.1                        # metres for each second: the hand of a press
SURE = 2.0                               # a press counts above this output of the brain. Between 0 and 2 the brain is
                                         # not sure, and such a press is often too early
ARRIVED, ASIDE = 0.03, 0.04              # metres between the palm and the line of a push: a push starts; a push goes back
AGAIN, AWAY = 10.0, 8.0                  # seconds: a robot that pushes at one place for so long and gets no new command steps
#                                          back; the longest time of the step back
NEAR, STAY, DOWN = 0.04, 0.10, 0.12      # metres from the place: a walking robot stops; a standing robot stays; a squatting
#                                          robot stays. `obey` moves the hand to the board only inside STAY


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
    place: tuple[float, float] | None = None  # where the pelvis stands; None: here
    low: bool = False                    # squat at the place
    face: tuple[float, float] = (1.0, 0.0)
    hand: tuple[float, float, float] | None = None
    press: bool = False                  # push the hand ahead from its place, until the command ends


def heading(d: mujoco.MjData) -> float:
    w, x, y, z = d.qpos[3:7]
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


class Legs:
    """Every robot and every person moves the body through this, at each control step. It is not learned.

    It walks to the place of the command, stops there, and squats there. It keeps what a gait needs to remember: the
    robot stops nearer to the place than it starts from, and a squat holds while the pelvis sways.
    A new direction each 0.1 s changes the walking speed, so a small change of direction or heading waits. A fast hand
    swings into the board, so the aim of the hand of a standing robot has a speed limit.
    """

    def __init__(self):
        self.gait, self.move, self.face, self.hand, self.depth, self.line = "stand", None, None, None, 0.0, None
        self.spot, self.pushed, self.back, self.left = None, 0, None, 0  # the place of the present pushes; their control steps;
        #                                                                  the place of a step back; its control steps that are left

    def _gait(self, act: Act, d: mujoco.MjData) -> tuple[str, tuple[float, float]]:
        here, speed, height = d.qpos[:2], d.qvel[:2], d.qpos[2]
        gap = np.zeros(2) if act.place is None else np.array(act.place) - here
        far = float(np.linalg.norm(gap))
        ahead = gap - COAST * speed      # the robot walks on for a moment after a stop
        if self.gait == "squat":
            # A squat moves the pelvis by up to 0.2 m. From a bad place the robot stands up and steps.
            if act.low and not (height < 0.60 and far > DOWN):
                return "squat", (0.0, 0.0)
            return "stand", (0.0, 0.0)
        walks = self.gait in ("step", "walk")
        # A squat starts from a good place only, or the robot goes down and up for ever.
        there = np.linalg.norm(ahead) <= NEAR if walks else far <= (0.07 if act.low else STAY)
        # Too fast and at the place: a stop is faster than a turn back.
        there = there or (far < 0.30 and np.linalg.norm(speed) > 0.2 and np.dot(gap, speed) < 0.02 * np.linalg.norm(speed))
        if there:
            return ("squat" if act.low else "stand"), (0.0, 0.0)
        if height < 0.70 and not walks:  # a robot that is low stands up before it steps
            return "stand", (0.0, 0.0)
        # The fast gait is for a far place only. It stops less exactly, so a robot that stands near does not start it.
        fast = far >= (0.6 if self.gait == "walk" else 0.8)
        way = gap if fast else ahead
        return ("walk" if fast else "step"), tuple(way / np.linalg.norm(way))

    def _push(self, act: Act, d: mujoco.MjData, palm: np.ndarray) -> np.ndarray:
        """Return the aim of the hand. A push is a motion of the body, not a place that the command names.

        The command says only that the robot must push. The body starts the push when it stands still and the palm is on
        the line through the place of the hand. It keeps that line until the hand is back: a command that changes for a
        moment does not move the hand sideways. A palm that leaves the line goes back and does not touch.
        """
        ahead = np.array([*act.face, 0.0]) / np.hypot(*act.face)
        if self.line is None:
            off = palm - np.array(act.hand)
            still = self.gait in ("stand", "squat") and np.linalg.norm(d.qvel[:2]) < 0.15 and abs(d.qvel[2]) < 0.05
            on_line = np.linalg.norm(off - (off @ ahead) * ahead) < ARRIVED and abs(off @ ahead) < 0.10
            if not (act.press and still and on_line):
                return np.array(act.hand)
            self.line = (np.array(act.hand), ahead)
        start, ahead = self.line
        off = palm - start
        forward = act.press and np.linalg.norm(off - (off @ ahead) * ahead) < ASIDE
        self.depth = min(self.depth + PRESS_SPEED / HZ, HOVER + THROUGH) if forward else self.depth - HAND_SPEED / HZ
        if self.depth <= 0:
            self.depth, self.line = 0.0, None
            return np.array(act.hand)
        return start + self.depth * ahead

    def _again(self, act: Act, d: mujoco.MjData) -> Act:
        """Return the command that the body follows. A push that does not land gets a new start.

        A touch gives a new command with another place. A robot that pushes at one place for AGAIN seconds did not touch:
        it stands badly. It takes the hand back, steps back to the line, and the command brings it to the board again.
        A person says "step back" for this. A robot that is alone has nobody, so the body does it.
        """
        ahead = np.array(act.face) / np.hypot(*act.face)
        if self.back is not None:
            self.left -= 1
            if self.line is not None:                # first the hand, as `_leave` does
                return replace(act, press=False)
            if self.left > 0 and np.linalg.norm(self.back - d.qpos[:2]) > STAY:
                # The hand waits in front of the body, at its height. A command with no hand lets the arm hang.
                front = d.qpos[:2] + 0.25 * ahead + 0.20 * np.array([ahead[1], -ahead[0]])
                return Act(tuple(self.back), face=act.face, hand=None if act.hand is None else (*front, act.hand[2]))
            self.back = None
        place = None if act.place is None else np.array(act.place)
        if place is None or self.spot is None or np.linalg.norm(place - self.spot) > 0.15:
            self.spot, self.pushed = place, 0
        self.pushed += bool(act.press and place is not None)
        if self.pushed <= AGAIN * HZ:
            return act
        self.pushed, self.back, self.left = 0, place - (LINE - 0.40) * ahead, int(AWAY * HZ)
        return replace(act, press=False)

    def __call__(self, act: Act, d: mujoco.MjData, palm: np.ndarray) -> tuple[Command, tuple | None]:
        act = self._again(act, d)
        self.gait, move = self._gait(act, d)
        mode, speed, height = GAITS[self.gait]
        if self.gait not in ("step", "walk"):
            self.move = None
        elif self.move is None or np.dot(move, self.move) < np.cos(0.17 if self.gait == "walk" else 0.5):
            self.move = move
        if self.face is None or np.dot(act.face, self.face) < np.cos(0.1):
            self.face = act.face
        command = Command(mode, self.move or (0.0, 0.0), self.face, speed, height)
        if act.hand is None:
            self.hand, self.depth, self.line = None, 0.0, None
            return command, None
        aim = self._push(act, d, palm)
        way = aim - (palm if self.hand is None else self.hand)
        limit = np.inf if self.move else HAND_SPEED / HZ
        self.hand = aim - way * max(0.0, 1 - limit / max(np.linalg.norm(way), 1e-9))
        return command, (None, self.hand)


def obey(wish: Wish, w: World, d: mujoco.MjData, palm: np.ndarray) -> Act:
    """Return the next command of a robot that does what the person said."""
    here, tall = d.qpos[:2], d.qpos[2] > 0.70
    ahead = (float(np.cos(heading(d))), float(np.sin(heading(d))))
    if wish.stop:
        return Act(low=not tall, face=ahead, hand=tuple(palm))
    near = min(w.names, key=lambda c: np.linalg.norm(w.centre[c][:2] - here))
    if near != wish.goal and np.linalg.norm(w.centre[near][:2] - here) < LINE - 0.1:
        return _leave(near, w, here, palm, tall)
    if not wish.goal:
        return Act(face=ahead)
    if wish.goal == "mat":
        far = np.linalg.norm(here)
        return Act((0.0, 0.0), face=tuple(-here / far) if far > 0.3 else ahead)
    return _touch(wish, w, d, palm)


def _leave(color: str, w: World, here: np.ndarray, palm: np.ndarray, tall: bool) -> Act:
    out = w.out[color]
    left, up, front = w.on_board(color, palm)
    if front < HOVER and abs(left) < 0.3 and abs(up) < 0.3:  # first take the hand away from the board
        return Act(low=not tall, face=tuple(out), hand=tuple(w.off_board(color, left, up, front + AHEAD + 0.05)))
    side, _, away = w.on_board(color, np.array([*here, 0]))
    return Act(tuple(w.off_board(color, side, 0, LINE)[:2]), face=tuple(out),
               hand=tuple(w.off_board(color, side - 0.20, 0, max(away - 0.25, HOVER + 0.04))))


def _touch(wish: Wish, w: World, d: mujoco.MjData, palm: np.ndarray) -> Act:
    color, here, out = wish.goal, d.qpos[:2], w.out[wish.goal]
    level, face, low = w.centre[color][2], tuple(out), w.height[color] == "low"
    left, _, front = w.on_board(color, np.array([*here, level]))
    line = w.off_board(color, SIDE, 0, LINE)[:2]
    if front > LINE + 0.25 or abs(left - SIDE) > 0.30:  # not in front of the board yet
        far = np.linalg.norm(line - here)
        return Act(tuple(line), face=tuple((line - here) / far) if far > 0.3 else face)
    yaw, tall = heading(d), d.qpos[2] > 0.70
    # The waiting hand stays in front of the body and never comes near the board.
    ready = tuple(w.off_board(color, left - 0.20, 0, max(front - 0.25, HOVER + 0.04)))
    # On the line the robot turns to the board and lifts the hand. Closer, a hand that goes up hits the board, and it
    # sways by 0.2 m during a step. So a robot with a low hand near the board goes back to the line.
    turned = np.cos(yaw) * out[0] + np.sin(yaw) * out[1] >= np.cos(0.25)
    lifted = abs(palm[2] - level) <= (0.15 if front > LIFT else 0.30)
    if tall and not (turned and lifted):
        return Act(tuple(line), face=face, hand=ready if turned and front > LIFT else None)
    if low and d.qpos[2] <= 0.63:
        place = w.off_board(color, SIDE, 0, 0.42)[:2]  # the middle of the places from which a squatting robot can reach
    else:
        place = w.off_board(color, SIDE, 0, OFF[w.height[color]])[:2]
        far = np.linalg.norm(place - here)
        if low and far < 0.20:           # the hand swings forward by 0.2 m while the robot goes down
            return Act(tuple(place), True, face, tuple(w.off_board(color, left - 0.20, 0.05, max(front - 0.10, 0.25))))
        if low or far > STAY or np.linalg.norm(d.qvel[:2]) > 0.15:
            return Act(tuple(place), low, face, ready)
    # The body starts the push when the palm is at the place (`Legs._push`).
    return Act(tuple(place), low, face, tuple(w.off_board(color, wish.left, wish.up, HOVER)), wish.push)
