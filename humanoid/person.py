"""A scripted person who talks the robot through the routine, and a check that words are enough.

The person knows the order and the hidden spots. It speaks when the robot needs help: where to go, how to move the hand,
and when to push. Each word arrives late, by the reaction of the person and the time to say it. In the check an exact
program obeys the words. So the check is the upper limit for a robot that understands words. It is not a result.

Usage: person.py --sonic <folder> [--scenes 10] [--steps 12] [--delay 0.5] [--out <folder>]   (--out needs MUJOCO_GL=egl)
"""
import argparse
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import mujoco
import numpy as np

from check_sonic import FPS, Robot
from routine import Film, World
from sonic import HZ, Sonic
from words import AMOUNT, HOVER, LINE, TICK, WAYS, Legs, Word, heading, meaning, obey, speak

SAY = {"go": 1.2, "home": 1.0, "move": 0.6, "push": 0.3, "back": 0.6, "stop": 0.3, "on": 0.4}  # seconds to say it
LISTEN = 0.1      # seconds from the end of a word to its text
SETTLE = 0.8      # seconds that the person watches the hand after a word
STALL = 20.0      # seconds without a new word or a touch: the person says "step back" and starts again
SLOW = 30.0       # seconds of one step without a touch: a patient person steps in. A robot that knows the step needs about 11 s
WAIT, WRONG = 2, 1.2  # a patient person: seconds that the robot stands; metres to a wrong board that the robot faces
LIMIT = 120.0     # seconds without a touch: the attempt ends. A second try of a step that fails takes about 40 s


class Person:
    def __init__(self, world: World, delay: float, rng: np.random.Generator, whims: float = 0.0, patient: bool = False):
        self.w, self.delay, self.rng = world, delay, rng
        self.patient = patient  # speak in a step only after the robot visibly needs it. For the lessons
        self.spoke = False     # in the present step
        self.stood: list[np.ndarray] = []  # place and heading of the body, in the last 2 seconds
        self.whims = whims     # share of the words that are random. For practice, so that the robot obeys each word
        self.on_the_way: list[tuple[float, Word]] = []
        self.quiet = 0.0       # the person says nothing before this time
        self.since = 0.0       # the start of the present step
        self.places: list[np.ndarray] = []  # of the hand, in the last second
        self.said = 0

    def touched(self, now: float) -> None:
        """A step ended. A patient person watches the next step from its start: the robot stood while it pressed."""
        self.quiet, self.spoke, self.stood, self.since = max(self.quiet, now), False, [], now

    def hear(self, now: float) -> list[Word]:
        """Return the words that arrive now."""
        ready = [w for t, w in self.on_the_way if t <= now]
        self.on_the_way = [(t, w) for t, w in self.on_the_way if t > now]
        return ready

    def watch(self, d: mujoco.MjData, palm: np.ndarray) -> float:
        """Keep the last places of the robot. Return how far its hand moved in the last second."""
        self.places = [*self.places, palm.copy()][-HZ // TICK:]
        yaw = heading(d)
        self.stood = [*self.stood, np.array([*d.qpos[:2], np.cos(yaw), np.sin(yaw)])][-WAIT * HZ // TICK:]
        return float(np.ptp(self.places, axis=0).max())

    def look(self, d: mujoco.MjData, palm: np.ndarray, heard: list[Word]) -> None:
        """Watch the robot for one tick and speak if it needs help."""
        moved = self.watch(d, palm)
        if self.on_the_way or d.time < self.quiet:
            return
        if self.patient and not self.spoke and not self.needs(d, moved):
            return
        word = self._next(d, palm, heard, moved)
        if self.rng.random() < self.whims * (1.0 if word else 0.1):
            word = self._whim()
        if word:
            goal = self.w.centre.get(word.color, np.zeros(3))[:2] - d.qpos[:2]
            word = speak(word, self.rng, np.arctan2(goal[1], goal[0]) - heading(d))
            self.said += 1
            self.spoke = True
            arrival = d.time + self.delay + SAY[word.kind] + LISTEN
            self.on_the_way.append((arrival, word))
            self.quiet = arrival + SETTLE

    def needs(self, d: mujoco.MjData, moved: float) -> bool:
        """The robot stands with a still hand for some seconds, it goes to a board that is not the next one, or the step
        takes too long: a robot that moves and does not get on needs help too."""
        w, here = self.w, d.qpos[:2]
        if d.time > self.since + SLOW:
            return True
        stands = len(self.stood) == WAIT * HZ // TICK and np.ptp(self.stood, axis=0).max() < 0.05 and moved < 0.03
        if w.at == len(w.order):
            return bool(stands)
        for color in w.names:  # the robot may stand at the board that it touched last; then it stands, and this counts
            to = w.centre[color][:2] - here
            faces = np.cos(np.arctan2(to[1], to[0]) - heading(d)) > 0.7
            if color not in (w.order[w.at], w.order[w.at - 1] if w.at else "") and np.linalg.norm(to) < WRONG and faces:
                return True
        return bool(stands)

    def _whim(self) -> Word:
        pick = lambda options: str(self.rng.choice(list(options)))
        kind = pick(("go", "move", "move", "back", "stop", "home"))
        return Word(kind, pick(self.w.names) if kind == "go" else "", *((pick(WAYS), pick(AMOUNT)) if kind == "move" else ()))

    def _next(self, d, palm, heard, moved) -> Word | None:
        w, wish = self.w, meaning(heard)
        if wish.stop:
            return Word("on")
        if w.at == len(w.order):
            return None if wish.goal == "mat" else Word("home")
        color = w.order[w.at]
        if wish.goal != color:
            near = min(np.linalg.norm(c[:2] - d.qpos[:2]) for c in w.centre.values())
            stepping_back = heard and heard[-1].kind == "back" and near < LINE - 0.1 and d.time < self.quiet + STALL
            return None if stepping_back else Word("go", color)
        if d.time > self.quiet + STALL:
            return Word("back")
        left, up, front = w.on_board(color, palm)
        if wish.push or moved > 0.03 or front > HOVER + 0.06 or max(abs(left), abs(up)) > 0.3:
            return None
        miss = w.spot[color] - (left, up)
        axis = int(np.argmax(np.abs(miss)))
        if abs(miss[axis]) < 0.03:
            return Word("push")
        way = next(k for k, v in WAYS.items() if v[axis] == np.sign(miss[axis]))
        return Word("move", way=way, amount=min(AMOUNT, key=lambda a: abs(AMOUNT[a] - abs(miss[axis]))))


def attempt(sonic: Sonic, world: World, delay: float, film=None) -> dict:
    """One routine with an exact program that obeys the words."""
    robot, person, legs = Robot(sonic, world.m), Person(world, delay, np.random.default_rng(world.seed)), Legs()
    d, heard, at, reason, since = robot.d, [], 0, "", 0.0
    while not reason and not world.done(d):
        palm = robot.arms.palm(d, 1)
        heard += person.hear(d.time)
        person.look(d, palm, heard)
        act = obey(meaning(heard), world, d, palm)
        for _ in range(TICK):
            if not robot.step(*legs(act, d, robot.arms.palm(d, 1))):
                reason = "fell"
                break
            world.update(d, robot.arms.palm(d, 1))
            if film:
                film(d)
        if world.at > at:
            at, heard, since = world.at, [], d.time
        if d.time > since + LIMIT:
            reason = reason or f"no touch for {LIMIT:.0f} s, with {[*heard]}"
        reason = world.failed or reason
    return dict(done=not reason, at=world.at, reason=reason, seconds=d.time, words=person.said)


SONIC: Sonic | None = None  # one for each worker process


def ready(a) -> None:
    global SONIC
    SONIC = Sonic(a.sonic / "models", gpu=a.gpu, threads=1)


def one(job) -> dict:
    a, seed = job
    start, world = time.time(), World(a.sonic, seed, a.steps)
    film = Film(world.m) if a.out and seed == a.first else None
    r = attempt(SONIC, world, a.delay, film)
    if film:
        import imageio.v2 as imageio
        a.out.mkdir(parents=True, exist_ok=True)
        imageio.mimwrite(a.out / "person.mp4", film.frames, fps=FPS)
    return dict(r, seed=seed, wall=time.time() - start)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sonic", type=Path, required=True)
    p.add_argument("--scenes", type=int, default=10)
    p.add_argument("--first", type=int, default=0, help="seed of the first scene")
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--delay", type=float, default=0.5, help="seconds: reaction of the person")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--gpu", action="store_true", help="run SONIC on the GPU (1.5 GiB for each worker)")
    p.add_argument("--out", type=Path, help="write a film of the first scene")
    a = p.parse_args()
    good = 0
    with get_context("spawn").Pool(a.workers, ready, (a,)) as pool:
        for r in pool.imap(one, [(a, s) for s in range(a.first, a.first + a.scenes)]):
            good += r["done"]
            print(f"scene {r['seed']}: {'done' if r['done'] else 'FAILED'}  {r['at']} of {a.steps} touches  {r['words']} words  "
                  f"{r['seconds']:.0f} s  {r['reason']}  ({r['wall']:.0f} s of wall time)", flush=True)
    print(f"{good} of {a.scenes} whole routines")
    return 0 if good == a.scenes else 1


if __name__ == "__main__":
    sys.exit(main())
