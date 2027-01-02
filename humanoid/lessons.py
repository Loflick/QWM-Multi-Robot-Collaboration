"""One lesson: a scripted person teaches one routine in one room, and the robot then does it alone (`LESSONS.md`).

The person is patient. It speaks in a step only when the robot stands or goes to a wrong board, and then it talks the robot
through the step. The words of a step that ends with a right touch are the note of this step.

  notes       No training. The robot has the note of each step in its input.
  live        The robot trains at each right touch, on the moments of that step.
  live_late   The same training, after the attempt.
  show        The person says nothing. It takes the control when the robot needs help, until the touch. The robot trains
              at each right touch, on the moments in which the person had the control.
  show_rough  The same, with an error of the person: 3 cm at the hand and 10 degrees in the heading.

The label of a moment with speech is the command that the practised brain gives when it has the note of the step. The label
of a moment that the person shows is the command of the person. The input of the label has no words. So the robot learns to
do alone what the person made it do. A step that the robot did alone keeps its commands. A step in which the robot touched
wrongly alone is forgotten: the note goes, or the label becomes "stand", and the person teaches the step again.

The record of an attempt has its seconds, and the seconds in which the person had the control. A second of showing can
cost more than a second of watching, and the reader of the record sets this cost.

After each 5 minutes of human time the robot tries 12 times alone, from other starts. These attempts cost no human time.

Usage: lessons.py --sonic <folder> --model <folder of Qwen3.5-0.8B> --load <practised weights> --out <folder>
                  --arm notes|live|live_late --seed <room>
It needs MUJOCO_GL=egl and a GPU with 25 GiB free (8 for `notes`).
"""
import argparse
import copy
import itertools
import json
import time
from pathlib import Path

import numpy as np

from practice import PRACTICE, VIEW, Robots, collect, pack, slopes, think
from words import SURE

ARMS = {"notes": "patient", "live": "patient", "live_late": "patient", "show": "shows", "show_rough": "shows roughly"}  # the person
TICK = 0.2                               # seconds of one moment
STAND = np.array([0, 0, 0, 0, 1, 0, 0, 0, 0, 0], np.float32)  # the command "stand here, hand down", as a label
KEPT = 600                               # samples that the robot keeps for one step


def quiet(text: str) -> str:
    """The input text of a moment, without the words of the person and without a note."""
    return text[text.index("Step "):text.index("Heard: ")] + "Heard: nothing."


def label(out: np.ndarray) -> np.ndarray:
    """The output of a brain as the label of a sample: each yes or no as 1 or 0, the heading with the length 1."""
    y = out.astype(np.float32).copy()
    y[[0, 1, 9]] = y[[0, 1, 9]] > (0, 0, SURE)  # as `brain.command` reads them
    y[9] *= y[1]                         # no press without a hand
    size = np.linalg.norm(y[4:6])
    y[4:6] = y[4:6] / size if size > 1e-6 else (1, 0)
    return y


class Learner:
    """The weights of the robot in a lesson, and the samples that it keeps."""

    def __init__(self, brain, old: list[tuple], steps: int, a, rng):
        import torch
        self.brain, self.old, self.a, self.rng, self.done = brain, old, a, rng, 0
        self.teacher = copy.deepcopy(brain).eval().requires_grad_(False)  # the practised brain gives each label
        for q in brain.body.visual.parameters():  # the picture layers do not learn (`practice.py`)
            q.requires_grad_(False)
        new = [*brain.state.parameters(), *brain.head.parameters()]
        learns = [q for q in brain.body.parameters() if q.requires_grad]
        self.optimizer = torch.optim.AdamW([dict(params=learns, times=1), dict(params=new, times=5)], lr=a.rate,
                                           weight_decay=0.01, fused=True)
        self.kept: list[list[tuple]] = [[] for _ in range(steps + 1)]  # for each step, and for the way home
        self.fresh: list[tuple] = []     # not yet used for training
        self.stands: set[int] = set()    # the steps whose kept samples say "stand" (`forget`)
        self.losses: list[float] = []

    def keep(self, step: int, moments: list[tuple], note: str | None) -> None:
        """Keep the moments of one step that ended right. `note` is None when the person said nothing.

        A moment is (picture, text, state, output of the robot, the person had the control, command of the person)."""
        if any(m[4] for m in moments):   # the moments before the person took the control were wrong, and nobody gave them a label
            moments = [m for m in moments if m[4]]
            labels = [m[5] for m in moments]
        elif note is None:
            labels = [label(m[3]) for m in moments]
        else:
            looks = [(m[0], note + quiet(m[1]), m[2]) for m in moments]
            parts = [think(self.teacher, looks[i:i + 16]) for i in range(0, len(looks), 16)]
            labels = [label(y) for part in parts for y in part]
        samples = [(pack(m[0]), quiet(m[1]), m[2], y) for m, y in zip(moments, labels)]
        if step in self.stands:          # the person taught the step again: "stand" and the new labels disagree in the same places
            self.kept[step] = []
            self.stands.discard(step)
        self.kept[step] = [*self.kept[step], *samples][-KEPT:]
        self.fresh += samples

    def forget(self, step: int, moments: list[tuple]) -> None:
        """The robot touched wrongly alone in this step. It learns to stand here, so that the person can teach the step."""
        self.kept[step] = [(pack(m[0]), quiet(m[1]), m[2], STAND) for m in moments][-KEPT:]
        self.stands.add(step)
        self.fresh += self.kept[step]

    def train(self) -> None:
        """One training step for each `ratio` fresh samples. A quarter of a batch is fresh, a quarter is of the whole
        lesson, and a half is old practice, so that the robot does not forget how to obey."""
        everything = [x for step in self.kept for x in step]
        if not self.fresh or not everything:
            return
        self.brain.train()
        pick = lambda rows, n: [rows[i] for i in self.rng.integers(len(rows), size=n)]
        b = self.a.batch
        for _ in range(int(np.ceil(len(self.fresh) / self.a.ratio))):
            for group in self.optimizer.param_groups:  # the first steps of Adam are large in each weight
                group["lr"] = self.a.rate * group["times"] * min(1.0, (self.done + 1) / 30)
            rows = [*pick(self.fresh, b // 4), *pick(everything, b // 4), *pick(self.old, b - 2 * (b // 4))]
            value, size = slopes(self.brain, sorted(rows, key=lambda x: len(x[1])))
            if not np.isfinite([value, size]).all():
                raise FloatingPointError(f"training step {self.done}: loss {value}, gradient {size}. The lesson stops, "
                                         "and its record until now is in the output file.")
            self.optimizer.step()
            self.losses.append(value)
            self.done += 1
        self.fresh = []


def strike(missed: list[int], step: int, limit: int) -> bool:
    """Count a wrong touch that the robot made alone in this step. Return True when the robot must forget the step.

    One wrong touch does not show a wrong note: the hand misses a spot that it knows in some attempts. A robot that forgets
    at once stands in this step in each attempt of the next test alone."""
    missed[step] += 1
    if missed[step] < limit:
        return False
    missed[step] = 0
    return True


def teach(robots: Robots, brain, a, number: int, notes: list[list], learner: Learner | None, missed: list[int]) -> dict:
    """One attempt with the person. Change the notes, or train. Return the record of the attempt.

    `missed` has, for each step, the wrong touches alone since the last right end of the step."""
    rest = [None] * (robots.n - 1)
    new = dict(seed=a.seed, steps=a.steps, start=number, person=ARMS[a.arm], notes=[list(n) for n in notes])
    look, reason, touches, talk, seconds, shown, _ = robots([(None, new), *rest])[0]
    moments, taught, words, showing = [], [], 0, 0  # the moments of the present step, as `Learner.keep` needs them
    while True:
        if talk is not None:             # a step ended right: a touch, or the robot is home
            step = a.steps if reason == "done" else touches - 1
            missed[step] = 0
            if talk or any(m[4] for m in moments):
                taught.append(step)
                words += len(talk)
                notes[step] = talk if a.arm == "notes" else []
            if learner:
                learner.keep(step, moments, "Note: " + ". ".join(w.text for w in talk) + ". " if talk else None)
                if a.arm != "live_late":
                    learner.train()
            moments = []
        if reason:
            break
        out = think(brain, [look[:3]])[0]
        moments.append((*look[:3], out, shown, look[3]))
        showing += shown
        look, reason, touches, talk, seconds, shown, _ = robots([(out, None), *rest])[0]
    alone = moments and moments[-1][1].endswith("Heard: nothing.") and not moments[-1][4]
    forgot = bool(reason.startswith("touched") and alone and strike(missed, touches, a.misses))
    if forgot:                           # the person could not help in time. The robot must not do this again
        notes[touches] = []
        if learner:
            learner.forget(touches, moments)
    if learner:
        learner.train()
    return dict(kind="attempt", number=number, seconds=round(seconds, 1), touches=touches, reason=reason, taught=taught,
                words=words, shown=round(showing * TICK, 1), forgot=forgot)


def alone(robots: Robots, brain, a, notes: list[list], first: int) -> dict:
    """The robot tries without the person, once from each start. Return the record."""
    jobs = [(None, dict(seed=a.seed, steps=a.steps, start=first + i, person="none", notes=[list(n) for n in notes]))
            if i < a.alone else None for i in range(robots.n)]
    answers, results = robots(jobs), {}
    while len(results) < a.alone:
        busy = [i for i in range(a.alone) if i not in results]
        out = think(brain, [answers[i][0][:3] for i in busy])
        jobs = [None] * robots.n
        for i, y in zip(busy, out):
            jobs[i] = (y, None)
        answers = robots(jobs)
        results.update({i: answers[i] for i in busy if answers[i][1]})
    return dict(kind="alone", done=sum(r[1] == "done" for r in results.values()), of=a.alone,
                touches=[results[i][2] for i in sorted(results)], reasons=[results[i][1][:40] for i in sorted(results)],
                presses=[results[i][6] for i in sorted(results)])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sonic", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--load", type=Path, required=True, help="the weights of the practice")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arm", choices=list(ARMS), required=True)
    p.add_argument("--seed", type=int, required=True, help="the room and its routine")
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--minutes", type=float, default=30.0, help="human time of the lesson")
    p.add_argument("--every", type=float, default=5.0, help="minutes of human time between two tests alone")
    p.add_argument("--alone", type=int, default=12, help="attempts of one test alone")
    p.add_argument("--misses", type=int, default=2, help="wrong touches alone in a row at one step until the robot forgets the step")
    p.add_argument("--ratio", type=float, default=4.0, help="kept moments for one training step")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--rate", type=float, default=2e-5)
    p.add_argument("--old", type=int, default=3000, help="samples of practice that go into the batches")
    p.add_argument("--view", choices=VIEW, default="around", help="as in the practice of the weights")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--robots", type=int, default=6, help="for each worker")
    a = p.parse_args()
    if a.alone > a.workers * a.robots:
        raise SystemExit(f"a test alone has {a.alone} attempts, and there are only {a.workers * a.robots} robots")
    if a.misses < 1:
        raise SystemExit(f"--misses is {a.misses}; it must be 1 or more")
    if not a.load.is_file():
        raise SystemExit(f"no weights at {a.load}")
    import torch
    from brain import Brain
    trains = a.arm != "notes"
    free, total = (x / 2**30 for x in torch.cuda.mem_get_info())
    if free < (25 if trains else 8):
        raise SystemExit(f"only {free:.1f} GiB of GPU memory is free; this lesson needs {25 if trains else 8}")
    torch.cuda.set_per_process_memory_fraction((20 if trains else 6) / total)  # the robots and the desktop need the rest
    torch.manual_seed(a.seed)
    brain = Brain(a.model).cuda()
    brain.load_state_dict(torch.load(a.load, weights_only=True, map_location="cpu"))
    a.out.mkdir(parents=True, exist_ok=True)
    record = (a.out / f"{a.arm}_{a.seed}.jsonl").open("w")

    def write(row: dict) -> None:
        record.write(json.dumps(row) + "\n")
        record.flush()
        print(json.dumps(row)[:300], flush=True)

    write(dict(kind="lesson", **{k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}))
    robots, rng, learner = Robots(a.sonic, a.workers, a.robots, a.view), np.random.default_rng([a.seed, 7]), None
    if trains:
        brain.body.activation_checkpointing_enable()
        seeds = itertools.count(PRACTICE + 10**8 + 1000 * a.seed)
        old = [x for x in collect(robots, brain, a.old, 0.7, rng, seeds) if not x[1].endswith("Heard: nothing.") or "Note: " in x[1]]
        learner = Learner(brain, old, a.steps, a, rng)
        write(dict(kind="old", samples=len(old)))
    notes, human, shown, tests, start = [[] for _ in range(a.steps + 1)], 0.0, 0.0, 0, time.time()
    missed = [0] * (a.steps + 1)

    def test() -> None:
        nonlocal tests
        row = alone(robots, brain, a, notes, 10**6 + 100 * tests)
        tests += 1
        write(dict(row, human=round(human, 1), shown=round(shown, 1), wall=round(time.time() - start), training=learner.done if learner else 0,
                   loss=round(float(np.mean(learner.losses[-50:])), 3) if learner and learner.losses else None,
                   notes=sum(bool(n) for n in notes)))

    test()
    for number in itertools.count():
        row = teach(robots, brain, a, number, notes, learner, missed)
        before, human, shown = human, human + row["seconds"], shown + row["shown"]
        write(dict(row, human=round(human, 1), wall=round(time.time() - start)))
        if human // (60 * a.every) > before // (60 * a.every) or human >= 60 * a.minutes:
            test()
        if human >= 60 * a.minutes:
            break
    robots.close()
    record.close()


if __name__ == "__main__":
    main()
