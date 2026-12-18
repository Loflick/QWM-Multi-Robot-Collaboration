"""Practice before the lessons: the brain learns to do what it hears, from the picture.

Robots run random routines with the scripted person. At each command the exact program `obey` gives the label, also when the
brain drives. So the brain also sees its own mistakes (DAgger). Practice uses scenes from 10000 and checks use 500 to 599.

The words arrive as the hearing model gives them, with its errors (`heard.py`). A part of the attempts has notes: the words for
the present step as text, and the person is silent. The robot of the comparison `notes` needs this. With no words and no
notes the robot leaves the board and waits.

Usage: practice.py --sonic <folder> --model <folder of Qwen3.5-0.8B> --out <folder> [--hours 3] [--load <file>]
It needs MUJOCO_GL=egl, a GPU with 25 GiB free, and triton 3.7.1 or newer for an RTX 5090.
"""
import argparse
import copy
import io
import json
import multiprocessing as mp
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from check_sonic import Robot
from person import LIMIT, Person
from routine import Eyes, World
from sonic import HZ, Sonic
from words import AMOUNT, TICK, WAYS, Legs, Word, heading, meaning, obey, speak

PART = 16                                # samples in the memory of the GPU at one time
THREADS = ThreadPoolExecutor(4)          # for the pictures of a batch
HEARD = json.loads((Path(__file__).parent / "heard.json").read_text())  # sentence -> what the hearing model gives
CHECKS, PRACTICE = 500, 10000            # first seeds


class Attempt:
    """One robot, one scene, one person. `look` gives the input of the brain and the label; `move` runs 0.2 s."""

    def __init__(self, sonic: Sonic, folder: Path, seed: int, steps: int = 12, whims: float = 0.0, notes: bool = False):
        self.rng = np.random.default_rng([seed, 1])
        self.w = World(folder, seed, steps)
        self.robot, self.legs = Robot(copy.copy(sonic), self.w.m), Legs()
        self.person = Person(self.w, self.rng.uniform(0.3, 1.0), self.rng, whims)
        self.notes = [self._note(c) for c in self.w.order] if notes else []
        self.eyes = Eyes(self.w.m)
        self.heard: list[Word] = []      # since the last touch, with the text that the hearing gives
        self.touched: list[str] = []
        self.reason, self.since = "", 0.0

    def _note(self, color: str) -> list[Word]:
        """The words that bring the hand from the middle of a board to its spot."""
        words, rest = [Word("go", color, text=color)], self.w.spot[color].copy()
        while (axis := int(np.argmax(np.abs(rest)))) is not None and abs(rest[axis]) >= 0.03:
            way = next(k for k, v in WAYS.items() if v[axis] == np.sign(rest[axis]))
            amount = min(AMOUNT, key=lambda a: abs(AMOUNT[a] - abs(rest[axis])))
            rest[axis] -= np.sign(rest[axis]) * AMOUNT[amount]
            words.append(Word("move", way=way, amount=amount, text=f"{amount} {way}".strip()))
        return [*words, Word("push", text="push")]

    def words(self) -> list[Word]:
        """All words that count now: the note of this step, then the words of the person."""
        at = len(self.touched)
        note = self.notes[at] if at < len(self.notes) else [Word("home")] if self.notes else []
        return note + self.heard

    def text(self) -> str:
        """The note of the present step only. With the notes of all steps, the brain often took the note of another step."""
        at, note = len(self.touched), ""
        if self.notes:
            note = f"Note: {', '.join(w.text for w in self.notes[at]) if at < len(self.notes) else 'go back to the mat'}. "
        return (f"{note}Step {at + 1}. "
                f"Touched: {', '.join(self.touched) or 'nothing'}. Heard: {'. '.join(w.text for w in self.heard) or 'nothing'}.")

    def state(self) -> np.ndarray:
        """Place, heading, height, speed, and hand. Not the last command: with it the brain learns to repeat itself, and a
        robot that stands then stands for ever."""
        from brain import turn
        d, here, yaw = self.robot.d, self.robot.d.qpos[:2], heading(self.robot.d)
        palm = self.robot.arms.palm(d, 1)
        return np.concatenate([here / 2, [np.cos(yaw), np.sin(yaw), 10 * (d.qpos[2] - 0.78)], turn(d.qvel[:2], -yaw), [d.qvel[5]],
                               turn(palm[:2] - here, -yaw), [palm[2] - 0.9]]).astype(np.float32)

    def look(self) -> tuple:
        """Return the picture, the text, the state, and the command of the teacher."""
        from brain import numbers
        d, palm = self.robot.d, self.robot.arms.palm(self.robot.d, 1)
        said = [replace(w, text=str(self.rng.choice(HEARD[w.text]))) for w in self.person.hear(d.time)]
        self.heard += [w for w in said if w.text]  # a word that the hearing misses does not count, and the person says it again
        self.person.look(d, palm, self.words())
        self.teacher = obey(meaning(self.words()), self.w, d, palm)
        return self.eyes(d), self.text(), self.state(), numbers(self.teacher, d.qpos[:2], heading(d))

    def move(self, out: np.ndarray | None) -> None:
        """Drive with the output of the brain, or with the teacher when it is None."""
        from brain import command
        d = self.robot.d
        act = self.teacher if out is None else command(out, d.qpos[:2], heading(d))
        for _ in range(TICK):
            if not self.robot.step(*self.legs(act, d, self.robot.arms.palm(d, 1))):
                self.reason = "fell"
                return
            self.w.update(d, self.robot.arms.palm(d, 1))
        if self.w.at > len(self.touched):
            self.touched, self.heard, self.since = [*self.touched, self.w.last or self.w.order[self.w.at - 1]], [], d.time
            self.person.quiet = max(self.person.quiet, d.time)
        self.reason = self.w.failed or ("no touch" if d.time > self.since + LIMIT else "done" if self.w.done(d) else "")


def worker(pipe, folder: Path, number: int, robots: int) -> None:
    """Run some robots in threads. They share the networks of SONIC. One message in, one message out, for each 0.2 s.

    In: one job for each robot, (output of the brain or None, new attempt or None). Out: (look, reason, touches).
    """
    sonic, attempts = Sonic(folder / "models", gpu=True, threads=1), [None] * robots
    with ThreadPoolExecutor(robots) as pool:
        while (jobs := pipe.recv()) is not None:
            for i, (_, new) in enumerate(jobs):
                if new:
                    if attempts[i]:
                        attempts[i].eyes.close()
                    attempts[i] = Attempt(sonic, folder, **new)
            list(pool.map(lambda i: None if jobs[i][1] else attempts[i].move(jobs[i][0]), range(robots)))
            pipe.send([(a.look(), a.reason, len(a.touched)) for a in attempts])


class Robots:
    """All robots of all workers, in step."""

    def __init__(self, folder: Path, workers: int, robots: int):
        context, self.robots, self.pipes = mp.get_context("spawn"), robots, []
        for k in range(workers):
            ours, theirs = context.Pipe()
            context.Process(target=worker, args=(theirs, folder, k, robots), daemon=True).start()
            self.pipes.append(ours)
        self.n = workers * robots

    def close(self) -> None:
        for pipe in self.pipes:
            pipe.send(None)

    def __call__(self, jobs: list[tuple]) -> list[tuple]:
        for k, pipe in enumerate(self.pipes):
            pipe.send(jobs[k * self.robots:(k + 1) * self.robots])
        return [answer for pipe in self.pipes for answer in pipe.recv()]


def pack(picture: np.ndarray) -> bytes:
    data = io.BytesIO()
    Image.fromarray(picture).save(data, "JPEG", quality=92)
    return data.getvalue()


def think(brain, looks: list[tuple]) -> np.ndarray:
    import torch
    brain.eval()
    with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
        pictures = torch.from_numpy(np.stack([x[0] for x in looks])).permute(0, 3, 1, 2).cuda()
        return brain(pictures, [x[1] for x in looks], torch.from_numpy(np.stack([x[2] for x in looks])).cuda()).float().cpu().numpy()


def collect(robots: Robots, brain, samples: int, drive: float, rng, seeds) -> list[tuple]:
    """Return (jpeg, text, state, label). The brain drives a share of the time, in pieces of 7 s, so that it gets stuck."""
    fresh = lambda: (None, dict(seed=next(seeds), whims=0.15, notes=bool(rng.random() < 0.35)))
    answers, data = robots([fresh() for _ in range(robots.n)]), []
    driver = rng.random(robots.n) < drive
    while len(data) < samples:
        looks = [a[0] for a in answers]
        data += [(pack(x[0]), *x[1:]) for x in looks]
        out = think(brain, looks) if drive else [None] * robots.n
        change = rng.random(robots.n) < 0.03
        driver = np.where(change, rng.random(robots.n) < drive, driver)
        answers = robots([fresh() if a[1] else (out[i] if driver[i] else None, None) for i, a in enumerate(answers)])
    return data


def check(robots: Robots, brain, scenes: int, notes: bool, steps: int = 12) -> list[dict]:
    """The brain drives alone, with the person or with notes, one attempt for each scene."""
    todo, running, results = list(range(CHECKS, CHECKS + scenes)), [None] * robots.n, []
    start = lambda: (None, dict(seed=todo.pop(0), steps=steps, notes=notes))
    idle = (None, None)
    for i in range(robots.n):
        running[i] = todo[0] if todo else None
        answers_job = start() if todo else (None, dict(seed=CHECKS))
        running[i] = (running[i], answers_job)
    answers = robots([job for _, job in running])
    running = [seed for seed, _ in running]
    while any(r is not None for r in running):
        out, jobs = think(brain, [a[0] for a in answers]), []
        for i, a in enumerate(answers):
            if running[i] is not None and a[1]:
                results.append(dict(seed=running[i], touches=a[2], reason=a[1]))
                running[i] = todo[0] if todo else None
                jobs.append(start() if todo else idle)
            else:
                jobs.append((out[i], None) if running[i] is not None else idle)
        answers = robots(jobs)
    return sorted(results, key=lambda r: r["seed"])


def slopes(brain, rows: list[tuple]) -> tuple[float, float]:
    """Put the gradient of one batch into the brain. Return the loss and the size of the gradient before the cut to 1."""
    import torch
    from torchvision.io import decode_jpeg
    from brain import loss
    brain.zero_grad(set_to_none=True)
    total = 0.0
    for part in (rows[i:i + PART] for i in range(0, len(rows), PART)):
        # Not on the GPU: there decode_jpeg damages other memory (RTX 5090, torchvision 0.24), and the weights become NaN.
        pictures = torch.stack(list(THREADS.map(lambda x: decode_jpeg(torch.frombuffer(bytearray(x[0]), dtype=torch.uint8)), part))).cuda()
        states, goals = (torch.from_numpy(np.stack([x[k] for x in part])).cuda() for k in (2, 3))
        with torch.autocast("cuda", torch.bfloat16):
            out = brain(pictures, [x[1] for x in part], states)
        value = loss(out.float(), goals).sum() / len(rows)
        value.backward()
        total += value.item()
    return total, torch.nn.utils.clip_grad_norm_(brain.parameters(), 1.0).item()


def blind(brain, rows: list[tuple]) -> tuple[float, float]:
    """Return the loss of some samples, and their loss when each sample gets the picture of another sample.

    A brain that uses the picture has a much larger second number. Equal numbers mean a blind brain: it then learns
    from the words and the body only, and no check of the weights shows that.
    """
    import torch
    from torchvision.io import decode_jpeg
    from brain import loss
    brain.eval()
    values = []
    with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
        pictures = torch.stack([decode_jpeg(torch.frombuffer(bytearray(x[0]), dtype=torch.uint8)) for x in rows]).cuda()
        states, goals = (torch.from_numpy(np.stack([x[k] for x in rows])).cuda() for k in (2, 3))
        for shown in (pictures, pictures.roll(len(rows) // 2, 0)):
            values.append(loss(brain(shown, [x[1] for x in rows], states).float(), goals).mean().item())
    return values[0], values[1]


def train(brain, optimizer, data: list[tuple], steps: int, batch: int, rate: float, rng, warm: int = 0) -> float:
    """Change the weights. Return the mean loss.

    The training stops at a number that is not finite, so that it does not save damaged weights. In the first `warm`
    steps the rate grows from zero: the first steps of Adam are large in each weight, and the output layer is still random.
    """
    brain.train()  # without this the checkpointing does nothing
    losses = []
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = rate * group["times"] * min(1.0, (step + 1) / max(warm, 1))
        # Small parts with texts of about the same length need less memory and less padding.
        rows = sorted((data[i] for i in rng.integers(len(data), size=batch)), key=lambda x: len(x[1]))
        value, size = slopes(brain, rows)
        if not np.isfinite([value, size]).all():
            raise FloatingPointError(f"step {step}: loss {value}, gradient {size}; the last saved weights are still good")
        optimizer.step()
        losses.append(value)
    return float(np.mean(losses))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sonic", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--load", type=Path, help="weights of an earlier practice")
    p.add_argument("--teacher-first", action="store_true", help="the loaded brain cannot drive yet, for example after a change of the picture")
    p.add_argument("--hours", type=float, default=3.0)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--robots", type=int, default=6, help="for each worker")
    p.add_argument("--samples", type=int, default=12000, help="new samples for each round")
    p.add_argument("--steps", type=int, default=1000, help="training steps for each round")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--rate", type=float, default=3e-5)
    p.add_argument("--checks", type=int, default=12, help="scenes of one check")
    a = p.parse_args()
    import itertools

    import torch
    from brain import Brain
    free = torch.cuda.mem_get_info()[0] / 2**30
    if free < 25:
        raise SystemExit(f"only {free:.1f} GiB of GPU memory is free; the practice needs 25")
    torch.cuda.set_per_process_memory_fraction(18 / (torch.cuda.mem_get_info()[1] / 2**30))  # the robots and the desktop need the rest
    torch.manual_seed(0)
    a.out.mkdir(parents=True, exist_ok=True)
    brain, rng, seeds = Brain(a.model).cuda(), np.random.default_rng(int(time.time()) if a.load else 0), None
    seeds = itertools.count(PRACTICE + (int(time.time()) % 10**6 * 100 if a.load else 0))
    brain.body.activation_checkpointing_enable()  # 15 GiB in place of more than 22, for about 40% more time
    other = []
    if a.load:
        old, now = torch.load(a.load, weights_only=True, map_location="cpu"), brain.state_dict()  # a copy on the GPU costs 3 GiB
        other = sorted(k for k in now if k not in old or old[k].shape != now[k].shape)
        more = [k for k in other if k in old and old[k].shape[1:] == now[k].shape[1:] and len(old[k]) < len(now[k])]
        for k in more:                   # the command got numbers at its end: the old numbers keep their weights
            old[k] = torch.cat([old[k], now[k][len(old[k]):].cpu()])
        other = [k for k in other if k not in more]
        if other or more:                # weights of an earlier form of the command
            print(f"start new, because the form is different: {other}; longer now: {more}", flush=True)
        brain.load_state_dict({k: v for k, v in old.items() if k in now and k not in other}, strict=False)
        del old, now
    # The picture layers do not learn. Their first layer has weights near 0.005, and Adam moves each weight by about the
    # rate at each step. Some dozen steps made all pictures look alike, and each earlier practice had a blind brain.
    for q in brain.body.visual.parameters():
        q.requires_grad_(False)
    new = [*brain.state.parameters(), *brain.head.parameters()]
    learns = [q for q in brain.body.parameters() if q.requires_grad]
    optimizer = torch.optim.AdamW([dict(params=learns, times=1), dict(params=new, times=5)], lr=a.rate,
                                  weight_decay=0.01, fused=True)
    robots, data, start = Robots(a.sonic, a.workers, a.robots), [], time.time()
    for k in itertools.count():
        t = time.time()
        torch.cuda.empty_cache()
        first = not k and (not a.load or bool(other) or a.teacher_first)  # a brain with a new output layer cannot drive yet
        data += collect(robots, brain, a.samples * (2 if first else 1), 0.0 if first else 0.7, rng, seeds)
        collected, t = time.time() - t, time.time()
        data, spent = data[-300000:], (time.time() - start) / 3600 / a.hours
        rate = a.rate * float(np.clip(1.1 - spent, 0.1, 1.0))
        value = train(brain, optimizer, data, a.steps, a.batch, rate, rng, warm=0 if k else 200)
        right, wrong = blind(brain, [data[i] for i in rng.integers(len(data), size=PART)])
        print(f"round {k}: {len(data)} samples, loss {value:.3f}, with other pictures {wrong:.3f} against {right:.3f}, "
              f"{collected:.0f} s robots, {time.time() - t:.0f} s training, "
              f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB, {(time.time() - start) / 60:.0f} min", flush=True)
        torch.save(brain.state_dict(), a.out / "brain.new")
        (a.out / "brain.new").replace(a.out / "brain.pt")
        if k % 3 == 2 or spent > 1:
            for notes in (False, True):
                r = check(robots, brain, a.checks, notes)
                print(f"  check with {'notes' if notes else 'speech'}: {sum(x['reason'] == 'done' for x in r)} of {len(r)} routines, "
                      f"{np.mean([x['touches'] for x in r]):.1f} touches before the end; {[x['touches'] for x in r]}; "
                      f"{sorted(set(x['reason'][:14] for x in r))}", flush=True)
        if spent > 1:
            break
    robots.close()


if __name__ == "__main__":
    main()
