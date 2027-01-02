"""Training with the memory as the teacher (`WEIGHTS.md` rung C).

The teacher is the practised brain with the note of the step in its input. The student is the same brain with the quiet
input. The student learns the output of the teacher. The record has what each round costs and what the student then does.

  --weights all    each text layer, the state layer, and the output layer, as in the first lessons
  --weights low    a low-rank change beside each MLP matrix; the first weights do not learn
  --weights one    the output matrix of the MLP of one layer (--layer)
  --weights head   the state layer and the output layer

  --policy teacher  the samples are the moments of the rehearsal, in which the teacher drives
  --policy student  after the first round the student drives with the quiet input, and the teacher gives the label of
                    each moment that the student visits

  --key <name>      the name of the routine stands before each quiet text of the student in this room. The quiet text
                    with no name is then free for the other rooms (`WEIGHTS.md` 6.5)

Usage: consolidate.py --sonic <folder> --model <folder> --load <weights> --data <rehearsal of weights.py> --out <folder>
It needs MUJOCO_GL=egl and a GPU with 25 GiB free.
"""
import argparse
import copy
import json
import pickle
import shutil
import time
from pathlib import Path

import numpy as np

from lessons import label, quiet
from practice import Robots, check, collect, slopes, summary
from routine import World
from weights import FIT, alone_many, detail, pictures, rehearse, run, split, step_of

WEIGHTS = ("all", "low", "one", "head")
CUT = 6.0                                # a yes or no output of the teacher beyond this size counts as this size


def low(linear, rank: int):
    """A linear layer with a low-rank change beside it. The layer itself does not learn. The change starts at zero."""
    import torch

    class Low(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base = linear.requires_grad_(False)
            self.down = torch.nn.Parameter(torch.randn(rank, linear.in_features) / linear.in_features ** 0.5)
            self.up = torch.nn.Parameter(torch.zeros(linear.out_features, rank))

        def forward(self, x):
            return self.base(x) + 2.0 * torch.nn.functional.linear(torch.nn.functional.linear(x, self.down), self.up)

    return Low().to(linear.weight.device)


def learners(brain, which: str, rank: int, layer: int | None, still: list[int] | None = None) -> list[dict]:
    """Set what learns. Return the groups for the optimizer: `times` is the factor of the learning rate of a group.

    `still` names the first and the last layer of a block that does not learn with `all` (`WEIGHTS.md` 6.35)."""
    for q in brain.parameters():
        q.requires_grad_(False)
    layers = brain.body.language_model.layers
    new = [*brain.state.parameters(), *brain.head.parameters()]
    if still and not 0 <= still[0] <= still[1] < len(layers):
        raise SystemExit(f"--still is {still[0]} {still[1]}; it needs FIRST <= LAST, from 0 to {len(layers) - 1}. Nothing ran.")
    if which == "all":
        held = {id(q) for block in (layers[still[0]:still[1] + 1] if still else ()) for q in block.parameters()}
        body = [q for q in brain.body.language_model.parameters() if id(q) not in held]
        groups = [dict(params=body, times=1), dict(params=new, times=5)]
    elif which == "low":
        for block in layers:
            for name in ("gate_proj", "up_proj", "down_proj"):
                setattr(block.mlp, name, low(getattr(block.mlp, name), rank))
        groups = [dict(params=[q for block in layers for n, q in block.mlp.named_parameters() if n.endswith((".down", ".up"))], times=1)]
    elif which == "one":
        if layer is None or not 0 <= layer < len(layers):
            raise SystemExit(f"--weights one needs --layer from 0 to {len(layers) - 1}")
        groups = [dict(params=[layers[layer].mlp.down_proj.weight], times=1)]
    else:
        groups = [dict(params=new, times=1)]
    for group in groups:
        for q in group["params"]:
            q.requires_grad_(True)
    return groups


def pace(done: int, total: int, fall: bool) -> float:
    """The factor of the learning rate at a step: a rise over the first 30 steps, then level, or a line to zero with `fall`.

    A rate that stays full to the last step leaves weights that differ much from round to round (WEIGHTS.md 6.14)."""
    return min(1.0, (done + 1) / 30) * ((1 - done / total) if fall else 1.0)


def pick(scores: list[int]) -> int:
    """The round that a run keeps: the one whose weights have the most touches in the next 12 attempts with shared control.

    The touches follow the tests alone (WEIGHTS.md 6.15) and use no start of a test. Of equal rounds the later one wins."""
    return max(range(len(scores)), key=lambda i: (scores[i], i))


class Mean:
    """A running mean of the weights that learn. `swap` exchanges the mean and the weights of the training, so a test or a
    saved file can use the mean, and a second `swap` gives the weights of the training back."""
    def __init__(self, params: list, keep: float):
        self.params, self.keep, self.steps = params, keep, 0
        self.mean = [q.detach().clone() for q in params]

    def step(self) -> None:
        # The mean keeps less in the first steps. Else the weights of the start stay in it for some rounds, and an early
        # test measures the unchanged brain.
        keep = min(self.keep, (1 + self.steps) / (10 + self.steps))
        self.steps += 1
        for m, q in zip(self.mean, self.params):
            m.lerp_(q.detach(), 1 - keep)

    def swap(self) -> None:
        for i, q in enumerate(self.params):   # the two tensors change places; a copy needs memory that the GPU lacks
            self.mean[i], q.data = q.data, self.mean[i]


class Named:
    """The brain with the name of the routine before each text. The name replaces the note: the routine is in the weights,
    and a quiet text with no name stays free for the other rooms."""
    def __init__(self, brain, name: str):
        self.brain, self.name = brain, name

    def eval(self):
        self.brain.eval()
        return self

    def __call__(self, pictures, texts, states):
        return self.brain(pictures, [self.name + t for t in texts], states)


def firm(told: np.ndarray) -> np.ndarray:
    """A label of the exact program as an output: each yes or no stands at the cut, where `distance` has no cost beyond."""
    out = told.astype(np.float32).copy()
    out[[0, 1, 9]] = (2 * out[[0, 1, 9]] - 1) * CUT
    return out


def distance(out, goal):
    """The loss of the practice, with another measure for each yes or no of a sample of the teacher (`--soft`).

    A goal has 20 numbers: the label, then the output of the teacher, or NaN for a sample of the old practice. A label
    says yes only above a bar. On the states of the student the teacher is often just below or just above the bar, so
    the labels of like states disagree, and the student that learns them stays below the bar and never presses. The
    distance to the output itself has no bar. An output beyond `CUT` on the side of the teacher costs nothing."""
    import torch
    from brain import loss
    yes, wish = [0, 1, 9], goal[:, 10:]
    soft = ~wish[:, 0].isnan()
    target = wish[:, yes].nan_to_num().clamp(-CUT, CUT)
    gap = out[:, yes] - target
    gap = torch.where(((target >= CUT) & (gap > 0)) | ((target <= -CUT) & (gap < 0)), torch.zeros_like(gap), gap)
    near = torch.nn.functional.smooth_l1_loss(gap, torch.zeros_like(gap), reduction="none", beta=1.0).sum(1)
    hard = torch.nn.functional.binary_cross_entropy_with_logits(out[:, yes], goal[:, yes], reduction="none").sum(1)
    return loss(out, goal[:, :10]) + soft * (near - hard)


def chances(pool: list[tuple], order: list[str], times: float) -> np.ndarray:
    """The chance of each sample in a draw from the pool, for --spot. The samples with the hand up at a step of the
    routine are drawn `times` as often as the other samples, on the mean. Each board of the routine gets the same share
    of these draws: a board that the routine visits once has as many draws of its spot as a board that it visits three
    times. A sample of the way home keeps the chance of the other samples, also with the hand up."""
    hand = np.array([m[3][1] > 0.5 for m in pool])
    steps = [step_of(m[1]) for m in pool]
    board = np.array([order[s] if s < len(order) else "" for s in steps])   # the way home has no board
    hand &= board != ""
    names, weight = sorted(set(board[hand])), np.ones(len(pool))
    for name in names:
        part = hand & (board == name)
        weight[part] = times * hand.sum() / (len(names) * part.sum())
    return weight / weight.sum()


def open_loss(brain, samples: list[tuple]) -> float:
    """The mean loss of the training on some samples, with no change of the weights."""
    import torch
    from torchvision.io import decode_jpeg
    from brain import loss
    brain.eval()
    total = 0.0
    with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
        for i in range(0, len(samples), 16):
            part = sorted(samples[i:i + 16], key=lambda x: len(x[1]))
            shots = torch.stack([decode_jpeg(torch.frombuffer(bytearray(x[0]), dtype=torch.uint8)) for x in part]).cuda()
            states, goals = (torch.from_numpy(np.stack([x[k] for x in part])).cuda() for k in (2, 3))
            total += loss(brain(shots, [x[1] for x in part], states).float(), goals).sum().item()
    return total / len(samples)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sonic", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--load", type=Path, required=True, help="the weights of the practice")
    p.add_argument("--data", type=Path, required=True, help="a rehearsal of weights.py")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--name", required=True, help="of this run, for its record")
    p.add_argument("--weights", choices=WEIGHTS, default="all")
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--layer", type=int)
    p.add_argument("--still", type=int, nargs=2, metavar=("FIRST", "LAST"),
                   help="with --weights all: the layers FIRST to LAST of the text model do not learn")
    p.add_argument("--policy", choices=("teacher", "student"), default="teacher")
    p.add_argument("--first", type=int, default=16, help="attempts of the rehearsal that give the first samples")
    p.add_argument("--more", type=int, default=12, help="--policy student: attempts of the student in each later round")
    p.add_argument("--held", type=int, default=8, help="the last attempts of the rehearsal test the open loop")
    p.add_argument("--every", type=int, default=3, help="use each n-th moment of an attempt")
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--steps", type=int, default=300, help="training steps of one round")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--rate", type=float, default=2e-5)
    p.add_argument("--replay", type=float, default=0.5, help="share of a batch that is old practice")
    p.add_argument("--old", type=int, default=3000, help="samples of practice that go into the batches")
    p.add_argument("--tests", type=int, default=3, help="tests alone of 12 attempts after a round; 0 is none")
    p.add_argument("--test-from", type=int, default=0, help="the first round with tests alone")
    p.add_argument("--share", type=float, default=1.0, help="chance that the student drives a piece of its attempts; the "
                   "driver is drawn again about each 7 s, and the teacher drives the other pieces. At 0 the teacher drives each "
                   "moment: the comparison with the same attempts, steps, and labels on the states of the teacher")
    p.add_argument("--keep", action="store_true", help="the old practice learns the output of the unchanged brain, and its "
                   "quiet samples stay in; needs --soft")
    p.add_argument("--test-each", type=int, default=1, help="the tests run after each so many rounds, and after the last")
    p.add_argument("--fall", action="store_true", help="the learning rate falls on a line to zero at the last step")
    p.add_argument("--mean", type=float, default=0.0, help="share that the running mean of the weights keeps at each step, "
                   "for example 0.998. The tests and the saved file use the mean; the student that drives does not. 0 is off")
    p.add_argument("--choose", action="store_true", help="keep the weights of the round whose next 12 attempts with shared "
                   "control have the most touches, as <name>.chosen.pt, and test them at the end; needs --policy student and --save")
    p.add_argument("--alone-each", type=int, default=0, help="after each n-th round with no tests: one short test of 12 "
                   "attempts alone with the quiet input, for the curve of a run; 0 is none")
    p.add_argument("--starts", type=int, default=10**6, help="first start of the tests alone; the choice of a setting uses "
                   "the default, and a number of the record needs another value")
    p.add_argument("--scenes", type=int, default=700, help="first scene of the check with speech")
    p.add_argument("--repeat", type=int, default=0, help="number of the repeat: other draws of the batches and of the drivers")
    p.add_argument("--labels", choices=("teacher", "program"), default="teacher", help="program: the goal of each moment "
                   "of the student is the command of the exact program that reads the note, not the output of the teacher; "
                   "the first samples of the rehearsal get the label of the teacher")
    p.add_argument("--key", default="", help="a name of the routine, for example 'Routine A.': it stands before each quiet "
                   "text of the student in this room, also in the tests alone")
    p.add_argument("--own", action="store_true", help="with --share below 1: only the moments that the student drove go "
                   "into the pool")
    p.add_argument("--forgive", action="store_true", help="--policy student: in an attempt for the pool a press that does "
                   "not count does not end the attempt, so an attempt can give moments of the later steps")
    p.add_argument("--spot", type=float, default=1.0, help="a sample with the hand up is drawn so many times as often as "
                   "another sample, with the same share for each board of the routine; 1 draws each sample alike")
    p.add_argument("--no-start", action="store_true", help="skip the two tests of the unchanged brain at the start")
    p.add_argument("--soft", action="store_true", help="each yes or no learns the output of the teacher, not its label")
    p.add_argument("--save", action="store_true", help="keep the changed weights")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--robots", type=int, default=6, help="for each worker")
    a = p.parse_args()
    for path in (a.load, a.data):
        if not path.is_file():
            raise SystemExit(f"no file at {path}")
    if not 0 <= a.share <= 1:
        raise SystemExit(f"--share is {a.share}; it must be from 0 to 1")
    if a.test_each < 1:
        raise SystemExit(f"--test-each is {a.test_each}; it must be 1 or more")
    if not 0 <= a.mean < 1:
        raise SystemExit(f"--mean is {a.mean}; it must be from 0 to below 1")
    if a.mean and a.weights == "low":
        raise SystemExit("--mean with --weights low gives a mean of the two factors, not of their product. Nothing ran.")
    if a.still and (a.weights != "all" or a.still[0] > a.still[1] or a.still[0] < 0):
        raise SystemExit("--still needs --weights all and FIRST <= LAST, from 0 on. Nothing ran.")
    if a.choose and (a.policy != "student" or not a.save or a.rounds < 3 or a.mean):
        raise SystemExit("--choose needs --policy student, --save, 3 or more rounds, and no --mean. Nothing ran.")
    if a.alone_each < 0:
        raise SystemExit(f"--alone-each is {a.alone_each}; it must be 0 or more")
    if a.keep and not a.soft:
        raise SystemExit("--keep needs --soft: the goal of an old sample is then an output and not a label. Nothing ran.")
    if a.labels == "program" and a.policy != "student":
        raise SystemExit("--labels program needs --policy student: the rehearsal has no command of the program. Nothing ran.")
    if (a.labels == "program" or a.own) and a.rounds < 2:
        raise SystemExit("--labels program and --own act from the second round on, and --rounds is 1. Nothing ran.")
    if a.own and (not 0 < a.share < 1 or a.policy != "student"):
        raise SystemExit("--own needs --policy student and --share between 0 and 1: else one driver has each moment. Nothing ran.")
    if any(word in a.key for word in ("Step", "Heard:", "Note:")):
        raise SystemExit(f"--key is {a.key!r}; it must not have 'Step', 'Heard:', or 'Note:', which the texts use. Nothing ran.")
    key = a.key.strip() + " " if a.key.strip() else ""
    if a.forgive and (a.policy != "student" or a.choose):
        raise SystemExit("--forgive needs --policy student, and it does not go with --choose: the touches of a forgiven "
                         "attempt are not the touches of a test")
    if not 1 <= a.spot <= 20:
        raise SystemExit(f"--spot is {a.spot}; it must be from 1 to 20")
    if not 0 <= a.replay < 1:
        raise SystemExit(f"--replay is {a.replay}; it must be from 0 to less than 1")
    if min(a.batch, a.steps, a.every, a.rounds) < 1:
        raise SystemExit("--batch, --steps, --every, and --rounds must be 1 or more. Nothing ran.")
    if (a.out / f"{a.name}.jsonl").exists():
        raise SystemExit(f"a record {a.name}.jsonl exists in {a.out}. Use another --name. Nothing ran.")
    import torch
    from brain import Brain
    free, total = (x / 2**30 for x in torch.cuda.mem_get_info())
    need = 25 + 3 * bool(a.mean)        # the mean is one more copy of the weights that learn
    if free < need:
        raise SystemExit(f"only {free:.1f} GiB of GPU memory is free; this training needs {need}. Nothing ran.")
    torch.cuda.set_per_process_memory_fraction((need - 3) / total)
    torch.manual_seed(a.repeat)
    brain = Brain(a.model).cuda()
    brain.load_state_dict(torch.load(a.load, weights_only=True, map_location="cpu"))
    teacher = copy.deepcopy(brain).eval().requires_grad_(False)
    kept = pickle.loads(a.data.read_bytes())
    seed, steps, notes = kept["seed"], kept["steps"], kept["notes"]
    if a.first + a.held > len(kept["attempts"]):
        raise SystemExit(f"the rehearsal has {len(kept['attempts'])} attempts; --first {a.first} and --held {a.held} need more")
    none = np.full(10, np.nan, np.float32)
    goal = lambda out: np.concatenate([label(out), out.astype(np.float32)]) if a.soft else label(out)
    told = lambda x: np.concatenate([x, firm(x)]) if a.soft else x  # the goal from a command of the exact program
    program = a.labels == "program"
    sample = lambda m, goal=goal: (m[0], key + quiet(m[1]), m[2], goal(m[-1]))  # the last part is the output of the teacher
    rows, _, parts = split(kept["attempts"][:a.first] + kept["attempts"][-a.held:], a.held, a.every)
    # With the labels of the program each yes or no of a goal stands at the cut, also in these first samples: their goal
    # is then the label of the teacher and not its output, so that one batch does not pull one flag to two scales.
    first = (lambda out: told(label(out))) if program else goal
    pool, held = ([sample(m, first) for m, t in zip(rows, parts) if (t == FIT) == fit] for fit in (True, False))
    if not pool or not held:
        raise SystemExit(f"{len(pool)} moments to learn from and {len(held)} to test: both must be more than 0. Nothing ran.")
    a.out.mkdir(parents=True, exist_ok=True)
    if a.choose and (room := shutil.disk_usage(a.out).free / 2**30) < 12:
        raise SystemExit(f"only {room:.1f} GiB of disk is free in {a.out}; --choose needs 12 for three files of weights. Nothing ran.")
    record = (a.out / f"{a.name}.jsonl").open("x")   # a record of this name stays: the open fails when it exists

    def write(row: dict) -> None:
        record.write(json.dumps(row) + "\n")
        record.flush()
        print(json.dumps(row)[:400], flush=True)

    write(dict(kind="run", **{k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}, seed=seed, room_steps=steps))
    robots, rng, start = Robots(a.sonic, a.workers, a.robots), np.random.default_rng([seed, 5] + [a.repeat] * bool(a.repeat)), time.time()
    old = collect(robots, brain, a.old, 0.7, rng, iter(range(3 * 10**8 + 1000 * seed, 4 * 10**8))) if a.replay else []
    if a.keep and old:
        # The goal is the output of the unchanged brain, also for a quiet sample with no note: in another room the
        # student stays as it is. The label of the exact program is not used.
        outs = run(teacher, pictures(old), old, [x[1] for x in old]).numpy()
        old = [(*x[:3], goal(y)) for x, y in zip(old, outs)]
    else:
        # A quiet sample with no note has a label that the brain cannot know. It stays out.
        old = [x for x in old if not x[1].endswith("Heard: nothing.") or "Note: " in x[1]]
        if a.soft:
            old = [(*x[:3], np.concatenate([x[3], none])) for x in old]
    if a.replay and not old:
        raise SystemExit(f"--replay is {a.replay} and no sample of the old practice is left. Use a larger --old or --replay 0.")
    groups = learners(brain, a.weights, a.rank, a.layer, a.still)
    learns = sum(q.numel() for g in groups for q in g["params"])
    optimizer = torch.optim.AdamW(groups, lr=a.rate, weight_decay=0.0 if a.weights != "all" else 0.01, fused=True)
    mean = Mean([q for group in groups for q in group["params"]], a.mean) if a.mean else None
    brain.body.activation_checkpointing_enable()  # less memory for about 40% more time (`practice.py`)
    quiet_notes = [[] for _ in range(steps + 1)]
    student = Named(brain, key) if key else brain  # the robot of the room: its texts have the name
    write(dict(kind="start", learns=learns, pool=len(pool), held=len(held), old=len(old), open=round(open_loss(brain, held), 4),
               with_notes=alone_many(robots, teacher, seed, steps, notes, a.tests, a.starts) if a.tests and not a.no_start else None,
               speech=None if a.no_start else summary(check(robots, teacher, 36, False, first=a.scenes), False)))
    done, drove, spent, labelled = 0, 0, 0.0, 0.0
    order = World(a.sonic, seed, steps).order if a.spot > 1 else []
    last, picked, scores = a.out / f"{a.name}.last.pt", a.out / f"{a.name}.chosen.pt", []

    def keep(path: Path) -> None:
        part = path.with_name(path.name + ".part")   # a stopped run leaves no file with the final name
        torch.save({k: v for k, v in brain.state_dict().items() if not k.startswith("body.visual")}, part)
        part.replace(path)

    def score(tries: list[dict]) -> None:
        """The touches of these attempts belong to the weights in `last`. The best round so far becomes the chosen file."""
        scores.append(sum(t["touches"] for t in tries))
        if pick(scores) == len(scores) - 1:
            last.replace(picked)

    for number in range(a.rounds):
        if a.policy == "student" and number:
            began = time.time()
            # With the program the robots have the notes, the student still gets the quiet text, and the last part of a
            # moment is the command of the program.
            tries = rehearse(robots, student, seed, steps, notes if program else quiet_notes,
                             list(range(1000 * number, 1000 * number + a.more)), (teacher, notes), a.share, rng, program=program,
                             forgive=a.forgive)
            labelled += time.time() - began
            pool += [sample(m, told if program else goal) for t in tries
                     for m, mine in list(zip(t["moments"], t["ours"]))[::a.every] if mine or not a.own]
            drove += len(tries)
            if a.choose:
                score(tries)
            ours, wish = (torch.from_numpy(np.stack([m[k] for t in tries for m in t["moments"]])) for k in (3, 4))
            driven = dict(touches=[t["touches"] for t in tries], **detail(ours, wish))
            if a.forgive:                # the presses that did not count, and the ends that are not whole routines
                driven.update(forgiven=[sum(not x[-1] for x in t["presses"]) for t in tries], ends=[t["reason"][:14] for t in tries])
            if program:                  # the student against the goal that it learns
                driven["program"] = detail(ours, torch.from_numpy(np.stack([firm(m[-1]) for t in tries for m in t["moments"]])))
        chance = chances(pool, order, a.spot) if a.spot > 1 else None   # the pool is new in each round
        brain.train()
        began, losses = time.time(), []
        for _ in range(a.steps):
            for group in optimizer.param_groups:
                group["lr"] = a.rate * group["times"] * pace(done, a.rounds * a.steps, a.fall)
            ours = a.batch - int(a.replay * a.batch)
            drawn = rng.integers(len(pool), size=ours) if chance is None else rng.choice(len(pool), size=ours, p=chance)
            batch = [pool[i] for i in drawn] + [old[i] for i in rng.integers(len(old), size=a.batch - ours)] * bool(old)
            value, size = slopes(brain, sorted(batch, key=lambda x: len(x[1])), distance if a.soft else None)
            if not np.isfinite([value, size]).all():
                raise FloatingPointError(f"training step {done}: loss {value}, gradient {size}. The run stops; its record is in {a.out}.")
            optimizer.step()
            if mean:
                mean.step()
            losses.append(value)
            done += 1
        spent += time.time() - began
        if a.choose:
            keep(last)
        if mean:                         # the open loss, the tests, and the saved file of this round use the mean
            mean.swap()
        row = dict(kind="round", number=number, steps=done, pool=len(pool), student_attempts=drove, train_seconds=round(spent), student_seconds=round(labelled),
                   loss=round(float(np.mean(losses)), 4), open=round(open_loss(brain, held), 4), wall=round(time.time() - start))
        if a.policy == "student" and number:
            # The student of the round before against the teacher, on the moments of the attempts for the pool. With
            # --share below 1 the teacher drives a part of them (at 0 each of them), and the touches are not touches
            # of the student alone.
            row["drive"] = driven
        if a.save and number == a.rounds - 1:   # before the last tests: a failure of a test does not lose the training
            keep(a.out / f"{a.name}.pt")
        if a.tests and number >= a.test_from and ((number + 1) % a.test_each == 0 or number == a.rounds - 1):
            row["quiet"] = alone_many(robots, student, seed, steps, quiet_notes, a.tests, a.starts)
            row["speech"] = summary(check(robots, brain, 36, False, first=a.scenes), False)
            row["with_notes"] = alone_many(robots, brain, seed, steps, notes, a.tests, a.starts)
            if key:                      # the quiet text with no name in this room: it must stay as it was
                row["bare"] = alone_many(robots, brain, seed, steps, quiet_notes, 1, a.starts)
        elif a.alone_each and (number + 1) % a.alone_each == 0:
            row["alone"] = alone_many(robots, student, seed, steps, quiet_notes, 1, a.starts)   # the first 12 starts of a test
        if mean and number < a.rounds - 1:   # the next round trains and drives with its own weights; the end keeps the mean
            mean.swap()
        write(row)
    if a.choose:
        # The last round has no next round: 12 more attempts score it. They add nothing to the pool.
        score(rehearse(robots, student, seed, steps, notes if program else quiet_notes,
                       list(range(1000 * a.rounds, 1000 * a.rounds + a.more)), (teacher, notes), a.share, rng, program=program,
                       forgive=a.forgive))
        last.unlink(missing_ok=True)     # the chosen file and the file of the last round stay
        best = pick(scores)
        choice = dict(kind="chosen", round=best, steps=(best + 1) * a.steps, touches=scores)
        if best != a.rounds - 1:         # else the tests of the last round are the tests of the chosen weights
            brain.load_state_dict(torch.load(picked, weights_only=True, map_location="cpu"), strict=False)
            if a.tests:
                choice.update(quiet=alone_many(robots, student, seed, steps, quiet_notes, a.tests, a.starts),
                              speech=summary(check(robots, brain, 36, False, first=a.scenes), False),
                              with_notes=alone_many(robots, brain, seed, steps, notes, a.tests, a.starts))
        write(choice)
    if "speech" in row:                  # the last round has the tests of these weights
        write(dict(kind="end", wall=round(time.time() - start)))
    else:
        write(dict(kind="end", speech=summary(check(robots, brain, 36, False, first=a.scenes), False),
                   with_notes=alone_many(robots, brain, seed, steps, notes, a.tests, a.starts) if a.tests else None, wall=round(time.time() - start)))
    robots.close()
    record.close()


if __name__ == "__main__":
    main()
