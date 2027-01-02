"""From memory to weights (`WEIGHTS.md`), rungs A and B.

  rehearse  The robot does its routine alone with its notes. The record keeps each moment.
  trace     Where does the note act? For each layer: patching, one vector for each step, and a linear map (rung A).
  scan      Write the linear map into the weight matrix of one layer or of some layers. The loss of the open loop for each
            setting (rung B).
  edit      The same change, and the test in the closed loop (rung B).

A noted input has the note of the present step. A quiet input is the same moment with no note. The teacher is the brain
with the noted input. All changes are at the last token, where the brain reads its output, or in the output matrix of the
MLP of one layer.

Usage: weights.py rehearse --sonic <folder> --model <folder> --load <weights> --out <folder> --seed <room>
       weights.py trace    --model <folder> --load <weights> --out <folder> --seed <room>
       weights.py scan|edit --sonic <folder> --model <folder> --load <weights> --out <folder> --seed <room> --layers <n ...>
It needs MUJOCO_GL=egl and a GPU with 12 GiB free.
"""
import argparse
import contextlib
import json
import pickle
import re
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from lessons import alone, label, quiet
from practice import PART, THREADS, Robots, check, collect, exact_notes, pack, summary, think
from routine import World

STRENGTHS = (0.01, 0.1, 1.0, 10.0)       # trace: of the term that keeps the change small, as a share of the size of the keys
SPARE = 10                               # GiB of main memory that stay free: the machine does not come back from a full memory
FIT, CHOOSE, REPORT = 0, 1, 2            # the parts of the moments (`split`)


def noted(text: str, notes: list[list]) -> str:
    """The quiet text of a moment with the note of its step before it, as `practice.Attempt.text` writes it."""
    step = step_of(text)
    note = notes[step] if step < len(notes) else []
    return (f"Note: {'. '.join(w.text for w in note)}. " if note else "") + text


def rehearse(robots: Robots, brain, seed: int, steps: int, notes: list[list], starts: list[int], guide: tuple | None = None,
             share: float = 1.0, rng=None, program: bool = False, forgive: bool = False) -> list[dict]:
    """The robot tries alone, one attempt for each start. A moment is (picture as JPEG, text, state, output of the brain).

    `guide` is (teacher, its notes) for a robot that drives with other notes or with none: each moment then has, as a
    fifth part, the output of the teacher with its note for the same picture and state.

    With `program` the robots have `notes`, the brain gets the quiet text, and each moment has, as its last part, the
    command of the exact program that reads the note of the step (`practice.Attempt.look`).

    With `share` below 1 the driver is drawn again about each 7 s, as in `practice.collect`: the brain with the chance
    `share`, else the teacher of the guide, or the exact program when there is no guide. At 0.7 a piece of the teacher
    lasts about 10 s and a piece of the brain 22 s. A brain that stops at a step then gets past it, and each attempt has
    moments of the later steps. The touches of such an attempt are not the touches of the brain alone. An attempt has
    in `ours`, for each moment, if the brain drove.

    With `forgive` a press that does not count does not end the attempt: the robot stays at its step, and the attempt
    can give moments of the later steps. It still ends after a fall or a long time with no touch. The touches of such
    an attempt are not the touches of a test."""
    if share < 1 and (rng is None or not (guide or program)):
        raise ValueError(f"a share of {share} for the brain needs a guide or the exact program for the rest, and a generator")
    todo, running, kept, done = list(starts), [None] * robots.n, [[] for _ in range(robots.n)], []
    # The first driver of each robot is a draw too. Before 2026-12-23 the brain drove each first piece, also at share 0.
    ours, who = (rng.random(robots.n) < share if share < 1 else np.ones(robots.n, dtype=bool)), [[] for _ in range(robots.n)]
    new = lambda start: (None, dict(seed=seed, steps=steps, start=start, person="none", notes=[list(n) for n in notes], forgive=forgive))

    def take(i: int):
        running[i], kept[i], who[i] = (todo.pop(0) if todo else None), [], []
        return new(running[i]) if running[i] is not None else None

    answers = robots([take(i) for i in range(robots.n)])
    while any(r is not None for r in running):
        jobs, busy = [None] * robots.n, []
        for i, answer in enumerate(answers):
            if running[i] is None:
                continue
            if answer[1]:                # the attempt ended in the last move
                done.append(dict(start=running[i], reason=answer[1], touches=answer[2], moments=kept[i], ours=who[i], presses=answer[6]))
                jobs[i] = take(i)
            else:
                busy.append(i)
        looks = [(x[0], quiet(x[1]) if program else x[1], x[2]) for x in (answers[i][0] for i in busy)]
        advice = think(guide[0], [(x[0], noted(x[1], guide[1]), x[2]) for x in looks]) if guide and busy else [None] * len(busy)
        if share < 1:
            ours = np.where(rng.random(robots.n) < 0.03, rng.random(robots.n) < share, ours)
        for i, look, out, wish in zip(busy, looks, think(brain, looks) if busy else [], advice):
            kept[i].append((pack(look[0]), look[1], look[2], out, *(() if wish is None else (wish,)), *((answers[i][0][3],) if program else ())))
            who[i].append(bool(ours[i]))
            jobs[i] = (out if ours[i] else wish, None)   # with no output the exact program drives
        answers = robots(jobs)
    return sorted(done, key=lambda x: x["start"])


def step_of(text: str) -> int:
    """The step of a moment, from 0, as its text gives it."""
    found = re.search(r"Step (\d+)\.", text)
    if not found:
        raise ValueError(f"the text of a moment has no step: {text[:60]!r}")
    return int(found.group(1)) - 1


def available() -> float:
    """GiB of main memory that a program can still take."""
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    raise OSError("/proc/meminfo has no line MemAvailable")


def save(path: Path, data: bytes) -> None:
    """Write a whole file or nothing: a file that exists is complete."""
    part = path.with_name(path.name + ".part")
    part.write_bytes(data)
    part.replace(path)


def pictures(rows: list[tuple]):
    """All pictures of the moments as one tensor on the CPU. On the GPU decode_jpeg damages other memory (`practice.slopes`)."""
    import torch
    from torchvision.io import decode_jpeg
    decode = lambda x: decode_jpeg(torch.frombuffer(bytearray(x[0]), dtype=torch.uint8))
    need, free = 2 * decode(rows[0]).numel() * len(rows) / 2**30, available()   # the list and the stack live together
    if free - need < SPARE:
        raise MemoryError(f"{len(rows)} pictures need {need:.1f} GiB and {free:.1f} GiB of main memory is available; "
                          f"{SPARE} GiB must stay. Nothing is decoded. Use a larger --every or fewer moments.")
    return torch.stack(list(THREADS.map(decode, rows)))


class Tap:
    """Read, set, or add to the state of the last token after each layer. Read the input of the output matrix of each MLP.

    `put` and `add` have, for a layer, one row for each sample of the batch. `wide` names one layer whose inputs of the
    output matrix are kept for each token."""

    def __init__(self, brain):
        self.layers = brain.body.language_model.layers
        self.after, self.keys, self.put, self.add, self.wide, self.all = {}, {}, {}, {}, None, None

    def __enter__(self):
        self.hooks = []
        for n, layer in enumerate(self.layers):
            self.hooks.append(layer.register_forward_hook(partial(self._layer, n)))
            self.hooks.append(layer.mlp.down_proj.register_forward_pre_hook(partial(self._key, n)))
        return self

    def __exit__(self, *error):
        for hook in self.hooks:
            hook.remove()

    def _layer(self, n, module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if n in self.put or n in self.add:
            hidden = hidden.clone()
            if n in self.put:
                hidden[:, -1] = self.put[n].to(hidden.dtype)
            if n in self.add:
                hidden[:, -1] += self.add[n].to(hidden.dtype)
            self.after[n] = hidden[:, -1].float()
            return (hidden, *output[1:]) if isinstance(output, tuple) else hidden
        self.after[n] = hidden[:, -1].float()

    def _key(self, n, module, inputs):
        self.keys[n] = inputs[0][:, -1].float()
        if n == self.wide:
            self.all = inputs[0].float()


def run(brain, shots, rows: list[tuple], texts: list[str], put: dict | None = None, add: dict | None = None, read: bool = False):
    """The outputs of the brain for the moments `rows` with `texts`. `shots` has their pictures (`pictures`).

    `put` and `add`: for a layer, a tensor with one row for each moment, for the last token after this layer.
    Return the outputs. With `read`, return also the states after each layer and the keys of each layer, as tensors of
    moments x layers x width on the CPU."""
    import torch
    brain.eval()
    outs, after, keys = [], [], []
    with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16), Tap(brain) as tap:
        for i in range(0, len(rows), PART):
            part = slice(i, i + PART)
            tap.put = {n: v[part].cuda() for n, v in (put or {}).items()}
            tap.add = {n: v[part].cuda() for n, v in (add or {}).items()}
            states = torch.from_numpy(np.stack([x[2] for x in rows[part]])).cuda()
            outs.append(brain(shots[part].cuda(), texts[part], states).float().cpu())
            if read:
                after.append(torch.stack([tap.after[n] for n in range(len(tap.layers))], 1).half().cpu())
                keys.append(torch.stack([tap.keys[n] for n in range(len(tap.layers))], 1).half().cpu())
    return (torch.cat(outs), torch.cat(after), torch.cat(keys)) if read else torch.cat(outs)


def miss(out, teacher) -> float:
    """The loss of the training between some outputs and the labels that the outputs of the teacher give."""
    import torch
    from brain import loss
    goal = torch.from_numpy(np.stack([label(y) for y in teacher.numpy()]))
    return loss(out, goal).mean().item()


def detail(out, teacher) -> dict:
    """Where some outputs differ from the outputs of the teacher: each yes or no, the place, the heading, and the hand."""
    ours, goal = (np.stack([label(y) for y in x.float().numpy()]) for x in (out, teacher))
    found = {f"{name}_same": float((ours[:, k] == goal[:, k]).mean()) for name, k in (("move", 0), ("hand", 1), ("press", 9))}
    found.update({f"{name}_teacher": float(goal[:, k].mean()) for name, k in (("move", 0), ("hand", 1), ("press", 9))})
    found.update({f"{name}_ours": float(ours[:, k].mean()) for name, k in (("move", 0), ("hand", 1), ("press", 9))})
    used = goal[:, 1] > 0
    found.update(place=float(np.linalg.norm(ours[:, 2:4] - goal[:, 2:4], axis=1).mean()),
                 face=float(np.linalg.norm(ours[:, 4:6] - goal[:, 4:6], axis=1).mean()),
                 reach=float(np.linalg.norm(ours[used, 6:9] - goal[used, 6:9], axis=1).mean()) if used.any() else None)
    return found


def solve(keys, values, cov, strength: float):
    """The change of a weight matrix that maps each key to its value with the least squared error.

    `keys` is pairs x inputs, `values` is pairs x outputs. `cov` is the mean of k k^T over the keys of other inputs: the
    change stays small for them. With no `cov`, each direction counts the same. `strength` is the weight of this term.
    Return outputs x inputs."""
    import torch
    k, v = keys.double(), values.double()
    ours = k.T @ k / len(k)
    other = torch.eye(k.shape[1], dtype=k.dtype, device=k.device) * ours.diagonal().mean() if cov is None else cov.double()
    change = torch.linalg.solve(ours + strength * other, k.T @ v / len(k)).T.float()
    if not torch.isfinite(change).all():
        raise FloatingPointError(f"the change for strength {strength} from {len(k)} keys is not finite. Use a larger strength.")
    return change


def covariance(brain, shots, rows: list[tuple], layer: int) -> tuple:
    """The mean of k k^T for the input of the output matrix of the MLP of one layer, over some moments: first over each
    token, then over the last token only. The last token is where the brain reads its output."""
    import torch
    from brain import PICTURE, STATE
    brain.eval()
    total, count, last = None, 0, 0
    with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16), Tap(brain) as tap:
        tap.wide = layer
        for i in range(0, len(rows), PART):
            part = rows[i:i + PART]
            texts = [x[1] for x in part]
            brain(shots[i:i + PART].cuda(), texts, torch.from_numpy(np.stack([x[2] for x in part])).cuda())
            real = brain.words([PICTURE + t + STATE for t in texts], return_tensors="pt", padding=True)["attention_mask"].bool()
            k = tap.all[real.to(tap.all.device)].double()
            total, count = (k.T @ k if total is None else total + k.T @ k), count + len(k)
            last = last + tap.keys[layer].double().T @ tap.keys[layer].double()
    return total / count, last / len(rows)


@contextlib.contextmanager
def changed(brain, changes: dict):
    """The brain with a change added to the output matrix of the MLP of some layers. The weights come back at the end."""
    weights = {n: brain.body.language_model.layers[n].mlp.down_proj.weight for n in changes}
    old = {n: w.data.clone() for n, w in weights.items()}
    try:
        for n, w in weights.items():
            w.data += changes[n].to(w.device, w.dtype)
        yield brain
    finally:
        for n, w in weights.items():
            w.data.copy_(old[n])


def fit(brain, shots, rows: list[tuple], bare: list[str], goal, use, layers: list[int], strength: float, last: float,
        other_shots, other: list[tuple]) -> dict:
    """The changes of some layers, from the first layer to the last. Each layer fits what the layers before it leave.

    `goal` has the states of the noted run after each layer. `use` marks the moments that fit. `other` are moments that
    the change must keep: `strength` weighs their keys at each token, and `strength * last` their keys at the last token."""
    changes = {}
    for layer in sorted(layers):
        with changed(brain, changes):
            _, after, keys = run(brain, shots, rows, bare, read=True)
            wide, narrow = covariance(brain, other_shots, other, layer)
        gap = (goal[:, layer].float() - after[:, layer].float()).cuda()
        changes[layer] = solve(keys[:, layer].float().cuda()[use], gap[use], wide + last * narrow, strength).cpu()
    return changes


def split(attempts: list[dict], held: int, every: int) -> tuple[list, np.ndarray, np.ndarray]:
    """The moments of all attempts, each `every`-th. Return them, their steps, and the part of each moment.

    The last `held` attempts do not fit. The first half of them chooses between settings (`CHOOSE`), and the second half
    gives the number of the record (`REPORT`), so that no number of the record comes from the moments that chose it."""
    if not 2 <= held < len(attempts):
        raise ValueError(f"{held} attempts for the test of {len(attempts)}: it must be 2 or more and less than all")
    rows, parts = [], []
    for k, attempt in enumerate(attempts):
        some = attempt["moments"][::every]
        rows += some
        parts += [FIT if k < len(attempts) - held else CHOOSE if k < len(attempts) - held // 2 else REPORT] * len(some)
    return rows, np.array([step_of(x[1]) for x in rows]), np.array(parts)


def trace(brain, attempts: list[dict], held: int, every: int) -> dict:
    """Rung A. For each layer, the loss against the teacher of the quiet run on the test moments, with three changes of the
    last token after this layer: the state of the noted run; one vector for each step; a linear map of the key."""
    import torch
    rows, steps, parts = split(attempts, held, every)
    test, choose = parts == REPORT, torch.from_numpy(parts == CHOOSE).cuda()
    missing = sorted(set(steps[test]) - set(steps[parts == FIT]))
    if missing:
        raise ValueError(f"the steps {missing} are in the test moments and in no moment that fits. Use more attempts.")
    shots, noted, bare = pictures(rows), [x[1] for x in rows], [quiet(x[1]) for x in rows]
    out_n, after_n, _ = run(brain, shots, rows, noted, read=True)
    out_q, after_q, keys = run(brain, shots, rows, bare, read=True)
    there = torch.from_numpy(test)
    rows_t, shots_t, bare_t, goal = [r for r, t in zip(rows, test) if t], shots[there], [b for b, t in zip(bare, test) if t], out_n[there]
    again = partial(run, brain, shots_t, rows_t, bare_t)
    result = dict(moments=len(rows), test=int(test.sum()), quiet=miss(out_q[there], goal), noted=miss(out_n[there], goal),
                  by_step={int(s): miss(out_q[there & torch.from_numpy(steps == s)], out_n[there & torch.from_numpy(steps == s)])
                           for s in np.unique(steps[test])}, layers=[])
    for n in range(after_n.shape[1]):
        gap = (after_n[:, n].float() - after_q[:, n].float()).cuda()
        k = keys[:, n].float().cuda()
        fit = torch.from_numpy(parts == FIT).cuda()
        vectors = {int(s): gap[fit & torch.from_numpy(steps == s).cuda()].mean(0) for s in np.unique(steps)}
        one = torch.stack([vectors[int(s)] for s in steps[test]])
        maps = {c: solve(k[fit], gap[fit], None, c).T for c in STRENGTHS}
        errors = {c: ((k[choose] @ m - gap[choose]).norm() / gap[choose].norm()).item() for c, m in maps.items()}
        best = min(errors, key=errors.get)
        result["layers"].append(dict(
            layer=n, size=gap.norm(dim=1).mean().item(),
            patch=miss(again(put={n: after_n[there][:, n].float()}), goal),
            vector=miss(again(add={n: one.cpu()}), goal),
            map=miss(again(add={n: (k[there.cuda()] @ maps[best]).cpu()}), goal), strength=best, map_error=errors[best]))
        print(json.dumps(result["layers"][-1]), flush=True)
    return result


def alone_many(robots: Robots, brain, seed: int, steps: int, notes: list[list], tests: int = 3, first: int = 10**6) -> dict:
    """Attempts alone from other starts, 12 for each test. With empty notes the input is quiet."""
    a = SimpleNamespace(seed=seed, steps=steps, alone=min(12, robots.n))
    rows = [alone(robots, brain, a, notes, first + 100 * k) for k in range(tests)]
    return dict(done=sum(r["done"] for r in rows), of=sum(r["of"] for r in rows),
                touches=[t for r in rows for t in r["touches"]], reasons=[x for r in rows for x in r["reasons"]],
                presses=[p for r in rows for p in r["presses"]])


def refit(a, brain, robots: Robots, notes: list[list], pool: tuple, setting: tuple, other: tuple, opens, keeps, speech,
          base: dict, result: Path) -> None:
    """Rung B with the student in control. Each round solves the change from the pool, lets the robot drive alone with the
    change and the quiet input, and adds its moments to the pool with the states of the teacher for them.

    A robot that drives with a small error comes to places that the rehearsal of the teacher does not have. There the
    change has no key. The teacher still has an answer for these places, because it reads the note. No human time is used."""
    import torch
    shots, rows, goal = pool
    rows, bare = [(*r[:3], None) for r in rows], [quiet(r[1]) for r in rows]
    quiet_notes, rounds = [[] for _ in range(a.steps + 1)], []
    for number in range(a.rounds + 1):
        began = time.time()
        changes = fit(brain, shots, rows, bare, goal, torch.ones(len(rows), dtype=torch.bool).cuda(), *setting, *other)
        row = dict(round=number, pool=len(rows), size=[round(c.norm().item(), 1) for c in changes.values()], fit_seconds=round(time.time() - began, 1))
        last = number == a.rounds
        with changed(brain, changes):
            began = time.time()
            row.update(opens(), other=keeps())
            tries = rehearse(robots, brain, a.seed, a.steps, quiet_notes, list(range(10**4 * (number + 1), 10**4 * (number + 1) + a.tries)))
            row.update(done=sum(x["reason"] == "done" for x in tries), of=len(tries), touches=[x["touches"] for x in tries],
                       reasons=[x["reason"][:40] for x in tries], drive_seconds=round(time.time() - began, 1))
            if last and a.final:
                row["quiet"] = alone_many(robots, brain, a.seed, a.steps, quiet_notes, first=a.first)
                row["speech"] = speech()
        moments = [m for x in tries for m in x["moments"][::a.every]]
        if moments:                      # the teacher has the unchanged weights and reads the note
            began = time.time()
            new, texts = pictures(moments), [noted(m[1], notes) for m in moments]
            wish, after, _ = run(brain, new, moments, texts, read=True)
            ours = torch.from_numpy(np.stack([m[3] for m in moments]))
            row.update(moments=len(moments), drive=miss(ours, wish), detail=detail(ours, wish), teacher_seconds=round(time.time() - began, 1))
            if not last:
                shots, goal = torch.cat([shots, new]), torch.cat([goal, after])
                rows, bare = rows + [(*m[:3], None) for m in moments], bare + [m[1] for m in moments]
        rounds.append(row)
        print(json.dumps({k: v for k, v in row.items() if k not in ("quiet", "detail")})[:500], flush=True)
        print(f"   {json.dumps(row.get('detail'))[:400]}", flush=True)
        save(result, json.dumps(dict(base=base, setting=setting, rounds=rounds)).encode())


def load(a):
    import torch
    from brain import Brain
    free, total = (x / 2**30 for x in torch.cuda.mem_get_info())
    if free < a.memory + 3:              # the robot workers and the context of the GPU are outside the cap
        raise SystemExit(f"only {free:.1f} GiB of GPU memory is free; this work needs {a.memory + 3}. Nothing ran.")
    torch.cuda.set_per_process_memory_fraction(a.memory / total)
    brain = Brain(a.model).cuda()
    brain.load_state_dict(torch.load(a.load, weights_only=True, map_location="cpu"))
    return brain


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("rehearse", "trace", "scan", "edit", "refit"))
    p.add_argument("--sonic", type=Path)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--load", type=Path, required=True, help="the weights of the practice")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True, help="the room and its routine")
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--attempts", type=int, default=24, help="rehearse: attempts alone with the notes")
    p.add_argument("--held", type=int, default=8, help="the last attempts test what the others fit")
    p.add_argument("--every", type=int, default=3, help="use each n-th moment of an attempt")
    p.add_argument("--layers", type=int, nargs="+", default=list(range(10, 24)), help="scan, edit: the layers whose MLP changes, one at a time")
    p.add_argument("--strengths", type=float, nargs="+", default=[0.1, 1.0, 10.0], help="scan, edit: weights of the term that keeps other inputs")
    p.add_argument("--lasts", type=float, nargs="+", default=[0.0], help="scan, edit: more weight for the last token of other inputs")
    p.add_argument("--together", action="store_true", help="scan, edit: change all layers of --layers in one setting")
    p.add_argument("--tag", default="", help="scan, edit: a name part for the record of this run")
    p.add_argument("--other", type=int, default=1200, help="scan, edit: moments of the practice in other rooms; half fit, half test")
    p.add_argument("--stride", type=int, default=8, help="scan, edit: keep each n-th moment of the practice, for more rooms and steps")
    p.add_argument("--first", type=int, default=10**6, help="edit: the first start of the attempts alone. A record uses another value than the choice")
    p.add_argument("--rounds", type=int, default=4, help="refit: times that the robot drives with the change and the change is solved again")
    p.add_argument("--tries", type=int, default=12, help="refit: attempts of the robot in one round")
    p.add_argument("--final", action="store_true", help="refit: test the last change with 36 attempts alone and the speech check")
    p.add_argument("--scenes", type=int, default=700, help="edit: the first of the 36 scenes of the speech check")
    p.add_argument("--memory", type=float, default=12.0, help="GiB of GPU memory that the brain may use")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--robots", type=int, default=6, help="for each worker")
    a = p.parse_args()
    if a.stage != "trace" and not a.sonic:
        raise SystemExit(f"the stage {a.stage} needs --sonic")
    if not a.load.is_file():
        raise SystemExit(f"no weights at {a.load}")
    bad = [name for name, ok in (("--every", a.every >= 1), ("--held", a.held >= 2), ("--other", a.other >= 2), ("--stride", a.stride >= 1),
                                 ("--attempts", a.attempts > a.held), ("--strengths", min(a.strengths) > 0), ("--lasts", min(a.lasts) >= 0),
                                 ("--layers", min(a.layers) >= 0)) if not ok]
    if bad:
        raise SystemExit(f"bad value of {', '.join(bad)}. Nothing ran.")
    data = a.out / f"rehearsal_{a.seed}_{a.steps}.pkl"
    result = data if a.stage == "rehearse" else a.out / f"{a.stage}_{a.seed}_{a.steps}{a.tag}.json"
    if a.stage != "rehearse" and not data.is_file():
        raise SystemExit(f"no rehearsal at {data}. Run the stage rehearse first.")
    if result.is_file():
        raise SystemExit(f"{result} exists. Use another --tag or --out. Nothing ran.")
    a.out.mkdir(parents=True, exist_ok=True)
    brain, start = load(a), time.time()
    if max(a.layers) >= len(brain.body.language_model.layers):
        raise SystemExit(f"the brain has {len(brain.body.language_model.layers)} layers; --layers has {max(a.layers)}. Nothing ran.")
    if a.stage == "rehearse":
        notes = exact_notes(World(a.sonic, a.seed, a.steps), np.random.default_rng([a.seed, 2]))
        robots = Robots(a.sonic, a.workers, a.robots)
        attempts = rehearse(robots, brain, a.seed, a.steps, notes, list(range(a.attempts)))
        robots.close()
        whole = sum(x["reason"] == "done" for x in attempts)
        save(data, pickle.dumps(dict(seed=a.seed, steps=a.steps, notes=notes, attempts=attempts, seconds=round(time.time() - start))))
        print(f"{whole} of {len(attempts)} whole routines with notes, {sum(len(x['moments']) for x in attempts)} moments, "
              f"{time.time() - start:.0f} s; {data}")
        return
    kept = pickle.loads(data.read_bytes())
    if a.stage == "trace":
        found = trace(brain, kept["attempts"], a.held, a.every)
        save(result, json.dumps(found).encode())
        print(f"quiet {found['quiet']:.3f}, noted {found['noted']:.3f}, {found['test']} test moments, {time.time() - start:.0f} s")
        return
    import torch
    from brain import loss
    rows, steps, parts = split(kept["attempts"], a.held, a.every)
    shots, bare = pictures(rows), [quiet(x[1]) for x in rows]
    began = time.time()
    out_n, after_n, _ = run(brain, shots, rows, [x[1] for x in rows], read=True)
    teacher_seconds = time.time() - began
    out_q = run(brain, shots, rows, bare)
    use, choose, there = (torch.from_numpy(parts == part) for part in (FIT, CHOOSE, REPORT))
    held = {name: (shots[mark], [r for r, m in zip(rows, mark.tolist()) if m], [b for b, m in zip(bare, mark.tolist()) if m], out_n[mark])
            for name, mark in (("open", choose), ("report", there))}
    # Moments of the practice in other rooms. One store gives the keys that the change must keep, and the other store
    # tests what the change keeps. The two stores have rooms of their own, and the name has the weights that drove.
    stores = {name: a.out / f"other_{a.load.stem}_{a.seed}_{a.other}_{a.stride}_{name}.pkl" for name in ("fit", "check")}
    robots = Robots(a.sonic, a.workers, a.robots) if a.stage in ("edit", "refit") or not all(s.is_file() for s in stores.values()) else None
    for k, (name, store) in enumerate(stores.items()):
        if not store.is_file():
            began, seeds = time.time(), iter(range(2 * 10**8 + 5 * 10**7 * k + 1000 * a.seed, 3 * 10**8))
            some = collect(robots, brain, a.other // 2 * a.stride, 0.7, np.random.default_rng([a.seed, 3, k]), seeds)[::a.stride]
            save(store, pickle.dumps(dict(moments=some, seconds=round(time.time() - began))))
    other = {name: pickle.loads(store.read_bytes()) for name, store in stores.items()}
    fit_rows, check_rows = other["fit"]["moments"], other["check"]["moments"]
    fit_shots, check_shots, check_goal = pictures(fit_rows), pictures(check_rows), torch.from_numpy(np.stack([x[3] for x in check_rows]))
    keeps = lambda: loss(run(brain, check_shots, check_rows, [x[1] for x in check_rows]), check_goal).mean().item()
    opens = lambda: {name: miss(run(brain, *h[:3]), h[3]) for name, h in held.items()}
    base = dict(open=miss(out_q[choose], out_n[choose]), report=miss(out_q[there], out_n[there]), other=keeps(), moments=len(rows),
                fits=int(use.sum()), chooses=int(choose.sum()), reports=int(there.sum()), others=len(fit_rows), checks=len(check_rows),
                rehearse_seconds=kept.get("seconds"), teacher_seconds=round(teacher_seconds, 1), other_seconds=other["fit"]["seconds"])
    print(json.dumps(base), flush=True)
    sets = [sorted(a.layers)] if a.together else [[n] for n in a.layers]
    settings = [(layers, strength, last) for layers in sets for strength in a.strengths for last in a.lasts]
    quiet_notes, results = [[] for _ in range(a.steps + 1)], []
    speech = lambda: summary(check(robots, brain, 36, False, first=a.scenes), False)
    if a.stage == "edit":
        # The speech check runs two times with no change: the distance of the two is the noise of this measure.
        base.update(with_notes=alone_many(robots, brain, a.seed, a.steps, kept["notes"], first=a.first),
                    quiet=alone_many(robots, brain, a.seed, a.steps, quiet_notes, first=a.first), speech=speech(), speech_again=speech())
        print(f"before: with notes {base['with_notes']['done']} of {base['with_notes']['of']}, quiet {base['quiet']['done']} of "
              f"{base['quiet']['of']};{base['speech'][:60]};{base['speech_again'][:60]}", flush=True)
        save(result, json.dumps(dict(base=base, rows=results)).encode())
    if a.stage == "refit":
        if len(settings) != 1:
            raise SystemExit(f"refit takes one setting and got {len(settings)}. Use --together or one layer, one strength, one last.")
        refit(a, brain, robots, kept["notes"], (shots[use], [r for r, m in zip(rows, use.tolist()) if m], after_n[use]),
              settings[0], (fit_shots, fit_rows), opens, keeps, speech, base, result)
        robots.close()
        return
    for layers, strength, last in settings:
        began = time.time()
        changes = fit(brain, shots, rows, bare, after_n, use.cuda(), layers, strength, last, fit_shots, fit_rows)
        row = dict(layers=layers, strength=strength, last=last, size=[round(c.norm().item(), 1) for c in changes.values()],
                   fit_seconds=round(time.time() - began, 1))
        with changed(brain, changes):
            row.update(opens(), other=keeps())
            if a.stage == "edit":
                row["quiet"] = alone_many(robots, brain, a.seed, a.steps, quiet_notes, first=a.first)
                row["speech"] = speech()
        results.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "quiet"})[:300], flush=True)
        if a.stage == "edit":
            print(f"   quiet alone {row['quiet']['done']} of {row['quiet']['of']}, touches {row['quiet']['touches']}", flush=True)
        save(result, json.dumps(dict(base=base, rows=results)).encode())
    if robots:
        robots.close()


if __name__ == "__main__":
    main()
