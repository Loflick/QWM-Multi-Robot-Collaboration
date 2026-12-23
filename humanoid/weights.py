"""From memory to weights (`WEIGHTS.md`), rungs A and B.

  rehearse  The robot does its routine alone with its notes. The record keeps each moment.
  trace     Where does the note act? For each layer: patching, one vector for each step, and a linear map (rung A).
  scan      Write the linear map into one weight matrix. The loss of the open loop for each layer and strength (rung B).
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

STRENGTHS = (0.01, 0.1, 1.0, 10.0)       # of the term that keeps the change small, as a share of the size of the keys


def noted(text: str, notes: list[list]) -> str:
    """The quiet text of a moment with the note of its step before it, as `practice.Attempt.text` writes it."""
    step = step_of(text)
    note = notes[step] if step < len(notes) else []
    return (f"Note: {'. '.join(w.text for w in note)}. " if note else "") + text


def rehearse(robots: Robots, brain, seed: int, steps: int, notes: list[list], starts: list[int], guide: tuple | None = None) -> list[dict]:
    """The robot tries alone, one attempt for each start. A moment is (picture as JPEG, text, state, output of the brain).

    `guide` is (teacher, its notes) for a robot that drives with other notes or with none: each moment then has, as a
    fifth part, the output of the teacher with its note for the same picture and state."""
    todo, running, kept, done = list(starts), [None] * robots.n, [[] for _ in range(robots.n)], []
    new = lambda start: (None, dict(seed=seed, steps=steps, start=start, person="none", notes=[list(n) for n in notes]))

    def take(i: int):
        running[i], kept[i] = (todo.pop(0) if todo else None), []
        return new(running[i]) if running[i] is not None else None

    answers = robots([take(i) for i in range(robots.n)])
    while any(r is not None for r in running):
        jobs, busy = [None] * robots.n, []
        for i, answer in enumerate(answers):
            if running[i] is None:
                continue
            if answer[1]:                # the attempt ended in the last move
                done.append(dict(start=running[i], reason=answer[1], touches=answer[2], moments=kept[i]))
                jobs[i] = take(i)
            else:
                busy.append(i)
        looks = [answers[i][0][:3] for i in busy]
        advice = think(guide[0], [(x[0], noted(x[1], guide[1]), x[2]) for x in looks]) if guide and busy else [None] * len(busy)
        for i, look, out, wish in zip(busy, looks, think(brain, looks) if busy else [], advice):
            kept[i].append((pack(look[0]), look[1], look[2], out) if wish is None else (pack(look[0]), look[1], look[2], out, wish))
            jobs[i] = (out, None)
        answers = robots(jobs)
    return sorted(done, key=lambda x: x["start"])


def step_of(text: str) -> int:
    """The step of a moment, from 0, as its text gives it."""
    found = re.search(r"Step (\d+)\.", text)
    if not found:
        raise ValueError(f"the text of a moment has no step: {text[:60]!r}")
    return int(found.group(1)) - 1


def pictures(rows: list[tuple]):
    """All pictures of the moments as one tensor on the CPU. On the GPU decode_jpeg damages other memory (`practice.slopes`)."""
    import torch
    from torchvision.io import decode_jpeg
    return torch.stack(list(THREADS.map(lambda x: decode_jpeg(torch.frombuffer(bytearray(x[0]), dtype=torch.uint8)), rows)))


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


def solve(keys, values, cov, strength: float):
    """The change of a weight matrix that maps each key to its value with the least squared error.

    `keys` is pairs x inputs, `values` is pairs x outputs. `cov` is the mean of k k^T over the keys of other inputs: the
    change stays small for them. With no `cov`, each direction counts the same. `strength` is the weight of this term.
    Return outputs x inputs."""
    import torch
    k, v = keys.double(), values.double()
    ours = k.T @ k / len(k)
    other = torch.eye(k.shape[1], dtype=k.dtype, device=k.device) * ours.diagonal().mean() if cov is None else cov.double()
    return torch.linalg.solve(ours + strength * other, k.T @ v / len(k)).T.float()


def covariance(brain, shots, rows: list[tuple], layer: int):
    """The mean of k k^T over each token of some moments, for the input of the output matrix of the MLP of one layer."""
    import torch
    from brain import PICTURE, STATE
    brain.eval()
    total, count = None, 0
    with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16), Tap(brain) as tap:
        tap.wide = layer
        for i in range(0, len(rows), PART):
            part = rows[i:i + PART]
            texts = [x[1] for x in part]
            brain(shots[i:i + PART].cuda(), texts, torch.from_numpy(np.stack([x[2] for x in part])).cuda())
            real = brain.words([PICTURE + t + STATE for t in texts], return_tensors="pt", padding=True)["attention_mask"].bool()
            k = tap.all[real.to(tap.all.device)].double()
            total, count = (k.T @ k if total is None else total + k.T @ k), count + len(k)
    return total / count


@contextlib.contextmanager
def changed(brain, layer: int, change):
    """The brain with `change` added to the output matrix of the MLP of one layer. The weights come back at the end."""
    weight = brain.body.language_model.layers[layer].mlp.down_proj.weight
    old = weight.data.clone()
    weight.data += change.to(weight.device, weight.dtype)
    try:
        yield brain
    finally:
        weight.data.copy_(old)


def split(attempts: list[dict], held: int, every: int) -> tuple[list, np.ndarray, np.ndarray]:
    """The moments of all attempts, each `every`-th. Return them, their steps, and a mark for the moments of the last
    `held` attempts: these test what the others fit."""
    if not 0 < held < len(attempts):
        raise ValueError(f"{held} attempts for the test of {len(attempts)}: it must be more than 0 and less than all")
    rows, test = [], []
    for k, attempt in enumerate(attempts):
        part = attempt["moments"][::every]
        rows += part
        test += [k >= len(attempts) - held] * len(part)
    return rows, np.array([step_of(x[1]) for x in rows]), np.array(test)


def trace(brain, attempts: list[dict], held: int, every: int) -> dict:
    """Rung A. For each layer, the loss against the teacher of the quiet run on the test moments, with three changes of the
    last token after this layer: the state of the noted run; one vector for each step; a linear map of the key."""
    import torch
    rows, steps, test = split(attempts, held, every)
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
        fit = ~there.cuda()
        vectors = {int(s): gap[fit & torch.from_numpy(steps == s).cuda()].mean(0) for s in np.unique(steps)}
        one = torch.stack([vectors[int(s)] for s in steps[test]])
        maps = {c: (k[there.cuda()] @ solve(k[fit], gap[fit], None, c).T) for c in STRENGTHS}
        errors = {c: ((m - gap[there.cuda()]).norm() / gap[there.cuda()].norm()).item() for c, m in maps.items()}
        best = min(errors, key=errors.get)
        result["layers"].append(dict(
            layer=n, size=gap.norm(dim=1).mean().item(),
            patch=miss(again(put={n: after_n[there][:, n].float()}), goal),
            vector=miss(again(add={n: one.cpu()}), goal),
            map=miss(again(add={n: maps[best].cpu()}), goal), strength=best, map_error=errors[best]))
        print(json.dumps(result["layers"][-1]), flush=True)
    return result


def alone_many(robots: Robots, brain, seed: int, steps: int, notes: list[list], tests: int = 3) -> dict:
    """Attempts alone from other starts, 12 for each test. With empty notes the input is quiet."""
    a = SimpleNamespace(seed=seed, steps=steps, alone=min(12, robots.n))
    rows = [alone(robots, brain, a, notes, 10**6 + 100 * k) for k in range(tests)]
    return dict(done=sum(r["done"] for r in rows), of=sum(r["of"] for r in rows),
                touches=[t for r in rows for t in r["touches"]], reasons=[x for r in rows for x in r["reasons"]])


def load(a):
    import torch
    from brain import Brain
    free, total = (x / 2**30 for x in torch.cuda.mem_get_info())
    if free < a.memory:
        raise SystemExit(f"only {free:.1f} GiB of GPU memory is free; this work needs {a.memory}. Nothing ran.")
    torch.cuda.set_per_process_memory_fraction(a.memory / total)
    brain = Brain(a.model).cuda()
    brain.load_state_dict(torch.load(a.load, weights_only=True, map_location="cpu"))
    return brain


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("rehearse", "trace", "scan", "edit"))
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
    p.add_argument("--other", type=int, default=600, help="edit: moments of the practice for the term that keeps other inputs")
    p.add_argument("--memory", type=float, default=12.0, help="GiB of GPU memory that the brain may use")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--robots", type=int, default=6, help="for each worker")
    a = p.parse_args()
    if a.stage != "trace" and not a.sonic:
        raise SystemExit(f"the stage {a.stage} needs --sonic")
    if not a.load.is_file():
        raise SystemExit(f"no weights at {a.load}")
    data = a.out / f"rehearsal_{a.seed}_{a.steps}.pkl"
    if a.stage != "rehearse" and not data.is_file():
        raise SystemExit(f"no rehearsal at {data}. Run the stage rehearse first.")
    a.out.mkdir(parents=True, exist_ok=True)
    brain, start = load(a), time.time()
    if a.stage == "rehearse":
        notes = exact_notes(World(a.sonic, a.seed, a.steps), np.random.default_rng([a.seed, 2]))
        robots = Robots(a.sonic, a.workers, a.robots)
        attempts = rehearse(robots, brain, a.seed, a.steps, notes, list(range(a.attempts)))
        robots.close()
        data.write_bytes(pickle.dumps(dict(seed=a.seed, steps=a.steps, notes=notes, attempts=attempts)))
        print(f"{sum(x['reason'] == 'done' for x in attempts)} of {len(attempts)} whole routines with notes, "
              f"{sum(len(x['moments']) for x in attempts)} moments, {time.time() - start:.0f} s; {data}")
        return
    kept = pickle.loads(data.read_bytes())
    if a.stage == "trace":
        result = trace(brain, kept["attempts"], a.held, a.every)
        (a.out / f"trace_{a.seed}_{a.steps}.json").write_text(json.dumps(result))
        print(f"quiet {result['quiet']:.3f}, noted {result['noted']:.3f}, {result['test']} test moments, {time.time() - start:.0f} s")
        return
    import torch
    rows, steps, test = split(kept["attempts"], a.held, a.every)
    shots, bare = pictures(rows), [quiet(x[1]) for x in rows]
    out_n, after_n, _ = run(brain, shots, rows, [x[1] for x in rows], read=True)
    out_q, after_q, keys = run(brain, shots, rows, bare, read=True)
    there = torch.from_numpy(test)
    rows_t, bare_t = [r for r, t in zip(rows, test) if t], [b for b, t in zip(bare, test) if t]
    robots, rng = Robots(a.sonic, a.workers, a.robots), np.random.default_rng([a.seed, 3])
    store = a.out / f"other_{a.seed}.pkl"
    if not store.is_file():              # moments of the practice in other rooms: what the change must keep
        store.write_bytes(pickle.dumps(collect(robots, brain, a.other, 0.7, rng, iter(range(2 * 10**8 + 1000 * a.seed, 3 * 10**8)))))
    other = pickle.loads(store.read_bytes())
    other_shots, other_goal = pictures(other), torch.from_numpy(np.stack([x[3] for x in other]))
    from brain import loss
    keeps = lambda: loss(run(brain, other_shots, other, [x[1] for x in other]), other_goal).mean().item()
    base = dict(open=miss(out_q[there], out_n[there]), other=keeps())
    print(json.dumps(dict(base, moments=len(rows), test=int(test.sum()), others=len(other))), flush=True)

    def change_of(layer: int, strength: float):
        gap = (after_n[:, layer].float() - after_q[:, layer].float()).cuda()
        k = keys[:, layer].float().cuda()
        if layer not in covs:
            covs[layer] = covariance(brain, other_shots, other, layer).cuda()
        return solve(k[~there.cuda()], gap[~there.cuda()], covs[layer], strength)

    covs, results = {}, []
    if a.stage == "scan":
        for layer in a.layers:
            for strength in a.strengths:
                change = change_of(layer, strength)
                with changed(brain, layer, change):
                    results.append(dict(layer=layer, strength=strength, size=change.norm().item(),
                                        open=miss(run(brain, shots[there], rows_t, bare_t), out_n[there]), other=keeps()))
                print(json.dumps(results[-1]), flush=True)
        (a.out / f"scan_{a.seed}_{a.steps}.json").write_text(json.dumps(dict(base=base, rows=results)))
        robots.close()
        return
    quiet_notes = [[] for _ in range(a.steps + 1)]
    base["with_notes"] = alone_many(robots, brain, a.seed, a.steps, kept["notes"])
    base["quiet"] = alone_many(robots, brain, a.seed, a.steps, quiet_notes, 1)
    base["speech"] = summary(check(robots, brain, 36, False, first=700), False)
    print(f"before: with notes {base['with_notes']['done']} of {base['with_notes']['of']}, quiet {base['quiet']['done']} of "
          f"{base['quiet']['of']};{base['speech'][:60]}", flush=True)
    for layer in a.layers:
        for strength in a.strengths:
            began = time.time()
            change = change_of(layer, strength)
            row = dict(layer=layer, strength=strength, size=change.norm().item(), solve_seconds=round(time.time() - began, 1))
            with changed(brain, layer, change):
                row["open"], row["other"] = miss(run(brain, shots[there], rows_t, bare_t), out_n[there]), keeps()
                row["quiet"] = alone_many(robots, brain, a.seed, a.steps, quiet_notes)
                row["speech"] = summary(check(robots, brain, 36, False, first=700), False)
            results.append(row)
            print(f"layer {layer}, strength {strength}: open {row['open']:.3f}, other {row['other']:.3f}, quiet alone "
                  f"{row['quiet']['done']} of {row['quiet']['of']}, touches {row['quiet']['touches']};{row['speech'][:60]}", flush=True)
            (a.out / f"edit_{a.seed}_{a.steps}.json").write_text(json.dumps(dict(base=base, rows=results)))
    robots.close()


if __name__ == "__main__":
    main()
