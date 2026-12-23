"""Where a trained student stops (`WEIGHTS.md` 6.4): its outputs against the teacher and against the exact program.

The teacher is the practised brain with the note in its input. The student is the brain of `consolidate.py --save` with the
quiet input. The check has two parts, and it changes no weight.

  1. On the moments of the last 8 attempts of the rehearsal, in which the teacher drives.
  2. On attempts that the student drives alone. The exact program that reads the note gives a third output for each moment.
     It tells a student that leaves the teacher from a teacher that is wrong on the states of the student.

`--raise` adds a number to the press output of the student in part 2, one run of attempts for each number. A student that
makes more touches with a raised output knows the moment of the press and is not sure of it.

Usage: stall.py --sonic <folder> --model <folder> --load <weights of the teacher> --weights <weights of the student>
                --data <rehearsal of weights.py> --out <result file>
"""
import argparse
import copy
import json
import pickle
from pathlib import Path

import numpy as np

from consolidate import Named
from lessons import label, quiet
from practice import Robots
from weights import SPARE, available, detail, miss, pictures, rehearse, run
from words import SURE

MEMORY = 12                              # GiB of GPU memory for the two brains


def press(ours, wish) -> dict:
    """The press output of the student where the teacher presses and where it does not: quantiles and shares."""
    ours, wish = ours.float().numpy(), wish.float().numpy()
    yes = (wish[:, 9] > SURE) & (wish[:, 1] > 0)
    cuts = lambda x: [round(float(v), 2) for v in np.quantile(x, [0.1, 0.25, 0.5, 0.75, 0.9])] if len(x) else None
    share = lambda x, bar: round(float((x > bar).mean()), 3) if len(x) else None
    return dict(moments=len(ours), teacher_presses=int(yes.sum()),
                student_where_teacher_presses=cuts(ours[yes, 9]), above_bar=share(ours[yes, 9], SURE), above_zero=share(ours[yes, 9], 0),
                student_elsewhere=cuts(ours[~yes, 9]), elsewhere_above_bar=share(ours[~yes, 9], SURE),
                teacher_where_it_presses=cuts(wish[yes, 9]), teacher_elsewhere=cuts(wish[~yes, 9]))


def as_output(labels: np.ndarray):
    """Labels of the exact program as outputs that `lessons.label` turns back into the same labels."""
    import torch
    out = labels.astype(np.float32).copy()
    out[:, [0, 1, 9]] = out[:, [0, 1, 9]] * 20 - 10
    return torch.from_numpy(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("sonic", "model", "load", "weights", "data", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--attempts", type=int, default=12, help="attempts of the student for each number of --raise")
    p.add_argument("--raise", dest="lift", type=float, nargs="+", default=[0.0], help="numbers to add to the press output")
    p.add_argument("--first", type=int, default=5 * 10**5, help="first start of the attempts")
    p.add_argument("--key", default="", help="the name of the routine, as in consolidate.py --key, for a student of such a run")
    p.add_argument("--share", type=float, default=1.0, help="chance that the student drives a piece of an attempt; at 0 the "
                   "teacher drives, and the teacher against the program is then the reference on the states of the teacher")
    a = p.parse_args()
    if a.attempts < 1 or not 0 <= a.share <= 1:
        raise SystemExit(f"--attempts is {a.attempts} and --share is {a.share}: at least 1 attempt, and a share from 0 to 1")
    if a.out.exists():
        raise SystemExit(f"{a.out} exists. Use another --out. Nothing ran.")
    if available() < SPARE + 4:
        raise SystemExit(f"{available():.0f} GiB of main memory is available; this check needs {SPARE + 4}. Nothing ran.")
    import torch
    from brain import Brain
    free, total = (x / 2**30 for x in torch.cuda.mem_get_info())
    if free < MEMORY + 3:
        raise SystemExit(f"only {free:.1f} GiB of GPU memory is free; this check needs {MEMORY + 3}. Nothing ran.")
    torch.cuda.set_per_process_memory_fraction(MEMORY / total)
    teacher = Brain(a.model).cuda()
    teacher.load_state_dict(torch.load(a.load, weights_only=True, map_location="cpu"))
    teacher.eval().requires_grad_(False)
    student = copy.deepcopy(teacher)
    found = student.load_state_dict(torch.load(a.weights, weights_only=True, map_location="cpu"), strict=False)
    if found.unexpected_keys or not all(k.startswith("body.visual") for k in found.missing_keys):
        raise SystemExit(f"{a.weights} does not fit the brain: {found.unexpected_keys[:3]} {found.missing_keys[:3]}. Nothing ran.")
    kept = pickle.loads(a.data.read_bytes())
    seed, steps, notes = kept["seed"], kept["steps"], kept["notes"]
    short = lambda d: {k: round(v, 3) if isinstance(v, float) else v for k, v in d.items()}
    result = dict(weights=a.weights.name, seed=seed, steps=steps, share=a.share, runs=[])

    rows = [m for x in kept["attempts"][-8:] for m in x["moments"][::3]]
    shots, wish = pictures(rows), torch.from_numpy(np.stack([m[3] for m in rows]))
    key = a.key.strip() + " " if a.key.strip() else ""
    ours, with_note = run(student, shots, rows, [key + quiet(m[1]) for m in rows]), run(student, shots, rows, [m[1] for m in rows])
    result["teacher_states"] = dict(loss=round(miss(ours, wish), 3), **short(detail(ours, wish)), press=press(ours, wish),
                                    student_with_note=dict(loss=round(miss(with_note, wish), 3), **short(detail(with_note, wish))))
    print(json.dumps(result["teacher_states"]), flush=True)
    del shots

    robots, lift = Robots(a.sonic, 2, 6), [0.0]
    student.register_forward_hook(lambda module, args, out: torch.cat([out[:, :9], out[:, 9:10] + lift[0], out[:, 10:]], 1))
    for k, value in enumerate(a.lift):
        lift[0] = value
        tries = rehearse(robots, Named(student, key) if key else student, seed, steps, notes, list(range(a.first + 100 * k, a.first + 100 * k + a.attempts)),
                         (teacher, notes), a.share, np.random.default_rng([seed, 7, k]), program=True)
        moments = [m for t in tries for m in t["moments"]]
        ours, wish = (torch.from_numpy(np.stack([m[i] for m in moments])) for i in (3, 4))
        exact = as_output(np.stack([m[5] for m in moments]))
        ends = []
        for t in tries:                  # the last 6 seconds of an attempt: who wants the press there
            o, w = (torch.from_numpy(np.stack([m[i] for m in t["moments"][-30:]])) for i in (3, 4))
            e = as_output(np.stack([m[5] for m in t["moments"][-30:]]))
            middle = lambda x: [round(float(v), 2) for v in np.median(np.stack([label(y) for y in x.float().numpy()]), 0)]
            ends.append(dict(student=middle(o), teacher=middle(w), program=middle(e), start=t["start"], touches=t["touches"], reason=t["reason"][:60], text=t["moments"][-1][1][:60],
                             press_teacher=round(float(np.median(w[:, 9].float().numpy())), 2), press_student=round(float(np.median(o[:, 9].float().numpy())), 2),
                             press_program=round(float((e[:, 9] > 0).float().mean()), 2), reach=detail(o, w)["reach"]))
        row = dict(lift=lift[0], done=sum(t["reason"] == "done" for t in tries), of=len(tries), touches=[t["touches"] for t in tries],
                   student_against_teacher=short(detail(ours, wish)), press=press(ours, wish),
                   student_against_program=short(detail(ours, exact)), teacher_against_program=short(detail(wish, exact)), ends=ends)
        result["runs"].append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "ends"}), flush=True)
    robots.close()
    a.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
