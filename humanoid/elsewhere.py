"""What the student does in other rooms (`WEIGHTS.md` 6.4): attempts alone with the quiet input and with the notes of the room.

The student learns the routine of one room with the quiet input. This check asks two questions for each other room:

  1. With the quiet input: does the student stay as still as the unchanged brain, or does it now play something?
  2. With the exact notes of the room: can the student still read a note there?

Without --weights the check tests the unchanged brain. That run is the reference. The check changes no weight.

Two options change the test and not the brain (`WEIGHTS.md` 6.25): --blind gives a state with no place and no heading
in the room (V8), and --shift sets how far a start can be from the middle of the mat (V10). A third option, --touch,
changes the allowed error of a touch. It is for a diagnosis only (`WEIGHTS.md` 6.64): a result uses the 6 cm of the task.

Each test has `presses`: for each attempt, each judged press as step, board, cm to the left and up of the middle of the
board, cm beside the spot, and 1 for a press that counts.

Usage: elsewhere.py --sonic <folder> --model <folder> --load <weights of the unchanged brain> [--weights <weights of the student>]
                    --rooms 901 902 ... --out <result file, JSON lines>
"""
import argparse
import json
from pathlib import Path

import numpy as np

from practice import SHIFT, Robots, exact_notes
from routine import TOUCH, World
from weights import SPARE, alone_many, available

MEMORY = 12                              # GiB of GPU memory for the brain
ATTEMPTS = 12                            # attempts of one test, as `weights.alone_many` makes them


def problems(a) -> list[str]:
    """The reasons to refuse the options. An empty list accepts them."""
    bad = [f"no folder {x}" for x in (a.sonic, a.model) if not x.is_dir()]
    bad += [f"no file {x}" for x in (a.load, a.weights) if x is not None and not x.is_file()]
    bad += [f"{name} is {value}; it must be 1 or more" for name, value in (("--steps", a.steps), ("--tests", a.tests),
            ("--starts", a.starts), ("--workers", a.workers), ("--robots", a.robots)) if value < 1]
    if not 0.01 <= a.touch <= 0.16:
        bad.append(f"--touch is {a.touch}; it must be 0.01 to 0.16 m")
    if not 0 <= a.shift <= 1:
        bad.append(f"--shift is {a.shift}; it must be 0 to 1 m")
    if a.workers * a.robots < ATTEMPTS:
        bad.append(f"--workers times --robots is {a.workers * a.robots}; one test needs {ATTEMPTS} robots")
    if len(set(a.rooms)) < len(a.rooms):
        bad.append(f"--rooms names a room twice: {a.rooms}")
    if a.out.exists():
        bad.append(f"{a.out} exists; use another --out")
    elif not a.out.parent.is_dir():
        bad.append(f"no folder {a.out.parent} for --out")
    return bad


def write(file, row: dict) -> None:
    """Add one row to the result file and flush it, so that a later failure keeps the row."""
    file.write(json.dumps(row) + "\n")
    file.flush()
    print(json.dumps(row)[:400], flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("sonic", "model", "load", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--weights", type=Path, help="the student of consolidate.py --save; without it the unchanged brain")
    p.add_argument("--rooms", type=int, nargs="+", required=True, help="seeds of the other rooms")
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--tests", type=int, default=3, help=f"tests of {ATTEMPTS} attempts alone for each input of each room")
    p.add_argument("--starts", type=int, default=10**6, help="first start of the tests alone")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--robots", type=int, default=6, help="for each worker")
    p.add_argument("--shift", type=float, default=SHIFT, help="metres: the farthest start from the middle of the mat, on each axis")
    p.add_argument("--blind", action="store_true", help="the state has no place and no heading in the room")
    p.add_argument("--touch", type=float, default=TOUCH, help="metres: the allowed error of a touch; for a diagnosis only")
    a = p.parse_args()
    bad = problems(a)
    if bad:
        raise SystemExit(f"bad options: {'; '.join(bad)}. Nothing ran.")
    if available() < SPARE + 4:
        raise SystemExit(f"{available():.0f} GiB of main memory is available; this check needs {SPARE + 4}. Nothing ran.")
    import torch
    from brain import Brain
    free, total = (x / 2**30 for x in torch.cuda.mem_get_info())
    if free < MEMORY + 3:
        raise SystemExit(f"only {free:.1f} GiB of GPU memory is free; this check needs {MEMORY + 3}. Nothing ran.")
    torch.cuda.set_per_process_memory_fraction(MEMORY / total)
    brain = Brain(a.model).cuda()
    brain.load_state_dict(torch.load(a.load, weights_only=True, map_location="cpu"))
    if a.weights:                        # the student keeps the visual part of the unchanged brain
        found = brain.load_state_dict(torch.load(a.weights, weights_only=True, map_location="cpu"), strict=False)
        if found.unexpected_keys or not all(k.startswith("body.visual") for k in found.missing_keys):
            raise SystemExit(f"{a.weights} does not fit the brain: {found.unexpected_keys[:3]} {found.missing_keys[:3]}. Nothing ran.")
    brain.eval().requires_grad_(False)
    robots = Robots(a.sonic, a.workers, a.robots, test=dict(shift=a.shift, blind=a.blind, touch=a.touch))
    quiet_notes = [[] for _ in range(a.steps + 1)]
    try:
        with open(a.out, "x") as file:
            write(file, dict(kind="run", **{k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}))
            for seed in a.rooms:
                notes = exact_notes(World(a.sonic, seed, a.steps), np.random.default_rng([seed, 2]))
                write(file, dict(kind="room", seed=seed,
                                 quiet=alone_many(robots, brain, seed, a.steps, quiet_notes, a.tests, a.starts),
                                 with_notes=alone_many(robots, brain, seed, a.steps, notes, a.tests, a.starts)))
    finally:
        robots.close()


if __name__ == "__main__":
    main()
