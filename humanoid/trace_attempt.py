"""Record each moment of attempts alone with the note, or replay a record on this machine.

Why: two machines give different results for the same check of room 902, with the same picture, the same files, and
the same package versions. A record keeps each input of the brain (picture, text, state) and its output, on the
path of the check: `practice.think`, with autocast to bfloat16. The replay gives the inputs of the record to the brain
of this machine. If the outputs match, the two brains are the same and the inputs differ (the controller or the
physics). If they do not match, the brain of one machine computes another result.

  python trace_attempt.py record <work folder> <record.jsonl> [--starts 2000001] [--room 902]
  python trace_attempt.py replay <work folder> <record.jsonl>
  python trace_attempt.py one <work folder>

`one` is the short test: the output of the brain for the first view of the room, on the path of the check. It needs
no worker and about one minute.

The work folder has `sonic`, `brain`, and `practice9/brain_261min.pt`. A record has about 100 MB for one attempt.
"""
import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

MEMORY = 5                               # GiB of free GPU memory that the brain and one worker need
STEPS = 12


def moment_row(start: int, look: tuple, out: np.ndarray) -> dict:
    """One moment as a row of text. The picture is a PNG, so the replay has each pixel of the record."""
    data = io.BytesIO()
    Image.fromarray(look[0]).save(data, "PNG")
    row = dict(kind="moment", start=start, text=look[1], state=np.asarray(look[2], dtype=np.float32).tolist(),
               out=np.asarray(out, dtype=np.float32).tolist(), png=base64.b64encode(data.getvalue()).decode("ascii"))
    if len(look) > 3 and look[3] is not None:        # the command of the exact program for the same moment
        row["program"] = np.asarray(look[3], dtype=np.float32).tolist()
    return row


def look_of(row: dict) -> tuple:
    """The input of the brain from a row: (picture, text, state)."""
    picture = np.array(Image.open(io.BytesIO(base64.b64decode(row["png"]))).convert("RGB"))
    return picture, row["text"], np.asarray(row["state"], dtype=np.float32)


def read(file: Path) -> list[dict]:
    """The rows of a record. A line that is not a row stops the program with the line number."""
    rows = []
    with open(file, encoding="utf-8") as lines:
        for number, line in enumerate(lines, 1):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise SystemExit(f"{file} line {number} is not a row ({error}). The file is damaged; make the record again.")
    if not rows or rows[0].get("kind") != "run":
        raise SystemExit(f"{file} does not start with a row of kind 'run'. It is not a record of this program.")
    return rows


def step_of(text: str) -> int:
    """The step of a moment, from 1, as its text gives it. 0 if the text has no step."""
    import re
    found = re.search(r"Step (\d+)\.", text)
    return int(found.group(1)) if found else 0


def compare(moments: list[dict], outs: list[np.ndarray]) -> list[dict]:
    """For each attempt and step: the number of moments, and the largest and the mean distance of the two outputs."""
    groups: dict[tuple, list[float]] = {}
    for row, out in zip(moments, outs):
        distance = float(np.abs(np.asarray(row["out"], dtype=np.float32) - out).max())
        groups.setdefault((row["start"], step_of(row["text"])), []).append(distance)
    return [dict(start=start, step=step, moments=len(d), largest=max(d), mean=sum(d) / len(d))
            for (start, step), d in sorted(groups.items())]


def load_brain(work: Path):
    """The practice brain on the GPU, as `elsewhere.py` loads it."""
    import torch
    from brain import Brain
    for part in (work / "sonic", work / "brain", work / "practice9" / "brain_261min.pt"):
        if not part.exists():
            raise SystemExit(f"{part} is missing. The work folder needs sonic, brain, and practice9/brain_261min.pt. Nothing ran.")
    free = torch.cuda.mem_get_info()[0] / 2**30
    if free < MEMORY:
        raise SystemExit(f"only {free:.1f} GiB of GPU memory is free; this program needs {MEMORY}. Nothing ran.")
    brain = Brain(work / "brain").cuda()
    brain.load_state_dict(torch.load(work / "practice9" / "brain_261min.pt", weights_only=True, map_location="cpu"))
    return brain.eval().requires_grad_(False)


def versions() -> dict:
    import platform
    import mujoco
    import onnxruntime
    import torch
    import transformers
    return dict(system=platform.system(), torch=torch.__version__, mujoco=mujoco.__version__,
                transformers=transformers.__version__, onnxruntime=onnxruntime.__version__, numpy=np.__version__)


def record(a) -> None:
    from practice import SHIFT, Robots, exact_notes, think
    from routine import World
    if a.file.exists():
        raise SystemExit(f"{a.file} exists. Give another name or move the file. Nothing ran.")
    brain = load_brain(a.work)
    notes = exact_notes(World(a.work / "sonic", a.room, STEPS), np.random.default_rng([a.room, 2]))
    robots = Robots(a.work / "sonic", 1, len(a.starts), test=dict(shift=SHIFT, blind=False))
    try:
        with open(a.file, "x", encoding="utf-8") as file:
            write = lambda row: (file.write(json.dumps(row) + "\n"), file.flush())
            write(dict(kind="run", room=a.room, starts=a.starts, versions=versions(),
                       notes=[" ".join(w.text for w in note) for note in notes]))
            new = lambda start: (None, dict(seed=a.room, steps=STEPS, start=start, person="none", notes=[list(n) for n in notes]))
            answers, live = robots([new(start) for start in a.starts]), list(range(len(a.starts)))
            while live:
                looks = [answers[i][0] for i in live]
                outs = think(brain, [look[:3] for look in looks])
                jobs = [None] * len(a.starts)
                for i, look, out in zip(live, looks, outs):
                    write(moment_row(a.starts[i], look, out))
                    jobs[i] = (out, None)
                answers = robots(jobs)
                for i in list(live):
                    if answers[i][1]:        # the attempt ended in the last move
                        write(dict(kind="attempt", start=a.starts[i], reason=answers[i][1], touches=answers[i][2]))
                        print(f"start {a.starts[i]}: {answers[i][2]} touches, {answers[i][1]}")
                        live.remove(i)
    finally:
        robots.close()
    print(f"record: {a.file} ({a.file.stat().st_size / 2**20:.0f} MB)")


def replay(a) -> None:
    from practice import think
    rows = read(a.file)
    moments = [r for r in rows if r["kind"] == "moment"]
    if not moments:
        raise SystemExit(f"{a.file} has no moment. Make the record again.")
    brain = load_brain(a.work)
    # One moment for each call, as the record of one attempt has it: the size of the batch changes the last digits.
    outs = [think(brain, [look_of(row)])[0] for row in moments]
    print(f"the record: {rows[0]['versions']}")
    print(f"this machine: {versions()}")
    for r in rows:
        if r["kind"] == "attempt":
            print(f"start {r['start']} on the other machine: {r['touches']} touches, {r['reason']}")
    print("| start | step | moments | largest distance | mean distance |\n|---|---|---|---|---|")
    for g in compare(moments, outs):
        print(f"| {g['start']} | {g['step']} | {g['moments']} | {g['largest']:.4f} | {g['mean']:.4f} |")
    worst = max(range(len(moments)), key=lambda k: float(np.abs(np.asarray(moments[k]["out"], dtype=np.float32) - outs[k]).max()))
    print(f"the moment with the largest distance: number {worst}, {moments[worst]['text'][:80]!r}")
    print(f"  the record:   {np.round(moments[worst]['out'], 3).tolist()}")
    print(f"  this machine: {np.round(outs[worst], 3).tolist()}")


def one(a) -> None:
    import mujoco
    import torch
    from brain import STATES
    from practice import think
    from routine import Eyes, World
    world = World(a.work / "sonic", a.room, STEPS)
    data = mujoco.MjData(world.m)
    mujoco.mj_forward(world.m, data)
    view = Eyes(world.m)(data)
    state = torch.randn(STATES, generator=torch.Generator().manual_seed(0)).numpy()
    brain = load_brain(a.work)
    print(f"versions {versions()}")
    for text in ("Touch red, then purple.", "Note: purple. Step 9. Touch the board."):
        print(f"{text!r} {[round(float(x), 4) for x in think(brain, [(view, text, state)])[0]]}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("mode", choices=("record", "replay", "one"))
    p.add_argument("work", type=Path)
    p.add_argument("file", type=Path, nargs="?", help="the record, for record and replay")
    p.add_argument("--starts", type=int, nargs="+", default=[2000001], help="one attempt for each start")
    p.add_argument("--room", type=int, default=902)
    a = p.parse_args()
    if a.mode == "one":
        return one(a)
    if a.file is None:
        raise SystemExit(f"{a.mode} needs the name of the record. Nothing ran.")
    if a.mode == "replay" and not a.file.exists():
        raise SystemExit(f"{a.file} is missing. Nothing ran.")
    if not 1 <= len(a.starts) <= 6:
        raise SystemExit(f"{len(a.starts)} starts: give 1 to 6. Nothing ran.")
    (record if a.mode == "record" else replay)(a)


if __name__ == "__main__":
    main()
