"""Experiment C of NEXT.md section 4.7: the Gaussian anchor with an encoder from random weights.

    python explore/run_scratch_anchor.py <name> --anchor-weight W [arguments of the script]

<name> is one of train, own_task, pairs, align, swap. The root is explore/runs_scratch_anchor/w<W>.

train runs explore/train_scratch.py with the learner of explore/anchor.py. The anchor gradient
goes through the features, so it moves the encoder too. The run record holds anchor_weight.
`--view top` is the shared camera of the gate. `--view side` gives the robot a camera of its own.
Weight 0 trains the same weights as explore/train_scratch.py alone.

The other names run the script of scripts/ unchanged. As in run_scratch.py, each run gets the
encoder weights of its own checkpoint and its own camera. Give a run, pairs, or align file as a
bare name (resolved below the root); own_task needs --run with a path below the root. The launcher
refuses a path below runs/ and below explore/runs_scratch, so it reads and writes no file of the
gate or of the pilot without the anchor.
"""
from __future__ import annotations

import argparse
import functools
import math
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import anchor as A  # noqa: E402
import scratch as S  # noqa: E402

import lgt.learner  # noqa: E402
import lgt.runs  # noqa: E402
from lgt.record import ROOT  # noqa: E402

NAMES = ("train", "own_task", "pairs", "align", "swap")
DIR = ROOT / "explore" / "runs_scratch_anchor"
CLOSED = (ROOT / "runs", S.DIR)       # the gate, and the pilot without the anchor


def check_args(args: list[str]) -> None:
    if any(a == "--root" or a.startswith("--root=") for a in args):
        raise SystemExit("run_scratch_anchor.py sets the root explore/runs_scratch_anchor/w<W> itself; do not pass --root.")
    for a in args:
        p = Path(a).resolve()
        for closed in CLOSED:
            if not a.startswith("-") and (p == closed or closed in p.parents):
                raise SystemExit(f"argument {a} points below {closed}. Give a bare name or a path below {DIR}.")


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in NAMES:
        raise SystemExit(f"usage: run_scratch_anchor.py <{'|'.join(NAMES)}> --anchor-weight W [arguments of the script]")
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--anchor-weight", type=float, required=True)
    known, args = p.parse_known_args(sys.argv[2:])
    weight, name = known.anchor_weight, sys.argv[1]
    if not (math.isfinite(weight) and weight >= 0):
        raise SystemExit(f"--anchor-weight must be finite and at least 0, got {weight}.")
    check_args(args)
    root = DIR / f"w{weight:g}"
    if name == "train":
        # explore/train_scratch.py imports the two names and reads scratch.DIR after these lines.
        lgt.learner.Learner = A.AnchorLearner
        lgt.learner.LearnerConfig = functools.partial(A.AnchorConfig, anchor_weight=weight)
        S.DIR = root
        script = ROOT / "explore" / "train_scratch.py"
        sys.argv = [str(script), *args]
    else:
        lgt.runs.load_backbone_of = S.load_backbone_of      # the scripts import the name after this line
        script = ROOT / "scripts" / f"{name}.py"
        sys.argv = [str(script), *args, "--root", str(root)]
    print(f"run_scratch_anchor: anchor weight {weight:g}, root {root}: {' '.join(sys.argv)}", flush=True)
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
