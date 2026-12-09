"""Run one script of scripts/ unchanged for experiment A of NEXT.md section 4.3 (the Gaussian anchor).

    python explore/run_anchor.py <name> --anchor-weight W [arguments of the script]

<name> is one of collect, train, own_task, pairs, align, swap. The root is explore/runs_anchor/w<W>.
For train, the launcher replaces lgt.learner.Learner and lgt.learner.LearnerConfig with the
classes of explore/anchor.py, so the run record holds anchor_weight. The other scripts need no
change: they load the saved networks only.

A full run reads step 0 and the offline buffers of the gate through two symlinks:
root/step0 -> runs/step0 and root/offline -> runs/offline. scripts/train.py only reads these
files. scripts/collect.py writes into root/offline, so the launcher runs it in smoke mode only.
Smoke mode uses root/smoke: step0 is a symlink to runs/step0, and offline is a real directory
that `collect --smoke` fills. Give a run, pairs, or align file as a bare name (resolved below the
root). The launcher refuses a path below runs/, so no file of the gate is written.
"""
from __future__ import annotations

import argparse
import functools
import math
import os
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import anchor as A  # noqa: E402

import lgt.learner  # noqa: E402
from lgt.record import ROOT  # noqa: E402

NAMES = ("collect", "train", "own_task", "pairs", "align", "swap")
GATE_RUNS = ROOT / "runs"
DIR = ROOT / "explore" / "runs_anchor"


def link(root: Path, name: str) -> None:
    """root/<name> -> runs/<name>, for read-only use."""
    lnk, target = root / name, GATE_RUNS / name
    if not target.is_dir():
        raise SystemExit(f"{target} does not exist. Run step 0 and the collect step of the gate first "
                         "(scripts/run_gate.sh), then run this launcher again.")
    root.mkdir(parents=True, exist_ok=True)
    try:
        lnk.symlink_to(os.path.relpath(target, root))
    except FileExistsError:
        # The two lanes of one job start together. A check before the call lets both lanes try to
        # make the link, and the second one fails. So make the link first and check it after.
        if not (lnk.is_symlink() and lnk.resolve() == target.resolve()):
            raise SystemExit(f"{lnk} exists and is not a symlink to {target}. Remove it, then run again.") from None


def check_args(args: list[str]) -> None:
    if any(a == "--root" or a.startswith("--root=") for a in args):
        raise SystemExit("run_anchor.py sets --root explore/runs_anchor/w<W> itself; do not pass --root.")
    for a in args:
        p = Path(a).resolve()
        if not a.startswith("-") and (p == GATE_RUNS or GATE_RUNS in p.parents):
            raise SystemExit(f"argument {a} points below {GATE_RUNS}. Give a bare name or a path below {DIR}.")


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in NAMES:
        raise SystemExit(f"usage: run_anchor.py <{'|'.join(NAMES)}> --anchor-weight W [arguments of the script]")
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--anchor-weight", type=float, required=True)
    known, args = p.parse_known_args(sys.argv[2:])
    weight, name = known.anchor_weight, sys.argv[1]
    if not (math.isfinite(weight) and weight >= 0):
        raise SystemExit(f"--anchor-weight must be finite and at least 0, got {weight}.")
    check_args(args)
    root, smoke = DIR / f"w{weight:g}", "--smoke" in args
    if smoke:
        link(root / "smoke", "step0")
        (root / "smoke" / "offline").mkdir(parents=True, exist_ok=True)
    elif name == "collect":
        raise SystemExit("run_anchor.py collect runs with --smoke only: a full run reads the offline buffers of the "
                         f"gate through {root / 'offline'}, and collect would write there.")
    else:
        link(root, "step0")
        link(root, "offline")
    if name == "train":                       # scripts/train.py imports both names after these lines
        lgt.learner.Learner = A.AnchorLearner
        lgt.learner.LearnerConfig = functools.partial(A.AnchorConfig, anchor_weight=weight)
    script = ROOT / "scripts" / f"{name}.py"
    sys.argv = [str(script), *args, "--root", str(root)]
    print(f"run_anchor: anchor weight {weight:g}: {' '.join(sys.argv)}", flush=True)
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
