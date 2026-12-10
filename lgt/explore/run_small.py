"""Run one script of scripts/ unchanged for the test of NEXT.md section 4.8 (the anchor on a latent with few free directions).

    python explore/run_small.py <name> --rank R --anchor-weight W [arguments of the script]

<name> is one of collect, train, own_task, pairs, align, swap. The root is
explore/runs_small/r<R>_w<W>. For every script the launcher replaces lgt.nets.Nets with SmallNets
of explore/small.py, so a script builds and loads networks whose z_w has R free directions. For
train it also replaces the learner and its config, so the run record holds anchor_weight and
latent_rank. A script that starts without this launcher cannot load these checkpoints: the
shapes differ, and the load stops with an error.

The root reads step 0 and the offline buffers of the gate through two symlinks, as in
explore/run_anchor.py. Smoke mode uses root/smoke, and `collect` runs in smoke mode only.
"""
from __future__ import annotations

import argparse
import functools
import math
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_anchor as RA  # noqa: E402
import small as S  # noqa: E402

import lgt.learner  # noqa: E402
import lgt.nets  # noqa: E402
import lgt.runs  # noqa: E402
from lgt.record import ROOT  # noqa: E402

DIR = ROOT / "explore" / "runs_small"


def check_args(args: list[str]) -> None:
    if any(a == "--root" or a.startswith("--root=") for a in args):
        raise SystemExit("run_small.py sets --root explore/runs_small/r<R>_w<W> itself; do not pass --root.")
    for a in args:
        p = Path(a).resolve()
        if not a.startswith("-") and (p == RA.GATE_RUNS or RA.GATE_RUNS in p.parents):
            raise SystemExit(f"argument {a} points below {RA.GATE_RUNS}. Give a bare name or a path below {DIR}.")


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in RA.NAMES:
        raise SystemExit(f"usage: run_small.py <{'|'.join(RA.NAMES)}> --rank R --anchor-weight W [arguments of the script]")
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--anchor-weight", type=float, required=True)
    known, args = p.parse_known_args(sys.argv[2:])
    rank, weight, name = known.rank, known.anchor_weight, sys.argv[1]
    if not S.MIN_RANK <= rank <= S.MAX_RANK:
        raise SystemExit(f"--rank must be in [{S.MIN_RANK}, {S.MAX_RANK}], got {rank}.")
    if not (math.isfinite(weight) and weight >= 0):
        raise SystemExit(f"--anchor-weight must be finite and at least 0, got {weight}.")
    check_args(args)
    root, smoke = DIR / f"r{rank}_w{weight:g}", "--smoke" in args
    if smoke:
        RA.link(root / "smoke", "step0")
        (root / "smoke" / "offline").mkdir(parents=True, exist_ok=True)
    elif name == "collect":
        raise SystemExit("run_small.py collect runs with --smoke only: a full run reads the offline buffers of the "
                         f"gate through {root / 'offline'}, and collect would write there.")
    else:
        RA.link(root, "step0")
        RA.link(root, "offline")
    S.SmallNets.rank = rank
    lgt.nets.Nets = S.SmallNets               # the scripts import the name after these lines
    lgt.runs.Nets = S.SmallNets               # load_run builds the networks through its own name
    if name == "train":
        lgt.learner.Learner = S.SmallLearner
        lgt.learner.LearnerConfig = functools.partial(S.SmallConfig, anchor_weight=weight, latent_rank=rank)
    script = ROOT / "scripts" / f"{name}.py"
    sys.argv = [str(script), *args, "--root", str(root)]
    print(f"run_small: rank {rank}, anchor weight {weight:g}: {' '.join(sys.argv)}", flush=True)
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
