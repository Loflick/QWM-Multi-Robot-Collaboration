"""Run one script of scripts/ unchanged on runs with an encoder from random weights, with the root explore/runs_scratch.

    python explore/run_scratch.py <name> [arguments of the script]

<name> is one of own_task, pairs, align, swap. The launcher replaces lgt.runs.load_backbone_of, so
each run gets the encoder weights of its own checkpoint and its own camera. Give a run, pairs, or
align file as a bare name (resolved below --root) or as a path below explore/runs_scratch; own_task
needs --run with a path. The launcher refuses a path below runs/, so no file of the gate is read
or written.
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scratch as S  # noqa: E402

import lgt.runs  # noqa: E402
from lgt.record import ROOT  # noqa: E402

NAMES = ("own_task", "pairs", "align", "swap")
GATE_RUNS = ROOT / "runs"


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in NAMES:
        raise SystemExit(f"usage: run_scratch.py <{'|'.join(NAMES)}> [arguments of the script]")
    name, args = sys.argv[1], sys.argv[2:]
    if any(a == "--root" or a.startswith("--root=") for a in args):
        raise SystemExit("run_scratch.py sets --root explore/runs_scratch itself; do not pass --root.")
    for a in args:
        p = Path(a).resolve()
        if not a.startswith("-") and (p == GATE_RUNS or GATE_RUNS in p.parents):
            raise SystemExit(f"argument {a} points below {GATE_RUNS}. Give a bare name or a path below {S.DIR}.")
    lgt.runs.load_backbone_of = S.load_backbone_of      # the scripts import the name after this line
    script = ROOT / "scripts" / f"{name}.py"
    sys.argv = [str(script), *args, "--root", str(S.DIR)]
    print(f"run_scratch: {' '.join(sys.argv)}", flush=True)
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
