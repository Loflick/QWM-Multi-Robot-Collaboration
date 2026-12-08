"""Run one script of scripts/ unchanged on runs with an unfrozen backbone, with the root explore/runs_ft.

    python explore/run_finetuned.py <name> [arguments of the script]

<name> is one of own_task, pairs, align, swap. The launcher replaces lgt.runs.load_backbone_of, so
each run gets the backbone weights of its own checkpoint. Give a run, pairs, or align file as a
bare name (resolved below --root) or as a path below explore/runs_ft. The launcher refuses a path
below runs/, so no file of the gate is read or written.
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finetune as F  # noqa: E402
from run_scrambled import GATE_RUNS, link_step0  # noqa: E402

import lgt.runs  # noqa: E402
from lgt.record import ROOT  # noqa: E402

NAMES = ("own_task", "pairs", "align", "swap")


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in NAMES:
        raise SystemExit(f"usage: run_finetuned.py <{'|'.join(NAMES)}> [arguments of the script]")
    name, args = sys.argv[1], sys.argv[2:]
    if any(a == "--root" or a.startswith("--root=") for a in args):
        raise SystemExit("run_finetuned.py sets --root explore/runs_ft itself; do not pass --root.")
    for a in args:
        p = Path(a).resolve()
        if not a.startswith("-") and (p == GATE_RUNS or GATE_RUNS in p.parents):
            raise SystemExit(f"argument {a} points below {GATE_RUNS}. Give a bare name or a path below {F.DIR}.")
    link_step0(F.DIR)
    if "--smoke" in args:                       # smoke mode reads root/smoke/step0
        link_step0(F.DIR / "smoke")
    lgt.runs.load_backbone_of = F.load_backbone_of      # the scripts import the name after this line
    script = ROOT / "scripts" / f"{name}.py"
    sys.argv = [str(script), *args, "--root", str(F.DIR)]
    print(f"run_finetuned: {' '.join(sys.argv)}", flush=True)
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
