"""Run one script of scripts/ unchanged, with the scramble installed and the root explore/runs.

    python explore/run_scrambled.py <name> [arguments of the script]

<name> is one of collect, train, own_task, pairs, align, swap. Give a run, pairs, or align file as a
bare name (resolved below --root) or as a path below explore/runs. The launcher refuses a path
below runs/, so no file of the gate is read as a scrambled run or written.
"""
from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scramble as S  # noqa: E402
from lgt.record import ROOT  # noqa: E402

NAMES = ("collect", "train", "own_task", "pairs", "align", "swap")
GATE_RUNS = ROOT / "runs"


def link_step0(root: Path) -> None:
    """root/step0 -> runs/step0: the scripts read choice.json and the PCA there, and the scramble was fitted on that PCA."""
    link, target = root / "step0", GATE_RUNS / "step0"
    if link.is_symlink() and link.resolve() == target.resolve():
        return
    if link.exists() or link.is_symlink():
        raise RuntimeError(f"{link} exists and is not a symlink to {target}. Remove it, then run again.")
    root.mkdir(parents=True, exist_ok=True)
    link.symlink_to(os.path.relpath(target, root))


def check_args(args: list[str]) -> None:
    if any(a == "--root" or a.startswith("--root=") for a in args):
        raise SystemExit("run_scrambled.py sets --root explore/runs itself; do not pass --root.")
    for a in args:
        p = Path(a).resolve()
        if not a.startswith("-") and (p == GATE_RUNS or GATE_RUNS in p.parents):
            raise SystemExit(f"argument {a} points below {GATE_RUNS}. Give a bare name or a path below {S.DIR}.")


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in NAMES:
        raise SystemExit(f"usage: run_scrambled.py <{'|'.join(NAMES)}> [arguments of the script]")
    name, args = sys.argv[1], sys.argv[2:]
    check_args(args)
    link_step0(S.DIR)
    if "--smoke" in args:                       # smoke mode reads root/smoke/step0
        link_step0(S.DIR / "smoke")
    S.install()
    script = ROOT / "scripts" / f"{name}.py"
    sys.argv = [str(script), *args, "--root", str(S.DIR)]
    print(f"run_scrambled: {' '.join(sys.argv)}", flush=True)
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
