"""Print the table of the lessons in one folder.

    python table.py <folder of lessons.py> [--cost 2] [--goal 0.8]

One row for each lesson: the share of whole routines in each test alone, and the
human time at which the robot first reaches the goal. `--cost c` counts each second
in which the person has the control of the robot as c seconds (LESSONS.md 3.4).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def read(path: Path) -> tuple[list[dict], int]:
    """The rows of one record, and the number of lines that are not a row (a job that stops can cut the last line)."""
    rows, bad = [], 0
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            bad += 1
    return rows, bad


def points(rows: list[dict], cost: float) -> list[tuple[float, float]]:
    """(minutes of human time, share of whole routines) of each test alone."""
    return [((r["human"] + (cost - 1) * r.get("shown", 0.0)) / 60, r["done"] / r["of"]) for r in rows if r["kind"] == "alone"]


def reached(curve: list[tuple[float, float]], goal: float) -> float | None:
    """The human time of the first test at the goal, or None."""
    return next((t for t, share in curve if share >= goal), None)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--cost", type=float, default=1.0, help="human seconds for one second of control")
    p.add_argument("--goal", type=float, default=0.8, help="share of whole routines alone")
    a = p.parse_args()
    files = sorted(a.folder.glob("*.jsonl"))
    if not files:
        raise SystemExit(f"no record of a lesson in {a.folder}")
    print(f"| arm | room | tests alone: share of whole routines at minutes of human time | minutes to {a.goal:.0%} | attempts | words |")
    print("|---|---|---|---|---|---|")
    for f in files:
        rows, bad = read(f)
        arm, _, room = f.stem.rpartition("_")
        curve = points(rows, a.cost)
        attempts = [r for r in rows if r["kind"] == "attempt"]
        at = reached(curve, a.goal)
        text = ", ".join(f"{share:.0%} at {t:.0f}" for t, share in curve) or "no test"
        print(f"| {arm} | {room} | {text} | {'not reached' if at is None else f'{at:.1f}'} | {len(attempts)} "
              f"| {sum(r['words'] for r in attempts)} |" + (f" {bad} cut lines" if bad else ""))


if __name__ == "__main__":
    main()
