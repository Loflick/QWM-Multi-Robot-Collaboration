"""The cost of a training to a level of success, from the logs of scripts/train.py.

Usage: practice_summary.py [--steps 20000] [--level 0.9] <name>=<log> [<name>=<log> ...]

A log is a train_*.jsonl file. The level is reached at the first step where the mean of 4 evaluations in a row
is at or above it (jev/design/FASTER_TRAINING.md section 5). The script reads files only.
"""
import argparse
import json
import sys

WINDOW = 4


def read(path: str, steps: int) -> list[dict]:
    """Return the rows of the first `steps` steps. Raise ValueError when the log does not hold them all."""
    with open(path) as f:
        rows = [json.loads(line) for line in f]
    rows = [r for r in rows if r["step"] <= steps]
    if not rows or rows[-1]["step"] != steps:
        raise ValueError(f"The log {path} ends at step {rows[-1]['step'] if rows else 0}, before step {steps}.")
    return rows


def reached(rows: list[dict], level: float) -> dict | None:
    """Return the row at which the mean of WINDOW evaluations in a row reaches the level, or None."""
    for i in range(WINDOW - 1, len(rows)):
        if sum(r["eval_success"] for r in rows[i - WINDOW + 1:i + 1]) / WINDOW >= level:
            return rows[i]
    return None


def summary(rows: list[dict], level: float) -> dict:
    """Return the steps and the minutes to the level (None when not reached), and the mean success of the curve."""
    at = reached(rows, level)
    out = {"steps": at and at["step"], "minutes": at and round(at["wall_min"], 1),
           "mean_success": round(sum(r["eval_success"] for r in rows) / len(rows), 4),
           "last_4": round(sum(r["eval_success"] for r in rows[-WINDOW:]) / WINDOW, 4)}
    parts = [r["practice"] for r in rows if "practice" in r]
    if parts:
        total = lambda key: sum(p[key] for p in parts)  # noqa: E731
        out["attempts"] = [sum(p["attempts_ended"][k] for p in parts) for k in range(len(parts[0]["attempts_ended"]))]
        out["solved"] = [sum(p["attempts_solved"][k] for p in parts) for k in range(len(parts[0]["attempts_solved"]))]
        out["labels"] = {name: sum(p["labels"][name] for p in parts) for name in parts[0]["labels"]}
        if "penalty_active_steps" in parts[0]:
            out["penalty_steps"], out["penalty_changed"] = total("penalty_active_steps"), total("penalty_changed_steps")
        if "marked_steps" in parts[0]:
            out["marked_steps"] = total("marked_steps")
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="The cost of a training to a level of success.")
    p.add_argument("logs", nargs="+", metavar="name=log")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--level", type=float, default=0.9)
    a = p.parse_args(argv)
    for item in a.logs:
        name, sep, path = item.partition("=")
        try:
            if not sep:
                raise ValueError(f"{item!r} is not <name>=<log>.")
            print(name, json.dumps(summary(read(path, a.steps), a.level)), flush=True)
        except (OSError, ValueError, KeyError, TypeError) as err:
            print(f"practice_summary.py: {err!r} No row for this log. Give a log of scripts/train.py.", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
