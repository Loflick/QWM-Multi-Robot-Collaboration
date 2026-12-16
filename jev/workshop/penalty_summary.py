"""The table of a penalty against plain second tries, from the control files of penalty_control.py.

Usage: penalty_summary.py --penalty <control> --plain <control> [<control> ...] <body folder> [<body folder> ...]

Each control is a name of penalty_control.py that ran with --all in each body folder: the penalty
of a label, and the control penalties with other draws (reroll, reroll_2, ...). Each control must
split the failed scenes by the same label. The script reads results/control_<name>.json. It prints, for the failed scenes with the label, for the other failed
scenes, and for the solved scenes, how many the penalty changes and how many each plain try changes.

The test asks if the penalty fixes more failed scenes than a plain second try. For each scene the
outcomes of the penalty and of the plain tries change places at random. The p value is the share of
these draws whose difference is as large as the measured one (two sides, 200,000 draws, seed 0).
The script reads files only.
"""
import argparse
import json
import os
import sys

import numpy as np

GROUPS = ("failed, with the label", "failed, with another label or none", "solved")
DRAWS = 200_000


class SummaryError(Exception):
    """An input file is missing or is not a control of each scene."""


def read_control(folder: str, name: str) -> dict:
    """Return the groups of one control and the label that splits its failed scenes."""
    path = os.path.join(folder, "results", f"control_{name}.json")
    try:
        with open(path) as f:
            data = json.load(f)
        groups = {group: (int(data["groups"][group]["scenes"]), set(data["groups"][group]["changed"])) for group in GROUPS}
        off, label = data["off"], data["label"]
    except (OSError, ValueError, KeyError, TypeError) as err:
        raise SummaryError(f"Cannot read the control {path}: {err!r}. No table was made. Make it with "
                           "penalty_control.py --all of this commit.") from err
    if off != 0 or not isinstance(label, str):
        raise SummaryError(f"The control {path} has its penalty off in {off} scenes and splits by the label {label!r}. No "
                           "table was made. The table needs controls with --all and one label.")
    return {"groups": groups, "label": label}


def outcomes(folder: str, names: list[str]) -> dict[str, np.ndarray]:
    """Return for each group the array [scenes, controls]: true where the control changed the outcome of the scene."""
    controls = [read_control(folder, name) for name in names]
    labels = sorted({control["label"] for control in controls})
    out = {}
    for group in GROUPS:
        sizes = sorted({control["groups"][group][0] for control in controls})
        keys = sorted(set().union(*(control["groups"][group][1] for control in controls)))
        # With --all and one label, each control has the same scenes in a group. Another size, or more changed
        # scenes than the group holds, shows controls of other scenes.
        if len(labels) != 1 or len(sizes) != 1 or len(keys) > sizes[0]:
            raise SummaryError(f"The controls {names} of {folder} do not hold the same scenes in the group {group!r}: the "
                               f"labels are {labels}, the sizes {sizes}, and {len(keys)} scenes changed. No table was made. "
                               "Run each control with --all on the same baseline and with the same --split label.")
        rows = np.array([[key in control["groups"][group][1] for control in controls] for key in keys], dtype=bool).reshape(len(keys), len(names))
        out[group] = np.concatenate((rows, np.zeros((sizes[0] - len(keys), len(names)), dtype=bool)))
    return out


def exchange_test(rows: np.ndarray, draws: int = DRAWS, seed: int = 0) -> tuple[float, float]:
    """Return the count of column 0 minus the mean count of the other columns, and its two-sided p value."""
    x = rows.astype(np.float64)
    others = x.shape[1] - 1
    stat = float((x[:, 0] - x[:, 1:].mean(axis=1)).sum())
    if len(x) == 0:
        return stat, 1.0
    total, rng, hits, done = x.sum(axis=1), np.random.default_rng(seed), 0, 0
    while done < draws:  # in parts: 200,000 draws of 142 scenes at once need much memory
        part = min(20_000, draws - done)
        chosen = x[np.arange(len(x))[None, :], rng.integers(0, x.shape[1], size=(part, len(x)))]
        null = (chosen - (total[None, :] - chosen) / others).sum(axis=1)
        hits, done = hits + int((np.abs(null) >= abs(stat) - 1e-9).sum()), done + part
    return stat, (hits + 1) / (draws + 1)  # the measured order counts as one draw, so p is above 0


def line(label: str, rows: np.ndarray, test: bool) -> str:
    counts = rows.sum(axis=0).astype(int).tolist()
    text = f"  {label}: {len(rows)} scenes; penalty {counts[0]}; plain tries {counts[1:]}"
    if test:
        stat, p = exchange_test(rows)
        text += f"; penalty minus the mean of the plain tries {stat:+.1f}, p {p:.4f}"
    return text


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="A penalty against plain second tries, from the control files.")
    p.add_argument("folders", nargs="+", help="body folders that hold the control files")
    p.add_argument("--penalty", required=True, help="the control name of the penalty")
    p.add_argument("--plain", nargs="+", required=True, help="the control names of the plain second tries")
    a = p.parse_args(argv)
    try:
        bodies = {os.path.basename(os.path.normpath(folder)): outcomes(folder, [a.penalty, *a.plain]) for folder in a.folders}
    except SummaryError as err:
        print(f"penalty_summary.py: {err}", file=sys.stderr)
        return 2
    print(f"Scenes whose outcome changes against the baseline: the penalty {a.penalty}, then the plain tries {a.plain}")
    for name, groups in [*bodies.items(), ("all", {group: np.concatenate([b[group] for b in bodies.values()]) for group in GROUPS})]:
        print(name)
        print(line("failed with the label, fixed", groups[GROUPS[0]], True))
        print(line("failed with another label or none, fixed", groups[GROUPS[1]], True))
        print(line("solved, broken", groups[GROUPS[2]], False))
        tries = groups[GROUPS[0]][:, 1:].sum(axis=1)
        by_count = [f"{int((tries == k).sum())} scenes that {k} plain tries fix, penalty {int(groups[GROUPS[0]][tries == k, 0].sum())}"
                    for k in range(len(a.plain) + 1)]
        print("  with the label: " + "; ".join(by_count))
    return 0


if __name__ == "__main__":
    sys.exit(main())
