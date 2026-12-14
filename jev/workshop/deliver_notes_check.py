"""Compare the notes of one person on the Deliver clips with the draft written tests.

Usage: deliver_notes_check.py <run folder> [<output file>]

The run folder holds <body>_s0/results/scenes_development.npz for each body: the records that the
page of clips was made from (jev/workshop/notes/deliver_door_s0/). Clip <body>-<n> is failed scene
number n of that record in scene order, as notes_page.py made it.

CODED holds a reading of the free notes of Logan by Claude. It is not the label list and not the
work of a person. The rule of the reading, from the words of a note only:
  stuck       the robot or a crate is stuck at, on, or between obstacles, or cannot get past one
  knocks_out  a crate leaves its goal: nudged out, taken out, or removed
  confused    confused, lost, loses track or focus, erratic, circles, cannot find, cannot decide
  time        the note names the time only
The script prints the agreement between this reading and the tests of deliver_labels.py. With an
output file it also writes one row for each clip. It reads the records only.
"""
import sys
from pathlib import Path

import numpy as np

import deliver_labels as dl

BODIES = ("omni", "diff", "car", "reach", "fork")
S, K, C, T = "stuck", "knocks_out", "confused", "time"
CODED = {
    "omni": [[S], [S], [S], [S], [S], [C], [S, C], [T], [C], [S], [S], [S]],
    "diff": [[S], [K, C], [C], [C], [S], [C], [C], [S], [S], [S], [C], [C]],
    "car": [[C], [C, K], [S], [C], [C, K, S], [C], [S], [S], [C], [S], [C], [S]],
    "reach": [[S], [S], [S, C], [S, C], [S], [S, C], [C], [S], [S, C], [K], [S], [K]],
    "fork": [[T], [C], [S], [S], [C], [K, C], [T], [C], [C], [C, K], [S], [C]],
}
# (name of the row, the codes of the notes that count, the labels of the tests that count)
PAIRS = (
    ("stuck", (S,), ("stuck",)),
    ("knocks_out", (K,), ("knocks_out",)),
    ("confused against fumbles", (C,), ("fumbles",)),
    ("confused or knocks_out against fumbles or knocks_out", (C, K), ("fumbles", "knocks_out")),
)


def agreement(first: list[bool], second: list[bool]) -> tuple[float, float]:
    """Return the share of equal answers and Cohen's kappa of two yes or no lists."""
    a, b = np.asarray(first, dtype=bool), np.asarray(second, dtype=bool)
    observed = float((a == b).mean())
    chance = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return observed, (observed - chance) / (1 - chance) if chance < 1 else float("nan")


def clip_rows(run: Path) -> list[tuple[str, list[str], dict[str, int]]]:
    """Return (clip name, codes of the note, labels of the tests with their steps) for each coded clip."""
    rows = []
    for body in BODIES:
        record = dl.load_record(str(run / f"{body}_s0" / "results" / "scenes_development.npz"))
        failed = np.flatnonzero(~record["success"].astype(bool))
        if len(failed) < len(CODED[body]):
            raise dl.LabelError(f"The record of {body} has {len(failed)} failed scenes and the notes have "
                                f"{len(CODED[body])} clips. Nothing was compared. Pass the run folder of the page of clips.")
        for n, codes in enumerate(CODED[body]):
            rows.append((f"{body}-{n + 1:02d}", codes, dl.label_scene(record, int(failed[n]))))
    return rows


def table(rows: list[tuple[str, list[str], dict[str, int]]]) -> str:
    out = ["# The notes of Logan and the draft written tests, clip by clip", "",
           "`jev/workshop/deliver_notes_check.py` made this file. The second column is a reading of the free",
           "notes by Claude (the rule is at the top of that script). The third column is the result of the",
           "draft tests of `jev/workshop/deliver_labels.py` on the state of the simulator.", "",
           "| Clip | Reading of the note | Draft tests (step of the first fault) |", "|---|---|---|"]
    for name, codes, labels in rows:
        tests = ", ".join(f"{label} {step}" for label, step in sorted(labels.items(), key=lambda kv: kv[1]))
        out.append(f"| {name} | {', '.join(codes)} | {tests or 'none'} |")
    return "\n".join(out) + "\n"


def main(argv: list[str]) -> int:
    if len(argv) not in (1, 2):
        print(__doc__)
        return 2
    try:
        rows = clip_rows(Path(argv[0]))
    except dl.LabelError as err:
        print(f"deliver_notes_check.py: {err}", file=sys.stderr)
        return 2
    print(f"{len(rows)} clips")
    for name, codes, labels in PAIRS:
        note = [any(c in row[1] for c in codes) for row in rows]
        test = [any(label in row[2] for label in labels) for row in rows]
        observed, kappa = agreement(note, test)
        both = sum(a and b for a, b in zip(note, test))
        print(f"{name}: notes {sum(note)}, tests {sum(test)}, both {both}, equal {observed:.3f}, kappa {kappa:.3f}")
    if len(argv) == 2:
        Path(argv[1]).write_text(table(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
