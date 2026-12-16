"""Compare the notes of two persons on the Deliver clips with each other and with the draft written tests.

Usage: deliver_notes_check.py <run folder> [<output file>]

The run folder holds <body>_s0/results/scenes_development.npz for each body: the records that the
page of clips was made from (jev/workshop/notes/deliver_door_s0/). Clip <body>-<n> is failed scene
number n of that record in scene order, as notes_page.py made it.

CODED holds a reading of the free notes of each person by Claude. It is not the label list and not
the work of a person. The rule of the reading, from the words of a note only:
  stuck       the robot or a crate is stuck at, on, or between obstacles, or cannot get past one
  knocks_out  a crate leaves its goal: nudged out, taken out, or removed
  confused    confused, lost, loses track or focus, erratic, circles, cannot find, cannot decide
  time        the note names the time only
A note with none of these has no theme. In the notes of Munish, "its position" and "the zone" are
read as the goal, "knocks a crate out of the way" is read as a crate that leaves its goal, "loops"
is read as circles, and "stuck" counts with no obstacle named.

The script prints the agreement of each reading with the tests of deliver_labels.py, and the
agreement of the two readings with each other. With an output file it also writes one row for each
clip. It reads the records only.
"""
import sys
from pathlib import Path

import numpy as np

import deliver_labels as dl

BODIES = ("omni", "diff", "car", "reach", "fork")
S, K, C, T = "stuck", "knocks_out", "confused", "time"
CODED = {
    "Logan": {
        "omni": [[S], [S], [S], [S], [S], [C], [S, C], [T], [C], [S], [S], [S]],
        "diff": [[S], [K, C], [C], [C], [S], [C], [C], [S], [S], [S], [C], [C]],
        "car": [[C], [C, K], [S], [C], [C, K, S], [C], [S], [S], [C], [S], [C], [S]],
        "reach": [[S], [S], [S, C], [S, C], [S], [S, C], [C], [S], [S, C], [K], [S], [K]],
        "fork": [[T], [C], [S], [S], [C], [K, C], [T], [C], [C], [C, K], [S], [C]],
    },
    "Munish": {
        "omni": [[S], [S], [S], [S], [S], [S], [S], [T], [], [S], [S], [K, S]],
        "diff": [[S], [K], [K], [C], [C], [K], [], [], [S], [S], [K], [C]],
        "car": [[K], [K], [S, K], [K, C], [K], [S, K], [K], [S], [C], [S], [C], [S]],
        "reach": [[S], [S], [S], [S], [S], [S], [C], [S], [S, K], [K], [S], [S, K]],
        "fork": [[C], [C], [S], [S], [C, K], [K], [K], [S], [K], [K, S], [S], [K]],
    },
}
PERSONS = tuple(CODED)
CLIPS = 12
# (name of the row, the codes of the notes that count, the labels of the tests that count)
PAIRS = (
    ("stuck", (S,), ("stuck",)),
    ("knocks_out", (K,), ("knocks_out",)),
    ("confused against fumbles", (C,), ("fumbles",)),
    ("confused or knocks_out against fumbles or knocks_out", (C, K), ("fumbles", "knocks_out")),
)

Row = tuple[str, dict[str, list[str]], dict[str, int]]


def agreement(first: list[bool], second: list[bool]) -> tuple[float, float]:
    """Return the share of equal answers and Cohen's kappa of two yes or no lists."""
    a, b = np.asarray(first, dtype=bool), np.asarray(second, dtype=bool)
    observed = float((a == b).mean())
    chance = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return observed, (observed - chance) / (1 - chance) if chance < 1 else float("nan")


def clip_rows(run: Path) -> list[Row]:
    """Return (clip name, codes of the note of each person, labels of the tests with their steps) for each clip."""
    rows = []
    for body in BODIES:
        record = dl.load_record(str(run / f"{body}_s0" / "results" / "scenes_development.npz"))
        failed = np.flatnonzero(~record["success"].astype(bool))
        if len(failed) < CLIPS:
            raise dl.LabelError(f"The record of {body} has {len(failed)} failed scenes and the notes have "
                                f"{CLIPS} clips. Nothing was compared. Pass the run folder of the page of clips.")
        for n in range(CLIPS):
            codes = {person: CODED[person][body][n] for person in PERSONS}
            rows.append((f"{body}-{n + 1:02d}", codes, dl.label_scene(record, int(failed[n]))))
    return rows


def line(name: str, first: list[bool], second: list[bool]) -> str:
    observed, kappa = agreement(first, second)
    both = sum(a and b for a, b in zip(first, second))
    return f"{name}: first {sum(first)}, second {sum(second)}, both {both}, equal {observed:.3f}, kappa {kappa:.3f}"


def table(rows: list[Row]) -> str:
    out = ["# The notes of two persons and the draft written tests, clip by clip", "",
           "`jev/workshop/deliver_notes_check.py` made this file. The columns of the persons are a reading of",
           "the free notes by Claude (the rule is at the top of that script). The last column is the result of",
           "the draft tests of `jev/workshop/deliver_labels.py` on the state of the simulator.", "",
           f"| Clip | {' | '.join(f'Note of {person}' for person in PERSONS)} | Draft tests (step of the first fault) |",
           "|---|" + "---|" * (len(PERSONS) + 1)]
    for name, codes, labels in rows:
        notes = " | ".join(", ".join(codes[person]) or "no theme" for person in PERSONS)
        tests = ", ".join(f"{label} {step}" for label, step in sorted(labels.items(), key=lambda kv: kv[1]))
        out.append(f"| {name} | {notes} | {tests or 'none'} |")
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
    for person in PERSONS:
        print(f"The notes of {person} (first) against the tests (second)")
        for name, codes, labels in PAIRS:
            note = [any(c in row[1][person] for c in codes) for row in rows]
            test = [any(label in row[2] for label in labels) for row in rows]
            print("  " + line(name, note, test))
    print(f"The notes of {PERSONS[0]} (first) against the notes of {PERSONS[1]} (second)")
    for code in (S, K, C, T):
        print("  " + line(code, *([code in row[1][person] for row in rows] for person in PERSONS)))
    if len(argv) == 2:
        Path(argv[1]).write_text(table(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
