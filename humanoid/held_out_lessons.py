"""Apply the rules of HELD_OUT.md section 5 to the lessons of parts 0 and 0b.

    python held_out_lessons.py <folder> [<folder> ...] [--rooms 910 911 912 913 914]

Each folder is the `--out` of `lessons.py` for one lesson of each arm and room.
The number of a lesson is whole routines alone over each test after the test at 0 minutes.
The number of an arm in a room is over its complete lessons.
`table.py <folder> --goal 0.5` and `table.py <folder> --touches` give the other numbers of the report.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from table import read

ARMS = ("notes", "show", "live")
TESTS = 7  # the test at 0 minutes and one test after each 5 minutes of a lesson of 30 minutes
ROOMS = 5  # the rule over the rooms is written for this number of rooms
AHEAD = 30.0  # points of `notes` above the other arm in one room
START = 0.5  # the test at 0 minutes must be under this share
LESSONS = 3  # lessons of one arm in one room for a result; fewer is an early reading


def lesson(rows: list[dict]) -> tuple[int, int, float] | None:
    """(whole routines, attempts, share at 0 minutes) of one lesson, or None if a test is missing."""
    alone = [r for r in rows if r.get("kind") == "alone"]
    if len(alone) != TESTS:
        return None
    return sum(r["done"] for r in alone[1:]), sum(r["of"] for r in alone[1:]), alone[0]["done"] / alone[0]["of"]


def room(folders: list[Path], number: int) -> tuple[dict[str, tuple[int, int, int]], list[str]]:
    """For each arm (whole routines, attempts, lessons) over the complete lessons of one room, and the notes."""
    total, notes = {}, []
    for arm in ARMS:
        done = of = count = 0
        for folder in folders:
            path = folder / f"{arm}_{number}.jsonl"
            if not path.is_file():
                notes.append(f"{path} is missing")
                continue
            one = lesson(read(path)[0])
            if one is None:
                notes.append(f"{path} has not {TESTS} tests and takes no part")
                continue
            if one[2] >= START:
                notes.append(f"{path} has {one[2]:.0%} at 0 minutes: the check before the comparison fails")
            done, of, count = done + one[0], of + one[1], count + 1
        total[arm] = (done, of, count)
    return total, notes


def ahead(total: dict[str, tuple[int, int, int]], other: str) -> float | None:
    """Points of `notes` above the other arm, or None if one of the two has no complete lesson."""
    if not total["notes"][1] or not total[other][1]:
        return None
    return 100 * (total["notes"][0] / total["notes"][1] - total[other][0] / total[other][1])


def verdict(gaps: list[float | None]) -> str:
    """The sentence over the rooms: it holds at 4 or more rooms and fails at 2 or fewer."""
    if None in gaps:
        return "not complete"
    holds = sum(g >= AHEAD for g in gaps)
    if len(gaps) != ROOMS:
        return f"no verdict, the rule needs {ROOMS} rooms ({holds} of {len(gaps)} rooms hold)"
    answer = "holds" if holds >= 4 else "fails" if holds <= 2 else "is not decided"
    return f"{answer} ({holds} of {len(gaps)} rooms)"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--rooms", type=int, nargs="+", default=[910, 911, 912, 913, 914])
    a = p.parse_args()
    for folder in a.folders:
        if not folder.is_dir():
            raise SystemExit(f"{folder} is not a folder. Give the --out folder of lessons.py.")
    print("| room | notes | show | live | notes above show | notes above live |")
    print("|---|---|---|---|---|---|")
    gaps, notes, least = {"show": [], "live": []}, [], LESSONS
    for number in a.rooms:
        total, new = room(a.folders, number)
        notes += new
        least = min(least, *(count for _, _, count in total.values()))
        cells = [f"{done} of {of} ({done / of:.0%}, lessons: {count})" if of else "no lesson" for done, of, count in total.values()]
        for other in gaps:
            gaps[other].append(ahead(total, other))
        marks = ["no number" if g[-1] is None else f"{g[-1]:+.0f} points, {'holds' if g[-1] >= AHEAD else 'does not hold'}"
                 for g in gaps.values()]
        print(f"| {number} | " + " | ".join(cells + marks) + " |")
    print()
    if least < LESSONS:
        print(f"Early reading: an arm has {least} complete lessons in a room, and a result needs {LESSONS}.")
    print(f"Told is ahead of shown: {verdict(gaps['show'])}.")
    print(f"Told is ahead of trained during the lesson: {verdict(gaps['live'])}.")
    for note in notes:
        print(f"Note: {note}.")


if __name__ == "__main__":
    main()
