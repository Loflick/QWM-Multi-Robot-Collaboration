"""Apply the rules of HELD_OUT.md section 5 to the runs of parts 1 and 3.

    python held_out_recipe.py <folder>

The folder has, for each room R and each repeat k of 0, 1, 2:
`frozen_R_rk.jsonl` and `plain_R_rk.jsonl` (the training records of `consolidate.py`, with the test on the
starts 2,000,000 in the last round) and `report_frozen_R_rk.jsonl` and `report_plain_R_rk.jsonl` (the records
of `elsewhere.py` on the starts 3,000,000).

The number is whole routines of 36 alone, with no note in the input.
"""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

REPEATS = 3
ATTEMPTS = 36
YES = 18  # rule 6.5 by the letter of HELD_OUT.md: each of the three runs of the recipe has this number or more
ABOVE = 5  # the kept run of the recipe must be more than this number above the kept run of plain training
ROOMS = 5  # the rule over the rooms is written for this number of rooms


def alone(path: Path) -> int:
    """Whole routines alone in the last test of one record."""
    if not path.exists():
        raise SystemExit(f"{path.name} is missing; the rule needs each record of a room")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    tests = [r["quiet"] for r in rows if "quiet" in r]
    if not tests:
        raise SystemExit(f"{path.name} has no test alone; this record is not complete")
    test = ast.literal_eval(tests[-1]) if isinstance(tests[-1], str) else tests[-1]
    if test["of"] != ATTEMPTS:
        raise SystemExit(f"{path.name}: the test has {test['of']} attempts, and the rule is written for {ATTEMPTS}")
    return test["done"]


def kept(folder: Path, method: str, room: int) -> tuple[list[int], int, int]:
    """(the three counts on the choice starts, the kept repeat, its count on the report starts)."""
    choice = [alone(folder / f"{method}_{room}_r{k}.jsonl") for k in range(REPEATS)]
    best = max(choice)
    if choice.count(best) != 1:
        raise SystemExit(f"{method} in room {room}: two runs have {best} on the choice starts. "
                         f"Section 5 does not say which run to keep; bring this to the authors")
    k = choice.index(best)
    return choice, k, alone(folder / f"report_{method}_{room}_r{k}.jsonl")


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    folder = Path(sys.argv[1])
    # The rooms print in the order of their numbers.
    rooms = sorted(int(re.fullmatch(r"frozen_(\d+)_r0", p.stem).group(1)) for p in folder.glob("frozen_*_r0.jsonl"))
    if not rooms:
        raise SystemExit(f"{folder} has no record `frozen_R_r0.jsonl`")
    print("| room | recipe, three runs | clear yes (rule 6.5) | recipe, kept run on the report starts "
          "| plain, three runs | plain, kept run on the report starts | recipe above plain | rule |")
    print("|---|---|---|---|---|---|---|---|")
    yes = beats = 0
    for room in rooms:
        recipe, rk, recipe_report = kept(folder, "frozen", room)
        plain, pk, plain_report = kept(folder, "plain", room)
        clear = all(n >= YES for n in recipe)
        ahead = recipe_report - plain_report
        yes += clear
        beats += ahead > ABOVE
        print(f"| {room} | {', '.join(map(str, recipe))} | {'yes' if clear else 'no'} | run {rk}: {recipe_report} "
              f"| {', '.join(map(str, plain))} | run {pk}: {plain_report} | {ahead:+d} "
              f"| {'beats' if ahead > ABOVE else 'does not beat'} |")
    print()
    print(f"Rule 6.5, a clear yes: {yes} of {len(rooms)} rooms.")
    if len(rooms) != ROOMS:
        print(f"{len(rooms)} rooms have records, and the rule needs {ROOMS}. The recipe beats plain training in {beats}.")
        return
    verdict = "holds" if beats >= 4 else "fails" if beats <= 2 else "is open: see which rooms hold"
    print(f'"Faster than plain training in held-out rooms": {verdict} ({beats} of {ROOMS} rooms).')


if __name__ == "__main__":
    main()
