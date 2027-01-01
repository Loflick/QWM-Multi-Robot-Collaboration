"""Apply the rule of HELD_OUT.md section 5 to the trades of part 2.

    python held_out_trades.py <folder>

The folder has one record `trade_R_low_of_G.jsonl` of `elsewhere.py` for each trade: the student of room R with
layers 0 to 5 of the student of room G, alone in room R. If the folder has `frozen_R_r0.jsonl`, the table also
gives the first board of the own student of room R.

The number of a trade is the attempts alone, of 36, whose first press is on the first board of room G.
The judge of `routine.py` counts a touch only on the right board at its spot, and it names the board of a press
that it refuses. So an attempt with one touch or more has its first press on the first board of its own room, and
an attempt with no touch has its first press on the board that its reason names.
"""
from __future__ import annotations

import ast
import collections
import json
import re
import sys
from pathlib import Path

FIRST = {910: "red", 911: "white", 912: "purple", 913: "green", 914: "yellow", 915: "purple", 916: "purple"}
ATTEMPTS = 36
HOLDS = 30  # attempts of 36 whose first press is on the predicted board
TRADES = 5  # the rule over the trades is written for this number of trades


def first_boards(test: dict | str, own: str) -> collections.Counter:
    """Count the board of the first press of each attempt of one test."""
    test = ast.literal_eval(test) if isinstance(test, str) else test
    if not len(test["touches"]) == len(test["reasons"]) == test["of"] == ATTEMPTS:
        raise SystemExit(f"a test does not have {ATTEMPTS} attempts with a reason each; this record is not complete")
    count: collections.Counter = collections.Counter()
    for touches, reason in zip(test["touches"], test["reasons"]):
        if touches >= 1:
            count[own] += 1
        elif reason.startswith("touched "):
            count[reason.split()[1]] += 1
        else:
            count[reason] += 1
    return count


def last_test(path: Path, key: str) -> dict | str:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if key in r]
    if not rows:
        raise SystemExit(f"{path.name} has no test `{key}`; this record is not complete")
    return rows[-1][key]


def show(count: collections.Counter) -> str:
    return ", ".join(f"{board} {n}" for board, n in count.most_common())


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    folder = Path(sys.argv[1])
    trades = sorted(folder.glob("trade_*_low_of_*.jsonl"))
    if not trades:
        raise SystemExit(f"{folder} has no record `trade_R_low_of_G.jsonl`")
    print("| receiver | giver | own first board | predicted first board | first press alone | own student alone "
          "| first press with the note | rule |")
    print("|---|---|---|---|---|---|---|---|")
    held = 0
    for path in trades:
        receiver, giver = (int(x) for x in re.fullmatch(r"trade_(\d+)_low_of_(\d+)", path.stem).groups())
        own, predicted = FIRST[receiver], FIRST[giver]
        if own == predicted:
            raise SystemExit(f"{path.name}: the two rooms have one first board; this trade predicts nothing")
        alone = first_boards(last_test(path, "quiet"), own)
        noted = first_boards(last_test(path, "with_notes"), own)
        student = folder / f"frozen_{receiver}_r0.jsonl"
        before = show(first_boards(last_test(student, "quiet"), own)) if student.exists() else "no record"
        ok = alone[predicted] >= HOLDS
        held += ok
        print(f"| {receiver} | {giver} | {own} | {predicted} | {predicted} {alone[predicted]} of {ATTEMPTS} ({show(alone)}) "
              f"| {before} | {show(noted)} | {'holds' if ok else 'does not hold'} |")
    print()
    if len(trades) != TRADES:
        print(f"{len(trades)} trades have a record, and the rule needs {TRADES}. {held} of {len(trades)} predictions hold.")
        return
    verdict = "holds" if held >= 4 else "fails" if held <= 2 else "is open: see which trades hold"
    print(f'"The first block carries the first board in held-out rooms": {verdict} ({held} of {TRADES} predictions).')


if __name__ == "__main__":
    main()
