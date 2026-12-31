# CLAUDE.md

Project scope. This file gives the state of the repository to each session.

## What this repository is now

The active work is one paper for ICML 2027 (abstract 2027-01-14, full paper 2027-01-22): a person teaches a
simulated humanoid a routine of 12 touches, and a robot that is told the routine performs sooner than a robot that
is shown it or that trains during the lesson. The work is in the folder `humanoid/`.

## Read first

1. `PAPER.md`: the claims, the rule for each claim, the evidence, the weak points, and the progress.
2. `humanoid/MAP.md`: the words, which page answers which question, and what each program does.

Do not read `humanoid/WEIGHTS.md` from its start: it has 3,200 lines. Go to the section that a page names.

## Rules of the record

- A result of the paper comes from the held-out rooms 910 to 914. Rooms 900 to 908 are rooms of the design, and a
  number from them is not a result.
- Each rule of a result is in `humanoid/HELD_OUT.md` section 5, in the record before its run. Do not change a rule,
  a room, a seed, or a limit after a run. Bring a wish for a change to the two authors.
- State a number only if a record or a named section has it. Give each count with its total.
- When a test does not carry a claim, the page says so and the claim goes out. `PAPER.md` section 5 has the list.
- No file of weights and no large data file goes into git. No key and no local folder path goes into a tracked file.
- The pages use short sentences in the active voice and the present tense. Keep this style in an edit.
- Update `PAPER.md` sections 7 and 8 when the state of a work item changes.

## The other folders

`qwm/`, `lgt/`, and `jev/` are earlier directions. `humanoid/MAP.md` section 5 has their state. Do not use their
numbers for this paper.
