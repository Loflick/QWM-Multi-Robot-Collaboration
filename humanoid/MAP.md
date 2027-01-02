# Map of the folder `humanoid/`

State of 2026-12-31. This page says what each word means, which page answers which question, and what each program
does. Start with `PAPER.md` in the top folder: it has the claims, the evidence, and the weak points. Then use this
map to find the detail.

## 1. The words

| Word | Meaning |
|---|---|
| Brain | The model that controls the robot: a small vision-language model (Qwen3.5-0.8B, 24 text layers) with a layer for the state of the body and a head with 10 outputs. One call gives one command for the next 0.2 s (`brain.py`) |
| Controller | The SONIC whole-body controller of the Unitree G1. It turns a command of the brain into joint targets (`sonic.py`) |
| Room | One seed of the task. A room has six boards on posts, one routine, and one hidden spot on each board |
| Routine | 12 touches of boards in a fixed order. A touch counts when the right palm is within 6 cm of the spot. A wrong touch ends the attempt (`routine.py`, `ROUTINE.md` section 1) |
| Attempt | One try of the routine from a random start on the mat. "Alone" means that the person is silent |
| Whole routine | An attempt with 12 right touches. Each result counts whole routines alone |
| Practice | The training of the brain before each lesson: it learns to do what it hears, from the picture. It uses other rooms (seeds from 10,000) (`practice.py`, `ROUTINE.md` section 5) |
| Lesson | 30 minutes of the time of a person in one room, with a test of 12 attempts alone after each 5 minutes (`lessons.py`, `LESSONS.md` section 2) |
| Person | A program that talks or shows as a person does, with a reaction time and with the errors of a real hearing model (`person.py`, `heard.py`, `LESSONS.md` section 4) |
| Told (`notes`) | The person talks the robot through each step. The robot keeps the words of a step as a note in its input. No weight changes |
| Shown (`show`) | The person says nothing and takes the control when the robot needs it. The weights train on these moments |
| Trained during the lesson (`live`) | The person talks as for the told robot. The weights train at each right touch, and the robot keeps no note |
| Note | The words of one step, as the robot heard them. An exact note is a note that a program writes from the true spot |
| Rehearsal | 24 attempts of the brain with exact notes in one room. The record keeps each moment (`weights.py rehearse`) |
| Recipe (frozen recipe) | The training that moves a routine from the note into the weights: the student drives a part of each attempt, and a program gives the goal of each moment (`consolidate.py`, `WEIGHTS.md` 6.20) |
| Plain training | Training on the rehearsal attempts only, with the outputs of the note-reading brain as goals |
| Student | A brain after the recipe or after plain training. Its test is alone with no note |
| Block | A group of text layers: the first block is layers 0 to 5, the middle block 6 to 17, the last block 18 to 23 |
| Trade | A brain that gets a block from another student, with no training (`mix.py`). The giver gives the block; the receiver is the rest |
| Starts | The numbers that set the start of each test attempt. Tests for a choice use starts from 2,000,000. Report tests use starts from 3,000,000 |
| Rooms of the design | Rooms 900 to 908. Each choice of the method was made there. No number from them is a result of the paper |
| Held-out rooms | Rooms 910 to 914, with the reserves 915 and 916. No design step used them. Each result of the paper comes from them (`HELD_OUT.md`) |
| Check of equal numbers | The unchanged brain with the note in room 902 must give 24 to 29 whole routines of 36 on a machine before its runs count (`HELD_OUT.md` section 3) |
| First machine, second machine | The machine of Munish (Linux), and the machine of Logan (Windows). The second machine fails the check (`HELD_OUT.md` 3.1) |

## 2. Which page answers which question

Read in this order.

| Question | Page | Read |
|---|---|---|
| What does the paper claim, and what is its state? | `../PAPER.md` | all of it |
| What is the hypothesis, and why can it be false? | `PLAN.md` | section 2 |
| What is the task? | `ROUTINE.md` | sections 1 and 5 |
| How does a lesson run, and what does each robot keep? | `LESSONS.md` | sections 1 to 5 |
| What did the lessons give in the rooms of the design? | `LESSONS.md` | section 9, the subsections 9.8 and 9.17 first |
| Which runs give the results of the paper, and by which rules? | `HELD_OUT.md` | all of it; section 5 has the rules, section 7 the results |
| What did the weight work find, in short? | `FINDINGS.md` | sections 2 to 4 |
| How does the narrative of the weight work stand after each test? | `NARRATIVE.md` | sections 1, 8, and 9 |
| What is the method and the number behind one finding? | `WEIGHTS.md` | the section that the finding names (6.x). The page has 3,200 lines; do not read it from the start |
| What did other people do? | `NOVELTY.md`, `WEIGHTS.md` section 7 | 7.1, 7.4, 7.6, 7.7 |
| How is the software set up? | `STACK.md` | section 6 |
| Where did the direction come from? | `SKYDIVE.md`, `TALK_TEST.md` | background only |

## 3. The programs

| Program | What it does |
|---|---|
| `routine.py` | The task: the world and its rules |
| `brain.py` | The brain: picture, words, and state in; one command out |
| `sonic.py`, `arms.py` | The walking controller and the hand targets of the robot |
| `words.py`, `heard.py` | What a person says, the motion that obeys it, and what the robot hears |
| `person.py` | The scripted person |
| `practice.py` | The practice before the lessons, and the robots that run in parallel for each test |
| `lessons.py` | One lesson of one robot in one room |
| `held_out_lessons.py`, `table.py` | The rules of `HELD_OUT.md` section 5 on the lesson records, and the table of one folder |
| `held_out_trades.py` | The rule of `HELD_OUT.md` section 5 on the trade records of part 2 |
| `held_out_recipe.py` | The rules of `HELD_OUT.md` section 5 on the runs of parts 1 and 3: the recipe against plain training |
| `weights.py` | The rehearsal, and the first two rungs of the weight work |
| `consolidate.py` | The recipe and plain training |
| `mix.py` | A brain from blocks of saved students |
| `elsewhere.py` | Tests of a brain alone, with no note and with the note |
| `moved.py`, `stall.py` | Which weights a training changes, and where a student stops |
| `trace_attempt.py` | A record of each moment of an attempt, for the comparison of two machines |
| `check_sonic.py`, `demo_walk.py`, `brain_speed.py`, `hearing_speed.py` | Checks of the setup. They give no result of the paper |

The tests are in `../tests/`. `HELD_OUT.md` section 4 has the command for the tests of this folder; they need no GPU.

## 4. The records

- `results/held_out/lessons_a`, `lessons_b`, and `lessons_c`: one record for each lesson of the three sets (15
  lessons each).
  A row of the kind `alone` is one test: `done` whole routines of `of` attempts, with the reason of each failure.
  The folder names in the first row are short forms, because the records come from another disk.
- `results/held_out/parity_902.jsonl`: the check of equal numbers on the first machine (28 of 36).
- Apply the rules: `python humanoid/held_out_lessons.py humanoid/results/held_out/lessons_a
  humanoid/results/held_out/lessons_b humanoid/results/held_out/lessons_c`.
- `results/held_out/weights`: the records of parts 1 to 3. `frozen_R_rk.jsonl` is run k of the recipe in room R,
  `plain_R_rk.jsonl` is run k of plain training, and `report_..._R_rk.jsonl` is the test of that brain on the report
  starts. `trade_R_low_of_G.jsonl` is the test of one trade. `parts_1_2.log` and `part_3.log` are the logs of the
  launcher, with each rehearsal.
- Apply the rule of the trades: `python humanoid/held_out_trades.py humanoid/results/held_out/weights`.
- Apply the rules of the recipe: `python humanoid/held_out_recipe.py humanoid/results/held_out/weights`.
- A file of weights (`.pt`, 3 GB each) is never in git. The students are on the disk of the first machine.

## 5. The other folders

| Folder | What it is | State |
|---|---|---|
| `qwm/`, `results/`, `docs/`, `viewer/`, `paper/main.tex` | The first direction: a team of robots that moves a payload | Done. Not a part of this paper |
| `lgt/` | A second direction: transfer of a goal in a latent space | Closed with no claim |
| `jev/` | A third direction: a model that labels the failures of robots | Paused. Its record is `jev/LABELS.md` |
| `humanoid/` | This paper | Active |

## 6. How to work with Claude on this folder

Claude Code reads `CLAUDE.md` in the top folder at its start, and that page points here. Some useful requests:

- "Read `PAPER.md` and `humanoid/MAP.md`. Then explain claim 1 and its rule to me, and show me the records behind
  the table of section 3.1."
- "Explain the three robots of a lesson from `humanoid/LESSONS.md` sections 2 to 4, with the code in `lessons.py`."
- "Read `humanoid/HELD_OUT.md`. Apply the rules of section 5 to the records in `humanoid/results/held_out` and
  check each number of `PAPER.md` section 3.1."
- "Take weak point 2 of `PAPER.md` section 4. Read the pages that it names. Argue as a reviewer that it sinks the
  claim, then say which test or which sentence answers it."
- "Find the section of `humanoid/WEIGHTS.md` that has the frozen recipe (6.20) and explain each option of the
  command."
- "Check the six papers of `humanoid/WEIGHTS.md` 7.7 against their full text. Report each sentence of ours that a
  paper does not carry."

Two rules for each answer: a number needs the record or the section that has it, and a number from rooms 900 to 908
is not a result of the paper.
