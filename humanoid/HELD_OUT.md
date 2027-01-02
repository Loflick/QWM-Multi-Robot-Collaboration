# The held-out rooms: a batch for the second machine

State: proposal of 2026-12-27; part 0 added on 2026-12-29, 10:06, on the word of Munish. The rules of section 5 are in
the record before the runs. The authors can change a room or a rule before the first run, and not after it. Part 0
is new and changes no rule of parts 1 to 3.

**Where the batch runs (2026-12-29, 16:16, the word of Munish).** The batch runs on the first machine, not on the
second. It runs in a separate environment that shares no file with the work in the design rooms:

- the code is a new clone of the branch `skydive` at commit `9a319a8`, with no changed file;
- the three folders of section 3 come out of the archive that was made for the second machine (its checksum
  matches);
- the Python environment is new, with the same 101 package versions as the first environment
  (`held_out_versions.txt` has the list, Python 3.12.13, Linux);
- the results go into a new, empty folder.

The unit tests pass in this environment (73 tests). The check of equal numbers of section 3 runs in it before the
first held-out run, by the same rule. The order of the parts and each rule of section 5 stay as written. No run in
rooms 910 to 916 happened before this time.

**The split over two machines (2026-12-29, 19:14, the word of Munish).** The batch is split so that it ends in about
two days.

| Machine | Parts | Time |
|---|---|---|
| First (Munish) | Part 0, then part 0b: the lessons | about 42 hours |
| Second (Logan) | The setup and the check of section 3, then part 1, part 2, part 3: the weights | about 46 hours |

- The second machine runs no lesson. The first machine runs no student, no trade, and no plain training.
- Each rule of section 5 stays as written. Part 0b now runs directly after part 0, because parts 1 and 2 are on the
  other machine.
- The lessons stay in rooms 910 to 914. A reserve room of section 2 changes the rooms of parts 1 to 3 only, and
  the record names it.
- The check of equal numbers passed on the first machine in the new environment: 28 of 36.

## 1. Why this batch

- The headline of the paper (decision of Munish, 2026-12-29): a robot that a person tells the routine performs
  sooner than a robot that the person shows, and sooner than a robot that trains during the lesson. Each lesson
  until now ran in the design rooms 900 to 908 (`LESSONS.md` section 9), and no number from them is a result. Part 0
  measures the headline in the five held-out rooms.
- The weights are the second part of the paper: the right attempts of the told robot teach its weights (parts 1 and
  3), and part 2 shows where one piece of this learning sits.
- The claim about the weights has one fact with content: the first six layers of a trained
  robot decide which board the robot goes to first, and they take this decision to another robot (`WEIGHTS.md` 6.48).
  Each test of this fact used the design rooms 902, 903, and 900. This batch tests it in five rooms that no run has
  used.
- The support claim is "faster than plain training". It needs the frozen recipe against plain training in rooms
  outside the design, with a selection step that does not use the report starts.
- Each saved student of this batch is a new giver and a new receiver for later trades.

## 2. The five tasks

A task is one room: six boards, a routine of 12 touches in a fixed order, and a hidden spot on each board. The room
number is the seed of the room.

| Task | Room | First board of its routine |
|---|---|---|
| 1 | 910 | red |
| 2 | 911 | white |
| 3 | 912 | purple |
| 4 | 913 | green |
| 5 | 914 | yellow |

- The rooms are the next five numbers after the design rooms 900 to 908, with one number left free. I chose them by
  number, before any run in them. I read only the order of each routine, because part 2 needs the first board.
- The practice of the base brain uses seeds from 10,000 on, so the base brain has not seen these rooms.
- Reserve rooms: 915, then 916 (both start with purple). A room goes out only by this rule: its rehearsal has fewer
  than 12 whole routines in 24 attempts. The next reserve room takes its place.

## 3. Setup, and the check of equal numbers

1. Do the setup of `STACK.md` section 6. Torch must be the version of that section.
2. Get three folders that are not in git: the controller (`sonic`, 1.9 GB), the base model (`brain`, 1.7 GB), and
   the brain of practice 9 (`practice9/brain_261min.pt`, 3.4 GB). Munish sends them.
3. Run the unit tests of the summary line in section 4. All must pass.
4. Run the check of equal numbers. The unchanged brain with the note in room 902 must have 24 to 29 whole routines of
   36. Four runs on the first machine gave 24, 27, 27, and 29. If the number is outside, stop and report it. No run
   of section 4 starts before this check passes.

```bash
python -u elsewhere.py $COMMON --out $OUT/parity_902.jsonl --rooms 902 --starts 2000000
```

The record has two parts for the room: `quiet` (the robot alone, no note) and `with_notes`. The check reads
`with_notes`.

### 3.1 The second machine fails the check; each part runs on the first machine (2026-12-31, 14:24)

- The second machine (Windows 11, the same type of GPU) gives 3 of 36 with the note in room 902. It gives 4 of 36
  with each of the 101 package versions of `held_out_versions.txt`, and 5 of 36 with the fast kernels off. The first
  machine gives 28 of 36 in the environment of this batch.
- Equal on the two machines: the SHA-256 of the brain of practice 9, the bytes of the first view of room 902, the 13
  notes of room 902, and the output of the brain in full precision on two fixed inputs (largest difference 0.003).
- The brain on its half-precision path is equal within its noise (14:50). The second machine recorded one
  attempt of room 902 with `trace_attempt.py` (516 moments, steps 1 to 8). The first machine gave each recorded input
  to its brain. The largest output of a moment differs by 0.075 as a mean. The first machine against itself, with one
  and with two moments in a call, differs by 0.089. For the seven outputs that move the robot, the two means are
  0.0019 and 0.0022.
- Not compared at this time: the walking controller and the physics. The cause is not known.
- Decision of Munish, 2026-12-31: parts 1, 2, and 3 run on the first machine after part 0b, in the same environment
  and at the same commit as the lessons. The second machine has no run in rooms 910 to 916.
- This changes the order of the parts and no rule of section 5. In part 3 the six report runs of a room follow the
  trainings of that room.
- No number of the second machine enters a result before its check passes.

## 4. The runs

WARNING: run one GPU job at a time. A run needs about 20 GB of free main memory. Do not start a run under that.

Each command runs in the folder `humanoid/` of the branch `skydive`. `$WORK` is the folder with the three folders of
section 3, and `$OUT` is a new folder for the results. On Linux, set `MUJOCO_GL=egl`. On Windows, leave it out.

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
COMMON="--sonic $WORK/sonic --model $WORK/brain --load $WORK/practice9/brain_261min.pt"
RECIPE="--weights all --soft --rounds 6 --steps 300 --test-each 6 --starts 2000000 --scenes 800 --save"
```

Unit tests, from the top folder of the repository, with no GPU:
`python -m pytest tests/test_start.py tests/test_elsewhere.py tests/test_routine.py tests/test_consolidate.py tests/test_weights.py tests/test_mix.py -q`

### Part 0: told, shown, and trained during the lesson (about 14 hours; this part runs first)

One lesson is 30 minutes of human time with a scripted person, and a test of 12 attempts alone after each 5 minutes
(`LESSONS.md` sections 2 to 4). Three arms: `notes` (the person talks, the robot keeps the words as notes, no weight
changes), `show` (the person takes the control and says nothing, the weights train), and `live` (the person talks,
the weights train at each right touch). For each room N of 910 to 914 and each ARM of `notes`, `show`, `live`:

```bash
python -u lessons.py $COMMON --out $OUT/lessons_a --arm ARM --seed N --ratio 1 --misses 2
```

- A lesson of `notes` takes about 30 minutes, of `show` about 65, of `live` about 75. One room takes about 2.8 hours.
- Each lesson writes `ARM_N.jsonl` and `ARM_N.log` into the folder. `python table.py $OUT/lessons_a` prints the tests.
- The settings are the settings of the lessons in the design rooms, with one change that is fixed here: a robot
  forgets a step at the second wrong touch alone in a row, not at the first (`--misses 2`, each arm; `LESSONS.md`
  sections 9.17 and 9.18).

### Part 0b: two more lessons of each arm and room (about 28 hours; after part 2, before part 3)

The same 15 commands two more times, with `--out $OUT/lessons_b` and `--out $OUT/lessons_c`.

### Part 1: one student for each room (about 7 hours)

For each room N of 910, 911, 912, 913, 914:

```bash
python -u weights.py rehearse $COMMON --out $OUT --seed N
python -u consolidate.py $COMMON --out $OUT --data $OUT/rehearsal_N_12.pkl --name frozen_N_r0 $RECIPE \
  --policy student --share 0.7 --labels program --mean 0.998 --repeat 0
```

- The first command lets the base brain do the routine 24 times with exact notes. It takes about 6 minutes. Count
  the whole routines for the rule of section 2.
- The second command is the frozen recipe of `WEIGHTS.md` 6.20. It takes about 75 minutes with its tests and writes
  the student `frozen_N_r0.pt` (3 GB) and the record `frozen_N_r0.jsonl`.

### Part 2: the first block moves to another robot (about 1.5 hours)

Each receiver gets layers 0 to 5 of the student of the next room. Then it runs alone in its own room.

| Trade | Receiver (the test runs in its room) | Giver of layers 0 to 5 | Its own first board | Predicted first board |
|---|---|---|---|---|
| a | 910 | 911 | red | white |
| b | 911 | 912 | white | purple |
| c | 912 | 913 | purple | green |
| d | 913 | 914 | green | yellow |
| e | 914 | 910 | yellow | red |

For trade a (receiver R = 910, giver G = 911); the other four change the two numbers:

```bash
python mix.py --load $OUT/frozen_R_r0.pt --weights $OUT/frozen_G_r0.pt \
  --only layer00 layer01 layer02 layer03 layer04 layer05 --out $OUT/trade_R_low_of_G.pt
python -u elsewhere.py $COMMON --weights $OUT/trade_R_low_of_G.pt --out $OUT/trade_R_low_of_G.jsonl --rooms R --starts 2000000
```

If a reserve room replaces a room, its giver is the next room in the list whose first board differs from its own.

### Part 3: repeats, plain training, and the report starts (about 37 hours)

For each room N, two more runs of the recipe and three runs of plain training:

```bash
python -u consolidate.py $COMMON --out $OUT --data $OUT/rehearsal_N_12.pkl --name frozen_N_r1 $RECIPE \
  --policy student --share 0.7 --labels program --mean 0.998 --repeat 1 --no-start
# the same with r2 and --repeat 2
python -u consolidate.py $COMMON --out $OUT --data $OUT/rehearsal_N_12.pkl --name plain_N_r0 $RECIPE \
  --policy teacher --repeat 0 --no-start
# the same with r1 and r2
```

Then each of the 30 saved students runs on a second set of starts, about 12 minutes each:

```bash
python -u elsewhere.py $COMMON --weights $OUT/NAME.pt --out $OUT/report_NAME.jsonl --rooms N --starts 3000000
```

The disk needs about 110 GB for the 30 students and the 5 trades.

## 5. The rules, before the runs

**Parts 0 and 0b.** The number of a lesson is whole routines alone over each test after the test at 0 minutes (6
tests, 72 attempts). This is the area under the curve of `PLAN.md` section 4 as a mean. The number of an arm in a
room is over its three lessons (216 attempts).

- The check before the comparison: the test at 0 minutes has under 50% of whole routines in each room. The robot
  must need the lesson.
- "Told is ahead of shown" holds in a room if `notes` is 30 points or more above `show`. "Told is ahead of trained
  during the lesson" holds in a room if `notes` is 30 points or more above `live`. Two lessons of one setting
  differed by 13 points at most for `notes` in the design rooms.
- Each sentence holds for the held-out rooms at 4 or 5 of 5 rooms. It fails at 2 or fewer.
- A second of control of the person who shows counts as one second. This is the best case for showing.
- The numbers after part 0 alone (one lesson for each arm and room) are an early reading and carry this name.
- `held_out_lessons.py <folder> [<folder> ...]` applies these rules to the records. The program is in the
  repository before the first record comes back.
- Each report also gives: the right touches alone, the human minutes until the first test with 50% or more, and the
  words of the person.

**Limits of parts 0 and 0b to state with each result.** The person is a program, not a human. Its words pass
through a table of the errors of a real hearing model. The robot gets its true pose. One room is one routine.

**Part 2.** The number is first touches of the 36 attempts alone.

- A prediction holds if 30 or more of 36 attempts touch the predicted board first.
- "The first block carries the first board in held-out rooms" holds if 4 or 5 of the 5 predictions hold. It fails at
  2 or fewer. At 3 the record says which trades hold.
- A receiver whose own student has no touch in most attempts is reported with this fact. Its trade still counts.

**Part 3.** The number is whole routines of 36 alone.

- Rule 6.5 of `WEIGHTS.md`, by the letter: the recipe has a clear yes in a room if each of its three runs has 18 or
  more of 36 on starts 2,000,000.
- The selection step: of the three runs of one method in one room, keep the run with the most whole routines on
  starts 2,000,000. Report this run on starts 3,000,000. The report starts play no part in the choice.
- The recipe beats plain training in a room if its kept run has more than 5 whole routines above the kept run of
  plain training, on starts 3,000,000. The noise of one test is about 4 of 36.
- "Faster than plain training in held-out rooms" holds at 4 or 5 of 5 rooms. It fails at 2 or fewer.

**Limits to state with each result.** The recipe and plain training do not use equal data: the recipe adds attempts
of the student and goals of a program that reads the true state of the simulator. Both methods lose the use of the
note. One test of one brain has a noise of about 4 of 36.

## 6. What comes back

- Each `.jsonl` record and each log, with the folders of the lessons, as one archive to Munish. No `.pt` file goes
  into git. The records of part 0 come back first, before part 1 starts.
- The count of whole routines of each rehearsal.
- The number of the check of equal numbers.
- The students stay on the disk of the second machine for later trades.

## 7. Results

### 7.1 Part 0, the first lesson of each arm and room: an early reading (2026-12-30, 10:42)

This is an early reading by the words of section 5: each arm has one lesson in each room, and a result needs
three. The two more lessons of part 0b run now on the first machine.

The runs use the clone at commit `9a319a8` in the separate environment. The check of equal numbers gives 28 of 36.
`held_out_lessons.py` makes the first table. `table.py` with `--goal 0.5` makes the minutes.

Whole routines alone in the 6 tests after the test at 0 minutes (72 attempts):

| room | first board | told (`notes`) | shown (`show`) | trained during the lesson (`live`) | told above shown | told above trained |
|---|---|---|---|---|---|---|
| 910 | red | 52 (72%) | 0 (0%) | 0 (0%) | +72 points | +72 points |
| 911 | white | 71 (99%) | 0 (0%) | 2 (3%) | +99 points | +96 points |
| 912 | purple | 36 (50%) | 0 (0%) | 1 (1%) | +50 points | +49 points |
| 913 | green | 43 (60%) | 5 (7%) | 0 (0%) | +53 points | +60 points |
| 914 | yellow | 67 (93%) | 0 (0%) | 2 (3%) | +93 points | +90 points |
| all | | 269 of 360 (75%) | 5 of 360 (1%) | 5 of 360 (1%) | | |

**The rules of section 5, applied to one lesson.** The test at 0 minutes has 0 whole routines for each arm in each
room, so each room passes the check "under 50%". "Told is ahead of shown" holds in 5 of 5 rooms. "Told is ahead of
trained during the lesson" holds in 5 of 5 rooms. The smallest distance is 49 points, and the rule needs 30.

**The time to the first good test.** The robot that is told has its first test of 50% or more after 10.6, 7.2,
5.6, 5.2, and 5.2 minutes of human time. No other arm has a test of 50% in 30 minutes. The best single test of
another arm is 25% (shown, room 913, at 30 minutes).

**Right touches.** In the last test the shown robot has 10 to 56% right touches and the robot that trains during
the lesson has 0 to 35%. Each learns a part of the routine and finishes almost no whole routine.

**The spread of the robot that is told.** Rooms 912 and 913 are weaker: single tests are between 33% and 92%.
Rooms 911 and 914 are at 92% or more in each test after the first lesson time.

**One stop.** At 07:02 the available main memory was under 9 GB because of another program on the machine. The
launcher stopped the lesson of `notes` in room 914 and started it again from its start. The stopped record is in
the folder `stopped` and is in no count.

**Limits.** A program plays the person. The words go through a table of real hearing errors. The robot gets its
true pose. The shown robot trains only during the lesson.

### 7.2 Parts 0 and 0b, three lessons of each arm and room: the result (2027-01-01, 00:36)

This is the result by the words of section 5: each arm has three lessons in each room. The third set ends at 00:34
on 2027-01-01. All 45 lessons use the clone at commit `9a319a8` in the separate environment on the first machine.

`python humanoid/held_out_lessons.py humanoid/results/held_out/lessons_a humanoid/results/held_out/lessons_b
humanoid/results/held_out/lessons_c` makes the table. `table.py` with `--goal 0.5` makes the minutes.

Whole routines alone in the 6 tests after the test at 0 minutes, three lessons (216 attempts):

| room | first board | told (`notes`) | shown (`show`) | trained during the lesson (`live`) | told above shown | told above trained |
|---|---|---|---|---|---|---|
| 910 | red | 165 (76%) | 2 (1%) | 0 (0%) | +75 points, holds | +76 points, holds |
| 911 | white | 210 (97%) | 3 (1%) | 4 (2%) | +96 points, holds | +95 points, holds |
| 912 | purple | 94 (44%) | 3 (1%) | 1 (0%) | +42 points, holds | +43 points, holds |
| 913 | green | 120 (56%) | 8 (4%) | 0 (0%) | +52 points, holds | +56 points, holds |
| 914 | yellow | 187 (87%) | 1 (0%) | 9 (4%) | +86 points, holds | +82 points, holds |
| all | | 776 of 1080 (72%) | 17 of 1080 (2%) | 14 of 1080 (1%) | | |

**The rules of section 5.**

- The check: the test at 0 minutes has 0 whole routines in each of the 45 lessons. Each room passes "under 50%".
- "Told is ahead of shown" holds in 5 of 5 rooms. The rule needs 4.
- "Told is ahead of trained during the lesson" holds in 5 of 5 rooms. The rule needs 4.
- The smallest distance is 42 points (room 912, told above shown). The rule needs 30.

**The three lessons of the robot that is told**, whole routines of 72:

| room | first set | second set | third set | largest distance between two lessons |
|---|---|---|---|---|
| 910 | 52 | 51 | 62 | 15 points |
| 911 | 71 | 69 | 70 | 3 points |
| 912 | 36 | 29 | 29 | 10 points |
| 913 | 43 | 42 | 35 | 11 points |
| 914 | 67 | 63 | 57 | 14 points |

Section 5 gives 13 points as the largest distance between two lessons in the design rooms. Two held-out rooms are
above it (15 and 14 points). The smallest distance to another arm is 42 points, so the spread does not change a
rule.

**The time to the first good test.** The robot that is told has its first test of 50% or more after these minutes
of human time:

| room | first set | second set | third set |
|---|---|---|---|
| 910 | 10.6 | 8.2 | 5.1 |
| 911 | 7.2 | 6.9 | 8.0 |
| 912 | 5.6 | 11.1 | 20.9 |
| 913 | 5.2 | 5.1 | 11.0 |
| 914 | 5.2 | 5.0 | 5.3 |

No other arm has a test of 50% in one of its 30 lessons. The best single test of another arm is 3 of 12 (shown:
room 913 in the first set, room 912 in the second set, room 911 in the third set; trained during the lesson: room
914 in the second set).

**The weak rooms.** The robot that is told finishes under half of its attempts in room 912 (94 of 216) and a little
over half in room 913 (120 of 216). In room 912 one test of the second set has 0 of 12 at 33 minutes. The paper
shows each room and does not give the mean alone.

**Right touches, third set.** In the last test the shown robot has 19 to 41% right touches and the robot that
trains during the lesson has 12 to 58%. Each learns a part of the routine and finishes almost no whole routine. The
robot that is told has 65 to 100%.

**Stops.** The launcher stops a lesson when the available main memory is under 9 GB, and starts it again from its
start. It cannot read a result. The first set has one stop (7.1). The second set has five stops: `live` in room 912
one time, `notes` in room 913 one time, `show` in room 913 one time, and `live` in room 913 two times. The third
set has no stop. Each stopped record is in the folder `stopped` on the first machine and is in no count.

**Limits.** A program plays the person. The words go through a table of real hearing errors. The robot gets its
true pose. One room is one routine. The shown robot and the robot that trains during the lesson train only during
the lesson. Each robot starts from one practised brain.

### 7.3 Part 1, the rehearsals and the first student of each room (2027-01-01, 09:36)

Part 1 starts at 00:35 on 2027-01-01 and ends at 07:55, with no stop. The records are in
`results/held_out/weights`: `parts_1_2.log` has each rehearsal, and the last round of `frozen_R_r0.jsonl` has the
two tests of each student. The tests use the starts 2,000,000.

| room | first board | rehearsal with the note, of 24 | first student alone, of 36 | first student with the note, of 36 |
|---|---|---|---|---|
| 910 | red | 22 | 3 | 14 |
| 911 | white | 22 | 12 | 0 |
| 912 | purple | 12 | 0 | 5 |
| 913 | green | 11 | the room goes out | |
| 915 | purple | 20 | 13 | 26 |
| 914 | yellow | 22 | 22 | 32 |

**Room 913 goes out** by the rule of section 2: its rehearsal has fewer than 12 whole routines in 24 attempts.
Reserve room 915 takes its place in parts 1 to 3. The lessons of 7.2 keep room 913.

**This table is no result of part 3.** The rule of part 3 reads three runs of the recipe and three runs of plain
training for each room. Here each room has one run. One of the five first students has 18 or more of 36 alone
(room 914). Room 912 has 0 of 36. The student of room 911 finishes 0 of 36 with the note: it lost the use of the
note.

### 7.4 Part 2, the five trades: the result (2027-01-01, 09:36)

This is the result by the words of section 5. Part 2 runs from 07:55 to 08:46 on 2027-01-01.

`python humanoid/held_out_trades.py humanoid/results/held_out/weights` makes the table. The program is new: it
came into the repository after the run. It counts by the words of section 5 and of the judge in `routine.py`: an
attempt with one touch or more has its first press on its own first board, and an attempt with no touch has its
first press on the board that its reason names.

| receiver | giver of layers 0 to 5 | own first board | predicted first board | first press alone, of 36 | own student alone | first press with the note | whole routines alone | rule |
|---|---|---|---|---|---|---|---|---|
| 910 | 911 | red | white | white 36 | red 36 | red 36 | 0 | holds |
| 911 | 912 | white | purple | purple 36 | white 36 | white 36 | 0 | holds |
| 912 | 914 | purple | yellow | yellow 36 | purple 36 | purple 36 | 0 | holds |
| 915 | 914 | purple | yellow | yellow 35, no touch 1 | purple 36 | purple 36 | 0 | holds |
| 914 | 910 | yellow | red | red 36 | yellow 36 | yellow 36 | 0 | holds |

**The rule of section 5.** A prediction holds at 30 or more of 36. Each of the 5 predictions holds, with 179 of
180 first presses on the predicted board. "The first block carries the first board in held-out rooms" holds (5 of
5; the rule needs 4).

**The own students.** Each own student presses its own first board first in 36 of 36 attempts alone. No receiver
has a student with no touch in most attempts.

**The changes against the table of section 4.** Room 913 is out, so two trades change. The launcher had this case
in its code before the first student existed.

- Receiver 915 takes the place of receiver 913, and its giver is room 914. This is the sentence of section 4 for a
  reserve room.
- Receiver 912 had room 913 as its giver. Room 915 in that place has the first board of room 912 (purple), so that
  trade predicts nothing. The launcher gives receiver 912 the next room with another first board, room 914.
  Section 4 has this sentence for the reserve room only; the launcher uses it for each receiver.
- So two trades have one giver (room 914), and the five trades have four givers.

**What the record also shows, outside the rule.**

- With the note in its input each receiver presses its own first board first, in 36 of 36 attempts of each trade.
  The note decides the first board when it is there, and the first six layers decide it when it is not.
- No receiver finishes a whole routine alone after the trade (0 of 36 in each trade). With the note the receivers
  finish 8, 0, 16, 13, and 3 of 36. The trade moves the first board and breaks the routine after it.

**Limits.** The test reads the first step only. Each student comes from one practised brain and from one recipe,
so the trade is between trained copies of one model. Each room has one student at this time. The trade of layers
between such copies is a known method; the result is the measurement.

### 7.5 Part 3, the recipe against plain training: the result (2027-01-02, 12:44)

This is the result by the words of section 5. Part 3 runs from 08:46 on 2027-01-01 to 12:42 on 2027-01-02, with
no stop. Each room has three runs of the recipe and three runs of plain training. The rooms are 910, 911, 912,
914, and reserve room 915 in the place of room 913 (7.3).

`python humanoid/held_out_recipe.py humanoid/results/held_out/weights` makes the table. The program is new: it
came into the repository after the run, and it applies the three rules of section 5 by the letter. The records
are in `results/held_out/weights`.

Whole routines alone of 36, with no note in the input:

| room | recipe, three runs (starts 2,000,000) | clear yes (rule 6.5) | recipe, kept run on starts 3,000,000 | plain, three runs (starts 2,000,000) | plain, kept run on starts 3,000,000 | recipe above plain | rule |
|---|---|---|---|---|---|---|---|
| 910 | 3, 12, 1 | no | run 1: 17 | 3, 2, 0 | run 0: 2 | +15 | beats |
| 911 | 12, 13, 17 | no | run 2: 13 | 1, 0, 0 | run 0: 1 | +12 | beats |
| 912 | 0, 15, 0 | no | run 1: 11 | 0, 2, 0 | run 1: 2 | +9 | beats |
| 915 | 13, 15, 10 | no | run 1: 17 | 2, 6, 2 | run 1: 4 | +13 | beats |
| 914 | 22, 22, 24 | yes | run 2: 26 | 0, 1, 0 | run 1: 2 | +24 | beats |

**The rules of section 5.**

- Rule 6.5, by the letter: a clear yes needs 18 or more of 36 in each of the three runs of the recipe. It holds in
  1 of 5 rooms (room 914). The recipe has no clear yes in rooms 910, 911, 912, and 915.
- The selection step: the kept run has the most whole routines on the starts 2,000,000. No room has two runs with
  one best number.
- "Faster than plain training in held-out rooms" holds: the kept run of the recipe is more than 5 above the kept
  run of plain training in 5 of 5 rooms (the rule needs 4). The smallest distance is 9 (room 912).

**The level.** The kept run of the recipe finishes 11 to 26 of 36 alone on the report starts. It is under half in
four rooms (17, 13, 11, and 17 of 36). Of the 15 runs of the recipe, 3 have 18 or more on the starts 2,000,000 (each
of them in room 914), and 4 have 3 or fewer. Each of the 15 runs of plain training has 6 or fewer.

**Each run on the report starts**, whole routines alone of 36:

| room | recipe, runs 0, 1, 2 | plain, runs 0, 1, 2 |
|---|---|---|
| 910 | 6, 17, 0 | 2, 0, 0 |
| 911 | 8, 10, 13 | 1, 0, 0 |
| 912 | 4, 11, 0 | 0, 2, 0 |
| 915 | 19, 17, 7 | 3, 4, 1 |
| 914 | 21, 23, 26 | 0, 2, 0 |

**The use of the note after the training**, whole routines of 36 with the note, on the report starts. In the
rehearsal the brain with the note and with no training has 22, 22, 12, 20, and 22 of 24 (rooms 910, 911, 912, 915,
914).

| room | recipe, runs 0, 1, 2 | plain, runs 0, 1, 2 |
|---|---|---|
| 910 | 10, 28, 9 | 12, 24, 29 |
| 911 | 0, 1, 0 | 10, 0, 0 |
| 912 | 7, 2, 1 | 12, 14, 22 |
| 915 | 25, 25, 21 | 11, 5, 17 |
| 914 | 36, 23, 27 | 19, 23, 12 |

In room 911 each run of the recipe has 0 or 1 of 36 with the note. The loss of the note differs by room and by
run.

**A note on rule 6.5.** `WEIGHTS.md` 6.20 reads rule 6.5 with three parts, and its first part is relative: the
student alone has at least half of the whole routines of the brain with the note in that room. Section 5 of this
page, written before the runs, has the flat number 18. The result above uses section 5 by the letter.

**Limits.** The recipe and plain training do not use equal data: the recipe adds attempts of the student and
goals of a program that reads the true state of the simulator. Both methods lose a part of the use of the note.
One test of one brain has a noise of about 4 of 36. The selection step keeps one run of three. Room 915 stands in
the place of room 913. Each student starts from one practised brain.

