# The paper: state, plan, and progress

State of 2027-01-02, 12:44. This page is the one place for the state of the paper. Each author reads it first.
Each result changes it, and section 8 has the date of each change. The numbers and the methods are in the folder
`humanoid/`; `humanoid/MAP.md` says where each one is.

- Target: ICML 2027. Abstract: 2027-01-14. Full paper: 2027-01-22. Both are "anywhere on Earth" times.
- Authors: Munish Persaud and Logan Flickinger.
- Branch of the work: `skydive`. The branch `main` gets each milestone.

## 1. The paper in one paragraph

A person teaches a humanoid robot a routine of 12 touches. We compare three robots at equal time of the person. The
first robot is told: the person talks it through the routine, and it keeps the words as a note in its input. The
second robot is shown: the person takes the control and the weights train on these moments. The third robot is told
and its weights train during the lesson. The robot that is told does the routine alone after a few minutes. The
other two do not, in 30 minutes. The second part of the paper asks how the told routine goes into the weights later,
with no more time of the person, and what the weights then hold.

The headline, in the words of Munish (2026-12-29): "Performs sooner because it was told. Technically over time the
robot can be RL'd with a successful recipe."

## 2. What we claim, and the rule for each claim

Each rule is in `humanoid/HELD_OUT.md` section 5. Each rule is in the record before the run that it reads.

| # | Claim | Measure | The claim holds if | The claim fails if |
|---|---|---|---|---|
| 1 | Told is ahead of shown | Whole routines alone over the six tests of a lesson after the test at 0 minutes, three lessons (216 attempts for each robot and room) | The told robot is 30 points or more above the shown robot in 4 or 5 of 5 rooms | This is so in 2 rooms or fewer |
| 2 | Told is ahead of trained during the lesson | The same | The same against the third robot | The same |
| 3 | A recipe moves the told routine into the weights, and plain training does not | Whole routines of 36 alone, with no note in the input | The kept run of the recipe is more than 5 above the kept run of plain training, in 4 or 5 of 5 rooms | This is so in 2 rooms or fewer |
| 4 | The first six layers carry which board is first, and they take this to another robot | First touches of 36 attempts of a robot that got these layers from a robot of another room | 30 or more of 36 first touches are on the board of the giver, in 4 or 5 of 5 trades | This is so in 2 trades or fewer |

Claims 1 and 2 are the headline. Claims 3 and 4 are the second part. The paper can stand on claims 1 and 2 alone. The
second part gets the space that its results earn.

## 3. The evidence now

A number is a result of the paper only if it comes from the held-out rooms 910 to 914. Rooms 900 to 908 are rooms of
the design: we made each choice of the method there. A number from them shows why we expect a result. It is not a
result.

### 3.1 Claims 1 and 2: both hold in the held-out rooms

This is the result by the full rule. Whole routines alone, three lessons (216 attempts for each robot and room).
Source: `python humanoid/held_out_lessons.py humanoid/results/held_out/lessons_a
humanoid/results/held_out/lessons_b humanoid/results/held_out/lessons_c`. The page is `humanoid/HELD_OUT.md` 7.2.

| Room | Told | Shown | Trained during the lesson | Told above shown | Told above trained |
|---|---|---|---|---|---|
| 910 | 165 of 216 (76%) | 2 of 216 (1%) | 0 of 216 (0%) | +75 points, holds | +76 points, holds |
| 911 | 210 of 216 (97%) | 3 of 216 (1%) | 4 of 216 (2%) | +96 points, holds | +95 points, holds |
| 912 | 94 of 216 (44%) | 3 of 216 (1%) | 1 of 216 (0%) | +42 points, holds | +43 points, holds |
| 913 | 120 of 216 (56%) | 8 of 216 (4%) | 0 of 216 (0%) | +52 points, holds | +56 points, holds |
| 914 | 187 of 216 (87%) | 1 of 216 (0%) | 9 of 216 (4%) | +86 points, holds | +82 points, holds |
| All | 776 of 1080 (72%) | 17 of 1080 (2%) | 14 of 1080 (1%) | | |

- Claim 1 holds in 5 of 5 rooms, and claim 2 holds in 5 of 5 rooms. Each rule needs 4. The smallest distance in a
  room is 42 points, and the rule needs 30.
- The test at 0 minutes has 0 whole routines in each of the 45 lessons: each robot needs the lesson.
- The told robot has its first test of 50% or more after 5.0 to 20.9 minutes of the person, in each of its 15
  lessons. No other robot has a test of 50% in one of its 30 lessons. Its best single test is 3 of 12.
- The spread is real. The told robot is under half in room 912 (94 of 216) and near half in room 913. Two lessons
  of one room differ by 15 points at most. The paper must show each room.
- The limits of section 4 stand beside this result: points 1 to 6.

### 3.2 Claim 4: it holds in the held-out rooms

This is the result by the full rule. Source: `python humanoid/held_out_trades.py
humanoid/results/held_out/weights`. The page is `humanoid/HELD_OUT.md` 7.4.

| Receiver | Giver of layers 0 to 5 | Own first board | Board of the giver | First press alone on the board of the giver | Own student alone on its own board |
|---|---|---|---|---|---|
| 910 | 911 | red | white | 36 of 36 | 36 of 36 |
| 911 | 912 | white | purple | 36 of 36 | 36 of 36 |
| 912 | 914 | purple | yellow | 36 of 36 | 36 of 36 |
| 915 | 914 | purple | yellow | 35 of 36 | 36 of 36 |
| 914 | 910 | yellow | red | 36 of 36 | 36 of 36 |

- The prediction holds in 5 of 5 trades (179 of 180 first presses). The rule needs 30 of 36 in 4 trades.
- With the note in its input each receiver presses its own first board, in 36 of 36. The note wins over the layers.
- No receiver finishes a whole routine alone after the trade. The claim is about the first step only.
- Room 913 went out after its rehearsal (11 of 24; the limit is 12), and reserve room 915 took its place. So two
  trades share one giver, room 914. `HELD_OUT.md` 7.4 has the exact change.

### 3.3 Claim 3: it holds by its rule, and the recipe is not reliable

This is the result by the full rule. Source: `python humanoid/held_out_recipe.py
humanoid/results/held_out/weights`. The page is `humanoid/HELD_OUT.md` 7.5. Whole routines alone of 36, with no
note:

| Room | Recipe, three runs | Recipe, kept run on the report starts | Plain, three runs | Plain, kept run on the report starts | Recipe above plain |
|---|---|---|---|---|---|
| 910 | 3, 12, 1 | 17 | 3, 2, 0 | 2 | +15 |
| 911 | 12, 13, 17 | 13 | 1, 0, 0 | 1 | +12 |
| 912 | 0, 15, 0 | 11 | 0, 2, 0 | 2 | +9 |
| 915 | 13, 15, 10 | 17 | 2, 6, 2 | 4 | +13 |
| 914 | 22, 22, 24 | 26 | 0, 1, 0 | 2 | +24 |

- The claim holds in 5 of 5 rooms: the kept run of the recipe is more than 5 above the kept run of plain training.
  The rule needs 4.
- The recipe is not reliable. The clear yes of rule 6.5 (18 or more in each of three runs) holds in room 914 only.
  The kept run is under half in four rooms. Four of 15 runs have 3 or fewer.
- So the paper can say "the recipe moves more of the told routine into the weights than plain training". It cannot
  say "the recipe puts the routine into the weights" without the numbers of each run.
- After the training the use of the note differs by room: in room 911 each run of the recipe has 0 or 1 of 36 with
  the note.

## 4. Weak points, in the order of their weight

This section is for the critique. Each line is a point that a reviewer can make. Add a point when you find one, and
write what answers it.

| # | Weak point | Where to read | State |
|---|---|---|---|
| 1 | The person is a program, not a human. Its words pass through a table of the errors of a real hearing model | `LESSONS.md` section 4, `heard.py` | A limit that the paper states. A spoken lesson by a real person is not ordered |
| 2 | Each robot starts from one practised brain. Its practice taught it to do what it hears. It had no practice in learning from shown motion. A reader can say that the test measures this practice and not the way of teaching | `ROUTINE.md` section 5, `LESSONS.md` section 2 | Open. The paper must say what each robot has at the start |
| 3 | The shown robot and the third robot train only during the 30 minutes. A shown robot that trains after the lesson, with no limit of time, is a stronger opponent | `LESSONS.md` 3.4 and 3.5 | Open decision of the authors (section 6) |
| 4 | The two robots that train have one setting of the training. A reader can ask if another setting closes the distance | `LESSONS.md` 3.5 and 9.5 to 9.15 | Check how the setting was chosen, and say it |
| 5 | The robot gets its true pose in the room. The words "Step N" and "Touched" in its input come from the judge | `FINDINGS.md` section 4 | A limit that the paper states |
| 6 | One room is one routine. Five rooms, three lessons, one robot model, one brain, simulation only | `HELD_OUT.md` section 2 | A limit that the paper states |
| 7 | Claim 3: the recipe and plain training do not use equal data. The recipe adds attempts of the student, and its goals come from a program that reads the true state of the simulator | `NARRATIVE.md` section 7, point 1 | A limit. Its effect is the known effect of training on the states of the learner; the paper does not claim it as new |
| 8 | Claim 3: one set of options gives good and weak runs. The recipe needs a selection step (train three, keep the best on one set of starts, report on another set) | `WEIGHTS.md` 6.27 and 6.60, `HELD_OUT.md` section 5 and 7.5 | The selection step is a fixed part of the rule of part 3. In the held-out rooms the clear yes holds in 1 of 5 rooms, and the kept run is under half in four |
| 9 | Claim 3: a trained robot loses the use of the note. No result shows a robot that keeps old routines in its weights and learns a new one by speech | `NARRATIVE.md` sections 3 and 8 | Not claimed |
| 10 | Claim 4: the test reads the first step only. The trade of layers between trained copies of one model is a known method | `WEIGHTS.md` 6.55, 7.6, and 7.7, `HELD_OUT.md` 7.4 | The paper claims the measurement, not the method. The receivers finish no whole routine after the trade, and two trades share one giver |
| 11 | Novelty: speech for the teaching of robots has much earlier work | `NOVELTY.md`, `WEIGHTS.md` section 7 | Each cited paper needs a check against its full text |

## 5. What the paper does not say

Each of these had a test, and the test did not carry it. The record has the reason.

- "A good run repairs a weak run with no training." 4 of 20 trades repair (`WEIGHTS.md` 6.60).
- "Two good runs of one room share their parts." 5 of 12 trades work (`WEIGHTS.md` 6.54).
- "Block X holds Y" as a rule for each robot. It describes single runs (`WEIGHTS.md` 6.55).
- "The robot keeps old lessons in its weights and still learns by speech." No test carries it
  (`NARRATIVE.md` sections 3 and 8).

## 6. Decisions that are open for the authors

1. Does the shown robot get a second form that trains after the lesson with no limit of time (weak point 3)?
2. Does a real person give a spoken lesson for the paper (weak point 1)? The rule of the university on tests with
   people is not checked.
3. How much space does the second part get? This waits for the results of section 7.
4. Does the paper state the true state of the simulator as a limit of claim 3, or must a method without it come first?
5. The questions of `humanoid/FINDINGS.md` section 6 and `humanoid/NARRATIVE.md` section 6.

## 7. Progress

| Work | Where | State on 2027-01-02, 12:44 | Expected |
|---|---|---|---|
| Lessons, first set (15 lessons) | first machine | Done 2026-12-30. Records in `humanoid/results/held_out/lessons_a` | |
| Lessons, second set | first machine | Done 2026-12-31. Records in `humanoid/results/held_out/lessons_b` | |
| Lessons, third set | first machine | Done 2027-01-01, 00:34. Records in `humanoid/results/held_out/lessons_c` | |
| Result of claims 1 and 2 by the full rule | `HELD_OUT.md` 7.2 | Done. Each claim holds in 5 of 5 rooms | |
| Part 1: one student for each room | first machine | Done 2027-01-01, 07:55. Room 913 is out; reserve room 915 is in (`HELD_OUT.md` 7.3) | |
| Part 2: the five trades (claim 4) | first machine | Done 2027-01-01, 08:46. The claim holds in 5 of 5 trades (`HELD_OUT.md` 7.4) | |
| Part 3: repeats, plain training, report starts (claim 3) | first machine | Done 2027-01-02, 12:42. The claim holds in 5 of 5 rooms; the clear yes holds in 1 of 5 (`HELD_OUT.md` 7.5) | |
| Second machine | | It fails the check of equal numbers in room 902 (`HELD_OUT.md` 3.1). It runs nothing for the paper | |
| Draft of method and setup | Logan | Not started | |
| Critique of the narrative (section 4) | Logan | Not started | |
| Check of the cited papers | Logan | Not started | |

### 7.1 The outline of the paper, and the source of each part

| Part of the paper | Source in `humanoid/` | Who | State |
|---|---|---|---|
| Introduction and the question | `PLAN.md` section 2, this page sections 1 and 2 | Logan | Can start |
| Work of other people | `NOVELTY.md`, `WEIGHTS.md` sections 7.1 to 7.7 | Logan | Can start, with the check of each paper |
| The task and the robot | `ROUTINE.md` sections 1 and 5, `STACK.md` section 1, `routine.py`, `brain.py` | Logan | Can start |
| Three ways to teach | `LESSONS.md` sections 2 to 4, `lessons.py` | Logan | Can start |
| Experiment 1: who performs sooner | `HELD_OUT.md` sections 2, 4 (part 0), 5, and 7.2 | Logan | Can start. The numbers are final (section 3.1) |
| Experiment 2: from the note to the weights | `WEIGHTS.md` 6.20 (the recipe), `HELD_OUT.md` section 4 (parts 1 and 3), section 5, 7.3, and 7.5 | Logan | Can start with the numbers of section 3.3. The authors decide how much this part claims |
| Experiment 3: what the first layers carry | `HELD_OUT.md` section 4 (part 2), section 5, and 7.4 | Logan | Can start. The numbers are final (section 3.2) |
| Limits | `FINDINGS.md` section 4, `HELD_OUT.md` section 5, this page section 4 | Logan | Can start |

The draft goes into a new folder `paper/humanoid/`. The file `paper/main.tex` is the draft of the earlier direction
and stays as it is.

### 7.2 Rules for a number in the paper

1. The number comes from rooms 910 to 914 and from the first machine.
2. Its rule is in `HELD_OUT.md` section 5, and the paper applies the rule by the letter.
3. Each count has its total: "103 of 144", not "72%" alone.
4. Each result has its limits beside it (section 4).
5. A number that no record or log has does not go into a page.

## 8. Changes of this page

- 2026-12-31, 15:05: first version. The weight runs move to the first machine. The records of two lesson sets are in
  the repository.
- 2027-01-01, 00:37: the third lesson set is done. Claims 1 and 2 hold by the full rule, each in 5 of 5 held-out
  rooms (section 3.1). The records of the third set are in the repository. Part 1 of the weight runs is running.
- 2027-01-01, 09:36: parts 1 and 2 are done. Claim 4 holds by the full rule in 5 of 5 trades (section 3.2). Room 913
  is out of the weight parts and reserve room 915 is in. The first students are weak in three of five rooms
  (section 3.3). Part 3 runs.
- 2027-01-02, 12:44: part 3 is done, and each run of `HELD_OUT.md` is done. Claim 3 holds by its rule in 5 of 5 rooms
  (section 3.3). The recipe is not reliable: the clear yes of rule 6.5 holds in room 914 only.
