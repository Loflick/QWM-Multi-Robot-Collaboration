# The lessons: talking against showing on the humanoid

Status: design of 2026-12-17, changed on 2026-12-18. The first lessons ran on 2026-12-18 (section 9; the summary
is section 9.8). They are for the design and do not count. `PLAN.md` section 4 orders this test
and has its gate. The task is in `ROUTINE.md`. The code is `lessons.py`, with the arms `notes`, `live`, `live_late`, `show`, and
`show_rough`. The arm `after` has no code yet.

## 1. The question

A robot that understands words meets a routine that only one person knows. How much time of this person does it need until it does the
whole routine alone, with the person silent? We compare live speech, late speech, showing, and notes.

## 2. One lesson

- One seed is one room with one routine: the places, the order, and the hidden spots stay the same in all attempts. The robot starts each
  attempt on the mat, with a random heading and a shift of at most 15 cm.
- All arms start from the same practised brain (`practice.py`). It never saw this room.
- The robot tries the routine again and again. An attempt ends at a wrong touch, at a fall, after 60 s without a touch, or when the routine
  is complete.
- After each 5 minutes of human time, the robot does 12 attempts alone in the same room, with other starts. These attempts cost no human
  time and give no training.

## 3. The arms

| Arm | What the person does | What the robot keeps | Weights change |
|---|---|---|---|
| `live` | Speaks when the robot visibly needs it | The moments of each step that ended right, each with a label | At each right touch |
| `live_late` | The same | The same | After the attempt |
| `after` | Watches. Then says one sentence for each wrong part, at most 5, with the exact moment | Not designed in detail | After the attempt |
| `show` | Says nothing. Takes the control when the robot visibly needs it, until the touch | The moments in which the person had the control, with its commands | At each right touch |
| `notes` | Speaks as in `live` | The words of each step as a note in the input | Never |

### 3.1 The note of a step

The words that the robot hears in a step that ends with a right touch are the note of this step. The robot keeps them as it heard them,
with the errors of the hearing. A newer note of a step replaces the older one. The way home after the last touch has a note too.

### 3.2 The label

One rule gives the label in the arms that train: **the input has no words and no note, and the label is the command that the practised
brain gives at this moment when it has the note of the step.** So the robot learns to do alone what the words made it do.

- The labels come from a copy of the practised brain that does not change. A brain that trains on its own labels can drift.
- All moments of the step get this label, also the moments before the person spoke. A label then says "go to the spot" from the start
  of the step, and not "go to the middle of the board and wait for a correction".
- A step that the robot did alone keeps the commands that the robot gave.
- The first design used the commands of the robot itself while it obeyed, and it dropped the 2 s before each word. It was not built:
  its labels disagree in one step, before and after each correction.

### 3.3 A wrong touch of a robot that acts alone

A wrong touch ends the attempt, and the person cannot stop a press in time. So the robot would repeat the fault in each attempt.
The rule: when the robot touches wrongly in a step in which the person said nothing, the robot forgets this step.

- `notes`: the note of the step goes.
- `live`, `live_late`: the moments of the step get the label "stand here, hand down", and they replace the older samples of the step.

In the next attempt the robot stands at this step, and the person teaches the step again.

### 3.4 The person who shows

The person takes the control at the same moments at which the person of `live` starts to speak (section 4), after the same reaction
time. It keeps the control until the touch. Its commands have the same form as the commands of the brain, and they go through the same
fixed rule of the body (`Legs`). The person knows each spot, so the commands of `show` are exact. In `show_rough` each step has an
error of 3 cm at the hand and of 10 degrees in the heading.

- The label of a moment is the command of the person. The moments of the step before the person took the control get no label: they
  were wrong, and nobody said what was right. This is a difference to speech that the method gives, and the paper says so: the words
  of a step also tell what was right earlier in the step, at no cost for the person.
- A step that the robot did alone keeps its commands, and a wrong touch alone is forgotten, as in `live`.
- The record has the seconds of each attempt and the seconds in which the person had the control. The human time at the cost c is
  the first number plus c - 1 times the second number. The tests alone come after each 5 minutes of attempts, at each cost.

In a dry run with a robot that only stands, the person shows the whole routine in 169 s and has the control for 126 s of them. The
person who talks needs 292 to 311 s for the same routine. So at the cost 1 a shown routine takes 0.56 of the time of a spoken one, and
at the cost 2 they take the same time.

### 3.5 The training

One training step for each 4 kept moments. A batch of 32 has 8 new samples, 8 samples of the whole lesson, and 16 samples of the practice
in other rooms. The old samples keep the robot from forgetting how to obey. They have words or a note: a sample with no words says
"wait", and the lesson teaches the opposite for this room. The picture layers do not learn, as in the practice.

## 4. The person

The person sees the robot and not its commands or its notes. It is silent in a step until one of these is visible:

| What the person sees | What it does |
|---|---|
| The body and the hand of the robot are still for 2 s | Talks the robot through the step |
| The robot is closer than 1.2 m to a board that is not the next one, and it faces this board | The same |

"Talks the robot through the step" is the person of the practice: "go to the red board, behind you", then "higher" or "a bit left"
while the hand is still and beside the spot, then "push". It starts with the board also when the robot already stands at the right
board. A robot that gets the first words of a step in the middle of the step did not occur in the practice.

- The board that the robot touched last does not count as a wrong board. A robot that stays there stands, and the first row holds.
- The 2 s start again at each touch. The robot stands while it presses, and this time does not count for the next step.
- The reaction is 0.3 to 1.0 s, then the time to say the words, then the text as the hearing model gives it, with its errors.
- The person does not say "stop" at a wrong press. Its reaction and the word take 0.9 to 1.4 s, and a press takes about as long.

Human time is the time of the attempts with the person. The attempts alone cost none. For `show`, a second of showing counts c times
(section 3.4), and each result is given for all c from 1 to 10. The sources for c are in `TALK_TEST.md` section 4.

## 5. What decides

The main measure is the human time until the silent robot does 80% of the whole routines. The rules of `PLAN.md` section 4 hold. Two more
rules:

1. If `notes` needs the same or less human time than `live`, the claim about training falls, and the paper says so.
2. Before the test: the practised brain alone solves less than 50% of the routines (it must need the lesson), and with the person it
   solves nearly as many as the exact program does with the same words. The exact program does 33 of 36 (`ROUTINE.md` section 5.6).

Because rule 1 can end the claim, `live` and `notes` run first, with 3 seeds. These seeds are for the design and do not count later.

`table.py <folder>` prints the tests alone of each lesson and the human time to the 80%. `--cost c` counts a second of control as c seconds.

### 5.1 What I expect, written before the first lesson

`notes` reaches its level after the first whole routine with the person, with no training. `live` learns from the brain that has the
notes (section 3.2), so in the first attempts it cannot be better than `notes`. It can be better later in two ways: the training fits
the brain to this one room, and a trained robot does not need to read a note with errors of the hearing.

So I expect that `notes` needs less human time than `live` in this task, and that rule 1 ends the claim about training here. The claim
"talking is faster than showing" does not need the training: a robot with notes also learns from speech. The task "Writing" is
different: a correction of a motion ("rounder") has no meaning as a note without the motion that it corrects.

## 6. What can go wrong

| Failure | Answer |
|---|---|
| The robot forgets how to obey during a lesson | Old practice samples in each batch. The attempts with the person show it: the person must then say more |
| A hearing error is in a note or in a label | The robot goes wrong, the person teaches the step again, and the new note replaces the old one |
| The robot presses at a wrong place in each attempt | Section 3.3 |
| `notes` gets perfect text and `live` gets heard text | Both get heard text. The practice uses notes in this form since 2026-12-18 |
| The brain with the note is wrong, so the label is wrong | `live` cannot be better than its labels. The attempts alone of `notes` in the same room show how good they are |
| The 12 attempts alone are equal | Each has its own start, and the test reports each attempt |
| The lesson needs too much GPU time | See section 7 |

## 7. Cost on this machine, estimated

One lesson has 30 minutes of human time: about 7 attempts and 9000 moments. The robot of the lesson runs alone at about the speed of
the clock, so 30 minutes. Seven tests alone with 12 robots take about 4 minutes each. The training of `live` has about 2250 steps of
0.42 s, so 16 minutes. One lesson of `live` takes about 75 minutes, and one of `notes` about 60. The first comparison with 3 seeds takes
about 7 hours. The measurement of the first lesson replaces this estimate.

## 7a. Two views

Munish decided on 2026-12-18 to compare two views of the robot ("I guess we can A/B test 360 view vs only forward."). `--view ahead`
makes the strip of the picture black, in the practice and in the lessons. The robot then sees 90 degrees ahead, and it has no memory.
A second brain practises with this view, and both brains are measured on the same scenes.

The result of 2026-12-19 is in `ROUTINE.md` section 5.10: the two views are equal with speech (32 of 36 routines each), and the
forward view is not worse with notes (29 against 23 of 36). The lessons of section 9 use the view all round.

## 8. Open, for Munish and Logan

- Is the routine with hidden spots the right first task? A note can hold all of it (section 5.1).
- Who are the real people later, and does the university have a rule for tests with people?

## 9. The first lessons (2026-12-18)

Weights: practice 9 (`ROUTINE.md` section 5.9). One lesson is 30 minutes of human time in one room. After each 5 minutes the silent
robot tries 12 times from other starts. The numbers are the share of whole routines alone.

### 9.1 The robot with notes

| room | 0 min | 5 | 11 | 18 | 21 | 28 | 33 | attempts | words |
|---|---|---|---|---|---|---|---|---|---|
| 900 | 0% | 58% | 75% | 75% | 83% | 50% | 67% | 11 | 134 |
| 901 | 0% | 50% | 75% | 42% | 58% | 50% | 75% | 10 | 124 |
| 902 | 0% | 58% | 0% | 67% | 0% | 17% | 67% | 12 | 99 |

The first talk through a routine takes 5 minutes and about 49 words, and the silent robot then does one half of the routines. It does
not get steady after that. Three causes:

- In rooms 900 and 901 the robot failed 53 of 144 attempts alone after the first lesson, and 45 of these were a step with no touch. The
  same step fails again and again in one room. A trace shows the cause: the robot can stop up to 10 cm from its place and stay
  (`words.STAY`). From there the arm reaches the board only just, and the exact program changes between "push" and "get ready". A
  limit of 6 cm made the exact program a little worse (34 and 32 of 36), so it is not in the code.
- When the person steps in, the new note takes the place of the old one. A new note can be worse.
- One bad note for an early step fails all 12 attempts (room 902, 0% two times).

These three lessons ran before the person got the rule of section 9.3.

### 9.2 The first lesson of the robot that the person shows

Room 900, one training step for each 4 kept moments: 0% at each test in 31.5 minutes of human time, of which the person had the control
for 15.7 minutes (14 attempts, 1102 training steps). The robot goes to a board and touches it, but 6 to 13 cm beside the spot, or it
does not touch. The loss stayed at 0.4 to 0.7. This lesson had faults 2, 3, and 5 of section 9.3, so it is not a fair result.

### 9.3 Faults of the design that the first lessons showed

1. The patient person did not help a robot that moves and does not get on: it does not stand, and it does not face a wrong board. Two
   attempts of the first lesson with live training had no word in 120 s. The person now also steps in after 30 s of one step
   (`person.SLOW`).
2. After a wrong touch alone the samples of the step say "stand". When the person taught the step again, the new labels came on top of
   them, and the two disagree in the same places. A step that is taught again now drops its "stand" samples.
3. The robots that train saw each moment of a lesson about 4 times. The practice needed far more. `--ratio 1` gives four times as many
   training steps. The lessons of section 9.5 use it.
4. The first lesson with live training (before fix 1) had 0 of 12 at 10 and at 15 minutes. After one routine the robot went to the right
   first board and pushed at its middle. It learns the board before the spot, and a touch beside the spot ends the attempt.
5. The person who shows had no second try at a hard step. It pushed for 120 s and lost the attempt. It now steps the robot back after
   30 s of one try, as the person who talks does with the words "step back".

### 9.4 What this means for the plan

- `live` gets its labels from the brain that has the notes (section 3.2). So `live` can be as good as `notes` and not better, and
  rule 1 of section 5 ends the claim about training in this task by design. The comparison that can go both ways is speech against
  showing: `notes` against `show`.
- The goal "80% of whole routines alone" is at the ceiling of the task. The exact program does 33 of 36 with notes, and one hard step
  in a room holds a robot under 80%. A measure by steps, or a lower goal, shows the learning better. Munish decides.
- The training of a lesson costs time on the GPU that the measure does not count. The paper must name the training steps for each
  minute of human time.

### 9.5 The three arms in room 900, with the fixes

Code of commit `76f21c4`, `--ratio 1`, the same weights. `table.py --touches` gives the second number: the share of the 12 touches
that the robot does right alone. A whole routine is all or nothing, and this count also shows a robot that learns a part.

Share of whole routines alone:

| arm | 0 min | 6 to 7 | 11 to 14 | 15 to 19 | 21 to 24 | 26 to 27 | 31 to 32 | attempts | words | training steps |
|---|---|---|---|---|---|---|---|---|---|---|
| `notes` | 0% | 58% | 83% | 83% | 50% | 50% | 50% | 12 | 126 | 0 |
| `live` | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 6 | 205 | 8022 |
| `show` | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 14 | 0 | 6338 |

Share of right touches alone:

| arm | 0 min | 6 to 7 | 11 to 14 | 15 to 19 | 21 to 24 | 26 to 27 | 31 to 32 |
|---|---|---|---|---|---|---|---|
| `notes` | 0% | 69% | 93% | 85% | 68% | 71% | 64% |
| `live` | 0% | 0% | 3% | 4% | 0% | 8% | 12% |
| `show` | 0% | 0% | 1% | 3% | 8% | 2% | 30% |

The person of `show` had the control for 12.5 of the 32 minutes. At the cost 2 its last test is at 45 minutes.

- The robot with notes is far ahead of both robots that train. It reaches 83% of the whole routines after 11 minutes of human time.
- The two robots that train do no whole routine in 30 minutes. `live` is not ahead of `show`: 12% against 30% of the touches at the
  end. So in this room the gain of speech comes from the notes, and not from the training during the lesson.
- The loss of `live` goes down to 0.07 to 0.11, so the brain fits the moments of the lesson. Alone, from 12 other starts, it does not
  do the routine. Six attempts do not cover the places and headings that the robot meets alone. A note holds for each start, because
  the practice taught the brain to obey a note from any place.
- `live` got only 6 attempts in 30 minutes. The robot that trains acts more slowly with the person (437 s for the first routine against
  338 s), and two attempts ended at a step with no touch.
- `notes` falls from 83% to 50% after 16 minutes. The causes of section 9.1 hold: the hard step of the room, and a new note that is
  worse than the old one.

### 9.6 The three arms in room 901

The same code and settings as in section 9.5.

Share of whole routines alone:

| arm | 0 min | 5 to 7 | 11 to 12 | 16 to 17 | 20 to 22 | 26 to 27 | 31 to 32 | attempts | training steps |
|---|---|---|---|---|---|---|---|---|---|
| `notes` | 0% | 0% | 75% | 50% | 67% | 67% | 75% | 12 | 0 |
| `live` | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 12 | 6075 |
| `show` | 0% | 0% | 0% | 0% | 0% | 0% | 33% | 16 | 6592 |

Share of right touches alone:

| arm | 0 min | 5 to 7 | 11 to 12 | 16 to 17 | 20 to 22 | 26 to 27 | 31 to 32 |
|---|---|---|---|---|---|---|---|
| `notes` | 0% | 74% | 85% | 87% | 93% | 95% | 87% |
| `live` | 0% | 0% | 1% | 9% | 16% | 22% | 36% |
| `show` | 0% | 4% | 0% | 19% | 22% | 10% | 78% |

The person of `show` had the control for 9.2 of the 32 minutes.

- The order of the arms is the same as in room 900. The robot with notes has 74% of the touches after one talked routine of 5 minutes.
- `show` rises late and fast in both rooms: 30% and 78% of the touches at the last test. A lesson of 30 minutes can end before the
  robots that train reach their level. Lessons of 60 minutes for `show` and `notes` run next, in rooms 901 and 900.
- A new fault of `live`. After a wrong touch alone at the first step, the robot learns "stand here" (section 3.3). In the next three
  attempts the robot did not do the first step in 120 s, with the person. So the "stand" samples also stop a robot that hears words.
  These attempts cost 6 of the 30 minutes. The cause is not traced yet.
- A fault of the record: the words of a step that does not end with a right touch are not in the count of words. The human time is
  right.

### 9.7 Room 902, and lessons of 60 minutes

Room 902, 30 minutes, the same code and settings. Share of right touches alone, and the best share of whole routines:

| arm | 0 min | 6 to 8 | 12 to 14 | 15 to 19 | 20 to 23 | 27 to 28 | 31 to 32 | best whole routines |
|---|---|---|---|---|---|---|---|---|
| `notes` | 0% | 83% | 74% | 73% | 93% | 66% | 82% | 92% at 20 min |
| `live` | 0% | 1% | 1% | 1% | 2% | 1% | 1% | 0% |
| `show` | 0% | 0% | 6% | 9% | 24% | 10% | 3% | 0% |

Lessons of 60 minutes with a test after each 10 minutes (`--minutes 60 --every 10`). Share of right touches alone:

| arm | room | 11 to 13 min | 20 to 23 | 30 to 32 | 40 to 41 | 51 to 53 | 61 to 62 | best whole routines |
|---|---|---|---|---|---|---|---|---|
| `notes` | 900 | 83% | 87% | 65% | 72% | 90% | 61% | 83% at 51 min |
| `notes` | 901 | 72% | 83% | 92% | 83% | 78% | 63% | 67% at 32 to 52 min |
| `show` | 900 | 0% | 22% | 29% | 28% | 41% | 12% | 8% at 53 min |
| `show` | 901 | 15% | 6% | 17% | 21% | 62% | 15% | 25% at 52 min |

### 9.8 What the first lessons say

Three rooms with 30 minutes and two rooms with 60 minutes. All rooms are rooms of the design, so no number here is a result.

| arm | right touches alone at the end of 30 minutes, rooms 900, 901, 902 | best whole routines in 30 minutes |
|---|---|---|
| `notes` | 64%, 87%, 82% | 83%, 75%, 92% |
| `live` | 12%, 36%, 1% | 0%, 0%, 0% |
| `show` | 30%, 78%, 3% | 0%, 33%, 0% |

1. Speech that the robot keeps as notes is far ahead of showing, from the first test on. One talked routine of 5 to 7 minutes gives
   69% to 83% of the touches alone. The robot that the person shows is under 30% in 4 of 5 lessons after 30 minutes.
2. The training during a lesson is the weak part, for speech and for showing. `live` is not ahead of `show`. So the first prediction
   of the hypothesis holds in these rooms only for speech with notes.
3. More time does not help the robots that train. `show` falls back at the end of both lessons of 60 minutes.
4. No arm is steady. `notes` is best at 10 to 30 minutes and then loses: 61% and 63% of the touches at 60 minutes.
5. Two lessons in the same room differ much. `show` in room 901 has 78% of the touches at 32 minutes in one lesson and 17% at 30
   minutes in the other. The test with real seeds needs more than one lesson for each room.

Open causes, not traced yet: why a robot that trains falls back, and why the notes get worse with more help of the person. Two
checks of 2026-12-19 on the records:

- The "stand" samples of section 3.3 do not explain the low tests of the robots that train. Tests with a "stand" step in the memory
  have 10% of the touches (18 tests). Tests with none have 15% (30 tests).
- The failures of `notes` alone are mostly stalls at the same step of a room, however often the person teaches the step again
  (section 9.9).

### 9.9 The stalls of the robot with notes, and the step back of the body (2026-12-19)

The count is on the tests alone of the three lessons of section 9.5 to 9.7, after the first talked routine: 216 attempts. A stall is
an attempt that ends after 120 s with no touch. Each other failure is a touch of the right board more than 6 cm beside its spot.

| lessons of `notes`, rooms 900, 901, 902 | whole routines | stalls | touches beside the spot |
|---|---|---|---|
| before (commit `76f21c4`) | 133 of 216 (62%) | 63 | 20 |
| with the step back of the body (`ROUTINE.md` section 5.11) | 169 of 216 (78%) | 14 | 33 |

Before, the stalls sit at few steps: step 7 in room 900 (11 of 18), steps 10 and 11 in room 901 (17 of 26), step 2 in room 902 (12 of
19). The hand pushes and does not land, and the body does not start again.

The same lessons with the step back, one lesson for each room:

| room | whole routines alone at the tests | right touches alone | minutes to 80% of whole routines |
|---|---|---|---|
| 900 | 100, 100, 83, 67, 83, 100 % | 100, 100, 90, 81, 88, 100 % | 5.2 (before: 10.7) |
| 901 | 92, 75, 83, 83, 75, 75 % | 94, 78, 91, 88, 96, 83 % | 5.2 (before: not reached) |
| 902 | 75, 58, 67, 67, 58, 67 % | 90, 82, 83, 88, 78, 78 % | not reached (before: 20.1) |

- The stalls fall in each room: 18 to 1, 26 to 5, 19 to 8. Room 902 keeps 5 stalls at step 2.
- The touches beside the spot go up, most in room 902 (5 to 17). There, 14 of the 17 are touches of the blue board 6 to 7 cm beside
  its spot, at steps 5, 7, and 10. The limit is 6 cm. So the next fault of `notes` is the accuracy of the hand at one board, not
  a stall. The cause is not traced.
- Two rooms reach the goal of 80% after one talked routine of about 5 minutes. Room 902 does not reach it in 30 minutes.
- Each row is one lesson. Two lessons in the same room differ much (section 9.8), so the size of the gain is not known. The fall of
  the stalls is the same in the three rooms.
- The arms `live` and `show` did not run with the step back yet. The rule is part of the body, so it applies to them too.

### 9.10 The three arms with the step back (2026-12-20)

`live` and `show` run again in rooms 900, 901, and 902 with the code of commit `96268b2`: 30 minutes, the weights of practice 9, one
lesson for each room. The rows of `notes` are the rows of section 9.9.

| arm | right touches alone at the end of 30 minutes, rooms 900, 901, 902 | best whole routines in 30 minutes |
|---|---|---|
| `notes` | 100%, 83%, 78% | 100%, 92%, 75% |
| `live` | 0%, 10%, 10% | 0%, 0%, 33% |
| `show` | 9%, 63%, 88% | 0%, 0%, 83% |

How the attempts alone end, all tests after the first of the three rooms:

| arm | attempts | whole routine | no touch in 120 s | touch of a wrong board | right board, beside its spot |
|---|---|---|---|---|---|
| `notes` | 216 | 169 | 14 | 0 | 33 |
| `live` | 204 | 6 | 169 | 17 | 12 |
| `show` | 216 | 10 | 73 | 94 | 39 |

- The step back does not change the order of the arms. `notes` is far ahead. `live` and `show` stay near 0% of whole routines.
- The three arms fail in three ways. `notes` knows the order and misses the spot by a little. `show` touches a wrong board: it does
  not keep the order. `live` stands: 97 of its 204 attempts end with no touch at all, before the first board.
- `show` in room 902 has 83% of whole routines at 31 minutes, after 0% in each test before. A jump of this kind in room 901 did not
  repeat (section 9.8). One test of 12 attempts is not a result.
- `live` uses 192 to 232 words of the person in 30 minutes and `notes` about 100. The person talks more to the robot that trains,
  because it forgets.
- The samples of the practice in each batch are not the cause of the stalls of `live`. `lessons.py` removes each sample of the
  practice that has no words and no note, so no sample teaches the robot to stand with this input. The cause is open.

### 9.11 Routines of 3 steps (2026-12-20)

The second prediction says that the gain of speech grows with the number of steps. A first look: the lessons of section 9.10 again
with `--steps 3`. All other settings are the same: rooms 900, 901, and 902, 30 minutes, the weights of practice 9, one lesson for
each arm and room. The brain practised with routines of 12 steps only.

| arm | room | whole routines alone at the tests, about each 5 minutes |
|---|---|---|
| `notes` | 900 | 83, 100, 100, 92, 92, 92 % |
| `notes` | 901 | 92, 100, 100, 92, 100, 100 % |
| `notes` | 902 | 92, 100, 100, 75, 67, 83 % |
| `show` | 900 | 0, 50, 0, 75, 50, 33 % |
| `show` | 901 | 0, 67, 42, 25, 17, 50 % |
| `show` | 902 | 0, 0, 0, 67, 83, 58 % |
| `live` | 900 | 8, 8, 8, 0, 0, 0 % |
| `live` | 901 | 33, 25, 83, 17, 0, 0 % |
| `live` | 902 | 0, 0, 0, 17, 75, 0 % |

All tests alone after the first, three rooms together:

| arm | 3 steps: whole routines | 3 steps: right touches | 12 steps: whole routines | 12 steps: right touches |
|---|---|---|---|---|
| `notes` | 199 of 216 (92%) | 96% | 169 of 216 (78%) | 88% |
| `show` | 74 of 216 (34%) | 50% | 10 of 216 (5%) | 23% |
| `live` | 33 of 216 (15%) | 29% | 6 of 204 (3%) | 11% |

- Showing works in part with 3 steps: each room has a test with 67% or more. With 12 steps it has almost no whole routine.
- The distance between `notes` and `show` is larger with 12 steps: 58 points of whole routines with 3 steps, 73 with 12. In right
  touches: 46 points with 3 steps, 65 with 12. The direction agrees with the second prediction. Two numbers of steps and one lesson
  for each are not a result. The lessons with 6 steps run next.
- `live` learns a routine of 3 steps for a short time and loses it: 83% at 17 minutes in room 901 and 0% from 27 minutes on, 75%
  at 25 minutes in room 902 and 0% at 31. So the training can hold a short routine. It does not stay.
- No robot that trains is steady with 3 steps. The tests of `show` in one room go from 0% to 75% and back to 33%.
- `live` still stands most of the time alone: 151 of 216 attempts end with no touch.

### 9.12 Routines of 6 steps (2026-12-20)

The lessons of section 9.11 again with `--steps 6`. Whole routines alone at the tests, about each 5 minutes:

| arm | room 900 | room 901 | room 902 |
|---|---|---|---|
| `notes` | 92, 100, 83, 83, 92, 92 % | 100, 75, 67, 67, 75, 75 % | 0, 83, 92, 42, 58, 83 % |
| `show` | 0, 0, 0, 0, 0, 8 % | 0, 0, 0, 0, 42, 17 % | 0, 0, 17, 0, 0, 8 % |
| `live` | 0, 8, 0, 17, 0, 17 % | 0, 0, 25, 0, 0, 25 % | 0, 8, 0, 0, 0, 0 % |

All tests alone after the first, three rooms together, for the three numbers of steps:

| arm | whole routines: 3 steps | 6 steps | 12 steps | right touches: 3 steps | 6 steps | 12 steps |
|---|---|---|---|---|---|---|
| `notes` | 92% | 75% | 78% | 96% | 87% | 88% |
| `show` | 34% | 5% | 5% | 50% | 21% | 23% |
| `live` | 15% | 6% | 3% | 29% | 15% | 11% |
| `notes` minus `show` | 58 points | 70 | 73 | 46 points | 66 | 65 |

- The distance between `notes` and `show` grows from 3 steps to 6 steps and then stays. `show` is at its floor from 6 steps on: about
  5% of whole routines and a fifth of the touches.
- So the second prediction holds in these lessons between 3 and 6 steps. Above 6 steps the measure cannot show a growth, because
  one arm is at the floor. A measure that can show it needs lessons longer than 30 minutes, or numbers of steps between 3 and 6.
- `notes` loses from 3 steps to 6 steps (92% to 75%) and not from 6 to 12. In room 902 the first test with 6 steps has 0% of whole
  routines and 75% of the touches: the robot fails at the same step in each attempt until the person teaches it again.
- Each cell is one lesson for each room. Second lessons of `notes` and `show` with 12 steps and with 3 steps run next, to see how much
  two lessons of one setting differ.

### 9.13 A second lesson of each setting (2026-12-20 and 2026-12-21)

`notes` and `show` run a second time in each room, with 12 steps and with 3 steps. The settings and the code are the same as in the
first lesson. Each cell: whole routines alone over all tests after the first (72 attempts), first lesson and second lesson.

| arm | steps | room 900 | room 901 | room 902 |
|---|---|---|---|---|
| `notes` | 12 | 89% and 89% | 81% and 69% | 65% and 60% |
| `show` | 12 | 0% and 0% | 0% and 3% | 14% and 1% |
| `notes` | 3 | 93% and 89% | 97% and 97% | 86% and 92% |
| `show` | 3 | 35% and 43% | 33% and 43% | 35% and 33% |

The same for the right touches:

| arm | steps | room 900 | room 901 | room 902 |
|---|---|---|---|---|
| `notes` | 12 | 93% and 93% | 88% and 88% | 83% and 76% |
| `show` | 12 | 8% and 17% | 35% and 31% | 27% and 14% |
| `notes` | 3 | 94% and 90% | 99% and 99% | 95% and 97% |
| `show` | 3 | 42% and 52% | 61% and 61% | 47% and 44% |

- The mean over all tests of a lesson is steady in these lessons: two lessons of one setting differ by 13 points at most, and the
  distance between the arms is 46 points or more in each cell. With 5 steps, two lessons of `show` differ by 27 points in one room
  (section 9.15).
- One test is not steady. `show` in room 902 had 83% at the last test of the first lesson and has 0% there in the second. `notes`
  in rooms 901 and 902 has 0% at the first test of the second lesson and 67% to 92% after it.
- So the measure "minutes to 80%" depends on single tests and moves much between two lessons. The mean over the tests of a lesson
  is the better measure for the comparison. Munish decides the measure of the paper (section 8).
- The order of the rooms is the same in both lessons of `notes` with 12 steps: 900 is the easy room and 902 the hard room.

### 9.14 Routines of 4 and 5 steps (2026-12-21)

`notes` and `show` with `--steps 4` and `--steps 5`, one lesson for each room. A room has the same boards and spots for each number of
steps, and a shorter routine is the start of the longer one (`routine.World`). The table has all lessons with the step back of the
body: two lessons for each room with 3 and with 12 steps, one with 4, 5, and 6 steps. Each value is over all tests alone after the
first.

| steps | `notes`: whole routines | rooms 900, 901, 902 | `show`: whole routines | rooms 900, 901, 902 | `notes`: right touches | `show`: right touches |
|---|---|---|---|---|---|---|
| 3 | 92% | 91, 97, 89 | 37% | 39, 38, 34 | 96% | 51% |
| 4 | 94% | 96, 94, 90 | 28% | 33, 33, 17 | 96% | 45% |
| 5 | 83% | 90, 74, 85 | 37% | 35, 43, 33 | 87% | 51% |
| 6 | 75% | 90, 76, 60 | 5% | 1, 10, 4 | 87% | 21% |
| 12 | 75% | 89, 75, 62 | 3% | 0, 1, 8 | 87% | 22% |

- `show` does not fall step by step. It has about a third of the whole routines with 3, 4, and 5 steps, and almost none with 6 and
  with 12. The fall is between 5 and 6 steps in each of the three rooms.
- With 6 steps the robot that the person shows fails at the start of the routine: 161 of its 216 attempts alone end before the
  second right touch, against 95 with 5 steps. So the sixth step is not what fails. The longer routine makes the first steps worse.
  The cause is not traced.
- `notes` falls slowly: 92% to 94% with 3 and 4 steps, 83% with 5, 75% with 6 and with 12. Room 900 stays near 90% for each number
  of steps. The loss is in rooms 901 and 902.
- The distance between the arms in whole routines: 55 points with 3 steps, 66 with 4, 46 with 5, 70 with 6, 72 with 12. It is not
  a smooth growth with the number of steps. It is one step up, between 5 and 6 steps, where `show` falls.
- The fall of `show` at 6 steps rests on one lesson for each room with 5 and with 6 steps. Second lessons of `show` with 5 and 6 steps
  run next.

### 9.15 A second lesson of `show` with 5 and with 6 steps (2026-12-21)

Whole routines alone over all tests after the first, first lesson and second lesson:

| steps | room 900 | room 901 | room 902 | both lessons, three rooms | right touches |
|---|---|---|---|---|---|
| 5 | 35% and 32% | 43% and 22% | 33% and 6% | 123 of 432 (28%) | 47% |
| 6 | 1% and 8% | 10% and 14% | 4% and 1% | 28 of 432 (6%) | 23% |

- The fall between 5 and 6 steps stays with two lessons for each room: 28% against 6% of whole routines, and 47% against 23% of
  the touches. It is smaller than the first lessons said (37% against 5%).
- Two lessons of `show` with 5 steps differ by 27 points in room 902 and by 21 points in room 901. So one lesson for each room is not
  enough for an arm near its fall. The test with real seeds needs three lessons or more for each room and setting.
- With the second lessons, `show` has 37% with 3 steps, 28% with 4 (one lesson), 28% with 5, 6% with 6, and 3% with 12.

### 9.16 The lessons with two other brains (2026-12-22)

All lessons until now use the weights of practice 9. `notes` and `show` run with the two brains of `ROUTINE.md` section 5.10: 4 hours of
practice each from the original weights, one with the forward camera only (`--view ahead`), one with the view all round. Rooms 900,
901, and 902, 12 steps, 30 minutes, one lesson for each room. Each value is over all tests alone after the first.

| brain | `notes`: whole routines | rooms 900, 901, 902 | `notes`: right touches | `show`: whole routines | `show`: right touches |
|---|---|---|---|---|---|
| practice 9, all round (two lessons) | 75% | 89, 75, 62 | 87% | 3% | 22% |
| 4 hours, forward only | 82% | 90, 79, 76 | 88% | 0% | 8% |
| 4 hours, all round | 65% | 64, 62, 69 | 84% | 0% | 9% |

- The result of the lessons does not depend on one brain. With each of the three brains `notes` has 65% or more of the whole
  routines and `show` has 3% or less.
- The view all round gives no gain in the lessons. The brain with the forward camera only is ahead with `notes` by 17 points. On the
  36 scenes of the practice it was ahead with notes too (29 against 23 of 36). Each view has one practice, so this is not yet a
  claim. A second practice of each view runs next.
- The brain with the forward camera stalls alone in 3 of 216 attempts with `notes`. The brain of 4 hours with the view all round
  stalls in 19.
- `show` is worse with the brains of 4 hours (8% and 9% of the touches) than with the brain of practice 9 (22%).

### 9.17 Six more rooms, and why a test of `notes` falls to 0% (2026-12-22)

`notes` and `show` with 12 steps in rooms 903 to 908: 30 minutes, the weights of practice 9, one lesson for each room. Each value is
over all tests alone after the first.

| room | `notes`: whole routines at the tests | `notes`: all tests | `notes`: right touches | `show`: all tests | `show`: right touches |
|---|---|---|---|---|---|
| 903 | 83, 92, 100, 100, 100, 83 % | 93% | 96% | 0% | 11% |
| 904 | 92, 75, 83, 83, 92, 0 % | 71% | 84% | 0% | 21% |
| 905 | 92, 83, 100, 0, 92, 83 % | 75% | 86% | 1% | 11% |
| 906 | 75, 75, 0, 67, 33, 67 % | 53% | 77% | 0% | 9% |
| 907 | 100, 83, 100, 100, 83, 100 % | 94% | 99% | 4% | 24% |
| 908 | 75, 50, 83, 83, 75, 50 % | 69% | 81% | 0% | 16% |
| six rooms | | 328 of 432 (76%) | 87% | 4 of 432 (1%) | 15% |

- The six rooms repeat the first three: `notes` 76% against 75%, `show` 1% against 3%. The rooms differ much for `notes`: 53% to 94%.
- A test of `notes` with 0% has one cause. The attempt before it ended with a wrong touch that the robot made alone. Then the robot
  forgets the note of this step (section 3.3). The test comes before the person teaches the step again, so the robot stands at
  this step in each attempt.
- In all 12 lessons of `notes` with 12 steps and the step back: 5 of 72 tests come directly after a forgotten step. They have 0 of 60
  whole routines and 54 of the 116 stalls of all tests. The other 67 tests have 654 of 804 whole routines (81%).
- One wrong touch does not show a wrong note. The same note gave right touches in the attempts before. This is the cause that
  section 9.8 names as open: the notes get worse with more help of the person.
- The change that runs next: the robot forgets a step only at the second wrong touch in a row at this step (`--misses 2`, for each
  arm). A right end of the step starts the count again.

### 9.18 A robot that forgets a step at the second wrong touch (2026-12-22 to 2026-12-29)

`--misses 2`, arm `notes`, rooms 903 to 906, the other settings of section 9.17, one lesson for each room. Whole
routines alone over all tests after the first, with the rule of section 3.3 and with the new rule:

| room | forgets at the first wrong touch (section 9.17) | forgets at the second (`--misses 2`) | forgotten steps |
|---|---|---|---|
| 903 | 93% | 90% | 0 and 0 |
| 904 | 71% | 86% | 1 and 0 |
| 905 | 75% | 94% | 3 and 0 |
| 906 | 53% | 67% | 3 and 1 |
| four rooms | 210 of 288 (73%) | 243 of 288 (84%) | 7 and 1 |

- No test of the new lessons has 0% after the first talked routine. The lessons before had 3 such tests in these
  rooms.
- Each row is one lesson, and two lessons of `notes` differ by 13 points at most (section 9.13). The gain is above
  this in rooms 904, 905, and 906.
- The arm `show` has no lesson with the new rule yet, and rooms 907 and 908 did not run. The rule applies to each
  arm.
- The lessons in the held-out rooms use `--misses 2` for each arm (`HELD_OUT.md` part 0). The code has the option
  since this date; `--misses 1` is the rule of section 3.3.

