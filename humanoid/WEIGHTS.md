# From memory to weights

Record of the work that Munish ordered on 2026-12-22: find the link between the memory of the robot (its notes) and training.
"This could be a weight space training paper for robotics or something, ie using memory to change specific weights for quicker end
outcomes."

## 1. The problem

The robot with notes does a routine of 12 steps alone after one talked routine (`LESSONS.md` section 9). The robot that trains on
the same lesson does not (3% of whole routines). So the knowledge is in the memory and the training does not move it into the
weights.

The question: which change of which weights makes the brain act with no note as it acts with the note? And how fast can the robot
compute this change from its memory, with no more human time?

## 2. Terms

- The brain is `f(picture, text, state; weights)`. It has 24 layers of width 1024 and reads its output at the last token.
- A noted input has the note of the present step before the text: `Note: <words>. Step n. Touched: ... Heard: nothing.`
- A quiet input is the same moment with no note: `Step n. Touched: ... Heard: nothing.`
- The teacher is the brain with the noted input and the practised weights. It gives the label of each moment.
- Consolidation is a change of the weights after which the brain with the quiet input gives the output of the teacher, in the room
  of the routine. The brain must keep what it can do: obey words in other rooms.
- Rehearsal is a run of the robot alone with its notes. It costs robot time and no human time.

## 3. What a result must show

Each method gets the same memory: the notes of one room. Human time is the time of the lesson that gave the notes, the same for each
method. The measures:

1. Whole routines alone with the quiet input, 36 attempts from random starts in the room. The brain with notes is the reference.
2. What the brain keeps: whole routines with speech on the 36 scenes 700 to 735 (`ROUTINE.md`), before and after the change.
3. The cost of the change: rehearsal attempts, samples, gradient steps, and seconds on this GPU.
4. Which weights change, and how many.

A method is useful if it reaches the reference in measure 1 with a small loss in measure 2. It is of interest for the paper if it
does this with far less cost than plain training, or if it shows where the memory acts in the brain.

## 4. The ladder of experiments

Each rung has a question and a gate. A rung starts only when the rung before it has its answer in section 6.

### Rung A. Where does the note act? No weight changes

Data: moments of rehearsal in one room. For each moment the brain runs two times, noted and quiet, and the record keeps the state
of the last token after each layer.

- A1. The size of the effect of the note on the output, for each step.
- A2. Patching: the quiet run gets the last-token state of the noted run after layer L. From which layer on does the output become
  the output of the teacher?
- A3. One vector for each step: the mean difference between the noted and the quiet state after layer L, from other attempts. Does
  the quiet run with this vector added give the output of the teacher? If yes, the memory of a routine is 12 vectors at one layer.
- A4. A linear map from the quiet state to the difference, fitted on some attempts and tested on others. Its rank says how many
  directions the memory needs.

Gate: a layer exists at which A3 or A4 brings the loss against the teacher under a fifth of the loss of the quiet run. If not, the
note does not act as a simple change at the last token, and rung B starts with the gradient methods only.

### Rung B. Write the memory into weights with no gradient step

The map of A4 becomes a change of one weight matrix: the output matrix of the MLP of the layer of rung A
(`mlp.down_proj`, 1024 x 3584). The keys are the inputs of this matrix at the last token of the quiet run. The values are the
differences that the layer must add. The solution is a ridge regression with the covariance of keys from the practice, so that
the change is small for the inputs of other rooms. This is the method of the editing work on language models (section 7), with
many keys for each step.

The test is the closed loop: the changed weights drive the robot with the quiet input. The change acts at each token, not only at
the last one, so the closed loop is the only fair test.

Gate: more than 50% of the reference in measure 1 with less than 3 routines of 36 lost in measure 2.

### Rung C. Training with the memory as the teacher, as the comparison

- C1. Offline, with much rehearsal data: does plain training reach the reference at all? This is the upper limit of training.
- C2. The same with the student in control and the teacher as the label (the robot rehearses with the quiet input). The first
  lessons used only the moments of attempts with the person.
- C3. Which weights: all text layers, the last layers, the one matrix of rung B, low-rank adapters, the output layer only.
- C4. The curve: measure 1 against rehearsal attempts and against gradient steps, for each choice of C3.

Gate: none. C gives the numbers that rung B and rung D compare with.

### Rung D. Both together, and the limits

- D1. The change of rung B as the start, then few gradient steps on the same weights.
- D2. Several rooms in one set of weights: 2, 4, and 8 routines.
- D3. Routines of 3, 6, and 12 steps.
- D4. Notes of a real lesson with the scripted person, not the exact notes.
- D5. Rehearsal attempts that end with a wrong touch do not go into the change. Can the weights then be better than the notes?

## 5. What can go wrong, and what the record then says

| Failure | Sign | What happens |
|---|---|---|
| The quiet input does not tell the steps apart | A2 shows no layer, and C1 fails with much data | The text of the step is the fault. The record says it, and the work stops for a new input |
| The change holds in the open loop and fails in the closed loop | Low loss in A4, no touches in rung B | The robot leaves the states of the rehearsal. The fix is rehearsal with the student in control (C2) |
| The change destroys other skills | Measure 2 falls | A stronger covariance term, or fewer weights. The record gives both numbers |
| A method works in one room only | Rooms 900 to 908 differ | Each result has all rooms, never the best room |
| The GPU memory or the main memory is short | `free -g` under 12 GB or less than the need of the job free on the GPU | The job does not start. One GPU job runs at a time |

Rules of the work: the rooms 900 to 908 are rooms of the design. No number from them is a result of the paper. The rooms of the test
get their numbers after the method is fixed, and Munish names them.

## 6. Results

All rooms here are rooms of the design. The weights are those of practice 9 (`ROUTINE.md` section 5.9).

**Where the work stands (2026-12-29, 14:34). The sections below have the numbers.**

| Question | Answer so far | Section |
|---|---|---|
| Where does the note act? | In the middle layers, from layer 14 on; a linear map holds most of it | 6.1 |
| Does a change of weights with no gradient step hold the routine? | No. It holds in the open loop and gives 0 whole routines in the closed loop | 6.2, 6.3 |
| Does training with the outputs of the note-reading brain as goals hold it? | No. The student stops where the teacher says "hold": 0 or 1 of 36 | 6.4, 6.7 |
| Does plain training on attempts of the teacher hold it? | 4 of 36; the student takes a board that is not due | 6.8 |
| Does training with the commands of the exact program on states that the student shares hold it? | In part. Room 900: 17 and 9 of 36 after 1,800 steps, 23 and 17 after 3,600. Room 901, three runs: 20, 5, and 0, then 1, 2, and 0 | 6.9, 6.12 to 6.14, 6.16 |
| What do the two parts of that recipe do? | The commands of the program remove the stops. The states of the student give more right touches (307 to 332 of 432 against 174 and 151); in whole routines one comparison run does not settle it | 6.10, 6.15 |
| What does it cost? | The speech check loses 6 to 10 of 36, and the brain with the note loses half. `--keep` does not repair it | 6.9, 6.11 |
| Why is it not a result yet? | The weights swing from round to round: 0 of 12, then 8 of 12, then 2 of 36 within 1,200 steps | 6.14 |
| Does the choice of the best round of a run repair the swing? | No. The rule rejects the worst round and picks the best tested round (138 right touches against 40 at the last round), and that round has 2 of 36 | 6.16 |
| Does a running mean of the weights repair the swing? | In both runs so far, yes. Room 901: 20 and 22 of 36 after 1,800 steps, 28 and 26 after 3,600, and no fall between. The same draws with no mean: 5 and 0, then 2 and 0. Room 900: 20, then 21, with an order error at the last step after 3,600 steps | 6.17 to 6.19 |
| Is the recipe frozen? | Yes, as a proposal: the recipe of 6.9 with the mean and 1,800 steps. It runs in rooms 902, 903, and 900 with unused starts, three repeats each | 6.20 |
| Does the frozen recipe hold on unused starts? | Not as written. First run of each room, alone: 0, 18, and 11 of 36, where the unchanged brain with the note has 24, 31, and 34. No run passes each part of the rule, so a clear yes is out for this recipe. It is not a clear no | 6.21 |
| Are the earlier numbers an effect of the first test starts? | No. Four saved students change by -8, -4, +4, and -3 whole routines of 36 on unused starts. Room 901 with 3,600 steps: 32 and 23 of 36 alone | 6.22 |
| Does the recipe give more than plain training on the unused starts? | In two rooms of three. Plain training has 0 of 36 alone in each room; the recipe has 18, 11, and 0 | 6.23 |
| Is the miss of room 902 a property of the room? | No. A second training with the same options has 34 of 36 alone after 1,800 steps. The spread between two runs of one recipe is the open problem; the validation plan is in 6.24 | 6.24 |
| Does the good run of room 902 hold under checks? | Mostly. No leak; 30 of 36 in a new process; 0 of 36 for the unchanged brain with no note; 0 of 36 in other rooms. A third set of starts gives 69 of 108, under the limit of 72 | 6.25, 6.26 |
| How often does the frozen recipe give a good run in room 902? | In 5 runs of 7 the student has at least 12 of 36 alone (0, 34, 28, 15, 25, 3, 13). The mean is 47%; the note-reading brain has 67% to 75% | 6.27 |
| Do the weights show which run is good? | No. Seven students of room 902 change the same parts by the same amount (3.1% to 3.2% of the norm); two students have a cosine of 0.13 to 0.15, good or bad. The mean of five runs has 8 of 36 alone: it is no repair of the spread | 6.29, 6.31 |
| Which parts of the change does the routine need? | One student, block by block: without the change of layers 0 to 5 the robot touches nothing; without layers 18 to 23 it goes to the right first board and misses the hidden spot; layers 12 to 17, the embedding, and the state layer are not needed. The change of layers 18 to 23 is what breaks the use of the note (31 of 36 with the note without it). The pattern holds in a second student; two runs can trade their first six layers (25 and 15 of 36); no single layer is needed | 6.30, 6.32, 6.34 |
| Does a run keep its rate on starts that it did not see? Does plain training hold the routine in room 902? | Five students keep their order on new starts (28, 16, 22, 4, 13 of 36); one test run has a spread of about 4 of 36. Plain training has 0 of 36 alone in two repeats and also loses the note | 6.36 |
| Can a block of a good run go into another run? | Two good runs trade each of the three blocks (25, 19, 23 of 36 alone). One bad run has its fault in layers 6 to 17 (3 to 14 of 36); the other is not repaired by one block. A traded brain has 25 alone and 18 with the note | 6.38 |
| Does the note stay when the last six layers do not learn? | Not by the rule. Two runs have 19 of 36 alone; with the note they have 12 and 0 (rule: at least 14). The spot goes into the layers below | 6.39 |
| Is a block specific to its routine? (reason C of the paper, the decision of the user) | A block of a student of another room gives 0 of 36 in 6 of 6 tests, where the block of a student of the same room gives 19 to 25. For the middle and the last block this 0 does not tell "wrong content" from "does not fit" | 6.40, 6.41, 6.48 |
| What does a block carry? | Layers 0 to 5 decide which board is first, in 6 brains (3 first blocks, 2 receivers each); a trained receiver does not override them. For the other blocks no content is shown. The place on the board comes from the receiver in two clear cases | 6.41, 6.46, 6.48 |
| Which block holds the place on the board? | No one block, by the rule written first. The last block of the strong student `r3` carries the place to a robot with no other part of `r3` (29 of 36 within 6 cm). The last block of the weaker student of room 900 does not carry it alone. The middle and the first block give the place in at most 6 of 36 attempts. The case repeats in room 902 (28 of 36). In room 900 the same brain presses at a third place (0 of 36 at either spot), so the block holds no fixed place | 6.50, 6.52, 6.58 |
| What does the middle block hold? | No general answer. `r3` without it makes steps 1 and 2 and then goes to a wrong board; `r1` without it stops after step 1. A foreign middle block fails as a removal does, so its 0 says nothing about the giver. Each of four runs without its middle block still makes step 1 and finishes 0 routines (rule first); the weak runs `r2` and `r5` make 4 and 5 steps without it | 6.53, 6.55, 6.58 |
| Which last layers matter for the press? | In `r1`, layers 20 and 21: without them 11 of 36 alone and 23 to 25 with the note, two tests. The misses are 6 to 8 cm at step 1, at the limit, and the note repairs them. Without layers 22-23 or 18-19 the student is as before | 6.53, 6.55 |
| Do two good runs share their parts? | The middle layers: no, as a group (5 of 12 trades work). `r1` is the one giver that works in each receiver of that group of four runs; `r3` works in 2 of 4. The weak runs `r2` and `r5` work in 0 of 6. The last layers trade between runs that hold the routine (4 of 4) and do not repair a failed run (0 of 2). Where a trade breaks does not go with the giver: two predictions, both fail | 6.43, 6.54, 6.55, 6.58 |
| Does the middle block of a good run repair a weak run? | No, by the rule written first. Twelve runs of the recipe: 5 good, 5 weak. Of 20 trades (5 givers, 4 receivers) 4 repair; no run repairs two thirds of its receivers; `r1` repairs 2 of 4. 9 trades end at 0 to 2 whole routines | 6.57, 6.59, 6.60 |
| Does a traded brain read a note? (reason A) | No reading; A stays out. A student of 1,800 steps reads the note of room 903 (28 of 36) and not of its own room | 6.42 |
| How do the last layers hold the routine and block the note? | Layer by layer: with 0, 1, 2, 3, 6 layers removed the routine alone goes 28, 21, 11, 2, 0 and the note goes 2, 12, 23, 25, 31 | 6.44 |
| Where is the spot when the last layers do not learn? | In layers 12 to 17. The place of a part moves; in the students seen the order of the parts stays | 6.45 |
| Where does room 902 stop? | At step 4, where yellow is due a second time: the student goes to red and stands there, and the note-reading brain does not leave that place either | 6.22 |
| Where is the change in the weights? | In each layer, in many directions. Two runs of one recipe share little of it (cosine 0.12; head 0.93) | 6.6, 6.14 |

Not shown yet: a recipe that is stable over the steps, a third room, notes of a real lesson in place of the exact notes, and
a teacher that does not read the true state of the simulator. The next runs are in 6.24.

### 6.1 Rung A in room 900: the note acts in the middle layers, and a linear map holds most of it (2026-12-22)

The robot rehearses 24 times alone with exact notes (`practice.exact_notes`): 23 whole routines, 16,963 moments. Each 6th moment is
used: 2,827 moments. The moments of the last 8 attempts are the test (855). The others fit the vectors and the maps. The loss is
the loss of the training against the label that the output of the teacher gives.

- The quiet run has a loss of 3.14. The noted run has 0.10 against its own label, so 0.10 is the floor.
- Patching, the state of the noted run at the last token: no effect up to layer 8 (3.1). The loss falls between layers 9 and 14
  (2.83, 2.36, 2.33, 2.09, 1.58, 0.56). From layer 21 on it is at the floor (0.14, 0.10). So the note reaches the last token in
  layers 9 to 14, and a little more of it comes until layer 21.
- One vector for each step is not enough: the best layer (14) gives 2.14. The effect of a note is not the same in each moment of
  its step. It depends on what the robot sees and where it is.
- A linear map from the key of the quiet run to the difference, fitted on other attempts, gives 0.83 at layer 14, 0.60 at layer
  17, and 0.53 at layer 21. The gate was a fifth of the quiet loss (0.63): layers 17 to 21 pass it.

| layer | patching | one vector for each step | linear map of the key |
|---|---|---|---|
| 8 | 2.97 | 3.07 | 2.98 |
| 10 | 2.36 | 2.86 | 2.40 |
| 12 | 2.09 | 2.86 | 2.17 |
| 13 | 1.58 | 2.72 | 1.70 |
| 14 | 0.56 | 2.14 | 0.83 |
| 16 | 0.36 | 2.23 | 0.62 |
| 17 | 0.33 | 2.26 | 0.60 |
| 19 | 0.29 | 2.35 | 0.59 |
| 21 | 0.14 | 2.39 | 0.53 |
| 22 | 0.10 | 2.49 | 0.65 |
| 23 | 0.10 | 2.45 | 1.34 |

What this says about the link between memory and training: for one room, the note is close to a linear function of what the
brain already computes with no note. About 83% of the loss that the note removes comes back with one matrix at one layer, fitted
by a linear solution on about 2,000 moments. This is the open loop, and the change is only at the last token. Rung B tests the
change of the weights, which acts at each token, and the closed loop.

### 6.2 Rung B in room 900: the change of one matrix holds in the open loop and fails in the closed loop (2026-12-23)

The data are the data of 6.1. The change is a true change of `mlp.down_proj` of one layer, so it acts at each token. The term
that keeps other inputs is the covariance of the keys at each token, from 600 moments of the practice in other rooms.

First scan, open loop (14 layers, 3 strengths; file `scan_900_12_first.json`). "Other" is the loss on moments of other rooms
against their own labels. It is 0.23 with no change.

| layer | strength | loss against the teacher (3.14 with no change) | other (0.23 with no change) |
|---|---|---|---|
| 12 | 1 | 2.09 | 0.23 |
| 13 | 1 | 1.63 | 0.27 |
| 14 | 1 | 0.86 | 0.97 |
| 17 | 1 | 0.71 | 0.86 |
| 21 | 1 | 0.56 | 0.85 |
| 21 | 10 | 0.82 | 0.38 |
| 23 | 1 | 0.54 | 1.20 |

- The change learns the routine from layer 14 on, as the patching of 6.1 says.
- At the strength that learns the routine, the loss on other rooms is four times the loss with no change.

First closed loop (layer 21, strength 1; file `edit_900_12_first.json`):

| | with no change | with the change |
|---|---|---|
| Open loop: loss against the teacher | 3.14 | 0.56 |
| Whole routines alone with the quiet input | 0 of 12 (31 of 36 with notes) | 0 of 36, and no touch in 35 attempts |
| Whole routines with speech on the scenes 700 to 735 | 35 of 36 | 12 of 36 |

The gate of rung B fails for this version on both measures. This is the second failure of the table of section 5: the change
holds in the open loop and fails in the closed loop. It is also the third: the change destroys other skills. The job stopped
after this setting, because the three settings that were left were weaker versions of the same change.

Two reviews of the code came before the next run (one for the truth of the measures, one for the memory and the failure
paths). Their findings changed the measures from here on:

- The last 8 attempts of the rehearsal have two parts. The first 4 choose between settings ("choose"), and the last 4 give
  the number of the record ("report"). Before, the same moments did both.
- The moments of other rooms come from two stores with rooms of their own: one gives the covariance, the other tests what
  the change keeps. Before, both halves came from the same 12 robots in the same rooms, so the test was too kind. Each 8th
  moment is kept, for more rooms and more steps in the same number of moments.
- The term that keeps other inputs has a second part: the covariance of the keys at the last token, with its own weight
  ("last"). The output is read at the last token, and the first term has about 120 picture tokens for each last token.
- The closed loop has a start number of its own for the record (`--first`). The reference with the quiet input has 36
  attempts, and the speech check runs two times with no change, which gives the noise of this measure.
- The record of a run has the seconds of the rehearsal, of the teacher, and of the practice in other rooms.
- A job stops before a decode that leaves less than 10 GiB of main memory, and it does not write over a record.

Second scan, open loop, with these measures (files `scan_900_12_single.json`, `scan_900_12_together.json`). With no change
the loss against the teacher is 3.04 (choose) and 3.26 (report), and the loss on other rooms is 0.20.

| layers | strength | last | choose | report | other (0.20 with no change) |
|---|---|---|---|---|---|
| 21 | 1 | 0 | 0.49 | 0.62 | 0.54 |
| 21 | 1 | 10 | 0.55 | 0.69 | 0.27 |
| 21 | 1 | 100 | 0.57 | 0.71 | 0.26 |
| 21 | 10 | 10 | 0.91 | 1.08 | 0.21 |
| 17 | 1 | 10 | 0.75 | 0.83 | 0.25 |
| 14, 17, 21 | 1 | 0 | 0.33 | 0.42 | 0.84 |
| 14, 17, 21 | 1 | 10 | 0.35 | 0.44 | 0.41 |
| 14, 17, 21 | 1 | 100 | 0.36 | 0.45 | 0.40 |
| 14, 17, 21 | 10 | 10 | 0.58 | 0.60 | 0.32 |

- The term for the last token removes most of the damage to other rooms for a small price: with one layer, 0.54 falls to
  0.27 and the loss against the teacher rises from 0.62 to 0.69.
- Three layers together learn more of the routine than one layer (0.44 against 0.69), with more damage (0.41 against 0.27).
  Each layer fits what the layers before it leave.
- The solution of one layer takes 20 to 25 seconds, and that of three layers 60 seconds. The teacher needs 21 seconds for its
  states. No gradient step is used.

The open loop does not say if the robot does the routine. Section 6.3 has the closed loop with the student in control.

### 6.3 Rung B with the student in control: the coarse routine goes into the weights, the exact spot does not (2026-12-23)

The stage `refit` of `weights.py` is the fix that section 5 names, with no gradient step. A round has three parts. The change
is solved from the pool of moments. The robot drives 12 attempts alone with the change and the quiet input. The teacher, which
has the unchanged weights and reads the note, gives its states for each 6th moment of these attempts, and the moments go into
the pool. The teacher does not drive, and no human time is used. Settings from the second scan of 6.2: strength 1, last 10.

Three layers (14, 17, 21), file `refit_900_12_three.json`:

| round | moments in the pool | loss where the student drives | place error | heading error | whole routines | attempts with a touch |
|---|---|---|---|---|---|---|
| 0 | 1,983 | 8.34 | 0.51 | 0.63 | 0 of 12 | 1 |
| 1 | 3,203 | 1.46 | 0.10 | 0.07 | 0 of 12 | 2 |
| 2 | 4,285 | 1.71 | 0.10 | 0.10 | 0 of 12 | 6 |
| 3 | 5,320 | 1.24 | 0.06 | 0.05 | 0 of 12 | 2 |
| 4 | 6,057 | 1.31 | 0.07 | 0.06 | 0 of 12 | 3 |

The last change, 36 attempts alone from the starts of the choice: 0 whole routines. 16 attempts have 1 or 2 right touches. 20
attempts end with no touch, and 16 with a touch beside the spot. Speech on the scenes 700 to 735: 24 of 36 (35 with no change).

One layer (21), file `refit_900_12_one.json`: the loss where the student drives falls from 13.4 to 1.0 and the place error from
0.82 to 0.10. No attempt of a round has a touch. The last change has 0 whole routines of 36 (4 attempts with one touch), and the
speech check has 8 of 36.

What the rounds show:

- In round 0 the loss where the student drives is 8.3, and the loss on the moments of the teacher is 0.44. The student leaves
  the states of the rehearsal at once. This is the cause of the failure of 6.2.
- One round with the student in control removes most of this. The place error falls from 0.51 to 0.10. The robot then walks
  to the right board and reaches out.
- The rounds after that do not help. The loss on the moments of the teacher rises from 0.44 to 0.57 as the pool grows: a
  linear change of three matrices does not hold all moments.
- The part that stays wrong is the fine part. After round 4 the press agrees with the teacher in 84% of the moments: the
  teacher presses in 23% of them and the student in 12%. The other yes and no outputs agree in more than 99%.
- This fine part is what the note carries: the place of the hidden spot on the board, and from that the moment of the push.
  The order of the boards goes into the weights. The exact spot does not.
- The loss on other rooms in the open loop (0.41 and 0.36) does not predict the speech check (24 and 8 of 36). The closed
  loop is the only fair test for measure 2 also.
- One round takes about 60 to 80 seconds for the solution, 2 to 4 minutes for the 12 attempts, and 15 seconds for the teacher.

The gate of rung B fails for these versions: 0% of the reference in measure 1, and 11 or more routines lost in measure 2.
Rung B gives two results that stay: the place where the note acts, and the split between the coarse routine and the exact
spot. Rung C tests if training with the same teacher and the same student-in-control data gets the exact spot.

### 6.4 Rung C, first run: training gets the walk and the reach, and the press stays below its bar (2026-12-23)

`consolidate.py` is rung C. The teacher is a copy of the practised brain that does not change, and it reads the note. The
student is the same brain with the quiet input. Its text layers, its state layer, and its output layer can change (753
million numbers). Its picture layers do not change. Round 0 learns from
the moments of 16 attempts of the rehearsal. From round 1 on, the student drives 12 attempts alone before the round, the
teacher gives its output for each moment, and each 3rd moment goes into the pool. A round has 300 steps, a batch has 32
samples, half of them from the old practice, and the rate is 2e-5. The label of a sample is the output of the teacher
after the bars of `lessons.label`. File `train_student_all.jsonl`.

| round | steps | moments in the pool | loss of the training | loss on the moments of the teacher | whole routines alone | right touches of 432 | attempts with no touch at the end |
|---|---|---|---|---|---|---|---|
| start | 0 | 3,956 | | 3.21 | | | |
| 0 | 300 | 3,956 | 0.37 | 0.53 | 0 of 36 | 0 | 23 |
| 1 | 600 | 5,598 | 0.30 | 0.43 | 0 of 36 | 0 | 36 |
| 2 | 900 | 8,010 | 0.23 | 0.48 | 0 of 36 | 1 | 36 |
| 3 | 1,200 | 10,452 | 0.22 | 0.47 | 0 of 36 | 54 | 30 |
| 4 | 1,500 | 12,503 | 0.23 | 0.49 | 0 of 36 | 81 | 29 |
| 5 | 1,800 | 14,939 | 0.21 | 0.49 | 0 of 36 | 20 | 36 |

Before the training, the brain with the note has 30 whole routines of 36, and the speech check has 33 of 36. After the
training, the speech check has 28 of 36, and the trained brain with the note has 5 of 36. The training takes 697 seconds
and the 60 attempts of the student with the labels of the teacher take 730 seconds. The tests take most of the 111 minutes.

The run is far from the reference of measure 1: no whole routine alone. The best attempt has 8 right touches of 12.

Why the robot stops. A check with the saved weights compares the student with the teacher, moment by moment. Its script is
not in the repository yet.

| | moments of the teacher (1,707) | moments where the student drives (9,241) |
|---|---|---|
| "move" the same as the teacher | 99.3% | 100% |
| "hand" the same | 98.4% | 99.8% |
| "press" the same | 93.1% | 49.7% |
| share of moments with a press: teacher, student | 14.2%, 7.9% | 56.2%, 5.9% |
| place error, reach error | 0.06 m, 0.02 m | 0.04 m, 0.02 m |
| press output of the student where the teacher presses, median | 2.3 | 0.6 |
| share of these moments above the bar of 2.0 | 53% | 11% |
| share of these moments above 0 | 77% | 65% |

- The student walks to the right board and holds the hand 1 to 3 cm from the place that the teacher names. Then it stands.
  All 12 attempts end with "no touch" after 120 seconds with the hand out.
- In 3 of the 6 attempts that the check prints, the teacher says "press" with an output of 3 to 4, and the student has
  an output of 1.3 or less. A press counts only above 2.0 (`words.SURE`). The student knows the moment of the press and is not sure of it.
- In the other 3, the teacher itself is below the bar: its output is between -1.6 and 1.5, because the hand of the
  student is 2 to 3 cm beside its place. One quarter of the moments with no press of the teacher have an output above 0.7.
- This is a fault of the label and not of the weights. The label says "yes" above the bar and "no" below it. On the states
  of the student the teacher stays near the bar, so like states get the two labels, and the student that learns them ends
  between them: below the bar. The practice had no such fault, because its labels came from the exact program.
- With 2.0 added to the press output of the student, 12 attempts have 16 right touches and not 6, and no whole routine.
  They stop at step 2 or 3, where the reach error is 0.07 m and the press output is -3.7 against 5.2 of the teacher. The
  student has few moments of its own at the later steps, because each attempt stops early. More rounds give these moments.
- The trained brain with the note agrees with the teacher on the moments of the teacher (press 94.6% the same), and has
  5 whole routines of 36. A small error in the press is enough to stop a routine of 12 touches.

The second run changes one thing (`--soft`): each yes or no learns the output of the teacher itself, with no bar. An output
beyond 6.0 on the side of the teacher costs nothing. This goal also has more weight than the label: for an output that is on
the right side of the bar and not as far as the teacher, the pull is up to 20 times as strong. The record of a round now has the comparison of the table above for the
12 attempts that the student drives before the round. File `train_student_soft.jsonl`.

| before round | right touches in the 12 attempts of the student | place error | reach error | share of moments with a press: teacher, student |
|---|---|---|---|---|
| 1 | 2 | 0.53 m | 0.08 m | 3%, 10% |
| 2 | 10 | 0.04 m | 0.03 m | 31%, 6% |
| 3 | 21 | 0.03 m | 0.02 m | 53%, 8% |
| 4 | 17 | 0.12 m | 0.03 m | 30%, 6% |
| 5 | 39 | 0.06 m | 0.02 m | 27%, 10% |

After round 5, 36 attempts alone: 0 whole routines and 124 right touches of 432. The first run has 20 there, and 81 at its
best round. Each attempt has 1 to 5 right touches. 30 attempts end with no touch and 6 with a touch beside the spot. The
speech check falls from 31 to 21 of 36, and the trained brain with the note has 8 of 36 (30 before). The training takes 699
seconds and the attempts of the student 744 seconds.

- The output of the teacher as the goal helps: the robot now gets to step 4 or 5 in most attempts, and it does not fall back.
- The robot gets about one step farther for each round. It learns a step only after it has moments of its own at this step,
  and it has them only after it passes the step before. With 12 steps this needs many rounds.
- The damage to the speech in other scenes grows (10 routines lost). The old practice in each batch does not stop it. The
  quiet samples of the old practice are not in the batch, and these are the inputs that the student now answers in a new way.

Two changes follow, one for each fault, and each is one run:

- `--share 0.7`: in the attempts for the pool, the driver is drawn again about each 7 seconds: the student with a chance
  of 70%, else the teacher. A piece of the teacher lasts about 10 seconds, and a piece of the student about 22. This is the mix of the two drivers of the practice, with the brain that reads the note in the
  place of the exact program. An attempt then gets past the step where the student stops. The tests stay with the student
  alone.
- `--keep`: each sample of the old practice has the output of the unchanged brain as its goal, and the quiet samples stay
  in. The student learns the teacher with the note in its room, and itself as it is in all other rooms.

The third run adds `--share 0.7` to the second run. File `train_soft_share.jsonl`. The touches of the attempts for the pool
are not touches of the student alone, so the table has only the test after round 5.

| run | whole routines alone | right touches of 432 | attempts with 10 or more touches | speech in other scenes, before and after | brain with the note after |
|---|---|---|---|---|---|
| 1: labels | 0 of 36 | 20 | 0 | 33, 28 | 5 of 36 |
| 2: outputs of the teacher | 0 of 36 | 124 | 0 | 31, 21 | 8 of 36 |
| 3: and the teacher drives 30% of the pool attempts | 1 of 36 | 219 | 8 | 33, 18 | 4 of 36 |

Each run has 1,800 steps, 60 attempts for the pool, and about 700 seconds of training. The attempts for the pool take 730,
744, and 969 seconds.

- The mixed control helps: the student alone makes half of all touches, and 8 attempts stop at touch 10 or 11. One attempt
  is a whole routine. The reference of 30 of 36 is far.
- 28 attempts end with no touch. The student still stands at some steps, most often after touch 5, 6, or 11.
- The damage to the speech in other scenes grows with the success in the room: 5, 10, and 15 routines lost. The two checks
  before a training give 31 and 33 of 36 for the same brain, so a difference of 2 is noise.

The fourth run adds `--keep` and has 12 rounds, with the tests after round 5 and round 11. The test after round 5 compares
with run 3 and shows what `--keep` does. The test after round 11 shows what more rounds do.

File `train_soft_share_keep.jsonl`. Before the training the brain with the note does 31 of 36 and the check with speech has 32.

| run 4 after | right touches alone, of 432 | whole routines alone | attempts with no touch | speech in other scenes | brain with the note |
|---|---|---|---|---|---|
| 1,800 steps, 60 attempts for the pool | 27 | 0 of 36 | 35 | 30 | no test |
| 3,600 steps, 132 attempts for the pool | 130 | 0 of 36 | 30 | 26, and 23 in a second check | 9 of 36 |

The touches in the attempts for the pool, in which the teacher drives 30% of the time, are 41, 79, 40, 81, 86, 75, 103, 109,
105, 92, and 117 of 144 for rounds 1 to 11. The training takes 1,442 seconds and the attempts for the pool 2,686 seconds.

- At the same 1,800 steps `--keep` keeps the speech (30 against 18 in run 3) and costs the routine (27 touches against 219).
- More rounds bring the routine back in part: 130 touches at 3,600 steps. The speech then falls too, to 26 or 23. The two
  goals trade against each other in this run, and neither one reaches its reference.
- The two checks with speech after round 11 use the same weights and the same scenes. They give 26 and 23. So the noise of
  this check is at least 3 routines, and not 2.
- The student does well where the teacher helps and stops where it is alone: 117 of 144 touches in the mixed attempts of
  round 11, and no whole routine alone in 36.

Two reviews of these runs (one of the code, one of the method, each with the order to refute) find no wrong number in the
record. They find these limits. Each limit holds for runs 1 to 4.

- Each option has one run. The speech check of the same brain gives 31 to 33 of 36, and the right touches of run 1 go from
  54 to 81 to 20 in three rounds. A difference between two runs is not yet a result. The 432 touches are not 432 trials: an
  attempt ends at its first fault, so a test has 36 trials.
- The options were chosen on the same 36 starts and the same 36 scenes. No number here is a number of the record. The
  options `--starts`, `--scenes`, and `--repeat` give other starts, scenes, and draws for it.
- Two runs differ in more than the named option: `--share` and `--keep` also change which samples each batch draws.
- The goal of `--soft` for the press does not have the rule "no press without a hand" of the label.
- The notes of the rehearsal are the exact notes. A program writes them from the true spots (`practice.exact_notes`). The
  teacher is then a brain with the answer in its input. "No human time" is true for the training and not for the notes.
- The brain with the note after the training (4 to 8 of 36) is in no measure of section 3. It is a loss too.
- The speech check has speech in each step. No test has the quiet input in another room, so no test shows if the routine
  of room 900 now runs in each room.

Controls that the reviews name, in the order of their worth for the time:

1. `--policy teacher` with the same steps: plain training on the moments of the teacher. Without it, "the student in
   control" has no comparison.
2. The labels of the exact program on the states of the student, in the place of the outputs of the teacher. This is the
   best teacher that this room can have. It shows if the limit is the teacher or the student.
3. The saved weights in other rooms, with the quiet input and with the notes of these rooms. Tests only.
4. `--share 0.7` with only the moments of the student in the pool. This tells the wider cover from more data of the teacher.
5. After the choice of one set of options: repeats with other draws, other starts, and other rooms.

### 6.5 The queue after run 4, and the rule that reads it (2026-12-23)

The four runs of 6.4 chose their options on one set of test starts, with one run for each option. This section fixes the order of
the next runs and the rule for a clear signal. It is in the record before the numbers of these runs exist.

**The finding that starts the queue.** Run 4 adds `--keep` to run 3. At the same 1,800 steps its student makes 27 right touches
alone of 432, against 219 in run 3, and the check with speech has 30 of 36 routines, against 18. The protection of the old skills
keeps the speech and costs the routine. A cause that fits: a quiet text has the same form in each room ("Step N. Touched: ...
Heard: nothing."). With `--keep` the quiet samples of other rooms say "stay as you were", and the samples of this room say "do the
routine". Only the picture tells the two apart. Run 3 has no such samples, and it loses the speech.

**A name for the routine.** The option `--key` puts a short name before each quiet text of the student in this room, for example
"Routine A.". The note of a step has the color, the side, and the distance. The name has none of them: the spots and the order must
be in the weights. A quiet text with no name stays the input of the other rooms, so the two goals no longer meet in one input.
The same name is the plain way to hold several routines in one set of weights (D2).

**The queue.** One GPU job runs at a time.

| # | Run | Question | How | About |
|---|---|---|---|---|
| 1 | Stall check | Is the teacher right on the states that the student visits? | `stall.py` on the student of run 3: teacher and student against the exact program | 20 min |
| 2 | Plain training | What does training on the attempts of the teacher give with the same steps? | `--policy teacher --soft`, 1,800 steps | 50 min |
| 3 | Name of the routine | Does the name remove the conflict of run 4? | run 4 with `--key` | 2 h |
| 4 | Own moments | Does mixed control help by the states it reaches, or by more moments in which the teacher drives? | run 3 with `--own` | 1 h |
| 5 | Other rooms | What do the saved weights do in other rooms, quiet and with the notes of those rooms? | `elsewhere.py`, tests only | 2 h |
| 6 | Labels of the program | Only when run 1 shows a teacher that is wrong on the states of the student | a new option | 2 h |
| 7 | Goals in the middle layers | Only when run 3 stalls: the student also learns the last-token state of the teacher from layer 14 on (rung A, 7.2) | a new option | 2 h |

Beside the queue, with no GPU: `moved.py` measures which weights the first three runs change (measure 4).

**The rule for a clear signal.** It is a working rule of this record. The authors can change it before the frozen recipe runs.
The recipe is frozen first. Then it runs with test starts and scenes that no run has used, in 3 repeats (`--repeat`), in room 900
and in two more rooms of the design.

- Clear yes: in each repeat the student alone, with the quiet input or the name, does at least half of the whole routines of the
  brain with notes. The plain training of run 2 with the same steps does less than half of that. The check with speech loses 4
  routines of 36 or fewer.
- Clear no: the labels of the exact program on the states of the student, with twice the steps, still give under 4 whole routines
  of 36. Then the student is the limit, and the path "learn the outputs of the brain that reads the note" is closed in this form.
- Between the two the record says "no signal yet", and the queue goes on with the next cause.

### 6.6 Measure 4: training of all text layers moves each layer, in many directions (2026-12-23)

`moved.py` compares the saved students of the first three runs of 6.4 with the unchanged brain. Each student has 1,800 steps from
the same start. The script runs on the CPU in 47 s. One number of it has a second calculation by hand that agrees (layer 14,
`mlp.down_proj`, run 3: ratio 0.069, stable rank 44.8).

| Question | Answer |
|---|---|
| How many numbers change? | All 753 M that can learn. The weight decay of the training moves each number |
| How large is the change? | 2.5% to 2.6% of the norm of the weights, 2.1% to 4.7% in each layer |
| Which layers? | Each one. Layers 0 to 13 hold 56% to 60% of the squared change, layers 14 to 23 hold 38% to 43%. The share of a layer follows its count of numbers |
| Which matrices? | Attention input and the three MLP matrices hold about 17% to 23% each, near their share of the numbers. The state layer holds 1.2% of the change with 0.14% of the numbers |
| How many directions? | The change of one MLP or attention matrix has a stable rank of 13 to 32, and 150 to 330 of 1,024 singular values hold 90% of it. Noise of this shape has a stable rank near 435 |
| Do the runs agree? | In part. The cosine of two changes is 0.17 to 0.24 for the whole model, 0.12 to 0.25 in layers 0 to 19, and it rises to 0.50 to 0.72 in layer 23. Chance is near 0.0005 |

What this shows: plain training of all text layers does not put the memory into the layers where the note acts (from layer 14,
6.1), and not into few directions. What it does not show:

- The optimizer takes steps of about the same size for each number. A flat share can come from the optimizer and not from the
  memory.
- The three runs share the start, the room, and most of the data. The shared part of their changes can be the shared data and
  not the routine.
- A norm does not say which part of the change carries the routine. Only a test in the room says it.

So the question of the paper, "which weights must change", needs runs and not norms. Two kinds, for the queue of 6.5 after its
first five runs:

- Cut a saved change and test it in the room, with no new training: only the layers from 14 on, only the layers before 14, and
  each matrix cut to its first k singular directions.
- Train fewer weights from the start (C3): `--weights low`, `one`, and `head`, and the layers from 14 on.

### 6.7 The stall check: where the student stops, the teacher has no way out either (2026-12-23)

`stall.py` runs the student of run 3 for 12 attempts alone in room 900. For each moment it keeps three outputs: the student
with the quiet input, the teacher with the note, and the command of the exact program that reads the note. Files
`stall_soft_share.json`, `stall_soft_share_ends.json`, and `stall_soft_share_teacher_drives.json`. No weight changes.

| On the moments of | student against teacher | teacher against program |
|---|---|---|
| the student alone, first run: 0 whole routines of 12, 9,907 moments | press the same 92%, place 4.7 cm, hand 2.9 cm | press the same 83%, place 6.4 cm, hand 8.3 cm |
| the student alone, second run from the same starts: 1 of 12 | press 91%, place 4.8 cm, hand 3.5 cm | press 82%, place 5.6 cm, hand 9.5 cm |
| the teacher at the controls after the first piece: 6 of 12 | press 96%, place 4.7 cm, hand 1.9 cm | press 69%, place 4.3 cm, hand 2.7 cm |
| the teacher at the controls from the start (the clean reference): 9 of 12 | press 95%, place 5.1 cm, hand 2.0 cm | press 82%, place 4.3 cm, hand 1.9 cm |

- The press of the student is no longer weak. Where the teacher presses, the press output of the student has a median of 2.75,
  and 70% are above the bar of 2.0. In run 1 the median was 0.64 and 11% were above the bar (6.4).
- The student follows the teacher on its own states: the hand is 3 cm from the hand of the teacher. The teacher is the one
  that leaves the program there: its hand is 8 to 10 cm from the hand of the program, against 2.7 cm when the teacher drives.
  The allowed error of a touch is 6 cm.
- The 8 stops of the second run have one pattern. Student, teacher, and program all give no press. The program wants the hand
  back at its ready place and the body about 10 cm more to the front. The teacher and the student hold the hand out at the
  board and ask for 5 to 8 cm. The robot stands so for 120 s.
- The teacher stops too. With the teacher at the controls, 3 of 12 attempts end with no touch, at steps 4, 4, and 9. There the
  program wants the press, with the hand 2 to 5 cm more to the front. The teacher and the student hold the hand short of it
  and do not press.
- Two runs from the same starts give other touches (1, 11, 3, 1, 1, 6, 8, 9, 0, 0, 0, 3 and 1, 11, 3, 0, 0, 11, 12, 0, 3, 0, 0,
  8). The simulation with the brain in the loop does not repeat exactly, so one attempt is not a fixed trial.
- A limit of the third row, found by a review: the student drives the first piece of each attempt, about 7 s in the mean and
  much longer for some robots. 3 attempts end with a wrong touch at step 1, 10 to 20 cm from the spot. So the row is not a
  clean reference of the teacher. `rehearse` now draws the first driver too, and the fourth row is the reference from that
  code (file `stall_teacher_drives_clean.json`): 9 whole routines of 12, 3 wrong touches, and no stop.
  A wrong touch at step 1 is a second fault of the student. It is not a stop.

What this means for the method. The outputs of the teacher are the wrong goal exactly where the student needs help: in a
stop the teacher says "hold". More attempts with the teacher as the label do not teach the way out. The exact program has a
way out, and it reads the same note. So the run with the labels of the program (item 6 of 6.5) is due now, and it moves
before the run with the name. The option is `--labels program`: the goal of each moment that the student visits is the
command of the program, with each yes or no at the cut of `--soft`. The first samples of the rehearsal get the label of the
teacher at the same cut, so that one batch has one scale for a yes or no. A student of this run can be better than its teacher brain (D5), because the program does not stop.

The program reads the note and the true state of the simulation. It is a teacher for a rehearsal in simulation. On a real
robot it does not exist, and the record must say so.

New order of the queue: plain training (running), labels of the program, the name of the routine, own moments, other rooms.

### 6.8 Plain training on the attempts of the teacher: more whole routines, and the other skills stay (2026-12-23)

Item 2 of the queue. `--policy teacher --soft`, 1,800 steps, file `train_teacher_soft.jsonl`. The samples are the 3,956 moments
of 16 attempts of the rehearsal, in which the teacher drives. The student drives no attempt. The training takes 720 seconds.

| After 1,800 steps | whole routines alone | right touches of 432 | no touch | wrong touch | brain with the note | speech in other scenes |
|---|---|---|---|---|---|---|
| plain training on the attempts of the teacher | 4 of 36 | 136 | 4 | 28 | 32 of 36 | 29 of 36 |
| run 3: the student drives, the teacher labels | 1 of 36 | 219 | 28 | 7 | 4 of 36 | 18 of 36 |
| run 4 at 3,600 steps: the same with `--keep` | 0 of 36 | 130 | 30 | 6 | 9 of 36 | 26, 23 |

- The plain training has more whole routines than each run with the student in control, with a tenth of the moments and with
  no attempt of the student. It keeps the brain with the note (32 of 36) and most of the speech (29). The reviews asked for
  this comparison. Without it the record had the wrong reading of runs 1 to 4.
- The two kinds of student fail in opposite ways. The plain student presses and goes to the wrong board: 23 of its 28 wrong
  touches are a clean touch of a board that is not due, most often blue when green or white is due (12 times), and purple
  or white at step 1 when red is due (6 times). The student in control goes to the right board and then stops.
- A cause that fits the damage of runs 1 to 4: an attempt that stops lasts 120 s, and each of its moments goes into the
  pool with the goal "hold" of the teacher (6.7). The pool of run 3 has 15,319 moments, and most attempts in it stop.
  The student learns to hold, with the note and without it.

So the two ways are not rivals. The attempts of the student give the states off the path of the teacher, where the plain
student takes the wrong board. The commands of the exact program give the way out of a stop. The run with `--labels program`
has both. It is running (file `train_program_share.jsonl`, 12 rounds, tests after rounds 6 and 12).

The plain training is also the cheap first step for the curve of C1: the same training with more attempts of the teacher,
and with more steps.

### 6.9 The labels of the exact program on the states of the student: 17, then 23 of 36 whole routines alone (2026-12-23)

Item 1 of the queue after 6.7. `--policy student --soft --share 0.7 --labels program`, 12 rounds of 300 steps, file
`train_program_share.jsonl`. Round 0 learns from the 16 attempts of the rehearsal. From round 1 the student and the teacher
share the control of 12 attempts in each round, as in run 3. The one change from run 3 is the goal of a sample: the command
of the exact program at that moment, and not the output of the teacher. The student gets the quiet text. The training takes
1,475 seconds, the 132 attempts take 2,127 seconds, and the run with its two sets of tests takes 7,858 seconds.

| Student | steps | whole routines alone | right touches of 432 | no touch | wrong touch | brain with the note | speech in other scenes |
|---|---|---|---|---|---|---|---|
| labels of the program, the student shares the control | 1,800 | **17 of 36** | 308 | 3 | 16 | 20 of 36 | 30 of 36 |
| the same run | 3,600 | **23 of 36** | 332 | 2 | 11 | 13 of 36 | 23 of 36 |
| run 3: outputs of the teacher, the student shares the control | 1,800 | 1 of 36 | 219 | 28 | 7 | 4 of 36 | 18 of 36 |
| plain training on 16 attempts of the teacher (6.8) | 1,800 | 4 of 36 | 136 | 4 | 28 | 32 of 36 | 29 of 36 |
| the unchanged brain (start of runs 1 to 4) | 0 | no test | | | | 30, 31 of 36 | 31 to 33 of 36 |

Touches in the 12 attempts with shared control, rounds 1 to 11: 45, 34, 30, 74, 62, 87, 112, 108, 112, 139, 67 of 144. The
pool has 28,052 moments at the end. Run 3 had 15,319 moments after half as many rounds: the attempts of this run stop less.

What the failures are (the step of a failure is its touches plus 1):

- **After 1,800 steps, alone, 19 failures.** 7 touch blue at step 5, where white is due; 5 of them are a clean touch of the
  blue board. 5 touch blue at step 10, where blue is due, 7 to 10 cm beside its spot. 4 touch the board that is due, 6 to
  10 cm beside its spot (steps 1, 2, 3, 11). 3 end with no touch at step 7.
- **After 3,600 steps, alone, 13 failures.** No failure is a touch of a board that is not due. 11 touch the board that is due,
  6 to 11 cm beside its spot (5 at step 5, 2 at step 11, and one each at steps 1 to 4). 2 end with no touch (steps 4, 8).
- **The brain with the note.** Each wrong touch is on the board that is due, 6 to 25 cm beside its spot: 16 after 1,800 steps,
  20 after 3,600 steps. 3 attempts end with no touch after 3,600 steps.

Readings:

- The stops go away. 3 and 2 attempts of 36 end with no touch, against 28 in run 3. This fits 6.7: the program gives a way
  out at the place where the output of the teacher says "hold".
- After 3,600 steps the student has the order of the 12 boards with no note: no failure is an order error. What it lacks is
  the last centimetres of the hidden spot. The allowed error is 6 cm, and most wrong touches are 6 to 8 cm beside the spot.
- The routine in the weights costs the other two skills. The brain with the note goes from 30 or 31 to 20 and then to 13 whole
  routines, and it fails by the same few centimetres. The speech check holds after 1,800 steps (30) and falls after 3,600
  steps (23; the noise of this check is at least 3). No sample of this run has a note, and the old practice has no goal
  that holds the first outputs (`--keep` is off).

Against the rule of 6.5: the "no" case is out, since the labels of the program give more than 4 of 36. The "yes" case is not
shown. After 1,800 steps the three numbers of the rule hold in this one run (17 is more than half of 31; plain training has 4;
the speech loses 2 or 3). The rule asks for a frozen recipe, three repeats, starts and scenes that no run used, and two more
rooms. After 3,600 steps the speech loses 9 or 10, which is more than the rule allows.

Limits of this result:

- It is one run in one room. The simulation does not repeat exactly (6.7), and the tests use the starts and scenes that the
  runs before also used.
- The teacher of this run is the exact program. It reads the note of the step and the true state of the simulator. The notes
  are the exact notes from the true spots, not the notes of a real lesson (rung D4). Whether such a teacher is acceptable for
  the claim is a decision of the authors.
- The comparison with plain training is not at equal data. This run has 132 more attempts, and the plain training of 6.8 has
  the outputs of the teacher as goals, not the commands of the program. The next run closes this gap.

Where the change is (`moved.py`, file `moved_900_program.json`; the saved student is the one after 3,600 steps, and the two
other students have 1,800 steps):

- The change is 4.6% of the norm of the weights (run 3: 2.6%, plain training: 2.3%). Each layer changes by 4.2% to 8.5%, and no
  layer holds more than 5% of the squared change. As in 6.6, the change has no place of its own.
- The direction is its own. The cosine with the change of run 3 is 0.13 and with the plain training 0.15; those two have
  0.29 with each other. Layer 22 (0.24, 0.26), layer 23 (0.47), the word table (0.46, 0.47), the state layer (0.48, 0.58), the head (0.66, 0.62),
  and the last norm (0.99) agree more.
- The limits of 6.6 hold: a norm does not show which part carries the routine. The cut of the change (item 5) tests that.

The queue from here, one GPU job at a time:

1. **The teacher drives each attempt** (`--share 0 --labels program`, file `train_program_teacher_drives.jsonl`, running). The
   attempts, the steps, and the labels are the same; only the states differ. It shows whether the states of the student
   matter, or whether the labels of the program and more attempts are enough. `--share 0` is a new value of the option.
2. **The same recipe with `--keep`**, to hold the speech and the brain with the note.
3. **Plain training at equal data**: `--share 0` with the outputs of the teacher as goals.
4. **The frozen recipe**: three repeats with unused starts and scenes (`--repeat`, `--starts`, `--scenes`), then two more rooms
   of the design, and `elsewhere.py` on the saved student.
5. **Where the change is** (`moved.py` on the saved student, then a cut of the change by layer and by direction).

### 6.10 The same labels on the states of the teacher: 6, then 10 of 36. The states of the student matter (2026-12-23)

Item 1 of the queue of 6.9. `--policy student --soft --share 0 --labels program`, file `train_program_teacher_drives.jsonl`.
The attempts (132), the steps, the labels of the program, and the tests are those of 6.9. The one change: the teacher drives
each moment of each attempt. The training takes 1,436 seconds and the attempts take 2,431 seconds. The pool has 35,475
moments at the end, more than in 6.9, because the attempts of the teacher are whole (115 to 144 touches of 144 in a round).

| Labels of the program, 132 attempts | steps | whole routines alone | right touches of 432 | no touch | wrong touch | brain with the note | speech in other scenes |
|---|---|---|---|---|---|---|---|
| the teacher drives each attempt | 1,800 | 6 of 36 | 174 | 18 | 12 | 11 of 36 | 25 of 36 |
| the teacher drives each attempt | 3,600 | 10 of 36 | 151 | 0 | 26 | 18 of 36 | 24 of 36 |
| the student shares the control (6.9) | 1,800 | 17 of 36 | 308 | 3 | 16 | 20 of 36 | 30 of 36 |
| the student shares the control (6.9) | 3,600 | 23 of 36 | 332 | 2 | 11 | 13 of 36 | 23 of 36 |

The four cells that the record now has, whole routines alone of 36 after 1,800 steps (after 3,600 steps in brackets):

| | goal: output of the teacher | goal: command of the exact program |
|---|---|---|
| states of the teacher, 16 attempts | 4 (6.8) | no run |
| states of the teacher, 76 attempts (148) | no run yet | 6 (10) |
| states of the student and the teacher, 76 attempts (148) | 1 (run 3) | **17 (23)** |

What the failures of the student of this run are, alone:

- **After 1,800 steps, 30 failures.** 18 end with no touch, at steps 1, 2, 4, 7, and 9. 9 touch the board that is due beside
  its spot. 3 are a clean touch of purple at step 1, where red is due.
- **After 3,600 steps, 26 failures.** 22 touch a board that is not due, 21 of them cleanly. 17 of the 22 are at step 1: purple
  12 times, yellow 3 times, white 2 times. 4 touch the board that is due beside its spot. No attempt ends with no touch.

Readings:

- The states of the student matter. With equal attempts, steps, and labels, the student that shares the control has 17 and
  23 whole routines, and the student that only watches the teacher has 6 and 10. The right touches of 432 differ more
  steadily: 308 and 332 against 174 and 151. A Fisher test on the whole routines gives 0.011 and 0.004, but it has no
  valid error rate here: the same test calls two runs of one recipe different (6.15). The repeat of 6.12 has 9 and 17.
- The failure of the watching student is the failure of the plain training of 6.8: a clean touch of a board that is not due,
  most often at the first step. It has no sample of the states that its own errors lead to. More attempts of the teacher do
  not repair this: 76 attempts give 6, and 148 attempts give 10. The 16 attempts of 6.8, with the output of the teacher as the goal, give 4.
- So both parts of the method carry weight in this room. The command of the program repairs the stop (run 3: 1 of 36 with
  the same states). The states of the student repair the order (this run: 10 of 36 with the same labels).
- The loss of the other skills is not a cost of the shared control. The watching student loses them too: the brain with the
  note has 11 and 18 whole routines, and the speech check has 25 and 24.

Limits: one training run on each side, one room, and the starts and scenes that earlier runs used. The cell "states of the
teacher, 148 attempts, output of the teacher" has no run yet (item 3 of the queue).

Running now: item 2, the recipe of 6.9 with `--keep` (file `train_program_share_keep.jsonl`).

### 6.11 The recipe of 6.9 with `--keep`: 0, then 8 of 36, and the other skills fall more, not less (2026-12-23)

Item 2 of the queue of 6.9. The options of 6.9 and `--keep`, file `train_program_share_keep.jsonl`. With `--keep` each sample
of the old practice has the output of the unchanged brain as its goal, and the quiet samples of the old practice stay in.
The training takes 1,435 seconds and the 132 attempts take 1,895 seconds.

| Labels of the program, shared control | steps | whole routines alone | right touches of 432 | no touch | wrong touch | brain with the note | speech in other scenes |
|---|---|---|---|---|---|---|---|
| with `--keep` | 1,800 | 0 of 36 | 116 | 15 | 21 | 0 of 36 | 17 of 36 |
| with `--keep` | 3,600 | 8 of 36 | 217 | 0 | 28 | 3 of 36 | 15 of 36 |
| without (6.9) | 1,800 | 17 of 36 | 308 | 3 | 16 | 20 of 36 | 30 of 36 |
| without (6.9) | 3,600 | 23 of 36 | 332 | 2 | 11 | 13 of 36 | 23 of 36 |

- After 3,600 steps each of the 28 failures alone is a touch of the board that is due, beside its spot. The student has the
  order and not the spot. After 1,800 steps no attempt goes beyond step 6.
- `--keep` does not do its work in this run. The speech check and the brain with the note end lower than without it. In run 4
  the same option held the speech (30, then 26 of 36). The two results do not agree, and one run on each side cannot say
  which part is the option and which part is the spread between training runs.

So the next run measures that spread: the recipe of 6.9 again with other draws of the batches and of the drivers
(`--repeat 1`, file `train_program_share_r1.jsonl`, running). No reading of `--keep` stands before that number is known.

### 6.12 A repeat of the recipe of 6.9: 9, then 17 of 36. The spread between training runs is about 6 to 8 (2026-12-23)

The options of 6.9 with `--repeat 1`: other draws of the batches and of the drivers. File `train_program_share_r1.jsonl`. The
tests are those of 6.9.

| Labels of the program, shared control | steps | whole routines alone | right touches of 432 | no touch | wrong touch | brain with the note | speech in other scenes |
|---|---|---|---|---|---|---|---|
| first run (6.9) | 1,800 | 17 of 36 | 308 | 3 | 16 | 20 of 36 | 30 of 36 |
| repeat 1 | 1,800 | 9 of 36 | 307 | 6 | 21 | 9 of 36 | 25 of 36 |
| first run (6.9) | 3,600 | 23 of 36 | 332 | 2 | 11 | 13 of 36 | 23 of 36 |
| repeat 1 | 3,600 | 17 of 36 | 311 | 5 | 14 | 15 of 36 | 26 of 36 |

- The right touches repeat well (308 and 307; 332 and 311). The whole routines differ by 8 and by 6. A whole routine needs
  12 right touches in a row, so a small change of the miss rate moves it much.
- After 3,600 steps the repeat fails as the first run does: each of its 14 wrong touches is on the board that is due, beside
  its spot, and 5 attempts end with no touch. No failure is an order error.
- Both runs after 3,600 steps (23, 17) are above each comparison at that size: the teacher in control 10 (6.10), `--keep` 8
  (6.11). After 1,800 steps the two runs (17, 9) are above the teacher in control (6), the plain training (4), and run 3 (1).
- With this spread the low result of `--keep` for the routine (0, then 8) can be the spread in part. Its speech check (17,
  then 15) is below both runs without it (30 and 25; 23 and 26).

Against the rule of 6.5, with two runs in one room:

- **The routine is in the weights.** After 3,600 steps the student alone has 20 of 36 whole routines in the mean of two runs,
  which is more than half of the brain with the note (30 or 31). After 1,800 steps the mean is 13, which is less than half.
- **The other skills pay more than the rule allows.** The speech check loses 6 to 10 of 36 after 3,600 steps (the rule: 4 or
  fewer), and the brain with the note loses half of its whole routines.
- **The rule also asks for two more rooms.** Room 901 runs now (file `train_program_share_901.jsonl`, with a test before the
  training).

So the state is: the method puts the order of a 12-step routine into the weights, both of its parts are needed, and two
problems are open. One is the last centimetres of the hidden spot. The other is the cost for the speech and for the brain
with the note, which `--keep` in its present form does not repair.

### 6.13 Room 901: the student alone equals the brain with the note after 1,800 steps, and falls to 1 of 36 after 3,600 (2026-12-23)

The recipe of 6.9 in a second room of the design. The rehearsal of room 901 has 24 attempts of the brain with the exact
notes; 16 are whole (file `rehearsal_901_12.pkl`, 17,323 moments, 375 seconds). The run is `train_program_share_901.jsonl`,
with a test before the training. The order of room 901 is purple, blue, green, blue, green, yellow, purple, green, yellow,
red, purple, white. No run of the weights used this room before, so its starts and scenes are new for it.

| Room 901 | steps | whole routines alone | right touches of 432 | no touch | wrong touch | brain with the note | speech in other scenes |
|---|---|---|---|---|---|---|---|
| the unchanged brain | 0 | no test | | | | 21 of 36 | 34 of 36 |
| labels of the program, shared control | 1,800 | **20 of 36** | 341 | 2 | 14 | 16 of 36 | 24 of 36 |
| the same run | 3,600 | 1 of 36 | 214 | 9 | 26 | 6 of 36 | 27 of 36 |

Touches in the 12 attempts with shared control, rounds 1 to 11: 41, 50, 77, 88, 58, 105, 71, 105, 120, 61, 111 of 144.

- **After 1,800 steps** the student with no note has as many whole routines as the unchanged brain with the note (20 and
  21). Each of its 14 wrong touches is on the board that is due, beside its spot.
- **After 3,600 steps** the same run has 1 whole routine. 9 attempts alone and 16 attempts with the note stop at step 12 and
  never touch the white board. The 26 wrong touches alone are all on the board that is due, 7 of them at step 4.
- In no test of this room does the student touch a board that is not due, except one touch with the note. The order is in
  the weights at both sizes. The loss is in the press and in the last centimetres.

The stall check on the student of 3,600 steps (`stall.py`, 12 attempts from start 500,000, file `stall_program_901.json`):
0 whole routines, 9 touches of the board that is due 6 to 9 cm beside its spot, and 3 stops at step 12.

- At the 3 stops the hands of the student, the teacher, and the program are 2 to 4 cm apart. The program presses in 33%,
  100%, and 100% of the last moments. The press output of the teacher is -1.0, 0.3, and 2.6. The press output of the
  student is -5.9, -5.7, and -5.7: a firm no.
- This is not the stop of run 3 (6.7), where the goal itself said "hold". Here the goal says "press" and the student does
  not learn it at this step.
- The press output of the student has two values and little between them. Where the teacher presses, its quantiles are
  -5.7, -5.6, 5.1, 7.2, 7.7. The goals of the program stand at the cut (plus or minus 6), so the student is firm on each
  side, and a firm wrong value at one step ends each attempt there.
- Over all moments the student is 4.0 cm from the hand of the program (the teacher: 2.2 cm) and 6.9 cm from its place (the
  teacher: 4.1 cm). The allowed error of a touch is 6 cm.

What the three runs of the recipe say together (whole routines alone of 36):

| | after 1,800 steps | after 3,600 steps | brain with the note before |
|---|---|---|---|
| room 900, first run | 17 | 23 | 30, 31 |
| room 900, repeat 1 | 9 | 17 | 30, 31 |
| room 901 | 20 | 1 | 21 |

- The order of a 12-step routine goes into the weights in each run. That part repeats.
- The number of whole routines does not have a stable course over the steps. Room 900 rises from 1,800 to 3,600 steps, and
  room 901 falls. Two tests in a run cannot show whether the result swings from round to round or drifts.
- The speech check loses 6 to 10 of 36 in each run.

So the recipe is not frozen yet, and the rule of 6.5 has no answer yet. The next run shows the course: room 901 with
`--repeat 1` and a short test alone (12 attempts, option `--alone-each 2`) after each second round, file
`train_program_share_901_r1.jsonl`. A swing from round to round asks for a falling rate or a mean of the weights over the
last rounds. A drift asks for a rule that stops the training.

### 6.14 The course of a run in room 901: the result swings from round to round (2026-12-23)

The recipe of 6.9 in room 901 with `--repeat 1` and `--alone-each 2`, file `train_program_share_901_r1.jsonl`. A short test is
12 attempts alone with the quiet input, from the first 12 starts of a full test. The training takes 1,469 seconds and the 132
attempts take 2,149 seconds.

| steps | test | whole routines alone | right touches | brain with the note | speech in other scenes |
|---|---|---|---|---|---|
| 600 | short | 0 of 12 | 34 of 144 | | |
| 1,200 | short | 0 of 12 | 26 of 144 | | |
| 1,800 | full | 5 of 36 | 258 of 432 | 21 of 36 | 25 of 36 |
| 2,400 | short | 0 of 12 | 35 of 144 | | |
| 3,000 | short | **8 of 12** | 119 of 144 | | |
| 3,600 | full | 2 of 36 | 83 of 432 | 0 of 36 | 10 of 36 |

Touches in the 12 attempts with shared control, rounds 1 to 11: 32, 69, 82, 59, 97, 100, 104, 55, 51, 138, 127 of 144.

- The result swings. 600 steps lie between 0 of 12 and 8 of 12, and 600 more steps lie between 8 of 12 and 2 of 36. No test
  before 3,000 steps points to the good round. (An earlier text of this point read the touches with shared control
  wrongly; 6.15 has the right reading, and it gives a signal for each round.)
- After 3,600 steps the whole brain is damaged, not only the routine. The brain with the note has 16 right touches of 432,
  and the speech check has 10 of 36. 34 of the 34 failures alone and 35 of the 36 failures with the note are a touch of the
  board that is due, beside its spot: the brain presses in the wrong place.
- Room 901 now has two runs: 20 and 5 whole routines of 36 after 1,800 steps, 1 and 2 after 3,600 steps.

Meaning for the method: the recipe has a training problem, and it is separate from the question of the labels and the
states. A rate that stays at its full value to the last step, goals at the cut on both sides, and a pool that changes each
round give weights that differ much from one round to the next. The next runs test the two usual repairs, one at a time,
in room 901 with the short tests:

1. A rate that falls to zero over the run.
2. A mean of the weights over the last rounds, which the tests and the saved file use.

A fact from the weights that fits the swing (`moved.py` on the CPU, file `moved_900_repeats.json`; three students of room 900
after 3,600 steps: the first run of 6.9, its repeat of 6.12, and the run with the teacher in control of 6.10):

- Each change is 4.4% to 4.8% of the norm of the weights. The two repeats of one recipe have a cosine of 0.12 over all
  weights. That is no more than each has with the run of the other recipe (0.14, 0.12).
- The runs agree in the head (0.93), in the state layer (0.71 to 0.76), and in layer 23 (0.55 to 0.58). In layers 1 to 21
  the cosine is 0.06 to 0.19 over the three pairs; layer 0 has 0.20 and layer 22 has 0.29 to 0.33.
- So most of the movement of the text layers belongs to the run and not to the routine: the draws of the batches decide
  it. The part that two runs share is small beside it. This fits a result that swings, and it names a third repair to
  test: a mean of the weights of two runs, in which the shared part stays and the other part shrinks.

Ready on the CPU for these tests (`mix.py`, no weight learns): three brains of room 900 from saved students of 3,600 steps.
`elsewhere.py` tests each one alone and with the note when the GPU is free.

| File | What it is | The question |
|---|---|---|
| `mix_900_mean2.pt` | the mean of the first run (23 of 36) and its repeat (17 of 36) | does the shared part hold the routine, and does the mean cost less speech |
| `mix_900_late14.pt` | the first run in layers 14 to 23, the state layer, and the head; layers 0 to 13 unchanged | is the routine in the layers where the note acts (6.1) |
| `mix_900_early14.pt` | the first run in layers 0 to 13; the rest unchanged | the other half of the same cut |
| `mix_900_scale76.pt` | the unchanged brain with 0.76 of the change of the first run (`mix.py --scale 0.76`) | the comparison for the mean: the change of the mean has 0.76 of the norm of the first run (16.98 against 22.34; the repeat has 22.97, the late half 14.55, the early half 16.96) |

The three brains wait for their test (6.16).

### 6.15 Review of 6.9 to 6.14: what stands, what does not, and a signal for each round (2026-12-24)

Two agents, both told to refute. One attacked the new code (`--share 0`, `--alone-each`, `--fall`, `--mean`, `mix.py`). It found
no defect that breaks a run; its findings on the mean, on the order of the save, and on `mix.py` are repaired. The other
checked about 180 numbers of 6.9 to 6.14 against the records and attacked the readings. Four numbers and two lists were
wrong and are corrected in place: the pool of run 3 (15,319), the speech check of the unchanged brain (31 to 33), the
attempts at 1,800 steps in the table of 6.10 (76, not 148), and the range of the cosines in 6.14.

**Readings that the review takes back or narrows.**

1. *The touches with shared control (6.14).* The 12 attempts of a round run before its training. So the touches in the
   row of round k belong to the weights after round k-1. The 138 touches are those of the weights of 3,000 steps (8 of 12
   alone), not a high value before a bad test. Read this way, the touches follow the tests: over the 9 tested rounds of
   the five runs with shared control, the right touches of a test and the touches of the next round have a rank
   correlation of 0.87 (the touches of the same row: -0.37). The run has a signal of its quality after each round, and
   the signal does not use a test start.
2. *"The states of the student matter" (6.10).* One run has the teacher in control. The spread between two runs of one
   recipe is larger than a Fisher test on the attempts assumes: room 901 gives 20 and 5 after 1,800 steps, which the same
   test calls different with 0.0004. Against the repeat of 6.12 the teacher in control is not clearly lower (9 against 6,
   17 against 10). The right touches are the steadier measure, and they differ in each pair (307 to 332 against 174 and
   151). The reading needs two more runs with the teacher in control.
3. *"More attempts of the teacher do not repair the order" (6.10).* 17 of the 22 order errors are at step 1, where no error
   of the student comes before. Step 1 is also a smaller share of the pool of the teacher (9% against 13%). The
   explanation "no sample of its own errors" does not cover step 1; a run that gives step 1 more weight would test it.
4. *"The order is in the weights in each run" (6.13).* After 1,800 steps the students still make order errors: 7 of 19
   failures in 6.9, 6 of 27 in its repeat, 4 in the second run of room 901. The claim holds after 3,600 steps in room 900
   (no order error in 32 failures of two runs). In the second run of room 901 after 3,600 steps most attempts end at
   step 1, so few choices of a board are seen.
5. *"The student equals the brain with the note" (6.13).* 20 against 21 is one run. The second run of room 901 has 5.
6. *"A training problem, separate from the labels and the states" (6.14).* Not shown. No run with the teacher in control has
   a test after each round, and a pool that follows the weights of the moment is a part of the shared control. Both runs
   of room 901 end low after 3,600 steps, in two ways (stops at step 12; misses at step 1).
7. *The cosines (6.14).* They compare the last weights of runs. They cannot show a swing inside a run, and they do not
   follow the routine: two runs of one recipe are no closer than runs of two recipes. A mean of two changes with a cosine
   of 0.12 has three quarters of the norm of one, so a smaller change alone can cost less speech. The test of
   `mix_900_mean2.pt` needs the comparison "one run, scaled to that norm".
8. *"The goal says press" (6.13).* True at 2 of the 3 stops. At the first the program presses in a third of the moments.

**What stands.**

- The swing is in the weights and not in the test. The unchanged brain with the note has 30, 30, 31, 31 whole routines in
  four tests, and two tests disagree on 7 to 9 of the 36 attempts, as independent attempts do. So a test of 36 has the
  noise of a draw and no more. 8 of 12 against 0 of 12, and against 2 of 36, is far outside that noise.
- The labels of the program against the outputs of the teacher: run 3 has 1 of 36 and 28 stops; each run with the labels
  of the program has few stops at its first test. (Run 3 has an older record with no field for its test starts; its
  starts were the default, as in the later runs.)
- In room 900 two runs of the recipe have 17 and 23, and 9 and 17, whole routines alone, where the unchanged brain has
  0 of 12 with the quiet input (6.2).
- A miss is most often 6 to 8 cm beside a spot with an allowed error of 6 cm. A shift of 1 cm moves the count of whole
  routines much. The right touches of 432 are the steadier measure, and each table has them.

**Open questions for the authors, from the review.** How far apart are the spots of two near boards (the white and the
blue board of room 900 trade places in the errors of step 5)? Does an attempt with 12 right touches and one more touch
count as a failure, as it does now (one case)? The choice of the recipe looked at the same 36 starts in each run of room
900; the numbers of a frozen recipe need other starts (the rule of 6.5 says so).

**The plan with the review in it**, for the time when the GPU is free again:

1. The signal of point 1 as a rule: a run saves its weights after each round, and the saved file of the run is the round
   whose next 12 attempts have the most touches. The first test of the rule needs no training: the second run of room 901
   again with a file for each round, and a test of the chosen round.
2. `--fall` and `--mean`, one at a time, in room 901 with the short tests.
3. Two more runs with the teacher in control, with the short tests, and the cell "states of the teacher, outputs of the
   teacher, 148 attempts". They settle point 2 and show whether the swing needs the shared control (point 6).
4. The three brains of `mix.py`, with the comparison of point 7.

### 6.16 Room 901 with the choice of a round: the rule picks the best tested round, and no round of this run holds the routine (2026-12-24)

The first step of the plan of 6.15. The recipe of 6.9 in room 901 with other draws (`--repeat 2`), a short test alone after
each second round (`--alone-each 2`), and `--choose`. With `--choose` the run scores the weights after each round with the
right touches of the next 12 attempts with shared control. Those attempts are a part of the training, so the score costs
no test start. The last round gets 12 attempts more. The run keeps the round with the highest score as
`<name>.chosen.pt` and gives it the full test when it is not the last round. Record `train_program_share_901_choose`;
wall 10,486 s; pool 27,509.

| Weights after round | Steps | Score (touches of the next 12 shared attempts) | Test alone | With the note | Speech check |
|---|---|---|---|---|---|
| 0 | 300 | 40 | | | |
| 1 | 600 | 39 | 0 of 12, 14 touches | | |
| 2 | 900 | 77 | | | |
| 3 | 1,200 | 75 | 0 of 12, 14 touches | | |
| 4 | 1,500 | 79 | | | |
| 5 | 1,800 | 89 | 0 of 36, 124 touches | 10 of 36, 255 touches | 20 of 36 |
| 6 | 2,100 | 49 | | | |
| 7 | 2,400 | 58 | 1 of 12, 51 touches | | |
| 8 | 2,700 | 89 | | | |
| 9, chosen | 3,000 | 123 | 0 of 12, 46 touches; full test 2 of 36, 138 touches | 1 of 36, 101 touches | 12 of 36 |
| 10 | 3,300 | 88 | | | |
| 11, last | 3,600 | 40 | 0 of 36, 40 touches | 0 of 36, 33 touches | 17 of 36 |

At the last round most attempts make one right touch and then miss the spot of the blue board, which is due at step 2
(25 of 36 alone, 31 of 36 with the note). At the chosen round 13 attempts end with no touch and 21 with a miss.

The three runs of the recipe in room 901, alone, whole routines of 36 and right touches of 432:

| Run | 1,800 steps | 3,600 steps | Best other test |
|---|---|---|---|
| first (6.13) | 20, 341 | 1, 214 | |
| `--repeat 1` (6.14) | 5, 258 | 2, 83 | 8 of 12 at 3,000 steps (short test) |
| `--repeat 2` (this run) | 0, 124 | 0, 40 | 2 of 36, 138 touches at 3,000 steps (chosen round) |

**Readings.**

1. *The rule does what it is for, in direction.* It rejects the last round, which has the lowest score and the worst
   test, and it picks the round with the most right touches of the three full tests (138 against 124 and 40). Inside
   this run the rank correlation of the score and the right touches of the test is 0.52 over six tested rounds. Over the
   15 tested rounds of the six runs with shared control it is 0.78 (0.87 before this run; the rounds of one run are not
   independent, so the number has no valid error rate).
2. *The rule does not make a poor run good.* No tested round of this run has more than 2 of 36 whole routines alone.
   The choice of a round repairs a late fall. It cannot repair a run that has no good round.
3. *The score orders the rounds of one run and does not compare two runs.* A score of 123 goes here with 3.8 right
   touches for each attempt alone. In the run of 6.14 a score of 138 goes with 9.9, and in 6.13 a score of 105 goes with
   9.5. With a share of 0.7 the teacher carries a weak student through many touches.
4. *The spread between runs is as large as the swing inside a run.* Three runs of one recipe give 20, 5, and 0 whole
   routines after 1,800 steps in room 901. Room 900 gives 17 and 9. So a repair must act on the run as a whole, not only
   on the choice of its end.
5. *The cost stays, and the choice does not protect the other skills.* The chosen round has the lowest speech check of
   the run (12 of 36; the unchanged brain has 31 to 33), and the brain with the note falls from 21 of 36 to 10, 1, and 0.

**Against the rule of 6.5.** The "no" case stays out (room 900). The "yes" case is further away for this recipe as it
is: the result is not stable between runs in room 901, and the other skills fall.

**What follows, in this order.**

1. `--mean 0.998` on the draws of 6.14 (`--repeat 1`), with the short tests. The pool attempts use the weights of the
   training and the tests use the mean, so the run shows the mean beside a course that is known to swing. On the GPU
   from 03:39 on 2026-12-24, record `train_program_share_901_r1_mean`.
2. The three brains of `mix.py` in room 900 with `elsewhere.py`. The cut at layer 14 asks whether a change of fewer,
   named weights holds the routine with less cost. The repeats agree only in the head (cosine 0.93), the state layer
   (0.71 to 0.76), and layer 23 (0.55 to 0.58), so the part of the change that two runs share is small and late.
3. If the mean does not give a steady course: a smaller change in place of a better end. `--weights low`, `one`, and
   `head`, and a lower rate, with the short tests. `--fall` comes with this step.
4. The two runs with the teacher in control (6.15, point 2).

### 6.17 Room 901 with a running mean of the weights: 20, then 28 of 36 alone, and no fall (2026-12-24)

One change to the run of 6.14: `--mean 0.998`. The run keeps a running mean of the learned weights, with a warm start
and then 0.998 of the old mean at each step (a horizon of about 500 steps, less than two rounds). The training and the
12 shared attempts of each round use the weights of the training. Each test and the saved file use the mean. The draws
are those of 6.14 (`--repeat 1`); the two runs do not follow one path, because the attempts differ after a few rounds.
Record `train_program_share_901_r1_mean`; wall 8,194 s; pool 25,213.

| Steps | With the mean, alone | The run of 6.14 (no mean), alone |
|---|---|---|
| 600 | 0 of 12, 38 touches | 0 of 12, 34 touches |
| 1,200 | 0 of 12, 82 touches | 0 of 12, 26 touches |
| 1,800 | **20 of 36**, 334 touches | 5 of 36, 258 touches |
| 2,400 | 5 of 12, 112 touches | 0 of 12, 35 touches |
| 3,000 | 7 of 12, 134 touches | 8 of 12, 119 touches |
| 3,600 | **28 of 36**, 387 touches | 2 of 36, 83 touches |

| Steps | The brain with the note | Speech check |
|---|---|---|
| before the training (6.13) | 21 of 36 | 34 of 36 |
| 1,800, with the mean | 10 of 36, 246 touches | 27 of 36 |
| 3,600, with the mean | 15 of 36, 243 touches | 24 of 36 |
| 1,800 and 3,600, the run of 6.14 | 21, then 0 of 36 | 25, then 10 of 36 |

The touches of the 12 shared attempts, by the weights of the training after rounds 0 to 10: 36, 70, 93, 77, 56, 78, 114,
85, 41, 104, 125. The weights of the training still swing (41 after round 8). The mean after round 9 has 7 of 12.

Where the attempts alone end after 3,600 steps: 28 whole routines; 4 misses at steps 11 and 12; 2 at step 2; 1 each at
steps 4 and 6. No attempt ends with no touch. With the note, 10 of the 21 failures are a miss at step 2 and 5 at step 6.

**Readings.**

1. *The best result alone so far, and the first run with no fall.* 28 of 36 whole routines with the quiet input, and 387
   of 432 right touches. The unchanged brain has 0 of 12 with the quiet input (6.2) and 21 of 36 with the note of this
   room (6.13). Each test from 1,800 steps on is at or above the test before it, in whole routines for each attempt.
2. *It is one run.* The three runs with no mean give 20, 5, and 0 after 1,800 steps (6.16), so one run with the mean
   cannot show that the spread between runs is gone. The repeat on the draws of the worst run (`--repeat 2`: 0 and 0 with
   no mean) is on the GPU from 06:00 on 2026-12-24, record `train_program_share_901_r2_mean`.
3. *The cost is smaller and still there.* The speech check has 27 and 24 of 36 against 34 before the training, and the
   brain with the note has 10 and 15 of 36 against 21. With the note the student now misses most at step 2.
4. *The mean is a known repair (7.5), not a new method.* What it shows here: the swing of 6.14 is a noise of the training
   around a good region, and the mean of about 500 steps is inside that region. So the routine is in the weights
   in a form that a simple mean keeps. The mean of two runs (6.14, `mix_900_mean2.pt`) asks the same question
   across runs.

**Against the rule of 6.5.** This is the first run that fits the "yes" case in whole routines alone in a room. The case
still needs the repeat, room 900 with the mean, a third room, and the cost in the speech check inside its limit
(the rule allows a loss of 4 of 36; this run loses 7 to 10).

**What follows, in this order.** The repeat with the mean (runs). Then room 900 with the mean. Then the brains of
`mix.py` (6.16, point 2). If both runs with the mean hold, the recipe is frozen with the mean in it, and the next
runs are the unused starts, a third room, and the cost: fewer weights and `--keep` with the mean.

### 6.18 The repeat with the mean in room 901: 22, then 26 of 36 alone, on the draws that gave 0 and 0 (2026-12-24)

The run of 6.17 with the draws of 6.16 (`--repeat 2`), which gave 0 of 36 at both tests with no mean. Record
`train_program_share_901_r2_mean`; wall 7,216 s; pool 24,243.

| Steps | With the mean, alone | The run of 6.16 (no mean), alone |
|---|---|---|
| 600 | 0 of 12, 30 touches | 0 of 12, 14 touches |
| 1,200 | 0 of 12, 67 touches | 0 of 12, 14 touches |
| 1,800 | **22 of 36**, 344 touches | 0 of 36, 124 touches |
| 2,400 | 6 of 12, 98 touches | 1 of 12, 51 touches |
| 3,000 | 9 of 12, 116 touches | 0 of 12, 46 touches (full test: 2 of 36) |
| 3,600 | **26 of 36**, 363 touches | 0 of 36, 40 touches |

| Steps | The brain with the note | Speech check |
|---|---|---|
| before the training (6.13) | 21 of 36 | 34 of 36 |
| 1,800, with the mean | 21 of 36, 327 touches | 30 of 36 |
| 3,600, with the mean | 21 of 36, 320 touches | 26 of 36 |
| 1,800 and 3,600, the run of 6.16 | 10, then 0 of 36 | 20, then 17 of 36 |

The touches of the 12 shared attempts, by the weights of the training after rounds 0 to 10: 37, 43, 78, 84, 127, 62, 69,
71, 74, 60, 137. After 3,600 steps the 10 failures alone are misses of a spot: 3 at step 2, 3 at steps 11 and 12, and 4
at steps 4 to 6. No attempt ends with no touch.

All runs of the recipe in room 901, alone, whole routines of 36:

| Draws | No mean: 1,800 steps | No mean: 3,600 steps | Mean: 1,800 steps | Mean: 3,600 steps |
|---|---|---|---|---|
| first | 20 | 1 | not run | not run |
| `--repeat 1` | 5 | 2 | 20 | 28 |
| `--repeat 2` | 0 | 0 | 22 | 26 |

**Readings.**

1. *The mean holds in the repeat.* Two runs with the mean have 20 and 22 whole routines alone after 1,800 steps and 28
   and 26 after 3,600. The short tests between them rise (5 and 7 of 12; 6 and 9 of 12). No test of a run with the mean
   is below the test before it by more than the noise of a test.
2. *The spread between runs is small with the mean.* 20 against 22, and 28 against 26, where the runs with no mean
   have 20, 5, and 0. Two runs cannot give a spread; they do show that the draws of the worst run are not a bad start.
   The weights of the training pass through a good region in each run, and the mean stays in it.
3. *The student alone is at the level of the brain with the note.* 20 to 28 of 36 with the quiet input against 21 of 36
   for the unchanged brain with the exact note of the room. The student reads no note in these tests.
4. *The cost differs between the two runs.* Here the brain with the note keeps its 21 of 36 at both tests, and the
   speech check has 30 and 26 of 36 against 34. In 6.17 the brain with the note has 10 and 15, and the speech check 27
   and 24. After 1,800 steps this run is inside the limit of the rule of 6.5 for the speech check (a loss of 4); after
   3,600 steps no run is. More steps give more whole routines and cost more speech.

**Against the rule of 6.5.** Room 901 now fits the "yes" case in whole routines alone in two runs of two. Open for the
case: room 900 with the mean (on the GPU from 08:01 on 2026-12-24, record `train_program_share_900_mean`), a third room,
starts that no choice has seen, and the speech check after 3,600 steps.

**The recipe as it stands**, to be frozen if room 900 holds: `--policy student --weights all --soft --share 0.7
--labels program --mean 0.998`, 12 rounds of 300 steps. The earlier runs chose its parts on the 36 test starts of
rooms 900 and 901, so the numbers for a claim need other starts and other rooms.

### 6.19 Room 900 with the mean: 20, then 21 of 36 alone; a plateau from 1,200 steps, and an order error at the last step (2026-12-24)

The recipe of 6.9 with `--mean 0.998` and the short tests. Record `train_program_share_900_mean`; wall 7,567 s; pool
24,961. The runs with no mean in room 900 had no short tests.

| Steps | With the mean, alone | First run, no mean (6.9) | Repeat, no mean (6.12) |
|---|---|---|---|
| 600 | 0 of 12, 17 touches | | |
| 1,200 | 9 of 12, 119 touches | | |
| 1,800 | **20 of 36**, 347 touches | 17 of 36, 308 touches | 9 of 36, 307 touches |
| 2,400 | 9 of 12, 135 touches | | |
| 3,000 | 11 of 12, 132 touches | | |
| 3,600 | **21 of 36**, 372 touches | 23 of 36, 332 touches | 17 of 36, 311 touches |

| Steps | The brain with the note | Speech check |
|---|---|---|
| unchanged brain (four tests, 6.15) | 30 to 31 of 36 | 31 to 33 of 36 |
| 1,800, with the mean | 21 of 36, 308 touches | 28 of 36 |
| 3,600, with the mean | 19 of 36, 281 touches | 27 of 36 |
| 1,800 and 3,600, first run, no mean | 20, then 13 of 36 | 30, then 23 of 36 |

**Readings.**

1. *The student has the routine after 1,200 steps.* 9 of 12 after 4 rounds, and 9, then 11 of 12 later. A short test
   uses the first 12 starts of a full test. On those starts the full tests have 8 of 12 after 1,800 steps and 7 of 12
   after 3,600; in five of the six full tests of the runs with the mean the first 12 starts have the most whole
   routines, so a short test reads a little high.
2. *The last 600 steps add an order error.* After 3,600 steps 7 of the 15 failures are at step 12: the student touches
   the purple board at its spot (1 to 4 cm) where the green board is due. On the same 12 starts the count falls from 11
   to 7. The mean removes the swing between rounds; it does not stop each late change. The right touches still rise
   (347 to 372 of 432).
3. *In whole routines the mean is level with the better run with no mean in this room (21 against 23), and above the
   repeat (17).* The gain of the mean in room 900 is the course: a plateau, and 20 of 36 after 1,800 steps where the runs
   with no mean have 17 and 9.
4. *The cost in this room is in the brain with the note.* It falls from 30 to 21 and 19 of 36. The speech check loses 3
   to 6 of 36.

The three runs with the mean, alone, whole routines of 36 and right touches of 432:

| Run | 1,800 steps | 3,600 steps | Speech check, of 36 (before, 1,800, 3,600) |
|---|---|---|---|
| room 901, `--repeat 1` (6.17) | 20, 334 | 28, 387 | 34, 27, 24 |
| room 901, `--repeat 2` (6.18) | 22, 344 | 26, 363 | 34, 30, 26 |
| room 900 (this run) | 20, 347 | 21, 372 | 31 to 33, 28, 27 |

The five runs with no mean have 17, 9, 20, 5, and 0 after 1,800 steps, and 23, 17, 1, 2, and 0 after 3,600.

### 6.20 The frozen recipe and its runs (2026-12-24, 10:30)

This section is written before the runs. It is a proposal of this record; the authors can change it. The rule of 6.5
reads the result, with no change.

**The recipe.** `consolidate.py --policy student --weights all --soft --share 0.7 --labels program --mean 0.998
--rounds 6 --steps 300`. Each other option has its default. In words: the student has the quiet input and learns all
text layers. The goal of each moment is the command of the exact program, which reads the note of the step and the true
state. From round 1 on, the student and the note-reading copy share the control of 12 new attempts for each round
(the student has 0.7 of the stretches). The tests and the saved file use the running mean of the weights.

**Why 1,800 steps and not 3,600.** The three runs with the mean have 20, 22, and 20 whole routines of 36 after 1,800
steps and 28, 26, and 21 after 3,600. The speech check loses 3 to 7 of 36 after 1,800 steps and 4 to 10 after 3,600, and
room 900 gets an order error in the last 600 steps (6.19). The shorter run costs half, and it is nearer to the limit of
the rule for the speech check. The price is known: fewer whole routines than 3,600 steps give in room 901.

**The runs.**

| Part | Choice |
|---|---|
| Rooms | 902 and 903, which no run of this record has used, and 900 |
| Repeats | `--repeat 0`, `1`, `2` in each room: 9 runs |
| Test starts | `--starts 2000000`: 36 attempts alone and 36 with the note, on starts that no run has used |
| Scenes of the speech check | `--scenes 800`: scenes 800 to 835 |
| Reference | the two tests of the unchanged brain at the start of the first run of each room, on the same starts and scenes |
| Comparison | plain training on attempts of the teacher with the same steps (`--policy teacher --weights all --soft --rounds 6 --steps 300`, the run of 6.8), one run for each room, same starts and scenes |
| Order | `--repeat 0` in rooms 902, 903, 900; then the repeats 1 and 2; then the plain training. One GPU job at a time, about 15 hours |

**How the rule of 6.5 reads them.** A clear yes needs three things. (1) In each of the 9 runs the student alone has at
least half of the whole routines that the unchanged brain has with the note in that room. (2) In each room the plain
training has less than half of the mean of the three runs of the recipe. (3) In each run the speech check loses 4 of 36
or fewer against the start test of the room. A result that fails one part is reported with that part named; it is
then not a clear yes.

**What the runs do not show.** The notes are exact notes from the true spots, not the notes of a lesson. The program
that gives the goals reads the true state of the simulator. The student has no name for the room, so one set of weights
holds one routine. Rooms 900 to 908 are rooms of the design.

### 6.21 The frozen recipe, first run in each room: 0, 18, and 11 of 36 alone; not a clear yes (2026-12-24, 14:30)

The first three runs of 6.20 are done: `--repeat 0` in rooms 902, 903, and 900 (`frozen_902_r0`, `frozen_903_r0`,
`frozen_900_r0`). Each run tests at the start and after 1,800 steps (`--test-each 6`, which changes only the time of
the tests). The runs take 80, 88, and 73 minutes. No log has an error.

The rehearsal with exact notes that gives the first moments has 19 whole routines of 24 in room 902, 23 of 24 in room
903, and 23 of 24 in room 900.

| Room | Unchanged brain with the note | Student alone | Student with the note | Speech check, start to end | Right touches in shared control, rounds 1 to 5 |
|---|---|---|---|---|---|
| 902 | 24 of 36 (347 touches) | **0 of 36** (112) | 4 of 36 (270) | 31 to 30 | 46, 33, 86, 64, 62 |
| 903 | 31 of 36 (391) | **18 of 36** (339) | 12 of 36 (280) | 34 to 29 | 31, 65, 57, 35, 94 |
| 900 | 34 of 36 (413) | **11 of 36** (254) | 17 of 36 (303) | 34 to 31 | 18, 24, 18, 80, 65 |

**How the rule of 6.5 reads them.**

| Room | Part 1: alone at least half of the brain with the note | Part 3: speech loses 4 or fewer |
|---|---|---|
| 902 | no: 0, and the limit is 12 | yes: 1 |
| 903 | yes: 18, and the limit is 15.5 | no: 5 |
| 900 | no: 11, and the limit is 17 | yes: 3 |

No run passes both parts. The rule needs each of the 9 runs, so a clear yes is out for the frozen recipe. It is not a
clear no: the clear no needs under 4 of 36 with twice the steps, and two rooms are above that with 1,800 steps. By the
rule the record says "no signal yet". In plain words: the recipe gives a student that does the routine alone in some
runs, and it is not a reliable method on a new room or on new starts.

**Where the attempts end.**

- Room 902, alone: 27 of 36 attempts end with "no touch" after 3 right touches, and the others miss a spot at step 4
  or 5. The student does the first three steps each time and then stops. This is the stop of 6.4 in a new place.
- Room 902, with the note: 16 attempts miss the spot of blue, 14 miss the spot of white. The unchanged brain misses
  blue 2 times.
- Room 903, alone: 18 whole routines; 7 attempts miss the spot of yellow, 6 end with "no touch".
- Room 900, alone: 11 whole routines; 11 attempts miss the spot of yellow, 5 red, 5 purple; 2 end with "no touch".

**The cost.** The brain with the note loses much in each room: 24 to 4, 31 to 12, and 34 to 17. The training on the
quiet input of one room damages the use of the note in that room.

**Room 900 against 6.19.** The run of 6.19 has the same recipe and the same `--repeat`, and it has 20 of 36 alone
after 1,800 steps on the first test starts. The two trainings are not the same run: the loss of round 0 is 0.71 there
and 0.68 here, and the pools differ from round 1 on. So 20 against 11 mixes two causes, the run and the starts. The
unchanged brain with the note is not worse on the unused starts (34 of 36, against 30 and 31 on the first ones).

**What the swing looks like now.** With the mean, the tests inside one run no longer swing (6.17 to 6.19). Between
runs and rooms the result still swings: 0, 11, 18, 20, 20, 22 after 1,800 steps over six runs with the mean. The count
of right touches in shared control is low in the first rounds where the result is low (rooms 902 and 900 here).

**The next checks, in this order.** One GPU job at a time.

1. Stall check on the saved student of room 902 (`stall.py`): what do the student and the teacher say at the moments
   where the student stops after step 3? About 20 minutes.
2. Tests of saved students on the other set of starts (`elsewhere.py`, tests only): `frozen_900_r0` on the first
   starts. This splits the run from the starts in the 20 against 11 of room 900.
3. The plain training of 6.20 in the three rooms. It is part of the frozen set; only the order changes. It comes before
   the repeats 1 and 2, because a clear yes is out and the open question is now part 2: does the recipe give more than
   plain training on the same unused starts?
4. The repeats 1 and 2, when the authors still want them.

### 6.22 Two checks after the first pass: where room 902 stops, and the unused starts (2026-12-24, 15:30)

**Check 1: the stop of room 902** (`stall.py` on `frozen_902_r0`, 12 attempts alone on starts from 500,000;
`stall_frozen_902.json`). The order of room 902 starts with yellow, red, white, yellow. The student has 0 whole
routines of 12; the touches are 3, 3, 3, 4, 3, 4, 3, 6, 3, 0, 3, 3.

- 9 of the 12 attempts end at step 4 with the text "Touched: yellow, red, white", where yellow is due a second time.
- 3 of these 9 end with a touch of red, 1 to 4 cm from the spot of red. The touch is exact and the board is wrong: red
  is the board that follows the first yellow.
- In 7 of the 12 end moments the exact program orders a step of 0.27 to 0.37 m back, and the student orders no step
  (-0.02 to 0.05 m). The note-reading brain orders no step there either (0.04 to 0.10 m). In 2 end moments the program
  and the note-reading brain order a step of 0.23 to 0.29 m ahead, and the student orders none.
- The press output of the student is low at 11 of the 12 end moments (-6.0 to -7.2), as is the output of the
  note-reading brain.

Reading: after white, the student goes to red and not to yellow, and then it stands there. The text tells the two
steps apart ("Touched: yellow" against "Touched: yellow, red, white"), and the student does not use that difference
after 1,800 steps. The note-reading brain does not leave that place either, so shared control does not repair it: the
unchanged brain has 9 ends with "no touch" of 36 in this room. This is one room and one run; it is a cause that fits,
not a proof.

**Check 2: saved students on the other set of starts** (`elsewhere.py`, tests only, 36 attempts alone and 36 with the
note for each line).

| Student | Steps | Alone, first starts | Alone, unused starts | With the note, first starts | With the note, unused starts |
|---|---|---|---|---|---|
| `frozen_900_r0` (room 900) | 1,800 | 19 (326 touches) | 11 (254) | 16 | 17 |
| `train_program_share_900_mean` (room 900, 6.19) | 3,600 | 21 (372) | 17 (365) | 19 | 18 |
| `train_program_share_901_r1_mean` (room 901, 6.17) | 3,600 | 28 (387) | **32** (397) | 15 | 17 |
| `train_program_share_901_r2_mean` (room 901, 6.18) | 3,600 | 26 (363) | 23 (336) | 21 | 21 |

- The run of room 900 in 6.21 is as good as the run of 6.19 on the same starts: 19 against 20 after 1,800 steps. The
  fall to 11 comes from the starts.
- The unused starts do not lower the result in general: the four students change by -8, -4, +4, and -3 whole routines.
  In room 900 both students lose; in room 901 one gains and one loses. So the numbers of 6.17 to 6.19 are not an
  effect of the first starts.
- In room 901 the students of 3,600 steps hold on starts that no run has used: 32 and 23 of 36 alone.

**What follows.** The frozen recipe has 1,800 steps (6.20), and room 902 has 0 of 36 with them. Room 901 has 0 of 12
at 1,200 steps and 20 to 22 of 36 at 1,800 in the runs with the mean, so "room 902 is slower" is open. One run with
3,600 steps in room 902 tests it. That run is outside the frozen recipe, and the record says so with its result. It
comes after the plain training of 6.21, which runs now in the order 903, 900, 902. Also open: the unchanged brain
with the note on the unused starts of room 901 (one test, 15 minutes).

### 6.23 Plain training on the same unused starts: 0 of 36 alone in each room (2026-12-24, 17:45)

The comparison of 6.20 is done: plain training on the attempts of the note-reading brain, with the same 1,800 steps,
starts, and scenes (`frozen_903_plain`, `frozen_900_plain`, `frozen_902_plain`; `--policy teacher --weights all --soft
--rounds 6 --steps 300`). Each run takes 42 to 47 minutes. No log has an error.

| Room | Recipe alone (6.21) | Plain alone | Recipe with the note | Plain with the note | Speech check, recipe | Speech check, plain |
|---|---|---|---|---|---|---|
| 903 | 18 of 36 (339 touches) | **0 of 36** (111) | 12 | 7 | 34 to 29 | 34 to 28 |
| 900 | 11 of 36 (254) | **0 of 36** (88) | 17 | 20 | 34 to 31 | 34 to 33 |
| 902 | 0 of 36 (112) | **0 of 36** (101) | 4 | 3 | 31 to 30 | 31 to 32 |

- Plain training gives no whole routine alone in any room, with 88 to 111 right touches of 432. Its loss on the
  rehearsal moments is low (0.17 to 0.21), so it fits the outputs of the teacher and fails in the closed loop. This is
  the result of 6.8 again (4 of 36 there), on unused starts and in two new rooms.
- In rooms 903 and 900 the recipe gives 18 and 11 whole routines where plain training gives 0. Part 2 of the rule
  holds there with the one recipe run of each room. In room 902 both have 0, and the right touches are near
  (112 against 101): after 1,800 steps the recipe gives nothing there that plain training does not give.
- Both trainings lower the brain with the note in rooms 903 and 902 (31 to 12 and 7; 24 to 4 and 3). So this cost
  comes from the training on the quiet input of the room, not from the commands of the program. Room 900 loses less
  with plain training (34 to 20) than with the recipe (34 to 17) by a small margin.

**State of the frozen set.** Done: `--repeat 0` in three rooms and the plain training in three rooms. Not done: the
repeats 1 and 2 (6 runs, about 8 hours). A clear yes is out (6.21), so the repeats now only size the spread between
runs; they wait for the word of the authors.

**Running now, outside the frozen recipe:** room 902 with 3,600 steps (`longer_902_r0`: the recipe with `--rounds 12`,
tests after 1,800 and 3,600 steps, same starts and scenes). It tests "room 902 is slower" (6.22). Its test after
1,800 steps is also a second sample of the frozen recipe in room 902, because two trainings with one `--repeat` are
not the same run (6.21).

### 6.24 A second sample in room 902 has 34 of 36 alone; the plan that validates it (2026-12-24, 19:10)

This section is written while the run `longer_902_r0` still trains (6.23). Its test after 1,800 steps is in the
record: the student alone has **34 of 36** whole routines (418 right touches of 432) on the unused starts. The student
with the note has 2 of 36 (30 attempts miss the spot of blue at step 6), and the speech check has 28 of 36 (31 at the
start of the room). Up to 1,800 steps the run has the options of the frozen recipe: the rate does not depend on the
count of rounds. So one recipe in one room gives 0 of 36 (6.21) and 34 of 36. The unchanged brain with the note has
24 of 36 on these starts.

One of the authors gives the direction on 2026-12-24: validate this result until it is airtight. If it does not hold,
the work goes on along the path of 6.21 to 6.23.

**The claim under test.** The recipe can put the 12-step routine of one room into the weights: a student with no note
does the routine on starts that no run has used. The claim is "can", not "does each time".

**What can make the number false.** Each line has its check.

| # | Threat | Check | Holds when |
|---|---|---|---|
| V1 | The note, the program, or the true state reaches the student at the test (a leak in the input, or a state that stays in a worker process from a test with notes) | Two reviewers read the test path with different tasks: one maps each input of the student at the test, one tries to refute the result. Each finding gets a test | No path is found, or each path is closed and the test is repeated |
| V2 | The test does not drive with the weights that the record names | The saved file is tested in a new process by `elsewhere.py` | The new process gives the same result on the same starts, within the spread of a repeat |
| V3 | The 36 starts are easy by chance | The saved file on a third set of starts, 108 attempts alone (`--starts 3000000 --tests 9`) | At least 72 of 108 whole routines |
| V4 | The room needs no note: a brain with no note also does it | The unchanged brain with the quiet input in room 902, same starts | Under 4 of 36 |
| V5 | The student has a general skill, not the routine of room 902 | The saved file with the quiet input in rooms 903 and 900 | Under 4 of 36 in each room |
| V6 | The judge counts a wrong attempt as whole | The reviewers read the judge. One attempt of the saved student is written out step by step: board, distance to the spot, time | The 12 touches have the order of room 902, each within 6 cm |
| V7 | One good run of many | Five new runs of the frozen recipe in room 902 (1,800 steps, each student saved, same starts and scenes) | Reported as a count of runs with at least 12 of 36; it sets the wording, it is not a gate |

**The student to validate.** `--save` keeps the weights of the last round. If the test after 3,600 steps is also good,
V2 to V6 use that file. If it is not, the first good run of V7 gives the file.

**What the plan does not change.** The limits of 6.20 stay: exact notes, a program that reads the true state for the
goals of the training, one routine in one set of weights, rooms of the design. V1 is about the test, not about the
training: the training may use the program, the test may not.

**Order.** The reviewers start now; they need no GPU. After the run: V4 and the test of the saved file (V2, V3), then
V5 and V6, then V7. One GPU job at a time.

### 6.25 V1 and V6, the two reviews of the test path: no leak and no error of the judge; four limits to state (2026-12-24, 19:15)

Two reviewers read the code of the test, each with its own task and with no view of the other report. One maps each
input of the student at the test. The other has the task to refute the 34 of 36. They read code; they run nothing.

**What holds.**

- No word of a note reaches the text of the quiet test: the attempt gets empty notes, and the text has "Note:" only
  for a note that is not empty (`practice.py`, `Attempt.text`).
- The command of the exact program and the output of the teacher do not reach the student: the test drops the program
  part of each look (`lessons.py`, `alone`), and the teacher drives only in `rehearse`.
- No state stays in a worker between attempts: each attempt builds a new world, robot, and notes.
- The picture has the robot, the mat, the posts, and the plain boards. No marker shows a spot.
- The quiet test and the test with notes of a round run on one module with the running mean in place. The teacher is
  a copy from before the training.
- The judge: a whole routine needs 12 touches in the order of this room, each under 6 cm from the spot, no failure, and
  the base on the mat. A wrong board, a miss, a 13th touch, or 120 s with no touch end the attempt as a failure.
  `touches` counts right touches only. 418 = 34 x 12 + 4 + 6.
- The starts of the tests (2,000,000 on) differ from each start of the training (0 to 23, and 1,000 x round + 0 to 11).

**Four limits that the reviewers name.** They do not make the number false. Each one narrows what it shows.

1. **The state has the true pose.** Four of the 11 state values are the place (x, y) and the heading of the base in
   the frame of the room, from the simulator. The spots and the posts are fixed in that frame. So the student can hold
   a spot as a place in the room. The note-reading brain has the same values.
2. **"Step N" and "Touched" come from the judge.** They change only when the judge counts a touch as right. A real
   robot knows its press, not the credit. The text does not name the next board.
3. **A start is a small change.** A start sets the heading (any direction) and the place within 15 cm on each axis. The
   room, the order, and the spots come from the seed of the room. After the first touch a test attempt is near to an
   attempt of the training. So "unused starts" tests the first approach, not a new situation.
4. **The judge takes a press by any part of the body** when the right palm is under 6 cm from the spot in the plane
   of the board. This is the same for each brain of this record.

**Two more findings.**

- The weights that give 34 of 36 after 1,800 steps are not on disk: `--save` keeps the last round (6.24 says this).
- The two runs of room 902 have the same seeds and options up to 1,800 steps. Only the arithmetic of the GPU and the
  batches of the control differ. So 0 and 34 of 36 are two draws of one recipe.

A note on the task: the spot of a board is 8 to 11 cm from the middle on its larger axis, so up to 15.6 cm in a
straight line (`routine.py`, `SPOT`, `CENTRE`).

**Done at once.** `tests/test_routine.py` tests the judge with no simulator: a whole routine, a board that is not due,
a touch beside the spot, a 13th touch, 11 touches, and an end off the mat. 6 tests pass.

**Added to the plan of 6.24.**

| # | Question | Check |
|---|---|---|
| V8 | How much does the student use the true pose? | The quiet test of the saved student with the 4 pose values set to zero. The brain with the note gets the same test |
| V9 | Does the student need the credit of the judge? | The quiet test with "Step" and "Touched" built from the presses of the robot itself |
| V10 | Does the routine hold from a start that is farther off? | The quiet test with starts up to 0.5 m from the middle of the mat |
| V11 | Do the attempts of one test depend on each other through the batch of the control? | The output for one look alone against the same look in a batch with longer texts |

V8 to V10 need small options in the test code. They come after V2 to V5.

### 6.26 V2 to V5: the saved student of room 902 in new processes (2026-12-24, from 20:00)

**The run `longer_902_r0` after 1,800 steps.** A guard of this session stops the run at 19:48, in its last tests,
because other work on the machine leaves under 9 GB of main memory. The training is whole (3,600 steps), and the file
with the running mean is saved before the last tests. The record has no row for round 11. The right touches in shared
control are 33, 83, 93, 90, and 102 of 144 in rounds 6 to 10 (rounds 1 to 5: 39, 66, 98, 83, 111). The speech check
after 3,600 steps is lost with the last tests; `elsewhere.py` has no speech check.

**The tests.** Each line is a new process of `elsewhere.py` that loads the unchanged brain and then the saved file.
Starts from 2,000,000 are the starts of the tests in the run.

| Check | Brain | Starts | Alone, no note | With the note |
|---|---|---|---|---|
| in the run, 1,800 steps (6.24) | student, not on disk | 2,000,000 | 34 of 36 (418 touches) | 2 of 36 (196) |
| V2 | saved student, 3,600 steps | 2,000,000 | **30 of 36** (387) | 1 of 36 (111) |
| V4 | unchanged brain | 2,000,000 | **0 of 36** (0 touches: 36 times "no touch") | 27 of 36 (375) |
| V3 | saved student, 3,600 steps | 3,000,000, 108 attempts | **69 of 108** (1,008 touches of 1,296) | 1 of 108 (465) |
| V5 | saved student, in room 903 | 2,000,000 | **0 of 36** (0 touches) | 0 of 36 (193) |
| V5 | saved student, in room 900 | 2,000,000 | **0 of 36** (0 touches) | 0 of 36 (107) |

- **V2 holds.** A new process with the saved file gives 30 of 36 alone. The 6 failures are 4 misses of blue and 2 of
  yellow. The weights after 3,600 steps hold the routine as the weights after 1,800 steps do.
- **V4 holds.** The unchanged brain with no note makes no touch in 36 attempts. The room needs the knowledge of the
  note or of the weights.
- **The spread of one test.** The unchanged brain with the note has 24 of 36 in the run of 6.21 and 27 of 36 here, on
  the same starts. So two runs of one test differ by about 3 whole routines of 36.
- **The note against the weights.** The saved student with the note has 1 of 36, with 111 right touches: it misses
  blue, white, and red. Alone it makes 387 right touches. The student has lost the use of the note.
- **V3 is under its limit.** The limit of 6.24 is 72 of 108; the result is 69 of 108 (64%). The 9 groups of 12
  attempts have 7, 5, 10, 8, 6, 9, 11, 5, and 8 whole routines. The failures are misses of a spot: blue 17, yellow 13,
  purple 4, white 3, red 2. No attempt ends with "no touch". So the first 36 starts are a little easy for this
  student (30 of 36). Over the 144 attempts of V2 and V3 the saved student has 99 whole routines alone (69%) and 1,395
  right touches of 1,728 (81%). The unchanged brain with the note has 24 and 27 of 36 (67% and 75%). The honest
  wording: the student alone is level with the brain that reads the note, not above it.
- **V5 holds, and it shows what the weights hold.** In rooms 903 and 900 the student with no note has 0 whole
  routines and 0 right touches. Each of the 72 attempts ends with a touch of yellow at step 1. Yellow is the first
  board of room 902. The student does the routine of room 902 in each room.
- With the note of the other room the student has 0 of 36 in both rooms: the use of the note is lost there too.

**Where the validation stands (2026-12-25, 18:00).**

| Check | Result |
|---|---|
| V1 leak of the note at the test | none found by two reviews (6.25) |
| V2 saved file in a new process | holds: 30 of 36 |
| V3 third set of starts, 108 attempts | under the limit: 69 of 108, the limit is 72 |
| V4 unchanged brain with no note | holds: 0 of 36 |
| V5 other rooms | holds: 0 of 36 in each, and the student does the routine of room 902 there |
| V6 judge | no error found by the review; 6 unit tests pass. The step-by-step record of one attempt is open |
| V7 count of good runs | 4 of 5 new runs have at least 12 of 36 alone (28, 15, 25, 3, 13); with the two earlier runs 5 of 7 (6.27) |
| V8 pose set to zero | holds by its rule, and shows a limit: with no pose the student has 3 of 36 alone and the unchanged brain with the note has 0 (6.33) |
| V10 wider starts | holds: 26 of 36 alone from starts up to 0.5 m, 28 from the usual starts (6.33) |
| V9 Step and Touched | by argument: the text has no more than the robot's own presses; the moment of acceptance is a limit (6.28) |
| V11 batch independence | open (6.25) |

### 6.27 V7: five new runs of the frozen recipe in room 902 (2026-12-25, 02:50)

**The question.** The frozen recipe gives 0 of 36 alone in one run (6.21) and 34 of 36 in a second run (6.24).
How often does it give a good run?

**The runs.** `frozen_902_r1` to `frozen_902_r5`: the frozen recipe of 6.20 in room 902 with `--repeat 1` to
`5`, `--no-start`, and `--save`. Each run has 1,800 steps. The tests use starts 2,000,000 and scenes 800. Each
run ends with exit code 0; no log has an error; the memory guard does not fire. The table adds the two
earlier runs with the same options up to 1,800 steps.

| Run | Alone, whole routines of 36 | Alone, right touches of 432 | Alone, attempts with all 12 right touches | With the note, of 36 | Speech check, of 36 |
|---|---|---|---|---|---|
| `frozen_902_r0` (6.21) | 0 | 112 | 0 | 4 | 30 |
| `longer_902_r0` at 1,800 steps (6.24) | 34 | 418 | 34 | 2 | 28 |
| `frozen_902_r1` | 28 | 382 | 28 | 2 | 24 |
| `frozen_902_r2` | 15 | 293 | 15 | 6 | 26 |
| `frozen_902_r3` | 25 | 363 | 25 | 4 | 29 |
| `frozen_902_r4` | 3 | 320 | 16 | 0 | 28 |
| `frozen_902_r5` | 13 | 301 | 18 | 4 | 28 |

The unchanged brain has 0 of 36 alone and 24 and 27 of 36 with the note (6.21, 6.26). Its speech check has
31 of 36.

**What the runs show.**

- **The count.** 4 of the 5 new runs have at least 12 of 36 alone. With the two earlier runs the count is
  5 of 7.
- **The level.** The seven runs have 118 whole routines of 252 alone (47%). The five new runs have 84 of 180
  (47%). The note-reading brain has 67% to 75%. The mean run is below the note-reading brain. The two best
  runs (34 and 28) are level with it.
- **The spread.** The seven results are 0, 3, 13, 15, 25, 28, 34. One recipe with one set of options gives
  each of them. Only `--repeat` and GPU arithmetic differ.
- **Each run learns most of the routine.** The run with the fewest right touches after `frozen_902_r0` has
  293 of 432 (68%). The unchanged brain with no note has 0 touches (6.26). No new run has the stall of
  `frozen_902_r0`.
- **The end of the routine is a separate failure.** `frozen_902_r4` does all 12 right touches in 16 attempts
  and has only 3 whole routines. In 12 of the other 13 attempts it touches a board again after the twelfth
  touch (white 9, yellow 3; each 3 to 4 cm from the spot). In 1 attempt it does not go to the mat.
  `frozen_902_r5` touches blue again in 5 attempts with all 12 right touches. The judge counts one more touch
  as a failure (6.25). The note-reading student of `frozen_902_r0` has the same end in 7 attempts.
- **The misses in the middle of the routine.** In the new runs most early ends are a touch of blue beside
  its spot (4, 13, 7, 3, 13 attempts), then yellow (1, 3, 2, 6, 4).
- **The cost is the same in each run.** With the note the students have 0 to 6 of 36 (the unchanged brain:
  24 and 27). The speech check loses 2 to 7 of 36.

**Does the shared control tell a good run early?** The table gives the right touches of the 12 shared-control
attempts of each round, and the result alone.

| Run | Round 1 | Round 2 | Round 3 | Round 4 | Round 5 | Alone, of 36 |
|---|---|---|---|---|---|---|
| `frozen_902_r0` | 46 | 33 | 86 | 64 | 62 | 0 |
| `frozen_902_r4` | 49 | 36 | 40 | 65 | 53 | 3 |
| `frozen_902_r5` | 19 | 32 | 58 | 100 | 88 | 13 |
| `frozen_902_r2` | 47 | 92 | 76 | 55 | 30 | 15 |
| `frozen_902_r3` | 60 | 77 | 71 | 106 | 124 | 25 |
| `frozen_902_r1` | 42 | 50 | 87 | 63 | 74 | 28 |
| `longer_902_r0` | 39 | 66 | 98 | 83 | 111 | 34 |

The three runs with the lowest count in round 5 (30, 53, 62) have 15, 3, and 0 alone. The four runs with the
highest count (74, 88, 111, 124) have 28, 13, 34, and 25. The rank correlation is 0.54 with 7 runs. This is a
weak sign. It is not a test that tells a good run from a bad run.

**What this means for the claim.**

- The claim "the recipe moves the routine from the note into the weights" holds for room 902 as a claim on
  most runs: 5 of 7 runs give a student that does at least 12 of 36 whole routines with no note, where the
  unchanged brain does none.
- The claim "the student is as good as the note-reading brain" holds only for the two best runs. It does not
  hold for the mean run.
- Plain training in room 902 has one run: 0 of 36 alone with 101 right touches (6.23). One run does not
  give its rate. A fair comparison needs the same count of plain runs.
- A selection step is a possible method: train several students and keep the one with the best result on a
  set of starts that the final test does not use. The seven saved or recorded runs do not test this yet. The
  five new students are on disk (`frozen_902_r1.pt` to `frozen_902_r5.pt`), so a test of the selection step
  needs no new training.
- The rooms 903 and 900 have one run of the recipe each (18 and 11 of 36). Their rate is not known.

**The rule of 6.5 on these runs.** The rule asks for each repeat. Half of the routines of the note-reading
brain is 12 to 14 of 36.

- Part 1 (the student alone has at least half): 5 runs of 7 pass. Not each repeat passes, so the part fails.
- Part 2 (plain training has less than half of that): the one plain run passes with 0 of 36. Its rate is open.
- Part 3 (the speech check loses 4 of 36 or fewer): the losses are 1, 3, 7, 5, 2, 3, 3. Two runs fail.
- The reading: not a clear yes. Not a clear no, because the students do not stay under 4 of 36. The record
  says "no signal yet", nearer to yes than after 6.21. The authors decide if "most repeats" is enough.

**The queue after V7, stopped at 03:05 on the word of the user (the machine is needed for other work).**

- Done: the student `frozen_902_r1` on starts 3,000,000 has 28 of 36 alone (378 right touches) and 3 of 36
  with the note (`sel_902_frozen_902_r1_starts3m_try1.jsonl`). Its result on starts 2,000,000 is also 28.
- Not done: the same test for `frozen_902_r2` to `frozen_902_r5`, and three runs of plain training in room 902
  (`--policy teacher --repeat 1` to `3`). They wait for the word of the user. They need about 4 hours.

**Open after V7.** V8 to V11 of 6.25. The repeats of plain training in room 902. The selection step on new
starts. The end of the routine (the touch after the twelfth touch). The lost use of the note.

### 6.28 The test options for V8 and V10, and V9 by argument (2026-12-25, 03:10; no run yet)

The user stopped all runs at 03:05. This section has only work that needs no GPU.

**The problem.** The reviews of 6.25 name three inputs that can make the test easier than the claim says: the
true pose in the state (V8), the words "Step N" and "Touched" (V9), and a start that is a small change (V10).

**The design.** The checks change the test and not the brain. `elsewhere.py` gets two options. They hold for
each attempt of the run, and the result file records them in its first row.

| Option | What it does | Where |
|---|---|---|
| `--blind` | The first 4 values of the state are 0: the place in the room, and cos and sin of the heading. The other 7 values stay | `practice.without_pose` |
| `--shift <m>` | A start is at most this far from the middle of the mat on each axis. The usual value is 0.15 | `practice.first_place` |

- One start number gives the same heading and the same direction for each `--shift`. Only the distance
  changes. The usual value gives the starts of the earlier results; a unit test holds this.
- A value out of 0 to 1 m is refused before a robot starts.
- A brain has not seen a state with 4 zeros. A failure with `--blind` has two readings: the brain needs the
  pose, or the new input confuses it. The unchanged brain with the note gets the same test. The comparison of
  the two results is the result of V8.
- 10 unit tests pass (`tests/test_start.py`, `tests/test_elsewhere.py`). The options have not run with a robot.

**V9 by argument.** A touch of a board that is not due ends the attempt. A touch beside the spot ends it.
So in each attempt that still runs, each press of the robot was a right touch. "Step N" is then the count of
its own presses plus 1, and "Touched" is the list of the boards that it pressed. The text has no fact about
the routine that the robot's own presses do not have. One thing is left: the text changes at the moment at
which the judge accepts a press. A real robot needs a sensor for "the board is pressed". This is a limit to
state. It is not a leak of the routine. No run is planned for V9.

**The queue when the user gives the machine back.** One GPU job at a time, with the memory guard.

| # | Run | About |
|---|---|---|
| 1 | The rest of the queue of 6.27: the students `frozen_902_r2` to `r5` on starts 3,000,000, then three runs of plain training in room 902 | 4 h |
| 2 | V8: `elsewhere.py --blind --rooms 902 --starts 2000000` for the student `frozen_902_r1` and for the unchanged brain | 30 min |
| 3 | V10: `elsewhere.py --shift 0.5 --rooms 902 --starts 2000000` for the same two | 30 min |

**V8 and V10 hold when** the student alone keeps at least half of its routines (14 of 36 for `frozen_902_r1`),
or loses no more than the unchanged brain with the note loses in the same test.

### 6.29 The weights of the seven students of room 902: a good run and a bad run look the same (2026-12-25, 03:15; CPU only)

**The question.** One recipe gives 0 of 36 and 34 of 36 (6.27). Do the weights show which run is good?

**The method.** `moved.py` on the CPU compares 7 saved students of room 902 with the unchanged brain, one
tensor at a time (file `moved_902_seven.json`). Six students have 1,800 steps (`frozen_902_r0` to `r5`; alone
0, 28, 15, 25, 3, 13 of 36). The seventh is `longer_902_r0` after 3,600 steps (30 of 36).

| Measure | Result |
|---|---|
| Size of the change | 3.1% to 3.2% of the norm of the weights for each student with 1,800 steps; 4.4% after 3,600 steps |
| Where | Each of the 24 layers has 1% to 5% of the change. No layer and no kind of matrix differs between the students |
| How many directions | The change of one large matrix has a stable rank near 19 (median); 228 to 254 singular values hold 90% of it |
| Two students, all weights | cosine 0.13 to 0.15 for each of the 21 pairs |
| Two students, by part | head 0.88 to 0.91; state layer 0.43 to 0.61; layer 23: 0.48 to 0.55; layer 22: 0.28 to 0.34; layers 1 to 19: 0.08 to 0.18 |
| Good pair against bad pair | the two best students: 0.134; the two worst: 0.141; the worst with the best: 0.153 |

**What it shows.**

- The size, the place, and the shape of the change do not tell a good run from a bad run. The run with 0 of 36
  and the run with 28 of 36 change the same parts by the same amount.
- The students agree at the output end of the brain (head, state layer, last two layers). In the text layers
  most of the change belongs to the run: the draws of the batches decide it. Room 900 shows the same (6.14).
- So the routine is not in one fixed set of weights that each run finds. Each run puts it in another place of
  the text layers. This fits the large spread between runs.
- A weight measure that needs no robot does not select the good run. A selection step needs attempts.

**A repair that follows: the mean of the runs.** The part that the runs share stays in a mean; the part of one
run shrinks. Two files exist (`mix.py` on the CPU). They use each of the five new students, so no result
selects them.

| File | What it is |
|---|---|
| `mix_902_mean5.pt` | the mean of `frozen_902_r1` to `r5`. With a cosine of 0.14 between the runs its change has about 0.56 of the size of one run |
| `mix_902_mean5_scale18.pt` | the same mean with its change times 1.8, which gives the size of one run |

No robot has run with them. Students that sit far apart in the weights can have a mean that does nothing. The
test decides it. It joins the queue of 6.28 as run 4: `elsewhere.py --rooms 902 --starts 2000000` for each
file, about 30 minutes for both. **It holds when** a mean has at least 25 of 36 alone, the level of the second
best single run.

### 6.30 Design: remove the change of the weights block by block (2026-12-25, 11:47)

The user asks on 2026-12-25 to remove layers in a systematic way and to see what happens. This section is the design.
No run of it has a result yet.

**The question.** A student differs from the unchanged brain in 28 groups of tensors: `embed_tokens`, the 24 layers of the
text model, `norm`, `state`, and `head`. Section 6.29 shows that each layer holds 1% to 5% of the change, and that the
size of the change does not separate a good run from a bad run. Which groups does the routine need?

**The method.** `mix.py --only` writes a brain that has the change of one student in the named groups and the weights of
the unchanged brain in each other group. No weight learns. `elsewhere.py` tests the brain as it tests a student: room 902,
starts 2,000,000, 36 attempts alone and 36 attempts with the note. The student is `frozen_902_r1`: 28 of 36 alone on two
sets of starts, and 2 and 3 of 36 with the note (6.27).

**Pass 1: twelve brains.** Each brain lacks the change of one block.

| Brain | The change that is removed |
|---|---|
| `drop_embed` | `embed_tokens` |
| `drop_state` | `state` (the layer that reads the state of the robot) |
| `drop_head` | `head` and `norm` |
| `drop_l00_05` | layers 0 to 5 |
| `drop_l06_11` | layers 6 to 11 |
| `drop_l12_17` | layers 12 to 17 |
| `drop_l18_23` | layers 18 to 23 |
| `drop_l00_11` | layers 0 to 11 |
| `drop_l00_17` | layers 0 to 17 |
| `drop_l12_23` | layers 12 to 23 |
| `drop_l06_23` | layers 6 to 23 |
| `drop_l00_23` | all 24 layers (the change stays in `embed_tokens`, `state`, `head`, `norm`) |

**The reading, written before the run.**

- A block carries the routine when the brain without it has under 14 of 36 whole routines alone (half of 28).
- A block does not carry the routine when the brain without it has at least 22 of 36. Two tests of one brain disagree on
  7 to 9 of 36 attempts (6.15), so a loss of 6 is inside the noise of a test.
- A count from 14 to 21 is unclear. The right touches of 432 then decide the order of the blocks, not a claim.
- A block blocks the note when the brain without it has at least 14 of 36 with the note, where the student has 2 and 3.
  This answers a second question: where does the student lose the use of the note?

**Pass 2, after the numbers of pass 1.** Single layers inside each block that carries the routine. Then the blocks that
matter in a second student (`frozen_902_r3`, 25 of 36), because one student is one run.

**Limits.** One student and one room. A removed block also changes the input of each later layer, so "the routine needs
this block" does not say "the routine is stored in this block". The test has 36 attempts.

**The order of the queue from 13:17** (the user: "Wait 1.5 hours then start"): the two means of five runs (6.29), pass 1
of this section, V8 and V10 (6.28), then the rest of the earlier queue (the saved students on starts 3,000,000 and three
runs of plain training in room 902). One GPU job at a time. A test starts only with 22 GB of main memory available and
with under 6 GB of GPU memory in use.

### 6.31 Result: the mean of five runs does not keep the routine (2026-12-25, 13:43)

The two brains of 6.29, room 902, starts 2,000,000, 36 attempts alone and 36 with the note. No log has an error.

| Brain | Alone of 36 | Right touches of 432 | Attempts with all 12 right touches | With the note of 36 |
|---|---|---|---|---|
| The five students, one by one (6.27) | 28, 15, 25, 3, 13 (mean 16.8) | 382, 293, 363, 320, 301 (mean 332) | 28, 15, 25, 16, 18 | 2, 6, 4, 0, 4 |
| `mix_902_mean5` (the mean of the five, scale 1.0) | 8 | 277 | 10 | 1 |
| `mix_902_mean5_scale18` (the same mean, scale 1.8) | 5 | 218 | 5 | 1 |

- The rule of 6.29 asks for at least 25 of 36 alone. The mean has 8. **The mean of runs is no repair of the spread.**
- The mean is worse than the mean result of the five students (8 against 16.8), and worse than four of the five.
- The mean still has 277 of 432 right touches. So the part of the change that the five runs share carries a part of the
  routine: the unchanged brain with no note touches nothing (6.25, V4).
- 24 of the 28 early ends of the mean are a touch of yellow. Room 902 starts with yellow. With scale 1.8 the early ends
  spread over all colors and 6 attempts have no touch: a larger step along the shared direction does not help.
- Reading: the five runs do not reach one solution with noise around it. Each run has its own solution, and the part that
  the runs share is not enough for whole routines. This agrees with the pair cosines of 0.13 to 0.15 (6.29).
- The mean does not bring back the use of the note (1 of 36).

### 6.32 Result of pass 1: the routine needs the first and the last layers, and the last layers break the note (2026-12-25, 16:52)

The twelve brains of 6.30. Each is the student `frozen_902_r1` without the change of one block. Room 902, starts
2,000,000, 36 attempts alone and 36 with the note. No log has an error. One test with its brain takes about 15 minutes.

| The change that is removed | Alone of 36 | Right touches alone of 432 | How the attempts alone end | With the note of 36 | Right touches with the note |
|---|---|---|---|---|---|
| nothing (the student, 6.27) | 28 | 382 | | 2 | |
| `embed_tokens` | 26 | 352 | blue 5, red 4, white 1 | 5 | 207 |
| `state` | 29 | 361 | yellow 4, red 2, blue 1 | 3 | 220 |
| `head` and `norm` | 18 | 304 | blue 13, yellow 2, red 2, no touch 1 | 0 | 173 |
| layers 0 to 5 | 0 | 0 | no touch 36 | 10 | 269 |
| layers 6 to 11 | 11 | 282 | no touch 9, purple 6, red 4, white 3, blue 3 | 5 | 241 |
| layers 12 to 17 | 24 | 365 | no touch 5, purple 3, blue 2, yellow 1, white 1 | 13 | 271 |
| layers 18 to 23 | 0 | 0 | yellow 36 | 31 | 402 |
| layers 0 to 11 | 0 | 0 | no touch 36 | 9 | 275 |
| layers 0 to 17 | 0 | 0 | no touch 36 | 7 | 253 |
| layers 12 to 23 | 0 | 0 | yellow 36 | 31 | 394 |
| layers 6 to 23 | 0 | 0 | yellow 29, no touch 7 | 33 | 421 |
| all 24 layers | 0 | 0 | no touch 36 | 32 | 410 |

A color in the column of the ends is a touch of that board that ends the attempt. Yellow is the first board of room 902.

**The reading by the rule of 6.30.**

- Layers 0 to 5 carry the routine (0 of 36). Layers 18 to 23 carry the routine (0 of 36). Layers 6 to 11 carry it (11).
- Layers 12 to 17 do not carry the routine (24). `embed_tokens` (26) and `state` (29) do not.
- `head` and `norm` are unclear (18).
- Layers 18 to 23 block the note: without their change the brain has 31 of 36 with the note. Layers 12 to 23 give the
  same 31. No other single block reaches 14.

**Three things that the table shows.**

1. *The first layers start the robot.* Without the change of layers 0 to 5 the robot touches nothing, as the unchanged
   brain with no note does (6.25, V4). With the change in layers 0 to 5 only (the row "layers 6 to 23"), the robot goes
   to yellow in 29 of 36 attempts. Yellow is the right first board. So the choice of the first board with no note is in
   the first six layers.
2. *The last layers hold the spot.* Without the change of layers 18 to 23 the robot goes to yellow in each of 36 attempts
   and touches it 7 to 11 cm beside the hidden spot. The spot is 8 to 11 cm from the middle of the board, so the touch is
   near the middle. With layers 0 to 5 only, the touch is 10 to 14 cm beside the spot. The record shows step 1 only,
   because a wrong touch ends the attempt.
3. *The loss of the note is in the last layers.* The student follows the note in 2 of 36 attempts. Without the change of
   layers 18 to 23 it follows the note in 31, and the unchanged brain has 24 and 27 on these starts (6.27). The change
   of the first layers does not harm the note: the brain with the change in layers 0 to 5 only has 33 of 36.

The trace of 6.1 finds that the note acts from layer 14 on in the unchanged brain. The change that holds the spot and
that breaks the note is in the same upper part of the brain. The first layers get a function that the trace does not
show: they start the robot with no note.

No brain of the table does both. The nearest is the brain without the change of layers 12 to 17: 24 alone and 13 with
the note.

**Limits.** One student, one room, one test of 36 attempts for each brain. A removed block changes the input of each later
layer, so "the routine needs this block" does not say "the routine is stored in this block". Readings 1 and 2 rest on
the first step of the routine.

**Pass 2, designed before its run (18 brains, about 4.5 hours, in this order).**

| Brain | What it is | What it answers |
|---|---|---|
| `r3_drop_l00_05`, `r3_drop_l18_23`, `r3_drop_l00_23` | the same three removals in a second student (`frozen_902_r3`, 25 of 36 alone) | does the pattern hold in a second run? |
| `r1low_in_r3` | `frozen_902_r3` with layers 0 to 5 of `frozen_902_r1` | can two runs trade their first layers? |
| `r3low_in_r1` | `frozen_902_r1` with layers 0 to 5 of `frozen_902_r3` | the same, the other way |
| `r1_drop_l06_17` | `frozen_902_r1` without the change of layers 6 to 17 | are the first six and the last six layers enough? |
| `r1_drop_l00` to `r1_drop_l05` | one layer removed | which of the first layers are needed? |
| `r1_drop_l18` to `r1_drop_l23` | one layer removed | which of the last layers are needed, and which one blocks the note? |

**The reading of pass 2, written before the run.**

- The pattern holds in the second student when `r3_drop_l00_05` has under 13 alone with mostly "no touch", and
  `r3_drop_l18_23` has under 13 alone and at least 14 with the note.
- Two runs can trade their first layers when each traded brain has at least 13 alone (half of the lower student). They
  cannot when each has under 7. This is a test of 6.31 at the level of a block: is the start of the robot one shared
  function, or a part of the solution of one run?
- A single layer carries the routine under 14 alone, and does not at 22 or more. A single layer blocks the note when the
  brain without it has at least 14 with the note.

### 6.33 Result of V8 and V10: each brain needs the true pose, and wider starts cost little (2026-12-25, 18:00)

The tests of 6.28. Room 902, starts 2,000,000, 36 attempts for each input. No log has an error.

| Test | Brain | Alone of 36 | Right touches alone | With the note of 36 | Right touches with the note |
|---|---|---|---|---|---|
| usual input (6.27) | `frozen_902_r1` | 28 | 382 | 2 | |
| usual input (6.27) | unchanged | 0 | 0 | 24 and 27 | |
| V8: no place and no heading in the state | `frozen_902_r1` | 3 | 166 | 0 | 149 |
| V8: no place and no heading in the state | unchanged | 0 | 0 | 0 | 82 |
| V10: starts up to 0.5 m from the middle | `frozen_902_r1` | 26 | 355 | 4 | 202 |
| V10: starts up to 0.5 m from the middle | unchanged | 0 | 0 | 28 | 397 |

- **V8.** The student alone falls from 28 to 3. The unchanged brain with the note falls from 24 and 27 to 0, and 29 of
  its 36 attempts have no touch. By the rule of 6.28 the check holds: the student loses no more than the brain with
  the note. The finding is a limit of the whole work and not of the student: **each brain needs the true place and
  heading of the robot in the room.** A real robot must get this pose from its own sensors. The paper must say so.
- **V10.** The student alone has 26 of 36 from starts up to 0.5 m, where it has 28 from starts up to 0.15 m. The
  unchanged brain with the note has 28. The check holds: the routine does not depend on the small starts.

### 6.34 Result of pass 2: the pattern holds in a second run, two runs can trade their first layers, and no single layer is needed (2026-12-25, 22:35)

The 18 brains of 6.32. Room 902, starts 2,000,000, 36 attempts alone and 36 with the note. No log has an error.

**The second student (`frozen_902_r3`: 25 of 36 alone, 4 of 36 with the note).**

| The change that is removed | Alone of 36 | How the attempts alone end | With the note of 36 |
|---|---|---|---|
| layers 0 to 5 | 0 | no touch 36 | 11 |
| layers 18 to 23 | 0 | yellow 31, no touch 4, red 1 | 30 |
| all 24 layers | 0 | no touch 36 | 25 |

By the rule of 6.32 the pattern holds in the second run: the first layers start the robot, the last layers hold the
spot, and the change of the last layers breaks the note.

**The trade of the first six layers between two runs.**

| Brain | Alone of 36 | Right touches alone | With the note of 36 |
|---|---|---|---|
| `frozen_902_r3` (6.27) | 25 | 363 | 4 |
| `frozen_902_r3` with layers 0 to 5 of `frozen_902_r1` | 25 | 361 | 18 |
| `frozen_902_r1` (6.27) | 28 | 382 | 2 |
| `frozen_902_r1` with layers 0 to 5 of `frozen_902_r3` | 15 | 276 | 0 |

By the rule of 6.32 two runs can trade their first layers: each traded brain has at least 13 alone. One direction has
no cost (25) and one has a cost (28 to 15). So the start of the robot is, to a large part, one function that two runs
learn, although the two changes of these layers have a cosine of only 0.08 to 0.18 (6.29). This differs from the mean of
whole runs, which fails (6.31). One traded brain is also the nearest to a brain that does both: 25 alone and 18 with
the note. This is one test.

**The first and the last six layers are not enough.** `frozen_902_r1` without the change of layers 6 to 17 has 0 of 36
alone (white 24, no touch 7, green 3, yellow 2) and 19 of 36 with the note. Layers 6 to 11 alone cost 17 routines and
layers 12 to 17 alone cost 4 (6.32); both together cost all. Without the middle layers the robot goes to a wrong board.

**One layer removed from `frozen_902_r1` (28 alone, 2 with the note).**

| Layer | 0 | 1 | 2 | 3 | 4 | 5 | 18 | 19 | 20 | 21 | 22 | 23 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Alone of 36 | 27 | 30 | 24 | 32 | 30 | 30 | 28 | 28 | 21 | 21 | 29 | 29 |
| Right touches alone of 432 | 367 | 387 | 342 | 394 | 387 | 396 | 368 | 372 | 332 | 289 | 372 | 366 |
| With the note of 36 | 2 | 5 | 2 | 7 | 6 | 3 | 5 | 7 | 12 | 11 | 2 | 0 |

- No single layer carries the routine: each brain has at least 21 of 36. Ten of the twelve are inside the noise of a test
  (22 or more). Layers 20 and 21 are unclear (21 each).
- No single layer blocks the note: no brain reaches 14 with the note. Layers 20 and 21 come nearest (12 and 11).
- So a block of six layers is needed, and no layer of the block is. The function is spread over the layers of a block.

**What passes 1 and 2 say together (two students, one room).**

| Part of the change | What the robot does without it | What it does to the note |
|---|---|---|
| layers 0 to 5 | touches nothing | no harm: with this change only, 33 of 36 with the note |
| layers 6 to 17 | goes to a wrong board | unclear |
| layers 18 to 23 | goes to the right first board and misses the hidden spot | this change breaks the note |
| `embed_tokens`, `state` | no clear loss | none |
| `head` and `norm` | loses 10 routines (one test) | none seen |

**Limits.** Two students of one recipe in one room. Each brain has one test of 36 attempts. The readings "first board"
and "spot" rest on step 1. A removed block changes the input of each later layer.

### 6.35 Design: where a bad run fails, and a training that leaves the last layers alone (2026-12-25, 22:37)

Passes 1 and 2 give two questions. This section is the design. No run of it has a result yet.

**Question A: where does a bad run fail? (pass 3, no training, 8 brains, about 2 hours)**

A bad run and a good run have the same size of change in each layer (6.29). Two good runs can trade their first six
layers (6.34). So a block of a good run in a bad run shows if the failure of the bad run is in one block.

| Brain | What it is |
|---|---|
| `r1mid_in_r3`, `r1top_in_r3` | `frozen_902_r3` (25 alone) with layers 6 to 17, or 18 to 23, of `frozen_902_r1` (28 alone): the trade of two good runs for the other two blocks |
| `r1low_in_r4`, `r1mid_in_r4`, `r1top_in_r4` | `frozen_902_r4` (3 alone, 16 attempts with all 12 right touches) with layers 0 to 5, 6 to 17, or 18 to 23 of `frozen_902_r1` |
| `r1low_in_r0`, `r1mid_in_r0`, `r1top_in_r0` | `frozen_902_r0` (0 alone, 112 right touches) with the same three blocks of `frozen_902_r1` |

The reading, written before the run:

- A block can be traded between good runs when the traded brain has at least 13 of 36 alone.
- A block of the good run repairs a bad run when the brain has at least 14 of 36 alone (half of 28). The failure of the
  bad run is then in that block. This reading is valid only for a block that can be traded between good runs.
- When no block repairs a bad run, its failure is not in one block.

**Question B: does the note stay when the last layers do not learn? (training, 2 runs, about 1 hour each)**

The change of layers 18 to 23 breaks the note in both students (6.32, 6.34). The same layers hold the hidden spot. A
training that leaves these layers alone must put the spot into the layers below, or fail.

- New option of `consolidate.py`: `--still FIRST LAST`. With `--weights all`, the layers FIRST to LAST of the text model
  do not learn. The head and the state layer learn as before.
- Failure cases of the option: `--still` with a kind of `--weights` other than `all`; FIRST above LAST; a layer number
  that the model does not have. Each stops the script before a training step, with a message that names the fault.
- The runs: the frozen recipe of 6.20 with `--still 18 23`, room 902, repeats 1 and 2, the usual tests.

The reading, written before the run:

- The method works when a run has at least 12 of 36 alone and at least 14 of 36 with the note. A brain that does the
  routine with no note and still follows a note has both forms of the memory. No student has this so far.
- The method fails when each run has under 12 alone. The spot then needs the last layers.
- When a run has at least 12 alone and under 14 with the note, the loss of the note moves down with the routine. The
  loss is then a part of the routine in the weights and not a property of the last layers.

**The order.** The earlier queue runs until about 02:30 (the saved students on starts 3,000,000, three runs of plain
training). Then pass 3, then the two runs of question B. One GPU job at a time, with the same guards.

### 6.36 The saved students on new starts, and plain training in room 902 (2026-12-26, 01:15)

**The saved students on new starts.** Each saved student of V7 runs alone on the starts from 3,000,000 on, room 902,
36 attempts. The student saw neither set of starts in its training. No log has an error.

| Student | Alone, starts 2,000,000 | Alone, starts 3,000,000 | With the note, starts 3,000,000 |
|---|---|---|---|
| `frozen_902_r1` | 28 | 28 and 32 (the same test, run two times) | 3 and 3 |
| `frozen_902_r2` | 15 | 16 | 2 |
| `frozen_902_r3` | 25 | 22 | 4 |
| `frozen_902_r4` | 3 | 4 | 1 |
| `frozen_902_r5` | 13 | 13 | 5 |

- The order of the five students is the same on the two sets of starts: `r1`, `r3`, `r2`, `r5`, `r4`. The largest
  difference between the two sets is 4 of 36.
- The same student on the same starts gives 28 and 32 in two runs of the test. The test itself has a spread of about
  4 of 36. A difference of this size between two brains is no finding.
- A good run stays good and a bad run stays bad on starts that it did not see. A selection step is thus honest: test
  each run on one set of starts, keep the best, and report it on another set. Whether the paper can use a selection
  step is a question for the authors (`FINDINGS.md` section 6).

**Plain training in room 902.** The comparison of 6.20 (`--policy teacher --no-start`, the same 1,800 steps), repeats 1
to 3, the same starts as the students. Repeat 3 ends at 01:53.

| Run | Alone | Right touches alone, of 432 | With the note | Speech check |
|---|---|---|---|---|
| `plain_902_r1` | 0 of 36 | 84 | 2 of 36 | 28 of 36 |
| `plain_902_r2` | 0 of 36 | 57 | 2 of 36 | 30 of 36 |
| `plain_902_r3` | 1 of 36 | 157 | 7 of 36 | 25 of 36 |
| the recipe, same repeats (6.27) | 28, 15, and 25 | | 2, 6, and 4 | |

- Plain training gives 0, 0, and 1 whole routines alone in room 902, as in each other room (6.23). Part 2 of the rule
  of 6.5 (plain training under half of the recipe) holds in each of the three repeats.
- Plain training also loses the note (2, 2, and 7 of 36 with the note). The loss of the note is thus no property of the recipe.
  Each training of all layers on this routine breaks the use of the note, with or without the routine in the weights.
  This fits 6.32: the change of the last six layers is what breaks the note.

### 6.37 The test brains of room 902 are deleted and can be built again (2026-12-26, 01:27)

The 32 files `mix_902_<tag>.pt` of 6.29 to 6.34 took 90 GB on a disk that was 94% full. The user ordered the deletion
on 2026-12-26, with the condition that each file is documented and can be built again.

- `humanoid/mixes_902.sh` holds the recipe of each of the 32 files: the base brain, the students, and the options of
  `mix.py`. With no option it lists the tags. A build takes about 16 seconds on the CPU.
- `humanoid/mixes_902.sha256` holds the SHA-256 of each file before the deletion. `mix.py` is deterministic: a new
  build has the same bytes.
- The check before the deletion was complete for 31 of 32 files: a new build of each has the SHA-256 of the record.
  `mix_902_mean5.pt` has no new build, because the mean of five students needs 21 GB of main memory and a training
  ran. It differs from `mix_902_mean5_scale18.pt`, which has a new build, only in `--scale`.
- The sources stay: the unchanged brain of practice 9 and the saved students `frozen_902_r1` to `r5`. The records of
  each test (`*.jsonl`) stay. The four files `mix_900_*.pt` of 6.14 stay; the queue of room 900 still needs them.

To build one file again and check it:

```
PYTHON=<python with torch> bash humanoid/mixes_902.sh <unchanged brain> <folder of the students> <out folder> r1_drop_l18_23
(cd <out folder> && sha256sum -c --ignore-missing <repository>/humanoid/mixes_902.sha256)
```

### 6.38 Result of pass 3: good runs trade each block, one bad run has its fault in the middle layers, and a traded brain keeps a part of the note (2026-12-26, 05:16)

Question A of 6.35. Eight brains, room 902, starts 2,000,000, 36 attempts alone and 36 with the note, 01:53 to 04:23.
No log has an error. One test has a spread of about 4 of 36 (6.36).

| Brain | Alone | Ends alone | With the note |
|---|---|---|---|
| `frozen_902_r1` (the giver of each block) | 28 | | 2 |
| `frozen_902_r3` | 25 | | 4 |
| `r3` with layers 0 to 5 of `r1` (6.34) | 25 | | 18 |
| `r3` with layers 6 to 17 of `r1` | 19 | blue 8, yellow 5 | 14 |
| `r3` with layers 18 to 23 of `r1` | 23 | purple 7 | 7 |
| `frozen_902_r4` | 3 | 16 attempts with all 12 right touches | 0 |
| `r4` with layers 0 to 5 of `r1` | 0 | red 20, yellow 15 | 1 |
| `r4` with layers 6 to 17 of `r1` | 14 | no touch 9 | 8 |
| `r4` with layers 18 to 23 of `r1` | 0 | no touch 15 | 1 |
| `frozen_902_r0` | 0 | 112 right touches | 4 |
| `r0` with layers 0 to 5 of `r1` | 4 | yellow 19 | 16 |
| `r0` with layers 6 to 17 of `r1` | 0 | purple 19 | 12 |
| `r0` with layers 18 to 23 of `r1` | 0 | no touch 27 | 2 |

By the reading of 6.35:

- **Two good runs can trade each of the three blocks.** Each traded brain has at least 13 alone (25, 19, 23). The
  routine in the weights is thus not one solution that needs each layer of its own run. The middle block costs the
  most (25 to 19).
- **The fault of `r4` is in its middle layers.** With layers 6 to 17 of the good run it has 14 alone, where it has 3.
  This is the lower limit of the rule, and the difference to 3 is far above the spread of the test. The other two
  blocks give 0. `r4` is the run that does all 12 touches and then one more (6.27).
- **The fault of `r0` is not in one block.** No block of the good run brings it above 4 alone.
- **A traded brain keeps a part of the note. This was not in the design.** Each student has 0 to 6 of 36 with the
  note. `r3` with the first layers of `r1` has 25 alone and 18 with the note; with the middle layers 19 and 14. Both
  brains pass the rule of question B (at least 12 alone and at least 14 with the note), with no training step. A
  possible cause: the loss of the note needs the layers of one run to fit each other, and the routine does not. This
  is a guess. The check is the same trade with other pairs of good runs and a repeat of the test.

**What is open.** One pair of good runs and one giver of the blocks. The trade in the other direction exists only for
the first layers (6.34: 15 alone, 0 with the note), so the gain with the note is in one direction only so far.

### 6.39 Result: a training that leaves the last layers alone holds the routine, and it does not keep the note (2026-12-26, 07:10)

Question B of 6.35. The frozen recipe with `--still 18 23`, room 902, repeats 1 and 2, 04:24 to 07:10. Each log names
630,540,490 learned numbers, which is the count of the design. No log has an error.

| Run | Alone | With the note | Speech check |
|---|---|---|---|
| `still1823_902_r1` | 19 of 36 (320 right touches) | 12 of 36 | 29 of 36 |
| `still1823_902_r2` | 19 of 36 (330 right touches) | 0 of 36 | 30 of 36 |
| the frozen recipe, repeat 1 (`frozen_902_r1`) | 28 of 36 | 2 of 36 | 24 of 36 |
| the frozen recipe, repeat 2 (`frozen_902_r2`) | 15 of 36 | 6 of 36 | 26 of 36 |

By the reading of 6.35, written before the run:

- **The method does not work by its rule.** No run has at least 14 of 36 with the note. One run has 12, which is
  under the rule and above each student of the frozen recipe (0 to 6). The other run has 0.
- **The third reading holds: the loss of the note moves down with the routine.** Each run has at least 12 alone and
  under 14 with the note. The loss of the note is thus no property of the last six layers. It comes with the routine,
  into the layers that hold it.
- **The hidden spot does not need the last layers.** Each run has 19 of 36 alone with layers 18 to 23 unchanged. In
  the students of the frozen recipe the spot is in the last layers (6.32). The training puts it where it is allowed to.

**Against 6.38.** A traded brain of two good runs has 25 alone and 18 with the note with no training step, and a
training with the last layers held still has 19 and 12, and 19 and 0. Two results now say that the routine and the
loss of the note can come apart in part (the traded brain, the first run here), and one says that they do not (the
second run here). Two repeats and one trade do not decide this.

**The queue is empty.** The user ordered a pause at this point for a talk about the results (2026-12-26). No GPU job
runs.

### 6.40 Decision of the user on the reason of the paper, and the rules of five controls (2026-12-26, 11:53; no result yet)

**The decision (the user, 2026-12-26).** The paper leads with candidate C of `NARRATIVE.md` section 3: surgery in the
weight space. Candidate B (faster than plain training) is support. Candidate A (keep and learn) enters only if its
result is clear. The user ordered the five controls below before a message goes to Logan. This lifts the pause of 6.39
for these controls only.

**The run.** One GPU job at a time. No control trains. Each test is `elsewhere.py` with 36 attempts alone and 36 with
the note, on starts 2,000,000. Room 902, where the text names no other room. The noise of one test is about 4 of 36
(6.36); the rules use a margin of 5. I write each rule here before the first result.

| Control | Brains | The number that counts | Rule |
|---|---|---|---|
| 1. A giver with the wrong content (decides C) | `r3` with layers 0-5, 6-17, or 18-23 of the student of room 903 (`frozen_903_r0`), and the same with the student of room 900: six brains | Whole routines alone. The right giver `r1` has 25, 19, and 23 (6.34, 6.38) | A block is specific to the routine if each wrong giver has 12 or fewer. A block is not specific if a wrong giver has 13 or more. C stands if at least two of the three blocks are specific. C falls if two or more blocks are not specific |
| 2. Does a traded brain read a note (decides A) | `r3` with layers 0-5 of `r1`, and `r3` with layers 6-17 of `r1`, in rooms 903 and 900 with the notes of those rooms. `r3` with no trade is the comparison | Whole routines with the note. The unchanged brain has 31 and 34 of 36 (6.21). A student of room 902 has 0 and 0 (6.26) | A traded brain reads a note if it has 16 or more in room 903 and 17 or more in room 900, and `r3` alone does not. It does not read a note if it has 5 or fewer in each room. All other results give no reading, and A stays out of the paper |
| 3. The repair of the bad run | `r4` with layers 6-17 of `r1`, two more tests (the first has 14). `r4` with layers 6-17 of `r3`. `r4` with layers 6-17 of the student of room 903 | Whole routines alone. `r4` has 3 and 4 | The repair holds if the mean of the three tests is 12 or more and no test is under 9. A second good giver repairs if it has 12 or more. The repair is specific to the routine if the wrong giver has 8 or fewer. If the wrong giver has 12 or more, a trained middle of any content repairs the run |
| 4. How many layers a block can lose | `r1` with the change removed in layers 20-21, 19-21, 2-3, and 1-3 | Whole routines alone. `r1` has 28 and 32. One layer removed: 21 to 32. The block removed: 0 | No rule of pass or fail. A size "does no harm" at 20 or more, and "breaks the block" at 12 or fewer. The record gives the curve from 1 to 6 layers |
| 5. Where the routine sits when the last layers did not learn | The two runs of 6.39 with the change removed in layers 0-5, 6-11, or 12-17: six brains | Whole routines alone. Each run has 19. `r1` keeps 24 with layers 12-17 removed (6.34) | "The spot moves down" has support if the removal of layers 12-17 gives 9 or fewer in both runs. It has no support if either run keeps 14 or more. The record gives each block |

**Not in this run.** The random change with the norm of each tensor (the second half of control 3 of the review), the
scale of a block by 5/6 and 1/2, and the trades with more pairs. Each needs new code or a longer run.

**The limits stay.** The rooms 900 to 908 are rooms of the design. One pair of good runs and one bad run are the
material. A result here is a result of the design, not a number of the paper.

### 6.41 Result of control 1: a block of a student of another room gives 0 of 36, and the first layers carry the first board of their own routine (2026-12-26, 13:02)

**The test.** `r3` (a good student of room 902: 25 and 22 of 36 alone) gets one block of the student of room 903 or of
room 900. Room 902, starts 2,000,000, 36 attempts alone and 36 with the note. No error in a log.

| Block that `r3` gets | From `r1`, room 902 (6.34, 6.38) | From the student of room 903 | From the student of room 900 |
|---|---|---|---|
| Layers 0-5 | 25 alone; 18 with the note | **0** alone (0 right touches); 8 with the note | **0** alone (0); 6 with the note |
| Layers 6-17 | 19; 14 | **0** alone (63 right touches); 15 | **0** alone (66); 31 |
| Layers 18-23 | 23; 7 | **0** alone (0); 25 | **0** alone (0); 18 |

**The rule of 6.40.** Each wrong giver has 12 or fewer in each block: 0 in six of six tests. The three blocks are
specific to the routine. **Candidate C stands.** The trade of 6.38 is not an effect of the size of the change or of
"a trained block of any kind". The difference is 19 to 25 against 0, and the noise of one test is about 4 to 5.

**How each brain fails (not in the rule; I read this after the result).**

The routines start: room 902 yellow, red, white; room 903 green, blue, purple; room 900 red, yellow, green.

| Block from the wrong giver | The failure in room 902, alone | Reading |
|---|---|---|
| Layers 0-5 of room 903 | 36 of 36 touch **green** first, 18 to 23 cm beside the spot of green in room 902 | Green is the first board of room 903. The routine of room 902 has no green |
| Layers 0-5 of room 900 | 36 of 36 touch **red** first; 35 of them within 5 cm of the spot of red in room 902, one at 15 cm | Red is the first board of room 900. Red is step 2 of room 902, and `r3` knows its spot |
| Layers 6-17 of each room | Yellow and red are right. Then 25 and 17 of 36 attempts touch purple, 39 of these 42 within 5 cm of its spot; white is due | The first two steps hold. The order breaks at step 3 |
| Layers 18-23 of each room | 71 of 72 touch yellow, the right board, 6 to 17 cm beside its spot (66 of 71 at 12 cm or more) | The board is right and the spot is lost, as with these layers removed (6.32) |

- **The first layers carry "which board is first" of the routine of their own room.** Two givers, two rooms, 72 of 72
  attempts. By chance one color of six fits in 1 of 6. The board has another place in room 902 (green: 20 degrees in
  room 902, 166 degrees in room 903), so the part that moves is the color, not a direction.
- **The receiver gives the spot when it knows the board.** With the first layers of room 900 the robot touches red
  within 5 cm of the spot of room 902 in 35 of 36 attempts. The spot of red in room 900 is 22 cm away from it. So the board comes from the
  giver and the place on the board comes from the receiver.
- **Limit.** These two readings come after the result, from two tests. The four predictions below test them.
- **The note (no rule, no reading for candidate A).** `r3` has 4 of 36 with the note. With a block of a wrong giver
  the brain with the note has 6 to 31. The routine alone is gone in each of these brains. The objection of the
  review holds here too: the note names the routine that most of the weights still hold.

**Four predictions, written before their tests.** The trade in the other direction, in the room of the receiver.
`elsewhere.py`, 36 attempts alone, starts 2,000,000.

| Brain | Room of the test | Prediction: the first touch alone | The other outcomes |
|---|---|---|---|
| Student of room 903 with layers 0-5 of `r3` | 903 | yellow (first board of room 902) in 30 or more of 36 | green: the receiver decides. Another color or no touch: no reading |
| Student of room 900 with layers 0-5 of `r3` | 900 | yellow in 30 or more of 36 | red: the receiver decides |
| Student of room 903 with layers 0-5 of the student of room 900 | 903 | red in 30 or more of 36 | green: the receiver decides |
| Student of room 900 with layers 0-5 of the student of room 903 | 900 | green in 30 or more of 36 | red: the receiver decides |

The reading "the first layers carry the first board" holds if at least three of the four predictions are right. Second
reading, no rule: the touch is within 6 cm of the spot of the room of the test, because each of these boards is in the
routine of the receiver. The four tests run after the controls of 6.40.

### 6.42 Result of control 2: a trade does not help a student to read a note; candidate A stays out (2026-12-26, 14:09)

**The test.** Three brains in rooms 903 and 900 with the notes of those rooms: `r3` with no trade, `r3` with layers 0-5
of `r1`, and `r3` with layers 6-17 of `r1`. Starts 2,000,000, 36 attempts. No error in a log.

| Brain | Room 903, with the note | Room 900, with the note | Alone, each room |
|---|---|---|---|
| Unchanged brain (6.21) | 31 | 34 | no test in these rooms; 0 in room 902 (6.26) |
| `r3`, no trade | **28** | **10** | 0; 36 of 36 touch yellow first |
| `r3` with layers 0-5 of `r1` | **31** | **14** | 0; 36 of 36 touch yellow first |
| `r3` with layers 6-17 of `r1` | **11** | **1** | 0; 36 of 36 touch yellow first |
| A student with 3,600 steps (6.26) | 0 | 0 | 0 |

**The rule of 6.40.** The traded brain must have 16 or more in room 903 and 17 or more in room 900, and `r3` must not.
The first trade has 31 and 14, and `r3` has 28 in room 903 with no trade. The second trade has 11 and 1. No brain
passes, and no brain is at 5 or fewer in each room. **No reading. Candidate A stays out of the paper.**

**What the test shows beside the rule.**

- **A trade does not help the note.** 31 against 28, and 14 against 10, are inside the noise of one test. The trade of
  the middle layers is worse than no trade. So "a traded brain keeps a part of the note" (6.38) has no support from
  this control. The review names a cause for the 18 of 36 in room 902: the note names the routine in the weights.
  No test of this control checks that cause.
- **A student of 1,800 steps still reads a note in a new room.** `r3` has 28 of 36 in room 903, where the unchanged
  brain has 31. In its own room 902 it has 4 of 36 with the note (6.36). So this student does not lose the reading of
  a note in general. It fails with the note in the room of its routine. This is one student, and room 900 has 10.
- **The loss can grow with the steps.** The student with 3,600 steps has 0 and 0. One student of each length.
- **Alone, each brain starts its own routine in a new room.** 216 of 216 attempts touch yellow first, the first board
  of room 902. Yellow stands at another angle in each room. This agrees with 6.41: the weights hold the color.

**Open, no test planned yet.** Why does `r3` read the note in room 903 and not in room 902? A test with no training:
`r3` in room 902 with the note of another routine. I do not start it without a rule.

### 6.43 Result of control 3: the repair of the bad run holds for the giver `r1`, and a second good giver does not repair (2026-12-26, 15:24)

**The test.** `r4` is the bad run of room 902 (3 and 4 of 36 alone). It gets layers 6-17 of a giver. Room 902, starts
2,000,000, 36 attempts. No error in a log.

| Giver of layers 6-17 | Alone | Right touches | With the note |
|---|---|---|---|
| None: `r4` (6.36, 6.38) | 3 (4 on starts 3,000,000) | | 0 (1 on starts 3,000,000) |
| `r1`, three tests of one brain | **14, 16, 13** | 289, 331, 300 | 8, 5, 11 |
| `r3`, the second good run | **0** | 189 | 11 |
| The student of room 903 | **0** | 29 | 6 |

**The rule of 6.40.**

- The repair holds: the mean of the three tests is 14.3 and no test is under 9. The step from 3 to 14 is no chance of
  one test.
- A second good giver does not repair: `r3` gives 0, and the limit is 12. With the layers of `r3` the robot does 5
  right touches on the mean, and 33 of 36 attempts end with a touch of yellow.
- The repair is specific by the letter of the rule: the wrong giver has 0, and the limit is 8. The good giver `r3`
  also has 0. So this 0 does not tell "specific to the routine" from "specific to the giver `r1`".

**Reading.** The sentence "the bad run has its fault in the middle layers" is too strong. The middle layers of `r1`
repair `r4`, and the middle layers of `r3` do not, though `r3` alone is a good run and takes each block of `r1`
(6.38). So the middle layers of two good runs are not the same part. A block moves between some pairs of runs, not
between each pair. `r1` gives well to `r3` and to `r4`. The record has one test of `r3` as a giver, and it fails.

**What this means for candidate C.** C has two parts. Part 1, "a block is specific to its routine", stands with a
wide margin (6.41). Part 2, "a block moves between robots", holds for one giver and fails for a second giver in one
test. The paper cannot say "the runs share their parts" before the trades of more pairs have a result: each of the
good runs `r1`, `r2`, `r3`, `r5` as a giver to each other, three blocks.

### 6.44 Result of control 4: in the last layers the routine goes and the note comes back, layer by layer (2026-12-26, 16:10)

**The test.** `r1` (28 and 32 of 36 alone; 2 and 3 with the note) with the change of some layers removed. Room 902,
starts 2,000,000, 36 attempts. No error in a log. The rows with 1 and 6 layers are from 6.32 and 6.34.

| Layers with the change removed | Alone | Right touches alone | With the note |
|---|---|---|---|
| None | 28 (32 on starts 3,000,000) | 382 | 2 (3 on starts 3,000,000) |
| 20 (one layer) | 21 | 332 | 12 |
| 21 (one layer) | 21 | 289 | 11 |
| 20-21 | **11** | 185 | **23** |
| 19-21 | **2** | 68 | **25** |
| 18-23 (the block) | 0 | 0 | 31 |
| 2 or 3 (one layer) | 24 and 32 | 342 and 394 | 2 and 7 |
| 2-3 | **28** | 361 | **3** |
| 1-3 | **26** | 359 | **6** |
| 0-5 (the block) | 0, no touch | 0 | 10 |

**By the terms of 6.40.** In the last block two layers break the block (11 is under 12). In the first block three
layers of six do no harm (26 is above 20).

**Reading.**

- **The last layers: a dose and its effect.** With 0, 1, 2, 3, and 6 layers removed the routine alone goes 28, 21, 11,
  2, 0, and the brain with the note goes 2, 12, 23, 25, 31. The two numbers move against each other at each step. So
  the change of layers 19 to 21 does two things at one time: it holds the routine with no note, and it blocks the
  note. The objection "a small change does no harm" does not fit: the harm grows with each layer. 21 against 28 for
  one layer was unclear in 6.34; the rows of 2 and 3 layers show that the step is real.
- **The first layers: half of the block can go.** Without layers 1 to 3 the robot has 26, and without the six layers
  it touches nothing. So the first board needs some of layers 0, 4, and 5, or any three of the six. This test does
  not tell these two apart.
- **Limit.** One student, one room, one test for each row.

### 6.45 Result of control 5: with the last layers held still, layers 12 to 17 hold the spot (2026-12-26, 17:23)

**The test.** The two students of 6.39 learned with layers 18 to 23 held still (19 of 36 alone each; 12 and 0 with
the note). Each loses the change of one lower block. Room 902, starts 2,000,000, 36 attempts. No error in a log.

| Layers with the change removed | Run 1: alone | Run 1: how it ends | Run 1: with the note | Run 2: alone | Run 2: how it ends | Run 2: with the note |
|---|---|---|---|---|---|---|
| None (6.39) | 19 | | 12 | 19 | | 0 |
| 0-5 | **0** | no touch 36 | 22 | **0** | no touch 36 | 3 |
| 6-11 | **0** | 156 right touches; 22 stop at step 7 | 16 | **0** | 40 right touches; 28 stop at step 2 | 6 |
| 12-17 | **0** | 35 touch yellow, the right first board, 7 to 11 cm beside its spot | 12 | **0** | 35 touch yellow, 7 to 13 cm beside its spot | 20 |

For comparison, a student of the frozen recipe (`r1`, 6.32): without layers 6-11 it has 11 alone, without layers 12-17
it has 24, and without layers 18-23 it has 0 with 36 touches of yellow beside the spot.

**The rule of 6.40.** The removal of layers 12-17 gives 0 in both runs, and the limit is 9. **"The spot moves down"
has support.** The failure is the same failure by kind: the right first board, and a miss of the spot at step 1.
The removal of each lower block gives 0, so the count alone does not single out layers 12 to 17. The kind of the
failure does, and the kind is not a part of the written rule.

**Reading.**

- **The place of a part is not fixed. In the students seen, its order is.** No rule tests the order. In each student the first block decides if the robot goes at
  all, and the last block that learned holds the spot of the board. When layers 18 to 23 learn, they hold the spot.
  When they do not learn, layers 12 to 17 hold it. So "layers 18 to 23 hold the spot" is a fact of the frozen recipe,
  not of the brain.
- **With fewer layers each block is needed.** `r1` keeps 24 without layers 12-17 and 11 without layers 6-11. These two
  students keep 0 in each case. 18 layers do the work of 24, and no block is spare.
- **The note gives no clear picture.** With the note the six brains have 3 to 22, and the two runs do not agree on
  any block. No reading.
- **Limit.** Two students, one room, one test for each cell.

**The five controls are complete.** 23 test jobs, 26 tests of one room, no failed job. The four predictions of 6.41 run now.

### 6.46 Result of the four predictions: the first layers carry the first board, 144 of 144 (2026-12-26, 18:12)

**The test.** The predictions of 6.41, written and pushed before the tests. A student gets layers 0-5 of a student of
another room and runs alone in its own room. Starts 2,000,000, 36 attempts. No error in a log.

| Receiver, and the room of the test | Giver of layers 0-5 | Predicted first touch | First touch | Distance to the spot of the room of the test |
|---|---|---|---|---|
| Student of room 903 (its own first board: green) | `r3`, room 902 | yellow | **yellow, 36 of 36** | median 3 cm; 34 of 36 within 6 cm |
| Student of room 900 (red) | `r3`, room 902 | yellow | **yellow, 36 of 36** | median 4 cm; 23 of 36 within 6 cm |
| Student of room 903 (green) | student of room 900 | red | **red, 36 of 36** | median 4 cm; 36 of 36 within 6 cm |
| Student of room 900 (red) | student of room 903 | green | **green, 36 of 36** | median 1.5 cm; 36 of 36 within 6 cm |

**The rule of 6.41.** Each prediction needs 30 of 36, and the reading needs three of four. Four of four are right, with
36 of 36 each. No attempt takes the first board of the receiver. With the two tests of 6.41 the count is six trades,
216 of 216 attempts. **The reading holds: layers 0 to 5 carry which board is first.**

**The second reading (no rule).** The touch is near the spot that the board has in the room of the test: 129 of 144
within 6 cm. In each case the board is in the routine of the receiver. The one case of 6.41 where the board is not in
the routine of the receiver (green in room 902) has a miss of 18 to 23 cm. So the place on the board comes from the
receiver, and the receiver knows it only for a board of its own routine.

**What the five controls and the predictions say together.** This table has the state after the review of 6.48.

| Statement | State | Evidence |
|---|---|---|
| The first six layers decide the first board, and the later layers of a trained receiver do not override them | Holds in 6 brains: 3 first blocks, 2 receivers each | 36 of 36 attempts in each brain (6.41, here). The 36 attempts are one decision seen from 36 starts |
| A block of another room carries the content of its routine | Shown for the first block only | The middle and the last block of a wrong giver give 0 of 36 (6.41). The removal of the block gives the same failure, so this 0 does not tell "wrong content" from "does not fit" |
| The later layers of the receiver give the place on the board | Two clear cases, one mixed, three with no power | Red in rooms 902 and 903: 35 and 36 of 36 near the spot of the receiver, 22 and 26 cm from the spot of the giver. Yellow in room 900: 23 of 36. See 6.48 |
| The last layers hold the routine and block the note | A trend in one student | Routine 28, 21, 11, 2, 0 and note 2, 12, 23, 25, 31 with 0, 1, 2, 3, 6 layers removed (6.44). The layers were picked after 6.34 |
| The place of the spot is a choice of the training | Support from the kind of the failure, two students | With layers 18-23 held still, the removal of layers 12-17 gives a miss of the spot (6.45). The order of the parts has no test |
| Two good runs share their parts | Not shown | `r1` gives each block to `r3` and repairs `r4` (14, 16, 13). The middle layers of `r3` give 0 in `r4` (6.43) |
| A traded brain reads a note (the rule of control 2) | No reading | `r3` reads the note of room 903 (28 of 36) and not of room 902 (4) or room 900 (10). A trade does not help (6.42) |

**The open points for candidate C, in the order of their weight.**

1. The trades between good runs of one room have one giver that works and one that fails. The trades of each pair
   of `r1`, `r2`, `r3`, `r5` decide what the paper can say.
2. Each result is of rooms of the design, with one student for each of rooms 903 and 900.
3. The test of a part is the first step of the routine. No test yet asks which layers carry steps 2 to 12.
4. The parts are blocks of six layers of 753 million numbers. A smaller part is not known.

### 6.47 Design: the middle layers of each pair of the four good runs (2026-12-26, 18:14; no result yet)

**The question.** 6.43 leaves one point open for candidate C: do two good runs of one room share their parts? `r1`
gives its middle layers to `r3` (19 of 36) and to the bad run `r4` (14, 16, 13). `r3` gives 0 to `r4`. One giver of
each kind is no answer. The user has not ordered this test. It needs no training and it deletes
nothing. **It does not run before the user says so**; the script is ready.

**The test.** The four runs of room 902 with 12 or more of 36 alone on starts 2,000,000: `r1` (28), `r2` (15), `r3`
(25), `r5` (13). Each receiver gets layers 6-17 of each other run: 12 ordered pairs. The pair `r1` to `r3` has a
result. So 11 new brains, `elsewhere.py`, room 902, starts 2,000,000, 36 attempts alone and 36 with the note. Then
three brains with the last block: `r1` with layers 18-23 of `r3`, of `r2`, and of `r5`. The disk has room for 14
brains with a floor of 40 GB; the script stops a build under this floor.

**The rule, before the run.** The number is whole routines alone.

- A trade works if the brain has 8 or more, and at least half of the rate of the weaker of its two parents (13 for
  the pair `r1` and `r3`; 8 for each other pair).
- A trade fails at 3 or fewer. A wrong giver has 0 (6.41), so 3 is the level of "no routine".
- "Good runs share their middle layers" holds if 9 or more of the 12 ordered pairs work. It does not hold if 6 or
  fewer work. Between the two the record states which giver and which receiver work.
- A second reading with no rule: is the outcome a property of the giver, of the receiver, or of the pair? The table
  of 4 by 4 shows it.

**Limits.** One room. One test for each brain, with a noise of about 5 of 36. `r2` and `r5` are weak runs, so their
limit of 8 is near the noise; a clear answer needs most cells far from the limit.

### 6.48 Review of 6.40 to 6.46 by two agents, and what stands after it (2026-12-26, 18:24)

One agent checked about 205 numbers against the records: the results are right, and 13 lines were wrong or loose. Each
is corrected. One agent had the order to refute. I checked each of its points against the records and the code. I
accept the points below, in the order of their weight.

| # | Statement under attack | Objection | State after my check | The test that answers it, with no training |
|---|---|---|---|---|
| 1 | The receiver gives the place on the board | Two of the four predicted trades cannot test it: the spot of yellow is 5 cm apart in rooms 902 and 903, and the spot of green is the same in rooms 903 and 900. The case of room 900 is mixed: 23 of 36 within 6 cm, 13 at 7 to 17 cm. Green in room 902 has a miss of 18 to 23 cm, and the spot of green of the giver is 18.7 cm away, so the touch can be at the spot of the giver | True. Two clear cases stay: red in room 902 (35 of 36) and red in room 903 (36 of 36), with spots 22 and 26 cm apart | Write the place of the palm on the board into the record. Then the five brains again, and new trades only for boards with spots more than 15 cm apart |
| 2 | The first layers carry the first board: "216 of 216, predicted" | 6.32 has it already: `r1` with only layers 0-5 changed touches yellow in 29 of 36 attempts, near the middle of the board. So the unchanged later layers turn the signal of the first block into a board. The trades add one fact: the later layers of a trained receiver do not override it. The text of step 1 is the same in each attempt, so 36 of 36 is one decision over 36 starts. The count is 6 brains | True. I checked the record of `r1_drop_l06_23`: yellow 29, no touch 7 | The unchanged brain with only layers 0-5 of the students of rooms 903 and 900, in room 902: 2 tests. Prediction: green and red, near the middle of the board |
| 3 | The four predictions | They are the other direction of two trades that had given the board of the giver 72 of 72 times. Two outcomes were plausible, so the chance of 1 in 6 is not the right comparison | True. The order of the writing is clean (rule, then test), and the risk was low. The right name is "a replication in the other direction" | A prediction with more risk: a later step, or a board that neither routine starts with |
| 4 | A block is specific to its routine | 0 of 36 from a wrong giver is a low bar for the middle and the last block. The last block of a wrong giver fails as the removal does (yellow, the spot lost). The middle block of both wrong givers fails in one way (purple at step 3) that is not the routine of the giver. Trades in one room fail too: `r3` to `r4`, and `r3` to `r1` costs 13 | True. Only the first block shows content of the giver | `r3` without layers 6-17 (1 test), and the pair trades of 6.47 for the rate of failure in one room |
| 5 | The last layers hold the routine and block the note, layer by layer | Layers 20 and 21 were the two worst single layers of 6.34, and then became the rows of 2 and 3 layers. The count of layers is mixed with which layers. Layers 22 and 23 alone do nothing. The second run of 6.39 has 0 with the note with layers 18-23 held still, so there layers 0-17 block the note | True. The trend down is real (two steps of about two widths of the noise). "Layer by layer" and "the same layers" are too strong | `r1` without layers 22-23 and without 18-19, and 20-21 and 19-21 a second time: 4 tests |
| 6 | The place of a part is a choice; the order is not | Each removal gives 0 in the runs of 6.39, so the rule of control 5 does not single out layers 12-17. "The last block that learned holds the precision of the press" fits as well as "holds the spot". The order has no test | True. Already made softer after the audit | The place of the palm (point 1). The order needs a training with layers 0-5 held still |
| 7 | The table of 6.46 | It marked three readings with no rule as "Holds" | True. The table is rewritten above | done |
| 8 | The record of the builds | The brains of the controls have no build command in git | True | Add each recipe and each checksum to the build script. No GPU |
| 9 | Novelty (from the memory of the agent, no search) | The method is close to "layer swapping" and "model stitching" between fine-tuned copies of one model, and to "task vectors". A reviewer will ask what is new | Not checked. A search of the work of other people comes first | A search by one agent; the result goes into section 7 |

**What stands after the review.**

- A wrong block gives 0 of 36 (six of six). This says that a trained routine does not survive a foreign block. It does
  not say what the block holds, except for the first block.
- The first six layers decide the first board, across receivers and rooms (6 brains).
- In two clear cases the receiver gives the place on the board.
- In one student the routine falls and the note comes back as last layers are removed.

**What the paper cannot say yet.** "A part moves between robots" beyond the first board. "The parts have a fixed
order." "The same layers hold the routine and block the note" as a general rule. And that the method is new.

**My read.** Candidate C stays the best candidate, and it is thinner than my messages of today said. The one fact with
content is the first board. A paper on surgery needs a second fact of the same kind: a later step, or the spot, moved
with a block and predicted before the test. The record of the place of the palm is the cheapest step to it.

### 6.49 Two steps from the review, with no GPU: the build record of the control brains, and the place of the palm (2026-12-26, 18:27)

**Point 8 of 6.48: the build record.** `mixes_902.sh` now has the recipe of each brain of 6.38 to 6.46: 62 tags.
`mixes_902.sha256` has 62 checksums. Three of the new brains, built again with the script, have the same bytes as
the files of the tests (`o900low_in_o903`, `r3mid_in_r4`, `still2_drop_l06_11`). `r1low_in_r3`, built today by the
script of the controls, has the checksum that the record had from 2026-12-25. The 31 test brains of today stay on the
disk (93 GB); a deletion waits for the user.

**Point 1 of 6.48: the place of the palm.** The text of a failed touch now has the place of the palm on the board,
in cm to the left and up of the middle: `touched green at -8 +11, 20 cm beside its spot at step 1`. The place comes
first, because a record keeps 40 characters. The judge does not change: the same touch counts and the same touch
fails. `tests/test_routine.py` checks that the place agrees with the miss. With the place a reader can tell the spot
of the room of the test from the spot of the room of the giver, and from the middle of the board. No test has run
with it yet.

### 6.50 Design: which block holds the place on the board (2026-12-26, 18:33; no result yet, and no run before the user says so)

**Why.** After the review (6.48) one fact has content: the first six layers decide the first board. The claim of
surgery needs a second fact of this kind. The cheapest one is the place of the touch on the board. The records of today
give a first idea, read after the result: the touch goes to the spot that the owner of the last block learned. This
design tests it with rules written first, and with the place of the palm in the record (6.49).

**The material.** Two students: `r3` (room 902, first board yellow) and the student of room 900 (first board red).
Each routine has yellow and red. The spots of the two rooms are far apart: yellow (+7, -10) cm in room 902 and
(-9, +4) in room 900, 21.7 cm; red (-10, +1) and (+10, +10), 22.2 cm. A touch counts within 6 cm, so the two spots
do not mix.

**The brains.** Each block (layers 0-5, 6-17, 18-23) comes from one of the two students: 8 brains. Six exist or are a
student (the trade of one block in one direction is the trade of two blocks in the other direction). Two are new:
the student of room 900 with layers 6-17 of `r3`, and with layers 18-23 of `r3`. The groups `embed_tokens`, `state`,
`head`, and `norm` come from the receiver of the build. In two brains they are not from the owner of the last block.
Two more brains repair this: the last block and these four groups from one owner. So 4 new builds and 10 tests.

**The test.** A brain with the first block of `r3` runs alone in room 900, where red is due: its touch of yellow is
a failure, and the record has the place. A brain with the first block of room 900 runs in room 902, where yellow is
due: its touch of red is a failure with a place. 36 attempts, starts 2,000,000. About 10 minutes for each test.

**Three readings, and what each predicts.** "Top": the place is the spot of the owner of layers 18-23. "Middle": of
the owner of layers 6-17. "First": of the owner of layers 0-5.

| First, middle, last block from | Board | Top predicts | Middle predicts | First predicts | Known today |
|---|---|---|---|---|---|
| 902, 902, 902 (`r3`) | yellow | spot of 902 | spot of 902 | spot of 902 | 16 to 20 cm from the spot of 900 (6.42) |
| 902, 900, 902 | yellow | spot of 902 | spot of 900 | spot of 902 | in room 902: right touch of yellow (6.41) |
| 902, 902, 900 | yellow | spot of 900 | spot of 902 | spot of 902 | in room 902: 6 to 17 cm from the spot of 902 |
| 902, 900, 900 | yellow | spot of 900 | spot of 900 | spot of 902 | 23 of 36 within 6 cm of the spot of 900 (6.46) |
| 900, 900, 900 (student of 900) | red | spot of 900 | spot of 900 | spot of 900 | no test in room 902 |
| 900, 902, 900 | red | spot of 900 | spot of 902 | spot of 900 | new brain |
| 900, 900, 902 | red | spot of 902 | spot of 900 | spot of 900 | new brain |
| 900, 902, 902 | red | spot of 902 | spot of 902 | spot of 900 | 35 of 36 within 5 cm of the spot of 902 (6.41) |

**The rule, before the run.**

- A brain "follows" an owner if 24 or more of its 36 attempts have the palm within 6 cm of the spot of that owner
  for the board that it touches.
- A reading holds if at least 3 of the 4 brains that tell it from each other reading follow its owner. For "top"
  against "middle" these are the 4 brains where the two blocks have different owners; for "top" against "first" also.
- If no reading holds, the record says "the place is not held by one block", and it gives the place of each brain:
  the spot of 902, the spot of 900, the middle of the board, or between.
- The two brains with the four small groups from the owner of the last block answer one more question: does the
  place move when these groups change? No rule; the record gives both numbers.
- The first board itself is a check, not a result: each brain must touch the board of its first block in 30 or more
  of 36 attempts, or the brain is out of the count.

**What a result gives.** If "top" holds, the paper has a second named part: the first block says which board, and the
last block says where on it. If no reading holds, candidate C stays with one fact, and the next step is a later step
of the routine. **Limits.** One pair of students, two boards, the first step only.

### 6.51 The go of the user, the deletion, and the rules of seven more tests (2026-12-27, 18:56; no result yet)

**The order.** The user answered the three questions of 6.48 to 6.50 on 2026-12-27: "Let's do the delete and run. Give
me Logan's message and the 5 tasks for his machine." So the test brains go, and the tests of 6.50, of 6.48, and of
6.47 run, in this order. `HELD_OUT.md` has the batch for the second machine.

**The deletion.** 25 of the 31 test brains are deleted (75 GB). Before the deletion each file had the checksum of
`mixes_902.sha256`. Six brains stay, because the next tests use them: `o900low_in_r3`, `o900mid_in_r3`,
`o900top_in_r3`, `r3low_in_o900`, `r1_drop_l19_21`, `r1_drop_l20_21`. The disk has 155 GB free. No record is deleted.

**The start.** The four new brains of 6.50 are built, and `mixes_902.sha256` has their checksums (66 lines). The
first start of the tests stopped after the builds: I changed `mixes_902.sh` while it ran, and the shell read a broken
line. The four builds were complete before the error. Rule from now on: no change of a script that runs. The tests of
6.50 started again at 18:56.

**The rules of seven more tests, before any of them runs.** They answer points 2, 4, and 5 of 6.48. Each test is
room 902, starts 2,000,000, 36 attempts alone and 36 with the note. `mixes_902.sh` has each recipe.

*Test A (point 2): the first block with no trained later layers.* Two brains: the unchanged brain with layers 0-5 and
the four small groups of the student of room 903 (`o903_drop_l06_23`), and the same with the student of room 900
(`o900_drop_l06_23`). This is the form of `r1_drop_l06_23` of 6.32, which touches yellow first in 29 of 36 attempts
and has no touch in 7.

- Prediction: green first for the student of room 903, red first for the student of room 900.
- The prediction holds for a brain if 24 or more of 36 attempts alone touch the predicted board first, and 3 or fewer
  touch another board first.
- The record states the place of the palm against the middle of the board, the spot of room 902, and the spot of the
  room of the giver. The place has no rule here; 6.50 has the rule for the place.

*Test B (point 4): the middle block removed from `r3`.* One brain: `r3_drop_l06_17`. With the middle block of a wrong
giver, `r3` touches yellow and red right and then purple at step 3, in 25 and 16 of 36 attempts (6.41; the count of 6.41 is 17 with one touch of purple at step 5).

- "A foreign middle block acts as a removal" holds if the brain has 3 or fewer routines alone and its most frequent
  end is purple at step 3, in 17 or more of 36 attempts.
- It does not hold if another end is the most frequent one, or if the brain has 8 or more routines.
- If it holds, the 0 of the two wrong givers in the middle block says nothing about the giver.

*Test C (point 5): two last layers of `r1`, at three places.* Two new brains: `r1_drop_l22_23` and `r1_drop_l18_19`.
Two brains a second time: `r1_drop_l20_21` (first test 11 alone, 23 with the note) and `r1_drop_l19_21` (2 and 25).

- A number repeats if the second test is within 5 of the first, alone and with the note.
- "The count of the layers decides" holds if the three places with two layers removed are within 5 of each other in
  routines alone. Layers 20-21 enter with the mean of their two tests.
- "The place of the layers decides" holds if the largest and the smallest of the three differ by 10 or more.
- Between the two the record says "not clear".

**The order of the runs.** The ten tests of 6.50, then tests A, B, and C, then the 14 trades of 6.47: 31 tests of one
room, about 6 hours. One job runs at a time, and each job waits for 22 GB of main memory.

### 6.52 Result of 6.50: by the rule no one block holds the place; read after the result, the last block of `r3` carries it and the last block of the weaker student does not (2026-12-27, 20:46)

Ten tests, records `spot_900_*` and `spot_902_*`, 18:58 to 20:45, no failed job. Each brain passes the check of the
first board: 31 to 36 of 36 attempts alone touch the board of the owner of layers 0-5 (yellow for `r3`, red for the
student of room 900), and the other attempts have no touch. The place is the place of the palm in the record (6.49),
against the true spots: yellow (+6.8, -10.5) cm in room 902 and (-9.3, +4.0) in room 900; red (-9.7, +0.8) and
(+10.4, +10.3).

| First, middle, last block from | Brain | Touches | Within 6 cm of the spot of 902 | of the spot of 900 | of the middle | Median distance to the spot of 902, of 900 (cm) | Place by the rule |
|---|---|---|---|---|---|---|---|
| 902, 902, 902 | `r3` | 36 | 31 | 0 | 0 | 4.9, 18.0 | spot of 902 |
| 902, 900, 902 | `o900mid_in_r3` | 36 | 25 | 0 | 1 | 5.6, 17.1 | spot of 902 |
| 902, 902, 900 | `o900top_in_r3` | 33 | 0 | 2 | 17 | 15.5, 12.5 | between |
| 902, 900, 900 | `r3low_in_o900` | 36 | 0 | 18 | 3 | 19.0, 6.1 | between |
| 900, 900, 900 | student of 900 | 36 | 0 | 18 | 3 | 17.8, 6.0 | between |
| 900, 902, 900 | `r3mid_in_o900` | 36 | 6 | 0 | 32 | 7.7, 15.5 | middle |
| 900, 900, 902 | `r3top_in_o900` | 36 | 29 | 0 | 10 | 2.7, 19.7 | spot of 902 |
| 900, 902, 902 | `o900low_in_r3` | 36 | 35 | 0 | 0 | 2.1, 23.7 | spot of 902 |
| 902, 902, 900 and the four small groups of 900 | `o900toprest_in_r3` | 31 | 0 | 14 | 11 | 17.8, 6.4 | between |
| 900, 900, 902 and the four small groups of 902 | `r3toprest_in_o900` | 33 | 27 | 0 | 7 | 1.9, 21.1 | spot of 902 |

**By the rule of 6.50: no reading holds.** The record says "the place is not held by one block".

| Reading | The 4 brains that tell it from "top" or from "middle" | Brains that follow its owner |
|---|---|---|
| Top, against middle | rows 2, 3, 6, 7 | 2 of 4 (rows 2 and 7) |
| Top, against first | rows 3, 4, 7, 8 | 2 of 4 (rows 7 and 8) |
| Middle, against top | rows 2, 3, 6, 7 | 0 of 4 |
| First, against top | rows 3, 4, 7, 8 | 0 of 4 |

**A fault of the rule, found with the result.** The student of room 900 itself does not pass the limit of 24: alone
in room 902 it has 18 of 36 touches within 6 cm of its own spot (median 6.0 cm). The rule had no reference for a
student in a room that is not its own. So no brain with the last block of this student can "follow" by the rule. I
do not change the rule after the result. The readings below have no rule.

**What the numbers show (read after the result).**

- "Middle" and "first" are out. In no brain does the palm go to the spot of an owner that does not own the last
  block: 0 in five of the six mixed brains (of 33 to 36 touches), and 6 of 36 in the sixth, which touches near the middle of the board.
- The last block of `r3` carries the place. Each brain with layers 18-23 of `r3` puts the palm at the spot of room
  902: 31, 25, 29, and 35 of 36, and 27 of 33 in the brain of row 10. Row 7 is the clear case: the first and the middle block are from the student of
  room 900, so the robot goes to red, and it presses red where `r3` learned it (29 of 36 within 6 cm, median
  2.7 cm; 0 at the spot of room 900). One robot gives the board and another gives the place on it.
- The last block of the student of room 900 does not carry the place alone. With the two other blocks of `r3` the
  palm is near the middle of the board (row 3: 2 of 33 at the spot of 900). The place of 900 comes only with the
  middle block of 900 (row 4: 18 of 36, the level of the student itself), or with the four small groups of 900 (row 9:
  14 of 31, median 6.4 cm). With the middle block of `r3` between its own two blocks, the student of 900 presses the
  middle of the board (row 6: 32 of 36).
- The four small groups: they move the place in one direction (row 3 against row 9: 2 to 14 at the spot of 900) and
  not in the other (row 7 against row 10: 29 of 36 and 27 of 33).
- The two students differ in strength. `r3` has 25 of 36 routines alone in its room, and the student of room 900 has
  11. A cause that fits, with no test: in a strong student the last block holds the place; in a weak student the
  place is spread over the middle block, the last block, and the small groups.

**What it means for candidate C.** The second fact with content exists in one direction: the last block of `r3`
moves the place of the press to a robot that has no other part of `r3`. It is one giver, two boards, and the first
step. It is not a general rule, and the pre-written rule says so. The claim "the first block says which board, the
last block says where" needs the same test with a second strong giver, and a rule with a reference: the count of
each mixed brain against the count of the pure student in the same foreign room.

**A repeat inside this test.** Row 4 is the brain of 6.46, which had 23 of 36 within 6 cm of the spot of room 900.
This run has 18. The run is a second test of one brain, and the place is in whole cm here, so a touch at the limit
can fall on the other side.

**Method of the count.** The text of a failed touch in the record starts with `touched <board> at <left> <up>`, in
whole cm. The count takes the attempts alone that touch the board of the first block, and the distance of this place
to each true spot and to the middle of the board.

### 6.53 Result of tests A, B, and C of 6.51 (2026-12-27, 22:30)

Seven tests, 20:47 to 22:22, room 902, starts 2,000,000, no failed job. Each rule is in 6.51.

**Test A: the first block with no trained later layers. The prediction holds for one of two brains.**

| Brain | First touch alone | Verdict by the rule |
|---|---|---|
| Unchanged brain with layers 0-5 and the small groups of the student of room 903 | green 25, no touch 11, other board 0 | Holds (24 or more, 3 or fewer on another board) |
| The same with the student of room 900 | no touch 36 | Does not hold (red 0) |
| For comparison, the same form with `r1` (6.32) | yellow 29, no touch 7 | |

- The place of the 25 touches of green: 24 within 6 cm of the middle of the board (median 3.2 cm), 0 at the spot of
  room 902, 1 at the spot of room 903. So the first block gives the board and no place.
- The student of room 900 is the weaker student again (11 of 36 alone in its room). Its first block decides the
  first board in a trained receiver (36 of 36 in 6.41; 33 to 36 of 36 in 6.52), and it gives no touch in the unchanged brain.
- Reading with no rule: the first block of a student names the board, and later layers must turn this into a walk
  and a touch. The unchanged later layers do it for two of three students.

**Test B: the middle block removed from `r3`. "A foreign middle block acts as a removal" holds.**

| Brain | Routines alone | Right touches | End at step 3 |
|---|---|---|---|
| `r3` without layers 6-17 | 0 | 72 (2 in each attempt) | purple 21, blue 14, white 1 |
| `r3` with layers 6-17 of the student of room 903 (6.41) | 0 | 2 in 31 attempts | purple 25, blue 6 |
| `r3` with layers 6-17 of the student of room 900 (6.41) | 0 | 2 in 29 attempts | purple 16, blue 7, white 6 |

- The rule: 3 or fewer routines, and purple at step 3 is the most frequent end in 17 or more attempts. It has 21.
- So the 0 of the two wrong givers in the middle block says nothing about the giver. Point 4 of 6.48 stands in full.
- A reading with no rule, which the place in the record gives: with no trained middle block the robot makes steps 1
  and 2, and then it touches a wrong board at the right place. 19 of the 21 touches of purple and each of the 14
  touches of blue are 5 cm or less from the spot of that board; two touches of purple are at 6 and 7 cm. The board
  that is due is white. So the spots stay
  and the order of the routine goes. With the note this brain has 22 of 36 whole routines.

**Test C: two last layers of `r1` at three places. "The place of the layers decides" holds.**

| Layers removed from `r1` | Routines alone | With the note |
|---|---|---|
| none (6.27, 6.36) | 28 | 2 |
| 22-23 | 29 | 1 |
| 20-21 | 11 and 11 | 23 and 25 |
| 18-19 | 24 | 6 |
| 19-21 | 2 and 5 | 25 and 25 |

- Both repeats hold: each second number is within 5 of the first.
- The three places with two layers removed have 29, 11, and 24. The largest and the smallest differ by 18, and the
  rule needs 10. The count of the layers does not decide.
- Layers 20 and 21 are the place: their removal cuts the routine from 28 to 11 and brings the note back. The removal of layers
  22-23 or 18-19 does neither. So the sentence "the routine falls and the note comes back layer by layer" is wrong
  for `r1`. The right sentence: in `r1` two layers, 20 and 21, hold most of the switch between the routine and the
  note. It is one student; layers 20 and 21 were picked after 6.34, and this test is their first test with a rule.

**What the three tests give, with the result of 6.52, as a picture with no rule.** In the strong students the three
blocks have different jobs at the first steps: layers 0-5 name the first board, layers 6-17 hold the order from step
3 on, and layers 18-23 hold where to press. Two facts carry a rule that held: the first board in a trained receiver
(6.41, 6.46; in test A of this section it held for one of two brains) and the removal of the middle block (this
section). The place of the press has one clear direction (6.52). The weaker
student of room 900 does not fit this picture in two tests. The picture needs the students of the held-out rooms.

### 6.54 Result of 6.47: good runs do not share their middle layers as a group; the strong givers work, the weak givers do not (2026-12-28, 09:55)

Fourteen tests, room 902, starts 2,000,000, records `lay_902_<giver>mid_in_<receiver>` and `lay_902_<giver>top_in_r1`.
No job failed. The machine was in suspend from 00:54 to about 08:45 (the system log has the suspend). The test of
`r5mid_in_r2` was running at that moment and ended after the machine woke; the four tests after it ran in the morning.
The simulator runs on its own clock, so a suspend must not change a result. A repeat of this one test on 2026-12-28
confirms it: 0 of 36 alone and 0 with the note in both tests, with 171 and 184 right touches alone. `mixes_902.sha256` has the checksum of each new brain (85 lines).

**The middle layers (6-17), whole routines alone of 36.** A row is the giver, a column is the receiver. The number
in brackets is the run with its own middle layers.

| Giver \ receiver | `r1` | `r2` | `r3` | `r5` |
|---|---|---|---|---|
| `r1` | (28) | 11 | 19 | 25 |
| `r2` | 4 | (15) | 0 | 6 |
| `r3` | 21 | 0 | (25) | 8 |
| `r5` | 6 | 0 | 1 | (13) |

**By the rule of 6.47.** A trade works at 8 or more and at least half of the weaker parent (13 for the pair `r1` and
`r3`). It fails at 3 or fewer.

- Works: 5 of 12 (`r1` to `r3`, `r3` to `r1`, `r1` to `r2`, `r1` to `r5`, `r3` to `r5`; the last one is at its limit
  of 8).
- Fails: 4 of 12 (`r3` to `r2`, `r2` to `r3`, `r5` to `r2`, `r5` to `r3`). Between: 3 (`r2` to `r1`, `r2` to `r5`,
  `r5` to `r1`).
- "Good runs share their middle layers" needs 9 of 12 and does not hold at 6 or fewer. **It does not hold.**

**The table, with no rule (giver, receiver, or pair).**

- The giver decides most. The two strong runs as givers work in 5 of 6 trades: `r1` (28 alone) in 3 of 3, `r3`
  (25) in 2 of 3. The two weak runs as givers work in 0 of 6: `r2` (15) and `r5` (13).
- The middle layers of `r1` lift a weak receiver: `r5` goes from 13 to 25. 6.43 has the same for the bad run `r4`
  (3 to 14, 16, 13). In `r2` they give 11, near its own 15.
- The middle layers of a weak run lower a strong receiver far: `r1` falls from 28 to 4 and 6 (between the two limits
  of the rule), `r3` from 25 to 0 and 1 (a fail). Of the 6 trades with a weak giver, 3 fail and 3 are between.
- `r2` is a bad receiver: 11, 0, and 0.
- So the 0 of `r3` in `r4` (6.43) fits a pattern of the receiver or of the pair, and `r1` is the one giver that
  works in each of four receivers.

**The last layers (18-23) into `r1`.** Each of the three trades works.

| Last block of | Routines alone | With the note |
|---|---|---|
| `r1` (its own) | 28 | 2 |
| `r3` | 26 | 22 |
| `r2` | 28 | 5 |
| `r5` | 27 | 15 |
| For comparison: `r3` with the last block of `r1` (6.38) | 23 | 7 |

- The last block of each run of room 902 works in `r1`, also the last block of the weak runs. With 6.38 this is 4
  of 4 trades of the last block inside one room. The last block of another room gives 0 (6.41).
- This fits the reading of 6.52 and 6.53: the last block holds where to press, and each run of one room learns the
  same spots. It is a reading with no rule.
- With the last block of `r3`, `r1` keeps the routine (26) and reads the note again (22 of 36, against 2). No rule
  was written for the note here. It is one test, and it needs a repeat before it is a result.

**What it means for candidate C.** The middle block is not a common part of good runs: it moves from a strong run
and not from a weak one. The last block is a common part inside one room. A sentence that the numbers carry: "inside
one room the last block is the same part in each run; the middle block is a part of its run, and the middle block of
a strong run repairs a weak run". Limits: one room, one test for each brain with a noise of about 4 to 5 of 36, and two
strong and two weak runs.

### 6.55 Review of 6.52 to 6.54 by two agents, and what stands after it (2026-12-28, 10:03)

One agent checked about 240 numbers against the records: about 230 are right, and 12 lines were wrong or loose. Each is
corrected in place; no verdict changes. One agent had the order to refute. I checked each of its points against the
records. I accept the five points below.

| # | Statement under attack | Objection | My check of the records | State |
|---|---|---|---|---|
| 1 | With no trained middle block the robot keeps the spots and loses the order (6.53, test B) | The spot of purple is 3 cm from the spot of red in board coordinates, so a touch of purple "at its spot" is also a touch at the place of the press of step 2. And `r1` does not do it: without layers 6-17 it stops after step 1 and misses the spot | True. Each of the 21 touches of purple is within 6 cm of the place of the red spot. Only the 14 touches of blue are clean. `r1_drop_l06_17` (6.32): 34 of 36 attempts have 1 right touch; then white, 5 to 12 cm beside its spot, in 23, and no touch in 7 | Falls as a general sentence. For `r3`: the first two steps stay, and 14 of 36 attempts press another board at its own spot |
| 2 | The picture: layers 0-5 the first board, layers 6-17 the order, layers 18-23 the place | It rests on `r3`. `r1` breaks the middle part (point 1). The student of room 900 breaks two parts. With the last layers held still, layers 12-17 hold the spot (6.45). Each strong student is of room 902, so "strong" and "room 902" cannot be told apart | True | Falls as a sentence for "strong students". It is a description of `r3` |
| 3 | In `r1`, layers 20 and 21 hold the switch between the routine and the note (6.53, test C) | The fall of the routine is mostly a miss of yellow at step 1 by 6 to 8 cm, at the limit of 6 cm. The note has the board and the move to the spot, so it corrects a press that is 1 to 2 cm off. The single layers 18, 19, 22, 23 gave 28 to 29 before (6.34), so the outcome of test C was known | True. Second test of layers 20-21: 10 of the 25 failures are yellow at step 1, 6 to 8 cm beside the spot. Layers 19-21: 16 of 31. Single layers (6.34): 28, 28, 21, 21, 29, 29 | Made smaller: without layers 20 and 21 the press of `r1` is 1 to 2 cm less exact, and the note repairs it. "Switch" is too strong |
| 4 | Strong runs work as givers of the middle block; the last block is a common part inside one room (6.54) | "Strong givers" is one giver: `r1` works in each receiver; `r3` gives 21, 0, 8, and 0 in `r4`. Whole routines are a cliff: the right touches of "works" and "between" trades are close (9.3 against 9.8 of 12 in `r5`). For the last block only `r1` was a new receiver, and `r1top_in_r4` and `r1top_in_r0` give 0 | True. I left the two older trades into the failed runs `r0` and `r4` out of "4 of 4" (0 and 0 of 36, 6.38). The fair part of the objection: a strong giver into a weak receiver has 11 whole routines in the mean, a weak giver into a strong receiver 2.75, so the giver matters | Made smaller: `r1` is the one giver whose middle block works in each receiver. The last block trades between runs that hold the routine (4 of 4); it does not repair a failed run (0 of 2) |
| 5 | The last block of `r3` carries the place to a robot with no other part of `r3` (6.52, row 7) | The room is not the cause: `r3` in room 900 presses at its spot of room 902, and a block trained in the test room does not give the place (row 3). What stays: one brain, one board, one test, read after the rule gave "no reading holds"; the other direction does not work | True | Stands as one case. It needs a repeat and the same brain in room 900 |

**What stands after this review.**

- Layers 0-5 of a trained student set the first board in a trained receiver, across rooms (6 brains, rule written
  first; 6.41, 6.46).
- A middle or a last block from a student of another room gives 0 of 36 (6.41). For the middle block this is the
  effect of a removal (6.53, test B, rule written first).
- In one brain the last block of `r3` puts the press at the spot of `r3` on a board that the other blocks chose
  (6.52, row 7). One case.
- Inside room 902 the trade of the middle block depends on the giver, and `r1` is the one giver that works in each
  receiver. Its middle block lifts two weak runs (`r4` 3 to 14; `r5` 13 to 25).

**What the record must not say.** "The middle block holds the order." "Layers 20 and 21 are a switch." "The blocks
have fixed jobs in strong students." "The last block is the same part in each run." Each breaks on a record of `r1`
or of the student of room 900.

**My read.** The batch gives one more case with content (row 7) and one robust effect (the middle block of `r1`
repairs weak runs). It does not give a map of the parts. The two students that the tests know best, `r1` and `r3`,
store the routine in different ways. A claim of the form "block X holds Y" is then a claim about one run, and the
paper needs either many students (the held-out rooms) or a claim that does not need a fixed map: "a part moves
between two robots, and what moves can be predicted from the giver".

**Tests that answer the open points, with no training.** (1) Row 7 again, and the same brain in room 900: 2 tests.
(2) The removal of the middle block from `r2` and `r5`, and from `r1` again with the place of the palm: 3 tests.
(3) The last block of `r3`, `r2`, and `r5` into each other good run, with a rule for the routine and for the note:
9 tests. (4) The test of the two last layers on `r3`: 3 tests. (5) Free: the records of test C again with a limit
of 8 cm at step 1.

### 6.56 The trades again with a softer measure, a mark of the giver, and the rules of seven more tests (2026-12-28, 10:12; no new run)

**Why.** The review (6.55, point 4) says that whole routines are a cliff. This section reads the same records with
two more numbers: the mean of right touches of 12, and the most frequent end of an attempt. No test ran for it.

| Middle block of (giver) | In (receiver) | Whole routines of 36 | Right touches of 12, mean | Most frequent end (step, board touched, attempts) |
|---|---|---|---|---|
| `r1` | `r2` | 11 | 8.7 | step 10, no touch, 18 |
| `r1` | `r3` | 19 | 8.1 | step 5, blue, 8 |
| `r1` | `r5` | 25 | 9.8 | step 6, blue, 3 |
| `r1` | `r4` (6.43) | 14 | 8.0 | step 10, no touch, 6 |
| `r3` | `r1` | 21 | 8.6 | step 7, red, 2 |
| `r3` | `r2` | 0 | 5.6 | step 7, yellow, 21 |
| `r3` | `r5` | 8 | 9.3 | step 11, purple, 18 |
| `r3` | `r4` (6.43) | 0 | 5.3 | step 7, yellow, 28 |
| `r2` | `r1` | 4 | 5.7 | step 6, purple, 13 |
| `r2` | `r3` | 0 | 4.9 | step 6, yellow, 34 |
| `r2` | `r5` | 6 | 7.6 | after 12 right touches, blue, 6 |
| `r5` | `r1` | 6 | 4.0 | step 3, blue, 12 |
| `r5` | `r2` | 0 | 4.8 | step 8, blue, 7 |
| `r5` | `r3` | 1 | 2.8 | step 3, blue, 26 |

The four runs with their own middle block, on starts 3,000,000: 10.5 (`r1`), 8.4 (`r2`), 9.4 (`r3`), 8.6 (`r5`) right
touches, and each has its most frequent end at step 6 on blue (4, 8, 4, and 11 attempts).

**What the softer measure shows (read after the result).**

- The giver effect stays. The middle block of `r1` gives 8.0 to 9.8 right touches in four receivers. The middle
  block of `r3` gives 8.6 and 9.3 in two receivers and 5.3 and 5.6 in two. The middle blocks of `r2` and `r5` give
  2.8 to 5.7 in a strong receiver.
- The limit of the rule cuts close cells apart: `r3` in `r5` has 8 whole routines and 9.3 right touches, and `r1` in
  `r2` has 11 and 8.7.
- **A mark of the giver.** Where a trade breaks goes with the giver in three of four givers. The middle block of
  `r3` breaks at step 7 with a touch of yellow in two receivers (21 and 28 of 36; red is due). The middle block of
  `r5` breaks at step 3 with a touch of blue in two receivers (12 and 26; white is due). The middle block of `r2`
  breaks at step 6 in two receivers (13 and 34), with different boards. The middle block of `r1` has no common place
  of failure. This is a pattern in 6 of the 10 trades of these three givers, read after the result.

**Seven tests with rules, before any of them runs. None runs before the user says so.** Each is 36 attempts alone
and 36 with the note, starts 2,000,000. `mixes_902.sh` has each recipe.

*T1 and T2: the one case of 6.52 (row 7), `r3top_in_o900`.* T1 is the same test again, in room 902. T2 is the same
brain in room 900, where red is due at step 1 and the spot of room 900 is 22 cm from the spot of room 902.

- T1 repeats if 24 or more of 36 touches of red are within 6 cm of the red spot of room 902 (first test: 29).
- T2: "the place goes with the last block of `r3` in the other room too" holds if 24 or more of 36 attempts end at
  step 1 with a touch of red within 6 cm of the red spot of room 902. It fails if 12 or fewer do. A right touch at
  step 1 is a touch at the spot of room 900; the record gives their count.

*T3: the middle block removed from `r2`, from `r5`, and from `r1` again with the place of the palm* (`r2_drop_l06_17`,
`r5_drop_l06_17`, `r1_drop_l06_17`). Known: `r3` 36 of 36 attempts with 1 or more right touches and 0 whole routines;
`r1` 34 and 0.

- "Without its middle block a run still makes step 1 and does not finish" holds for a run if 30 or more of 36
  attempts have 1 or more right touches, and 3 or fewer are whole. The sentence holds in general at 4 of 4 runs
  (`r3` counts with its result). It fails at 2 or fewer.

*T4: the mark of the giver, as a prediction.* Two new trades into the bad run `r4`: `r2mid_in_r4` and `r5mid_in_r4`.
`r4` had the middle block of `r3` before, with the end at step 7 on yellow in 28 attempts.

- Prediction: with the middle block of `r2` the most frequent end is at step 6. With the middle block of `r5` it is
  at step 3 with a touch of blue.
- A prediction holds if the most frequent end is the predicted one, in 12 or more of 36 attempts.
- "The giver predicts where a trade of the middle block breaks" holds if both hold. It fails if neither holds.
- A limit, stated first: step 6 is also the most frequent end of each run with its own middle block. So the
  prediction for `r2` has less risk than the prediction for `r5`.

### 6.57 Design: six more robots of room 902 and the repair test (2026-12-28, 23:37; no result yet)

**The order of the user (2026-12-28, about 23:35).** "Yes, can we do tonight's run then the robots in room 902 then
logan?" The seven tests of 6.56 run first. Then six runs of the frozen recipe train on this machine. Then the
held-out batch goes to Logan.

**The question.** The claim that leads is: a part of a good run repairs a weak run with no training. The record has
one giver that works. The middle block (layers 6-17) of `r1` lifts `r4` from 3 to 14, 16, and 13 of 36, and `r5`
from 13 to 25. It does not lift `r0` (0 to 0). The middle block of `r3` gives 0 in `r4` and 8 in `r5`. One giver and
three receivers are no method. The test needs more good runs and more weak runs.

**The runs.** `frozen_902_r6` to `frozen_902_r11`: the command of `r1` to `r5` (6.20) with `--repeat 6` to
`--repeat 11`, `--no-start`, and `--save`. One run after the other, about 57 minutes each. Nothing in the recipe
changes. Each run waits for 22 GB of main memory, and a guard stops the run under 9 GB.

**The classes, before the runs.** The number is whole routines alone of 36 in the end test of the run (starts
2,000,000).

- A good run has 18 or more (the number of rule 6.5).
- A weak run has 14 or fewer.
- A run with 15 to 17 is a receiver in no test and a giver in no test.

**The trades.** Each brain is a receiver with layers 6-17 of a giver (`mix.py`), then `elsewhere.py`, room 902,
starts 2,000,000, 36 attempts alone and 36 with the note. The givers are `r1`, `r3`, and each new good run. The
receivers are `r4`, `r5`, and each new weak run. Each pair of a giver and a receiver gets one test. Four pairs have
a result. The tests with `r1` as the giver run first.

**The rules, before the runs.**

- A repair is a mixed brain with 8 or more whole routines above its receiver alone. The noise of a test is about 4 to
  5 of 36.
- "The middle block of `r1` repairs a weak run" holds if `r1` repairs two thirds or more of the new weak runs. It
  does not hold below this share. The test needs 2 or more new weak runs.
- A good run is a giver if it repairs two thirds or more of its receivers. `r3` is no giver (0 of 2), and the new
  receivers do not change this unless `r3` repairs each of them.
- "A good run repairs a weak run" as a method holds if half or more of the good runs are givers, with 4 or more good
  runs in the count. It does not hold if `r1` is the only giver.
- A reading with no rule: which property of a giver goes with a repair. The candidates are the number alone, the
  step where its trades break (6.56), and the result of the run without its middle block (test T3 of 6.56).

**Limits.** One room and one base brain. One test for each pair. The classes come from one end test of 36 attempts,
so a run near 14 or 18 can be in the wrong class. `r0` is a third weak run of the old set with a result of `r1`
only (0); the page counts it with the receivers of `r1`. If fewer than 2 new runs are weak or no new run is good,
the page states this and the claim stays open.

**The disk.** Six students are 18 GB. Each mixed brain is 3 GB, and the floor is 40 GB. The trades after the first
five need the deletion of older test brains.

**The deletion (2026-12-28, 23:50).** The user says "Yes." to the deletion of the 29 older test brains. 28 files
match their line of `mixes_902.sha256` and are deleted (84 GB): each brain of 6.50 to 6.54 but `r3top_in_o900`.
This brain stays until its two tests of 6.56 end. The five new brains of the tests of 6.56 stay. The disk has
155 GB free. Each deleted brain has its recipe in `mixes_902.sh`.

### 6.58 Result of the seven tests of 6.56 (2026-12-29, 01:32)

The tests ran from 23:35 to 01:29 with no failed job. Each is 36 attempts alone and 36 with the note, starts
2,000,000. The rules are in 6.56, written before the run. A step number is the number of right touches plus one.

**T1: the case of 6.52 repeats.** `r3top_in_o900` in room 902 touches red first in 35 of 36 attempts. 28 touches are
within 6 cm of the red spot of room 902 (first test: 29; the rule needs 24). The median distance is 3.7 cm.

**T2: the place does not go with the last block into the other room. The rule fails.** In room 900 the same brain
touches red at step 1 in 36 of 36 attempts, and red is the right board there. 0 touches are within 6 cm of the red
spot of room 902, and 0 are within 6 cm of the red spot of room 900 (the rule fails at 12 or fewer). The touches lie
near 3 cm to the right and 7 cm below the middle: 15 cm from the spot of room 902 and 18 cm from the spot of room
900. With the note the brain makes 17 of 36 whole routines in room 900.

*What T1 and T2 say together.* The last block of `r3` moves the press away from the spot that the other blocks
learned, in each room. It gives the spot of room 902 only in room 902. So this block holds no fixed place for red.
The place comes from the block and from the scene. The red board has another height in room 900 (high; middle in
room 902); this is a candidate with no test. Sentence (3) of 6.55 is now: "in room 902 the last block of `r3` gives
the place of `r3`, two tests; in room 900 it gives a third place".

**T3: without its middle block a run still makes step 1 and does not finish. The rule holds, 4 of 4 runs.**

| Run without layers 6-17 | Attempts with 1 or more right touches | Whole | Right touches | Most frequent end | With the note |
|---|---|---|---|---|---|
| `r3` (6.53) | 36 | 0 | 72 | step 3: purple 21, blue 14 | |
| `r1` (first test) | 34 | 0 | 34 | step 2: white 23, no touch 7 | |
| `r1` (this test) | 34 | 0 | 34 | step 2: white 24, no touch 9 | 18 whole |
| `r2` | 35 | 0 | 116 | step 5: white 25 | 5 whole |
| `r5` | 35 | 0 | 148 | step 6: yellow 22 | 18 whole |

The runs differ in the number of steps that the other blocks make alone: `r1` 1, `r3` 2, `r2` 4 in most attempts,
`r5` 5 in most attempts. The two weak runs make more steps without their middle block than the two strong runs. One
reading, after the result: a strong run puts more of the order into its middle block. The repeat of `r1` gives the
same result.

**T4: the giver does not predict where a trade breaks. The rule fails (neither prediction holds).**

- `r2mid_in_r4`: 1 whole routine alone, 272 right touches. The most frequent end is step 7 with a touch of purple
  (16 attempts). The prediction was step 6. In 11 attempts the brain makes each of the 12 touches; in 10 of them it
  then makes a thirteenth touch (white).
- `r5mid_in_r4`: 2 whole routines alone, 198 right touches. The most frequent end is step 3 with a touch of white (6
  attempts); no end has 12. The prediction was step 3 with a touch of blue.

So "a mark of the giver" of 6.56 was a reading after the result, and it does not hold as a prediction. The page
makes no claim from it.

**For the repair test of 6.57.** The middle block of `r2` and of `r5` does not repair `r4` (1 and 2 whole; `r4`
alone has 3). `r1` stays the one giver with a repair. `r2mid_in_r4` knows the routine in 11 attempts and does not
stop, so "whole routines" hides a part of what this trade moves.

**Notes.** `r3top_in_o900` and `r1_drop_l06_17` were built again from their recipes; each file has the checksum of
its first build. `r3top_in_o900` is deleted after its two tests (the user's word of 6.57). The green spots of rooms
900 and 903 are 0.04 cm apart by chance of the draws; a test that moves green between these two rooms cannot tell
the two spots apart.

### 6.59 The six new robots of room 902, their classes, and the list of the trades (2026-12-29, 08:54; the trades run)

The runs of 6.57 trained from 01:30 to 08:53 with no failed job, 65 to 92 minutes each. Each student is saved.

| Run | Whole alone (of 36) | Whole with the note | Check with speech | Class by the rule of 6.57 |
|---|---|---|---|---|
| `r6` | 16 | 8 | 33 | between, no part in the test |
| `r7` | 25 | 0 | 30 | good, a giver |
| `r8` | 9 | 6 | 29 | weak, a receiver |
| `r9` | 14 | 4 | 28 | weak, a receiver |
| `r10` | 27 | 9 | 33 | good, a giver |
| `r11` | 23 | 1 | 33 | good, a giver |

**The twelve runs of the recipe in room 902.** Whole routines alone: 0, 28, 15, 25, 3, 13, 16, 25, 9, 14, 27, 23
(`r0` to `r11`). The mean is 16.5 of 36. Five runs are good (18 or more), five are weak (14 or fewer), two are
between. The number of rule 6.5 (18 or more) comes in 5 of 12 runs, so the recipe gives no signal by that rule as
one run; a method that turns a weak run into a good run with no training has a use here.

**The trades, by the design of 6.57.** The givers are `r1`, `r3`, `r7`, `r10`, `r11`. The receivers are `r4`, `r5`,
`r8`, `r9`. 20 pairs; 4 have a result (`r1` to `r4`: 14, 16, 13; `r1` to `r5`: 25; `r3` to `r4`: 0; `r3` to `r5`:
8). The 16 new tests run in this order: `r1` to `r8` and `r9`; `r7`, `r10`, and `r11`, each to `r8`, `r9`, `r4`,
`r5`; `r3` to `r8` and `r9`. A repair is 8 or more above the receiver alone: 11 for `r4`, 21 for `r5`, 17 for `r8`,
22 for `r9`. `mixes_902.sh` has the recipe of each brain. The chain started at 08:54.

### 6.60 Result of the repair test: the middle block of a good run does not repair a weak run (2026-12-29, 14:34)

The 16 trades of 6.59 ran from 08:54 to 14:32 with no failed job. Each brain is a receiver with layers 6 to 17 of a
giver; no brain trained. One test of 36 attempts alone and 36 with the note for each brain, starts 2,000,000. The
rules are those of 6.57, written before the runs.

Whole routines alone of 36. The number in brackets is the receiver alone. A repair is 8 or more above it.

| Giver (alone) | to `r8` (9), needs 17 | to `r9` (14), needs 22 | to `r4` (3), needs 11 | to `r5` (13), needs 21 | Repairs |
|---|---|---|---|---|---|
| `r1` (28) | 9 | 17 | 14, 16, 13 (6.38, 6.43) | 25 (6.54) | 2 of 4 |
| `r7` (25) | 15 | 6 | 15 | 16 | 1 of 4 |
| `r10` (27) | 0 | 0 | 0 | 24 | 1 of 4 |
| `r11` (23) | 2 | 0 | 0 | 8 | 0 of 4 |
| `r3` (25) | 2 | 1 | 0 (6.43) | 8 (6.54) | 0 of 4 |

The same 16 new brains with the note: `r1` 9 and 3; `r7` 10, 2, 15, 12; `r10` 23, 5, 14, 20; `r11` 12, 10, 11, 13;
`r3` 17 and 7 (the order of the columns above).

**The rules.**

1. "The middle block of `r1` repairs a weak run" needs two thirds of the new weak runs. It has 0 of 2 (`r8` stays
   at 9, `r9` goes from 14 to 17). The sentence does not hold. `r1` repairs 2 of its 4 receivers.
2. A good run is a giver if it repairs two thirds of its receivers. No run of the five is a giver.
3. The method "a good run repairs a weak run" needs half of the good runs as givers. It has 0 of 5. The method does
   not hold.

So the repair of 6.38 is a property of the pair `r1` and `r4` (and `r1` and `r5`), not of a good run.

**What the table shows beside the rules (a reading after the result, no claim).**

- 4 of 20 trades repair. 9 of 20 end at 0 to 2 whole routines. Over the 20 trades the mean change is -1.7 whole
  routines, so a trade of the middle block does not help on average.
- No giver repairs `r8` or `r9`. Two givers of five repair `r4`, and two repair `r5`.
- The rate of the giver alone does not order the result: `r10` has the best rate of the five (27) and gives 0 in
  three receivers.
- `r10` in `r8` and in `r4` makes almost no touch alone (32 and 36 of 36 attempts end with no touch) and finishes 23
  and 14 routines with the note. One test each; the cause is not known.

**What stands of the block work in room 902 after this test.** The first board moves with the first block (6
brains, 6.41, 6.46). A run without its middle block makes step 1 and finishes no routine (4 runs, 6.58). The last
block of `r3` gives the place of `r3` in room 902 only (6.58). Two runs of one recipe do not share their middle
layers: 5 of 12 trades work in 6.54, and 4 of 20 repair here. The recipe gives a good run in 5 of 12 runs (6.59),
and no step without training repairs a weak run.

**The files.** The records are `lay_902_<tag>_try1.jsonl`. `mixes_902.sh` rebuilds each brain, and
`mixes_902.sha256` has the checksum of each of the 16 brains.

**The next step.** No new run starts on this machine (the word of Munish, 2026-12-29). The batch of `HELD_OUT.md`
runs on the machine of Logan. Its part 0 decides the headline of the paper, and its parts 1 to 3 decide what the
weight part can say in rooms that the design did not see.

### 6.61 The trade brains of the repair test are deleted and can be built again (2026-12-29, 21:12)

**The order.** The user said on 2026-12-29: "Yes delete those 72GB rebuildable files."

**The deletion.** 21 brains are deleted (60 GB): the 18 middle-block trade brains of 6.57 to 6.60 and the 3 brains
without the middle block (`r1_drop_l06_17`, `r2_drop_l06_17`, `r5_drop_l06_17`). Before the deletion each file
matched its line of `mixes_902.sha256`. Each deleted brain has its recipe in `mixes_902.sh`. The 12 students of
room 902 stay, so each brain can be built again. No record is deleted. The archive for the second machine and its
four upload parts are deleted too (13 GB); the second machine has its copy. The disk has 216 GB free.

### 6.62 The first six layers carry the first board in the held-out rooms (2027-01-01, 09:36)

`HELD_OUT.md` 7.4 has the result and its limits. Five students of held-out rooms each get layers 0 to 5 of the
student of another room. Alone, 179 of 180 first presses are on the first board of the giver (36, 36, 36, 35, and
36 of 36), and each own student presses its own first board in 36 of 36. The rule of `HELD_OUT.md` section 5 holds
in 5 of 5 trades. This agrees with the design rooms (6.55). With the note in the input each receiver presses its
own first board in 36 of 36. No receiver finishes a whole routine alone after the trade.

`HELD_OUT.md` 7.3 has the first student of each room: 3, 12, 0, 13, and 22 of 36 alone (rooms 910, 911, 912, 915,
914). Room 913 is out after its rehearsal, and reserve room 915 takes its place. These numbers are no result of
part 3.

### 6.63 The recipe beats plain training in each held-out room, with no clear yes in four of five (2027-01-02, 12:44)

`HELD_OUT.md` 7.5 has the result and its limits. Five held-out rooms, three runs of each method. On the starts
2,000,000 the recipe has 3, 12, 1 (room 910), 12, 13, 17 (911), 0, 15, 0 (912), 13, 15, 10 (915), and 22, 22, 24
(914) of 36 alone. Plain training has 6 or fewer in each of its 15 runs. The kept run of the recipe is 9 to 24
above the kept run of plain training on the starts 3,000,000, so the rule "faster than plain training" holds in 5
of 5 rooms. The clear yes of rule 6.5 (18 or more in each of three runs) holds in room 914 only. The recipe is
uneven from run to run, as in room 902 (6.60), and the kept run is under half in four rooms.

## 7. Work of other people

Three surveys by agents on 2026-12-22. The agents read the abstract pages and some full texts. A small model made the extracts,
so each number needs a check against the paper before the paper of this project cites it. The two closest papers had a second
read of their full text.

### 7.1 The closest work

- **A closed-form change of weights from an instruction** ("Distilling Instructions into Weights", arXiv
  [2611.11894](https://arxiv.org/abs/2611.11894), 9 Nov 2026). The model is the policy pi-0.5. The change is in the output matrices
  of the MLPs of the vision-language part, layers 0 to 16, with 72 keys for each layer. A key is the mean input of the matrix
  under the original instruction. A value is the difference of the layer under a better instruction. The solution is a ridge
  regression with no covariance of other keys. The task has two steps. Success goes from 27 to 106 of 128 seeds, and the change
  is as good as the better instruction in the prompt (50 against 57 of 64). The better instruction is written by hand. The paper
  has no comparison with training.
- **A memory distilled into an adapter, with no gain** ("Externalise the Memory", arXiv
  [2610.30478](https://arxiv.org/abs/2610.30478), 21 Oct 2026, version 1, one author, pre-registered). The numbers below are
  checked against the full text on 2026-12-25. The task is a reach task of one arm in Isaac Lab. A large model (Gemma-4-31B-it)
  gives a target, and an open-loop servo moves the arm. The teacher retrieves lessons and pictures from its own past attempts.
  Each arm has 100 episodes. The numbers are success rates.
  - The teacher with the memory has 49.3%. The teacher with no memory has 22%.
  - A rank-16 adapter distilled from the teacher with the memory has 26%. An adapter with action goals only has 25%. This
    difference is the "+1 point" (z = 0.16). It compares two adapters. It is not a gain over the base model.
  - One adapter with retrieval added goes from 15% to 49%. This is the "+34 points" (z = 5.15). The authors mark it as
    exploratory. The pre-registered contrast is retrieval against the distilled adapter: 49% against 26%, +23 points.
  - With the memory attached, each set of weights has 48% to 55%. With no memory, each has 15% to 26%.
  - On a second, harder task the retrieval gain is +6 points and is not significant.
  - The authors withdraw the claim about memory in weights as underpowered, not as refuted. They say that distillation moves
    the part of the memory that is the same for each case and not the part that depends on the case.
  - The paper has no closed-loop control and no real robot. It names closed-loop control as later work.
  - The memory reaches the student through the training goals (the text of the lesson), not through a teacher that reads the
    memory on the states of the student. The paper does not use the term "context distillation".

  What this means for the comparison with this work: their distilled student has 26% where their teacher has 49% (about half),
  and it gains 4 points on the teacher with no memory. Here the student alone has 47% in the mean run where the note gives 67%
  to 75%, and the unchanged brain with no note has 0%. The contrast holds, but it is smaller than "+1 against +34" says. The
  tasks, the size of the change (rank 16 against all weights), and the training goals differ, so the two are not one experiment.
  An earlier version of this paragraph named 547 past episodes; the check did not cover that number, so it is removed.
- **Spoken corrections that become weights** ("Yell At Your Robot", arXiv [2403.12910](https://arxiv.org/abs/2403.12910); OLAF, arXiv
  [2310.17555](https://arxiv.org/abs/2310.17555)). The corrections become training data for the high part of the policy, in rounds
  after the task. DROC (arXiv [2311.10678](https://arxiv.org/abs/2311.10678)) keeps corrections as a text memory and changes no weight.

### 7.2 Methods that this work compares

| Method | Idea | Source |
|---|---|---|
| ROME, MEMIT | A key and a value for one fact, written into the output matrix of an MLP with a covariance of other keys | [2202.05262](https://arxiv.org/abs/2202.05262), [2210.07229](https://arxiv.org/abs/2210.07229) |
| AlphaEdit | The same change, projected into the null space of the keys that must stay | [2410.02355](https://arxiv.org/abs/2410.02355) |
| Context distillation, prompt baking | The model with the context teaches the model with no context. An adapter learns in minutes | [2209.15189](https://arxiv.org/abs/2209.15189), [2409.13697](https://arxiv.org/abs/2409.13697) |
| Deep context distillation | The student matches the hidden states of the teacher, not only its outputs | [2503.08727](https://arxiv.org/abs/2503.08727) |
| On-policy context distillation | The student acts with no context and the teacher with the context labels the states that the student visits | [2602.12275](https://arxiv.org/abs/2602.12275), [2601.19897](https://arxiv.org/abs/2601.19897) |
| Text or document to adapter | A second network writes an adapter from a text in under a second. Its training takes days | [2506.06105](https://arxiv.org/abs/2506.06105), [2602.15902](https://arxiv.org/abs/2602.15902) |

### 7.3 Facts that change the design

- Localization does not name the best layer to change. In the editing of facts, the choice of the layer explains 94.7% of the
  success and the tracing adds 0.1 points (arXiv [2301.04213](https://arxiv.org/abs/2301.04213)). So rung B tests each layer in the
  closed loop and does not trust rung A alone.
- Adapters on the MLP matrices learn better than adapters on the attention matrices at equal size, and the best learning rate
  of an adapter is about 10 times the rate of full training
  ([LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)). The first lessons trained all text layers at one low rate.
- A routine of 12 steps is a few hundred bits. The room in the weights is not the limit.
- Forgetting follows the distance between the outputs of the changed and the first policy
  (arXiv [2509.04259](https://arxiv.org/abs/2509.04259)). A term that holds the outputs on old inputs costs one more forward pass.
- A vendor page reports a 30-minute adapter training from 5 demonstrations on one RTX 5090 with 95% success
  ([GR00T 2](https://research.nvidia.com/labs/gear/gr00t-2/), not checked by others). A reader can hold this against the failure of
  the training in the first lessons. Rung C must show a training comparison that is as strong as this project can make it.

### 7.4 What is new if the ladder works, and what is not

Not new: a closed-form change of MLP matrices for an instruction (2611.11894); corrections trained into weights; sleep and
rehearsal; a teacher with a context for a student with none.

Open, as far as the surveys found: no paper moves a memory of 10 or more steps from one spoken lesson into the weights of a
policy. No paper compares, on the same lesson, the memory in the input with three ways into the weights (closed-form change,
distillation, on-policy distillation) and reports cost and what the policy keeps. No paper uses many keys for each step of a
routine with a covariance of other keys in a policy. The claim needs care: all of this is simulation, one model, and one kind
of task.

### 7.5 The swing between checkpoints: what other work reports, and the usual repairs (survey of 2026-12-24)

One agent, reading only. "Full" means that the agent read the full text or the part with the number; "abstract" means the
abstract only. Each number needs a check against the paper before the paper of this project cites it.

**The swing is known in imitation learning, and the loss does not show it.**

- robomimic ([2108.03298](https://arxiv.org/abs/2108.03298), 2021, full): the success rate "can vary drastically" from one epoch
  to the next. The checkpoint with the lowest validation loss has 2.7% where the best checkpoint has 80.7% (Square), and
  0.7% against 64.0% (Transport).
- Diffusion Policy ([2303.04137](https://arxiv.org/abs/2303.04137), 2023, full): the tables give the best checkpoint and the mean
  of the last 10. For LSTM-GMM on Transport they are 0.88 and 0.62.
- "Butterfly Effects of SGD Noise" ([2310.11428](https://arxiv.org/abs/2310.11428), 2023, full): the reward of a rollout swings
  between near checkpoints while the cloning loss stays smooth. More fresh data does not remove it.
- "Does Validation Loss Predict Real-Robot Success?" ([2611.00283](https://arxiv.org/abs/2611.00283), 2026, full): 82 checkpoints
  and 930 robot rollouts. The error on held-out actions does not predict the success among seeds on the same data.

**Repairs with a measured effect.**

- A running mean of the weights. In 2310.11428 it cuts the range of the reward over the middle of the training from 0.61 to
  0.06 for a small Transformer, and it never hurt. Diffusion Policy uses it as a standard part. In 2611.00283 two pairs of
  policies start 12 of 20 real rollouts with it and 2 of 20 without; the authors cannot separate it from the spread
  between runs.
- A falling rate and larger batches also help in 2310.11428, at a higher cost of compute.
- A mean of the weights of several policies: [2602.09021](https://arxiv.org/abs/2602.09021) (2026, full) merges policies that
  train on parts of the data, and each merge is better than the best single one. [2512.08333](https://arxiv.org/abs/2512.08333)
  (2025, abstract) puts the weights between the trained and the first policy.

**Training with a shared control.**

- DAgger ([1011.0686](https://arxiv.org/abs/1011.0686), 2011, full) does not return the last policy. Its algorithm ends with
  "Return best policy on validation".
- The sequence of policies does not always converge ([1801.07292](https://arxiv.org/abs/1801.07292), 2018, abstract). HG-DAgger
  ([1810.02890](https://arxiv.org/abs/1810.02890), 2019, full) reports "instability in later epochs".
- Work with a teacher that has privileged information keeps the samples of all rounds
  ([2010.11251](https://arxiv.org/abs/2010.11251), [1912.12294](https://arxiv.org/abs/1912.12294)), as this project does.

**What the survey did not find.** No work uses the outcome of the attempts with shared control of the next round as the
signal that selects the policy of a round (the rule of `--choose`, 6.15). The closest: Sirius
([2211.08416](https://arxiv.org/abs/2211.08416)) selects with separate trials, and 2602.09021 uses the loss on such data, not
the outcome. The survey also found no clean test of a running mean in a vision-language-action paper, and no measured
swing over the rounds for a student of a privileged teacher.

**Meaning for the plan of 6.15.** The swing of 6.14 is the known problem, not a fault of this recipe alone. The running mean
has the best evidence, so `--mean` runs before `--fall`. The choice of a round is what the first algorithm of this kind
asks for, and the signal that `--choose` uses seems to be new.

### 7.6 The trade of layer blocks between trained copies: what other work has (survey of 2026-12-26, 18:31)

One agent searched the work of other people for the method of 6.30 to 6.46. It read abstracts only, on the record of
arXiv for each paper. I did not check an entry myself. The queries had only general terms. Each line needs a check
against the full text before it goes into a paper.

**The closest work, by area.**

| Area | Closest papers | What they have | Distance |
|---|---|---|---|
| The trade of layers between trained copies of one model | arXiv 2410.01335 (ICLR 2025), 2505.18356, 2605.26735, 2601.22620 | In language models: the layers of an expert for a language replace the first and last layers of an expert for mathematics, with no training, and the result does mathematics in that language. A later paper puts reasoning in the middle layers by the same trade | Close. The same operation. Their two experts hold different skills; our copies hold one kind of skill |
| Model stitching | arXiv 2106.07682, 2110.14633 | Two networks joined through a trained layer | Related. Our join has no training |
| The mean of trained copies | arXiv 2203.05482 (model soups), 2205.12411, 2008.11687, 2307.06966 | The mean of copies from one start often works; one paper shows copies of one start with a barrier between them; one paper reports no barrier layer by layer | Close to 6.31 and 6.43. Our mean fails, which goes against the usual result and agrees with the paper on barriers |
| Task vectors and merges | arXiv 2212.04089, 2306.01708, 2311.03099, 2109.01903 | Add, cut, and mix the change of the weights | Related. A reviewer expects them as comparisons |
| Which layers a skill needs | arXiv 1902.01996 (reset one layer to its start: some layers are critical), 2302.06600, 2210.11466, 2410.17146 | The reset of a layer as a test; a skill in a small part of the change; the deep layers as the task-specific ones | Close to 6.32 as a method |
| Robot policies | arXiv 2511.18810 (a direct merge of robot experts has a success near zero), 2512.08333, 2609.33125, 2611.18891 (a merge with the base model brings back language), 2310.01362, 2309.13753, 1609.07088 | Merges of robot policies, and modules that are built to be joined | Close as a field. The agent found no paper that trades blocks of layers between trained robot policies |
| A note or a prompt moved into the weights | arXiv 2209.15189, 2409.13697 (the model keeps its use of a prompt after the move), 2211.00635 (plain training destroys learning from the context), 2611.11894 (an instruction moved into the weights of a robot policy), 2610.30478 (7.1) | The method of our training as a known method; the loss of the use of the context as a known cost | Close to the recipe and to the first half of 6.32 |
| A robot policy that stops to follow language | arXiv 2606.23641, 2509.22195, 2505.23705, 2610.06235 | The loss of the instruction after training of the actions | Close to "the training breaks the note" |
| Where a plan or a first step sits | arXiv 2609.36063, 2610.10178 (the effect of language sits in the early layers of two robot policies), 2406.00877, 2407.15421 | Probes and patches of activations, not trades of weights | Related |

**The judgement of the agent on each of our findings.**

| Our finding | Judgement | Reason |
|---|---|---|
| The removal of a block breaks the routine, each block in its way | Partly known | The reset of layers is a method of 2019. New: a routine of many steps, and a failure that differs by block |
| A block of a copy with another routine gives 0 | Partly known | Direct merges of robot experts fail (2511.18810). The trade of layers works when the two experts hold different skills; here both hold the same kind |
| The first layers decide the first board, and they take it to another copy | Appears new | No paper found that moves one named decision of a robot policy with a block of layers |
| Blocks of two runs of one routine trade in some pairs | Partly known | Copies of one start in different basins (2205.12411). New for robots |
| The mean of five runs loses the routine | Partly known | Against model soups, with the paper on barriers |
| The training that stores the routine breaks the note, and the removal of the last layers brings the note back | First half known; second half appears new | The agent found no paper that resets the last layers to bring back the use of the context. This rests on about three searches |

**What a reviewer will ask for, from this survey.**

- "How is this different from layer swapping?" The answer must be a result, not a sentence.
- Comparisons: task vectors, TIES, DARE, and a mix with the base weights in place of a hard reset.
- The success along the straight line between two runs, and block by block.
- A reset to random weights beside the reset to the base, and other cuts than 0-5, 6-17, 18-23.
- More than one run for each routine. One paper (2611.11894) reports that a second run with the same weights changes about a third of paired outcomes.

**Meaning for candidate C.** The operation is known in language models, and the failure of a merge is known for robot
policies. What no paper has, as far as this survey saw: a part of a trained routine of a robot that goes to another
robot with a block of layers and changes one decision that a person can name. This is the one fact of 6.48 that has
content. So the survey and the review point at the same next step: a second decision of this kind (a later step, or
the spot), predicted before the test.

### 7.7 The six closest papers in full text (check of 2026-12-26, 18:36)

One agent read the full text of six papers of 7.6 on arXiv. A fetch tool gave it the text of each page, so each quote
needs a check against the PDF before it goes into a paper. I did not read the papers myself.

| Paper | The operation | How it is judged | Does a named behaviour move with the part? | What it reports on failure |
|---|---|---|---|---|
| arXiv 2410.01335 (ICLR 2025) | Language model of 32 layers. Layers 0-4 and 30-31 of an expert for a language go into an expert for mathematics. Weights, no training. The layers come from a sweep by hand | A mathematics benchmark in four languages, 9 pairs, mean and best | No. Scores only | One language gets worse. A reset of the outer layers of the mathematics expert to the base keeps its skill |
| arXiv 2605.26735 (2026) | Language model of 36 layers. Layers 13-22 of an English expert go into an expert of another language | Five benchmarks | In part: the language of the reasoning moves to English with a wide window. The paper treats it as a side effect | The giver decides: with a Chinese or a German giver the gain is gone |
| arXiv 2511.18810 (CVPR 2026) | Robot policies. A merge of all weights of several experts fails (success 0.0). The paper changes the architecture, adds masks for each task, and keeps one last block for each task | Success in a robot benchmark | No | The conflict grows with the depth of the layer; the mean of more than 21 of 32 blocks fails |
| arXiv 2611.18891 (2026) | A robot policy merged with its base model, with one learned number for each direction of the change, to bring back language | Success, captions, questions on pictures | No | A small step to the base weights takes the success of the actions to zero |
| arXiv 2610.10178 (2026) | Patches of activations in two robot policies, no change of weights, no closed loop | The loss of the action | No. The paper names the closed loop as future work | |
| arXiv 2409.13697 (2024) | A prompt moved into a small adapter with the outputs of the prompted model as goals | Six text benchmarks | Yes: a persona and a fact | The model keeps its use of a later prompt. Our students of 3,600 steps do not |

**The sentence of difference that this check supports.** Earlier work trades layers between trained copies of one
language model and judges the result by a benchmark score. One of these papers already shows that the giver decides.
Earlier work on robot policies shows that a direct merge fails, and repairs it with a new architecture or with
learned numbers. This work trades whole blocks of layers between trained copies of one robot policy with no training
and no search, and it follows one decision in the closed loop: the first block takes the choice of the first board to
the receiver.

**What the paper must not claim.** That it is the first to report that the giver or the pair decides (arXiv
2605.26735 has it). That it is the first to show that a step to the base weights ends the actions (arXiv 2611.18891
has it with a mix of weights). That a trade of layers is a new method.

**A point that goes the other way.** In arXiv 2410.01335 the outer layers of an expert can go back to the base with
no loss of the skill. Here the first and the last block cannot. The task differs (a routine of 12 steps in a closed
loop), and so does the training (a note moved into each layer). This contrast is worth one sentence in the paper,
and it needs the check of the full text.

