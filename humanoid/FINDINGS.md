# What the weight work has found

State of 2026-12-26, 18:13. This page is the short form for the authors. The numbers and the methods are in
`WEIGHTS.md`; each line below names its section. Rooms 900 to 908 are rooms of the design. No number here is a
result of the paper yet.

## 1. The question

A robot that hears a lesson writes a note. With the note in its input it does the 12-step routine. The goal of
2026-12-22 asks for the link from this memory to training: can the note change the weights, so that the robot
does the routine with no note?

## 2. What is established

| Finding | Numbers | Section |
|---|---|---|
| The note acts in the middle layers of the brain | from layer 14 on | 6.1 |
| A weight change with no gradient step does not hold the routine | 0 whole routines in the closed loop | 6.2, 6.3 |
| Plain training on the rehearsal attempts does not hold it | 0 of 36 alone in 3 rooms, one run each | 6.23 |
| The frozen recipe moves the routine into the weights in most runs | room 902, 7 runs: 0, 3, 13, 15, 25, 28, 34 of 36 alone; 5 of 7 runs have at least 12 | 6.27 |
| The unchanged brain with no note does nothing | 0 of 36, 0 touches | 6.26 |
| The best students are level with the note-reading brain | 34 and 28 of 36 against 24 and 27 of 36 | 6.26, 6.27 |
| The good student does most routines on other starts, under the written limit | 30 of 36 in a new process; 69 of 108 on a third set of starts, where the limit of the check is 72 | 6.26 |
| The weights hold the routine of one room | in rooms 903 and 900: 0 of 36, each attempt starts with the first board of room 902 | 6.26 |
| The test has no leak of the note | two reviews of the code, one told to refute | 6.25 |
| The weights do not show which run is good | the six students of 1,800 steps change the same parts by 3.1% to 3.2% (the student of 3,600 steps by 4.4%); two students have a cosine of 0.13 to 0.15 | 6.29 |
| The mean of the weights of five runs does not keep the routine | 8 of 36 alone, where the five runs have 16.8 in the mean | 6.31 |
| The routine needs the change of the first and of the last layers (two students) | without layers 0 to 5: 0 of 36, no touch; without layers 18 to 23: 0 of 36, the right first board and a miss of the spot; without layers 12 to 17: 24 of 36 | 6.32 |
| The change of the last layers breaks the use of the note (two students) | with the note: 2 and 4 of 36 for the students, 31 and 30 of 36 without the change of layers 18 to 23 | 6.32, 6.34 |
| A block of six layers is needed, and no single layer is | one layer removed: 21 to 32 of 36 alone | 6.34 |
| Two good runs can trade each block of layers | 25, 19, and 23 of 36 alone after a trade of layers 0 to 5, 6 to 17, and 18 to 23 | 6.34, 6.38 |
| One good run repairs one bad run with its middle layers, and a second good run does not | With layers 6 to 17 of `r1` the bad run has 14, 16, and 13 of 36 alone, where it has 3. With layers 6 to 17 of `r3` it has 0. A second bad run is not repaired by one block | 6.38, 6.43 |
| A block of another room breaks the routine | A block of a student of another room gives 0 of 36 alone in 6 of 6 tests, where the block of a student of the same room gives 19 to 25. Content of the giver is shown for the first block only | 6.41, 6.48 |
| The first six layers decide which board is first, and a trained receiver does not override them | Six brains over three rooms (3 first blocks, 2 receivers each): each starts with the first board of the giver in 36 of 36 attempts. Four of the six were written before the test, as a replication in the other direction | 6.41, 6.46, 6.48 |
| The receiver gives the place on the board, in two clear cases | Red in rooms 902 and 903: 35 and 36 of 36 touches near the spot of the receiver, 22 and 26 cm from the spot of the giver. One case is mixed and three cannot test it | 6.46, 6.48 |
| In room 902 the last block of one strong student carries the place on the board to another robot; in another room it does not; no one block holds the place in general | A robot with the first and the middle block of the student of room 900 and the last block of `r3` goes to red and presses it where `r3` learned it: 29 of 36 within 6 cm, 0 at the spot of the other room. Each of five brains with the last block of `r3` does so (25 to 35 of 36, and 27 of 33). This is a reading after the result. The last block of the weaker student of room 900 does not carry the place alone (2 of 33). The rule written before the test says "no reading holds". The case repeats in room 902 (28 of 36). In room 900 the same brain presses red at a third place (0 of 36 at either spot, rule first), so the block holds no fixed place: the place comes from the block and the scene | 6.50, 6.52, 6.58 |
| A foreign middle block fails as a removed middle block does | `r3` without layers 6-17 makes steps 1 and 2 in 36 of 36 attempts and then goes to a wrong board, as with the middle block of another room. So that 0 says nothing about the giver (rule written first; it held). What the middle block holds has no general answer: `r1` without it stops after step 1 | 6.53, 6.55 |
| Without layers 20 and 21 the press of `r1` is less exact, and the note repairs it | 11 and 11 of 36 alone, 23 and 25 with the note. The misses are mostly yellow at step 1, 6 to 8 cm beside the spot, at the limit of 6 cm. Without layers 22-23 or 18-19: 29 and 24 alone. One student; the layers were picked after an older result | 6.53, 6.55 |
| The first block alone names the board for two of three students | In the unchanged brain, the first block of the student of room 903 gives green in 25 of 36 attempts, near the middle of the board. The first block of the weaker student of room 900 gives no touch | 6.53 |
| Inside one room the trade of the middle block depends on the giver; `r1` is the one giver that works in each receiver | Middle block: 5 of 12 trades between four runs work, so the rule "good runs share their middle layers" did not hold. `r1` works in each receiver and lifts two weak runs (`r4` 3 to 14, `r5` 13 to 25 of 36). `r3` works in 2 of 4; the weak runs `r2` and `r5` in 0 of 6. The last block trades between runs that hold the routine (4 of 4) and does not repair a failed run (0 of 2) | 6.54, 6.55 |
| In five held-out rooms the robot that is told is far ahead (result, three lessons) | Rule first. Whole routines alone of 1080: told 776 (72%), shown 17 (2%), trained during the lesson 14 (1%). Each of the two rules holds in 5 of 5 rooms. The smallest distance in a room is 42 points; the rule needs 30. The told robot is under half in room 912 (94 of 216) | `HELD_OUT.md` 7.2 |
| In five held-out rooms the first six layers carry the first board to another robot (result) | Rule first. Five students each get layers 0 to 5 of the student of another room. Alone, 179 of 180 first presses are on the first board of the giver; each own student presses its own first board in 36 of 36. The rule holds in 5 of 5 trades. With the note each receiver presses its own first board. No receiver finishes a whole routine alone after the trade. Two trades share one giver | `HELD_OUT.md` 7.4 |
| In five held-out rooms the recipe beats plain training, and it is reliable in one room only (result) | Rule first. Three runs of each method in each room. The kept run of the recipe has 17, 13, 11, 17, and 26 of 36 alone on the report starts; the kept run of plain training has 2, 1, 2, 4, and 2. The rule holds in 5 of 5 rooms. The clear yes of rule 6.5 (18 or more in each of three runs) holds in room 914 only: the runs are 3/12/1, 12/13/17, 0/15/0, 13/15/10, and 22/22/24 | `HELD_OUT.md` 7.5 |
| The middle block of a good run does not repair a weak run | Rule first, room 902, twelve runs of the recipe (5 good, 5 weak). 20 trades of layers 6 to 17 from 5 good runs into 4 weak runs: 4 repair (8 or more above the receiver alone), 9 end at 0 to 2 of 36. No run repairs two thirds of its receivers; `r1` repairs 2 of 4 and none of the 2 new weak runs. The repair of `r4` by `r1` is a property of that pair | 6.57, 6.59, 6.60 |
| Without its middle block a run still makes step 1 and finishes no routine | Four runs of room 902, rule first: 34 to 36 of 36 attempts have a right touch and 0 are whole. The strong runs `r1` and `r3` stop after 1 and 2 steps; the weak runs `r2` and `r5` after 4 and 5 | 6.53, 6.58 |
| In one student the routine falls and the note comes back as last layers are removed | With 0, 1, 2, 3, 6 layers removed: 28, 21, 11, 2, 0 of 36 alone and 2, 12, 23, 25, 31 with the note (one student) | 6.44 |
| The place of a part moves with the training; in the students seen the order of the parts stays | With layers 18 to 23 held still, the removal of layers 12 to 17 gives 0 of 36 with a miss of the spot (two students) | 6.45 |
| A student of 1,800 steps reads a note in one new room | 28 of 36 in room 903 and 10 in room 900 with the notes of those rooms; 4 in its own room. A trade of a block does not help it, and the trade of the middle layers makes it worse | 6.42 |
| A training with the last six layers held still holds the routine and does not keep the note | Two runs: 19 and 19 of 36 alone; 12 and 0 of 36 with the note | 6.39 |
| A run keeps its rate on starts that it did not see | Five students: 28, 15, 25, 3, 13 of 36 on one set of starts and 28, 16, 22, 4, 13 on another; the same order | 6.36 |
| Plain training loses the note too | Three plain runs in room 902: 0, 0, and 1 of 36 alone; 2, 2, and 7 of 36 with the note | 6.36 |
| Other rooms show the same direction | rooms 903 and 900: 18 and 11 of 36, one run each; room 901 with 3,600 steps: 32 and 23 of 36 | 6.21, 6.22 |

The recipe: the student controls the robot with a share of 0.7 beside the note-reading copy, the exact program
gives the training goals, the test uses a running mean of the weights. One run has 1,800 steps. It needs about
1 hour on one GPU with its tests (12 minutes of training steps and the attempts of the student) and no time of a
person.

## 3. What is not established

- **A reliable recipe.** One set of options gives 0 of 36 and 34 of 36. The mean of 7 runs is 47%. The
  note-reading brain has 67% to 81% (24, 27, 27, and 29 of 36 on the same starts).
- **A student above the note.** No run is above the note-reading brain on a large test.
- **A gain in speed or cost.** No measure yet compares the weights with something slower. The note alone
  already works and needs no training.
- **More than one routine in one set of weights.** Each student holds one room.
- **A robot that keeps the note.** With the note the students have 0 to 6 of 36 in their own room. The 18 of 36 of a traded brain
  (6.38) is no evidence: the control gives no reading (6.42). A training with the last layers held still has 19 alone and 12 or 0 with the note
  (6.39). No training run passes the rule. The speech check loses 1 to 7
  of 36.
- **The rate in other rooms, and the rate of plain training.** Rooms 903, 900, and 901 have one or two runs.
  Plain training has one run in rooms 903 and 900 (0 of 36 alone each) and four in room 902 (0, 0, 0, and 1 of 36).
- **A repair of the spread.** The mean of the weights of five runs has 8 of 36 alone, where the five runs have
  16.8 in the mean (6.31). So the mean is no repair: each run has its own solution. The test that removes the change
  block by block shows where the routine is (6.32, 6.34); it does not yet repair the spread.

## 4. Limits that a reader must know

- The state input has the true pose of the robot in the room, and each brain needs it. With no pose the
  student has 3 of 36 alone and the brain with the note has 0 of 36 (6.33). Starts up to 0.5 m on each axis from the
  middle cost little: 26 of 36 alone (6.33).
- The words "Step N" and "Touched" in the input come from the judge.
- The training goals come from a program that reads the true state of the simulator.
- The notes are exact notes, not notes from a real lesson.
- A start is a small change: any heading, at most 0.15 m on each axis from the middle.
- A press by any body part counts when the right palm is within 6 cm of the spot.
- One more touch after the twelfth right touch is a failure. One student loses 12 of its 16 attempts with all 12 right touches to this, and a second student loses some.

The checks V8 to V11 of `WEIGHTS.md` 6.25 test the first, second, and fifth limit. V8 and V10 have results (6.33), V9 is
closed by argument (6.28), and V11 is open.

## 5. My read

- The effect is real. It is not an error of the test. A routine of 12 steps moves from a note into 753 million
  weights with no time of a person, where plain training gives nothing.
- It is not yet a result of a paper. The spread between runs is too large, and the paper has no answer to the
  question "why weights, when the note already works?".
- The result of the notes against showing (`LESSONS.md`) stays the strongest part of the work. The weight work
  fits as its second part: the lesson gives a note in minutes, and the note then teaches the weights with no
  person.
- The closest work of other people (arXiv 2610.30478, numbers checked against its text on 2026-12-25,
  `WEIGHTS.md` 7.1) distils a memory into an adapter: the adapter has 26% where retrieval has 49%, and it is
  1 point above an adapter with no memory content. Here the weights reach 47% of whole routines in the mean
  run, where the note gives 67% to 81% and no note gives 0%. This contrast is the possible claim. It is
  smaller than "+1 against +34" says, and that paper has no closed-loop control.
- The user decided on 2026-12-26: the paper leads with the surgery in the weight space (a routine in the weights
  has parts; a part is specific to its routine and moves to another robot). After the five controls of that day and
  their review (6.48), one fact with content stands: the first six layers decide the first board and take this to
  another robot. The claim needs a second fact of this kind, and a search of the work of other people.
- The place test of 2026-12-27 (6.52) gives the second fact in one direction: the last block of `r3` moves the place
  of the press to a robot with no other part of `r3`. The rule written first does not hold, because the weaker
  student does not show it. The next step is the same test with a second strong giver.
- The review of 2026-12-28 (6.55) takes the "map of the parts" away: `r1` and `r3` store the routine in different
  ways, so "block X holds Y" is a sentence about one run. What stands: the first board moves with the first block
  (6 brains); one case of the place moving with the last block. The repair of a weak run by the middle block of a good run
  does not hold as a method (4 of 20 trades, 6.60).
- Two things decide if the weight part carries a claim of its own: a step that makes the recipe reliable, and
  a measure where the weights win.

`NARRATIVE.md` has the narrative link by link, the weakest point of each link, and a split of the next work.

## 6. Questions for the talk, in order

1. Why consolidate at all? Which gain must the weights show: no note in the input, many routines, speed of the
   control, or a robot that keeps what it learns when the note is lost?
2. Is "level with the note-reading brain in most runs" enough, or must the student be reliable in each run?
3. Is a selection step acceptable: train several students and keep the best on starts that the final test
   does not use?
4. Are the inputs of section 4 acceptable for the claim, or must V8 to V10 pass first?
5. Is a program that reads the true state acceptable as the source of the training goals?
6. Must one set of weights hold more than one routine?
7. Which rooms are test rooms, how many runs for each room, and when is the recipe frozen?
