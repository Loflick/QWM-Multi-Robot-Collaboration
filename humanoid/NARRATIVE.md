# The narrative of the weight work, link by link

State of 2026-12-29, 14:34: the headline changed (sentence 5 of section 1), and the repair test is in. The rest is the state of 2026-12-26, 18:13. Sections 8 and 9 have the state after the five controls of the same day and after their review; read them first. This page is a draft for the talk of the authors. `FINDINGS.md` has the findings and
`WEIGHTS.md` has the numbers and the methods. Each proposal here is mine; the authors decide.

## 1. The narrative in five sentences

1. A person teaches a humanoid a 12-step routine by speech, and the robot writes a note (`LESSONS.md`).
2. With the note in its input the robot does the routine. With no note it does nothing.
3. A recipe moves the note into the weights with no time of a person: the robot then does the routine with no note.
   Plain training on the rehearsal attempts does not do this. The two are not at equal data (section 7, point 1).
4. The routine sits in blocks of layers with different work. A block is specific to its routine, and the first
   block carries which board is first: it takes this to another robot (section 8).
5. The headline of the paper (the decision of Munish, 2026-12-29, quoted): "Performs sooner because it was
   told. Technically over time the robot can be RL'd with a successful recipe." So the first claim is sentences 1
   and 2 against a robot that a person shows and a robot that trains during the lesson, measured in the held-out
   rooms (`HELD_OUT.md` parts 0 and 0b). The weight work of sentences 3 and 4 is the second part: it says how the
   told routine can go into the weights later. This replaces the decision of 2026-12-26 ("the reason of the paper
   is the surgery in the weight space"). The answer to "do two good runs of one room share their parts" is no
   for the middle block (`WEIGHTS.md` 6.60).

## 2. Each link, its weakest point, and the test that closes it

| Link | Evidence now | Weakest point | Test that closes it | Cost |
|---|---|---|---|---|
| The note teaches the weights | Room 902: 28, 15, 25 of 36 alone against 0, 0, 1 for plain training on the same repeats (6.36). Rooms 903 and 900: 18 and 11 against 0 (6.23) | Each room is a room of the design. Rooms 903, 900, and 901 have one or two runs | The frozen recipe and plain training in five rooms that no design step used, three runs each | about 25 GPU hours |
| The recipe is usable | 5 of 7 runs have at least 12 of 36 (6.27). Five runs keep their order on new starts (6.36) | One set of options gives 0 and 34 of 36 | A selection step as a fixed part of the recipe: train three, test on one set of starts, keep the best, report on another set. The held-out rooms above measure it | in the 25 hours |
| The memory is the source of the goals | The goal of each moment is the command of a program that reads the note (6.9) | The program also reads the true state of the simulator. A reader can ask why the program does not control the robot | A statement of the limit in the paper, or goals from the note-reading brain with a way out of a stop (6.7 shows why this failed) | a decision; a new method costs days |
| The routine sits in blocks with different work | Two students: layers 0 to 5 start the robot, layers 18 to 23 hold the spot, no single layer is needed (6.32, 6.34) | One room. And the place is a choice of the training: with layers 18 to 23 held still the spot goes into the layers below (6.39) | The removal of blocks in a second room, and in one run of 6.39 | about 4 hours, no training |
| Good runs trade blocks, and a block shows the fault of a bad run | Trades with 25, 19, 23 of 36 alone. One bad run goes from 3 to 14 with the middle layers of a good run (6.38) | One pair of good runs, one giver, one test for each brain. The second bad run has no repair | The trades with three other pairs of good runs, in both directions, each test two times | 36 tests, about 11 hours, no training |
| The weights keep the routine and the note together | A traded brain has 25 alone and 18 with the note (6.38). One run of 6.39 has 19 and 12 | The note of the test is the note of the routine that the weights hold, so the test shows only that the note does not break the brain. The other run of 6.39 has 19 and 0. No rule passes in a training run | The trades above measure it with no training. If it holds: one brain that holds routine A in the weights and does routine B from a note | 6 hours, then about 1 day |
| The weights give a gain | none | The note alone works and needs no training | See section 3 | |

## 3. The reason of the paper: three candidates

| Candidate | What the paper says | What is needed | State |
|---|---|---|---|
| A. Keep and learn | The robot moves old lessons into its weights and still learns a new lesson by speech | One brain: routine A alone, routine B with a note; then B into the weights too | Out for now. The control gives no reading (6.42) |
| B. Faster than plain training | The memory as teacher needs N times fewer steps than plain training, or plain training never arrives | Plain training with 3 and 10 times the steps in one room | Support of C by the decision of the user. Not run. About 9 GPU hours for 3 and 10 times the steps |
| C. Surgery in the weight space | A trained routine has parts. A part moves between robots, and a part shows where a bad run fails | The trades of section 2 with more pairs | **The lead, by the decision of the user.** A block is specific to its routine (6.41, 6.46). The trades between good runs have one giver that works and one that fails (6.43) |

My lean: C is the result that this week found, and it is the closest to the idea of the goal ("change specific
weights"). A makes the strongest paper if it holds. B is cheap and gives a number in each case. I propose to run the
test of C first, because the same test also measures A.

## 4. The "why" questions that have no answer yet

1. **Why does one run hold the routine and another run with the same options does not?** The weights do not show it
   (6.29). One bad run has its fault in the middle layers (6.38). Not known: which part of the randomness decides
   (the order of the data, or the attempts of the student).
2. **Why does each training break the use of the note?** Plain training breaks it too (6.36), so the recipe is not the
   cause. A trade of blocks between two runs brings a part of it back (6.38). Not known: the cause.
3. **Why does the recipe work where plain training does not?** The student visits its own states, and the program
   names the right command there (6.9, 6.10). This is the known effect of training on the states of the learner. The
   paper must say so and must not claim it as new.

## 5. A split of the work for two machines (proposal)

| Machine | Work | Why there |
|---|---|---|
| This machine | The donor controls of section 7 (about 2 hours). The trades with more pairs (36 tests, about 11 hours). Then candidate B (about 9 hours). Then the first test of candidate A | Each needs the saved students, which are on this disk |
| The machine of Logan | The held-out rooms: the frozen recipe and plain training, five rooms, three runs each (about 25 hours) | The batch needs no file of this week. It is long and it has one fixed command |

Before the batch, the second machine needs the setup of `STACK.md` section 6 and three folders that are not in git:
the controller (1.9 GB), the base model (1.7 GB), and the brain of practice 9 (3.4 GB). The first job there is a
check of equal numbers: the brain of practice 9 with the note in room 902 must give 24 to 29 of 36 (the four runs on these starts give 24, 27, 27, and 29).

## 6. What the authors decide

1. The reason of the paper: decided on 2026-12-26. C leads, B is support, A enters only with a clear result.
2. The five test rooms, and the moment from which the recipe does not change.
3. Is the selection step a part of the recipe?
4. Does the paper state the true state of the simulator as a limit, or must a method without it come first?

## 7. Review of this page by two agents (2026-12-26)

One agent checked each number of this page and of `FINDINGS.md` against the test records: about 130 numbers agree, and
10 lines were wrong or loose. Each is corrected. One agent had the order to refute this page. I checked its points
against the record and I accept those below. They are in the order of their weight.

| # | Claim under attack | Objection | Control that answers it | Cost |
|---|---|---|---|---|
| 1 | The recipe against plain training | The two are not at equal data. The recipe has 60 more attempts with shared control, and its goals come from the program, where plain training has the outputs of the note-reading brain. One run with the goals of the program on the states of the teacher has 6, then 10 of 36 (6.10) | The goals of the program on the states of the teacher at equal attempts, three repeats. And the recipe with a share of 1.0, where the note-reading brain never drives | about 6 training runs of 1 hour |
| 2 | A traded brain keeps a part of the note | The note of the test names the routine that the weights hold. A brain with layers 12 to 17 removed has the same picture (24 alone, 13 with the note), and so have two brains with one layer removed. A student with the note of another room has 0 of 36 (6.26) | The traded brains in rooms 903 and 900 with the notes of those rooms | no training, about 1 hour |
| 3 | Two good runs trade each block | One pair, one giver. No giver of equal size and wrong content has a test. The trade in the other direction costs 13 of 36 | The same blocks in `r3` from a student of another room (`frozen_903_r0`, `frozen_900_r0`) and from a random change with the norm of each tensor | no training, about 2 hours |
| 4 | One bad run has its fault in the middle layers | 14 of 36 is the limit of the rule, from one test. Layers 6 to 17 are half of the text layers | The test two more times, and `r4` with the middle layers of `r3` and of a student of another room | no training, about 1 hour |
| 5 | Layers 18 to 23 hold the spot | The reading uses the first step, in one room. The place moves when these layers do not learn (6.39) | The removal of blocks on the two runs of 6.39 | no training, about 2 hours |
| 6 | No single layer is needed | With 36 attempts, 21 and 28 of 36 are not apart. The test does not tell "the work is spread" from "a small change does no harm" | Remove 1, 2, 3, and 6 layers of one block, and scale the change of the block by 5/6 and 1/2 | no training, about 2 hours |
| 7 | The words of the summary pages | Some lines read a result more kindly than its rule: 69 of 108 is under its limit of 72; the rule of 6.5 says "no signal yet"; "28, 15, 25" are three of seven runs | Corrected in `FINDINGS.md`. Each rule result is given as the rule states it | done |
| 8 | "A person teaches by speech" | The weight work uses exact notes, not notes of a real lesson | The recipe with the notes of real lessons, three runs | about 3 hours |

The verdict of the refuting agent: candidate C stands best, because a removed block gives 0 and a traded block gives 25,
far outside the spread of the test, and each block fails in its own way. Candidate A is the weakest. Control 3 decides
C: if the blocks of a student of another room also give 13 or more of 36, C falls. Control 2 decides A.

The controls 2 to 6 need no training and about 8 hours together. They are the first work after the pause, if the
authors agree.

## 8. After the five controls (2026-12-26, 18:13)

The user ordered five controls with no training. Each rule is in `WEIGHTS.md` 6.40, written before the first result.
The results are in 6.41 to 6.46.

| Control | Result | What it does to the narrative |
|---|---|---|
| 1. A giver with the wrong content | 0 of 36 in 6 of 6 tests, against 19 to 25 for a giver of the same room | C stands. A block is specific to its routine |
| 2. Does a traded brain read a note | No brain passes the rule | A stays out. "A traded brain keeps a part of the note" is withdrawn |
| 3. The repair of the bad run | The giver `r1` repairs in three tests (14, 16, 13). A second good giver gives 0 | "The fault is in the middle layers" is too strong. "Two good runs share their parts" is not shown |
| 4. How many layers a block can lose | Last layers: the routine goes 28, 21, 11, 2, 0 and the note goes 2, 12, 23, 25, 31 | The same layers hold the routine and block the note, layer by layer |
| 5. Where the routine sits when the last layers did not learn | Without layers 12 to 17: 0 and 0, with a miss of the spot | The place of a part moves. In the students seen the order of the parts stays |
| Four predictions, written before the test | 144 of 144 first touches on the predicted board | The first layers carry which board is first, as a color. The receiver gives the place on the board |

**The narrative that the evidence carries now.** A routine that training moves from a note into the weights has
parts, in the same order in each student seen. The first layers hold which board comes first. The last layers that learned hold the place on
the board. A part taken from another robot brings its own content: the robot then goes to the first
board of the giver, and it touches that board at the spot of its own room when the board is in its own routine. Only
the first step has a test. This is a result on what the weights hold and
on how a part moves. It is not yet a result on a gain for a person.

**The three weakest points.**

1. Two good runs of one room: one giver works, one fails. The trades of each pair of the four good runs decide if the
   paper says "runs share parts" or "a part moves only between some runs".
2. The test of a part is the first step. No test asks which layers carry steps 2 to 12.
3. Each number is of rooms of the design, with one student in each of rooms 903 and 900.

**The next work (proposal).**

| Machine | Work | Cost |
|---|---|---|
| This machine | The trades of each pair of the good runs `r1`, `r2`, `r3`, `r5`, three blocks, with a rule before the run | 36 tests, about 7 hours, no training |
| This machine | A trade that predicts a later step: a rule that names the board of step 2 or 3 before the test | a design first, then about 2 hours |
| This machine | Candidate B as support: plain training with 3 and 10 times the steps, and the goals of the program at equal attempts | about 9 to 15 GPU hours |
| The machine of Logan | The held-out rooms: the frozen recipe and plain training in five rooms, three runs each. Each saved student is then a new giver and a new receiver for the trades | about 25 GPU hours, after the setup of section 5 |

## 9. Review of section 8 by two agents (2026-12-26, 18:24)

`WEIGHTS.md` 6.48 has each point. The review makes section 8 smaller in four places.

| Sentence of section 8 | After the review |
|---|---|
| "A block is specific to its routine" | A foreign block breaks the routine (0 of 36, six of six). Content of the giver is shown for the first block only |
| "144 of 144 first touches on the predicted board" | Six brains, each with one decision. The predictions were a replication in the other direction with two plausible outcomes. An older test had the core of it: the first block alone already picks the board (6.32) |
| "The receiver gives the place on the board" | Two clear cases. Two of the predicted trades cannot test it, because the spots of the two rooms are at one place |
| "The same layers hold the routine and block the note, layer by layer" | A trend in one student, with layers picked after a result |

**The narrative that the evidence carries after the review.** A foreign block breaks a trained routine. The first six
layers decide which board the robot goes to first, and they take this decision to another robot. This is one fact
with content. A paper on surgery in the weight space needs a second one: a later step or the spot, moved with a block
and predicted before the test. It also needs a search of the work of other people on the trade of layers between
trained copies of one model, which is a known method.

**The next tests, no training, in this order (proposal; none runs before the user says so).**

1. Which block holds the place on the board: each of the three blocks from one of two students, with the place of
   the palm in the record and a rule for three readings (`WEIGHTS.md` 6.50). 4 builds, 10 tests, about 2 hours. This
   is the test for a second fact with content.
2. The unchanged brain with only the first block of the students of rooms 903 and 900. 2 tests.
3. `r3` without layers 6-17, and four tests on the last layers of `r1`. 5 tests.
4. The pair trades of `WEIGHTS.md` 6.47. 14 tests.

**State of 2026-12-27.** The user ordered the four tests on 2026-12-27; they run in this order, and `WEIGHTS.md` 6.51
has the rules of tests 2 and 3. The batch for the second machine is `HELD_OUT.md`: five rooms that no run has used
(910 to 914), with the rules of its results.

**Result of test 1 (`WEIGHTS.md` 6.52).** By the rule written first, no one block holds the place on the board. One
direction is clear: each of five brains with the last block of `r3` presses at the spot that `r3` learned (25 to 35
of 36, and 27 of 33), and one of them has no other part of `r3`. So one robot gives the board and another gives the place on it.
The last block of the weaker student of room 900 does not carry the place alone. The middle and the first block
give the place in at most 6 of 36 attempts. The claim "the first block says which board, the last block says where" needs a second strong
giver.

**Result of tests 2 and 3 (`WEIGHTS.md` 6.53).** With no trained middle block, `r3` makes steps 1 and 2 and then
touches a wrong board at its spot: the spots stay and the order goes. A foreign middle block fails in the same way.
In `r1`, layers 20 and 21 hold the switch between the routine and the note; layers 18-19 and 22-23 do not. The first
block of the student of room 903 names its board in the unchanged brain; the first block of the weaker student of
room 900 gives no touch there.

**Result of test 4 (`WEIGHTS.md` 6.54).** "Good runs share their middle layers" does not hold: 5 of 12 trades work.
The giver decides most. The strong runs `r1` and `r3` work as givers in 5 of 6 trades; the weak runs `r2` and `r5`
in 0 of 6. The middle block of `r1` lifts the weak run `r5` from 13 to 25 of 36. The last block of each run of room
902 works in `r1` (26, 28, 27 against 28).

**Review of the four results by two agents (`WEIGHTS.md` 6.55).** The numbers hold; 12 lines were loose and are
corrected. The picture "layers 0-5 the first board, layers 6-17 the order, layers 18-23 the place" does not stand as
a rule. It describes `r3`. `r1` without its middle block stops after step 1, and the student of room 900 fits in
neither test. Four sentences stand: (1) the first block sets the first board in a trained receiver, across rooms;
(2) a block of another room gives 0, and for the middle block this is the effect of a removal; (3) in one brain the
last block of `r3` gives the place of the press on a board that the other blocks chose; (4) inside one room the
middle block of `r1` works in each receiver and repairs two weak runs. A claim "block X holds Y" is a claim about
one run. The paper needs many students (the held-out rooms), or the claim "a part moves between two robots, and the
giver predicts what moves".

**Result of seven more tests (`WEIGHTS.md` 6.58, 2026-12-29).** Sentence (3) is smaller: the last block of `r3`
gives the place of `r3` in room 902 (two tests) and a third place in room 900, so it holds no fixed place. Each of
four runs without its middle block still makes step 1 and finishes no routine (rule first). The giver does not
predict where a trade breaks (two predictions, both fail). The repair claim rests on one giver, `r1`; six more
robots of room 902 train for the test of 6.57.

**Result of the repair test (`WEIGHTS.md` 6.60, 2026-12-29).** Sentence (4) is smaller. The recipe gives 5 good
and 5 weak runs of 12 in room 902. Of 20 trades of the middle block from a good run into a weak run, 4 repair, and
9 end at 0 to 2 whole routines of 36. No good run repairs two thirds of its receivers, and `r1` repairs none of
the two new weak runs. So "a good run repairs a weak run with no training" is not a method of the paper. The
weight part keeps three sentences for room 902: the first board moves with the first block; a run without its
middle block makes step 1 and finishes no routine; the recipe gives a good run in 5 of 12 runs. The held-out
rooms of `HELD_OUT.md` decide what the paper can say.

**Early reading of the headline (`HELD_OUT.md` 7.1, 2026-12-30).** The first lesson of each arm in the five
held-out rooms is done. The robot that is told finishes 269 of 360 routines alone, the shown robot 5, and the robot
that trains during the lesson 5. The two rules for sentence (5) hold in 5 of 5 rooms with one lesson. A result
needs three lessons; the two more lessons run now.

**Result of the headline (`HELD_OUT.md` 7.2, 2027-01-01).** The three lessons of each arm in the five held-out
rooms are done. The robot that is told finishes 776 of 1080 routines alone, the shown robot 17, and the robot that
trains during the lesson 14. The two rules for sentence (5) hold in 5 of 5 rooms; each rule needs 4. The smallest
distance in a room is 42 points, and the rule needs 30. The robot that is told is under half in room 912 (94 of
216), so the paper shows each room.

**Result of the trades in the held-out rooms (`HELD_OUT.md` 7.4, 2027-01-01).** Five students of held-out rooms
each get layers 0 to 5 of the student of another room. Alone, 179 of 180 first presses are on the first board of
the giver, and the rule holds in 5 of 5 trades. So the sentence "the first board moves with the first block" is a
result of the held-out rooms, for the first step. With the note in its input each receiver presses its own first
board: the note wins over the first block. The first students of part 1 are weak in three of five rooms (3, 12, 0,
13, and 22 of 36 alone); part 3 decides the sentence on the recipe.

**Result of the recipe in the held-out rooms (`HELD_OUT.md` 7.5, 2027-01-02).** The kept run of the recipe is 9 to
24 of 36 above the kept run of plain training, and the rule holds in 5 of 5 rooms. Plain training has 6 or fewer of
36 in each of its 15 runs. So "the recipe moves more of the told routine into the weights than plain training" is a
result of the held-out rooms. The recipe is not reliable: the clear yes of rule 6.5 holds in room 914 only, four
of 15 runs have 3 or fewer, and the kept run is under half in four rooms. The paper can say "more than plain
training". It cannot say "the recipe puts the routine into the weights" without the numbers of each run.
