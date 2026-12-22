# The task "Routine" on the humanoid

Status 2026-12-17: the robot does the whole routine when an exact program obeys a scripted person. The brain that sees only
the camera is in its first practice. The numbers here are checks and not results. Munish set the rule (long tasks with many steps)
and chose the humanoid for the first test. The details below are a proposal.

## 1. The task

The G1 touches 12 boards in an order that only the person knows, and goes back to the mat. One routine takes about 3.5 minutes of
robot time.

- Six posts stand around the mat, each with one plain board of one color: two low (0.65 m), two middle (0.90 m), two high (1.10 m). A
  low board needs a squat. Places, heights, spots, and the order change with the seed.
- On each board only one hidden spot counts, 8 to 15 cm from the middle. Nothing in the picture shows it. The allowed error is 6 cm.
- A touch is real contact: the hand moves the board 1.5 cm against a spring.
- A touch of the wrong board or beside the spot ends the attempt. The same board counts again only after the robot was 0.8 m away.
- Success is the whole routine, with the return to the mat. Single touches are not a result.

Why the spots are hidden: in the first version only the order was hidden. A person can say an order in one sentence before the
attempt, so live speech had nothing special to teach. Nobody can say a place on a plain board well before the attempt. The person sees
the hand and says "higher", "a bit left", "push".

Code: `routine.py` (world), `words.py` (words, their meaning, and the exact program that obeys), `person.py` (the scripted person).

## 2. Are words enough?

The person sees the robot and knows the order and the spots. It says where to go, how to move the hand, when to push, and "step back"
when a push fails. Each word arrives after the reaction (0.5 s), the time to say it, and 0.1 s of hearing. An exact program with perfect
knowledge of the room obeys. This is the upper limit for a brain that sees only the camera. The 2D test failed at this point with
60% and 44% (`TALK_TEST.md`). The gate was 90%.

| Scenes | Version | Whole routines | Falls |
|---|---|---|---|
| 0 to 31 | served to fix the program | 28 of 32 | 1 |
| 300 to 331, new | commit `3ff5a29` | 26 of 32 | 0 |
| 400 to 431, new, with the word "step back" | commit `15013b1` | 30 of 32 | 0 |

One routine needs about 46 sentences.

![The robot obeys the words. Left: outside. Right: the camera in the head](routine_words.jpg)

What the checks say about the body:

- After a stop the robot walks on for about 0.3 s. A squat moves the pelvis by up to 0.2 m. The hand swings by 0.2 m during a squat.
- Below about 0.3 m/s the robot can step in place for ever. At 0.8 m/s it can walk in circles around a near goal.
- A new direction each 0.1 s makes the walk about 50% faster, and a fast hand hits the board. So each arm of the experiment moves the
  body through one limiter (`words.py`).
- The camera of the G1 looks down and misses the boards. We add a wide camera in the head (90 degrees, 30 degrees down).

The earlier version with one button on each post did 20 of 20 new scenes with exact places and no words (commit `c435a9a`).

## 3. Is a small brain fast enough?

`brain_speed.py` measures Qwen3.5-0.8B (Apache-2.0, the same base as Dexter-1-0.8B) on the RTX 5090. The input is two head
pictures (320x240) and the last words, 205 tokens. The output is one command from a new layer, with no text generation.

| | One command, median | 95% | GPU memory |
|---|---|---|---|
| Alone | 26 ms | 27 ms | 1.6 GiB |
| Beside the training of all weights (batch of 8) | 80 ms | 117 ms | 1.6 + 11.0 GiB |

One training step takes 159 ms. The new layer is random, so this says nothing about how well the model learns.

Two traps of the setup, both fixed in the environment or the code: without the package `flash-linear-attention` a command
needs 1.8 s, and the 3D convolution of torch 2.9 needs 1.6 s in bfloat16. `brain_speed.py` uses an equal matrix product.

## 4. Is the hearing fast enough?

`hearing_speed.py` plays 20 short spoken corrections to Nemotron Speech Streaming 0.6B at the speed of speech. The voice is
synthetic (Piper) and clean, so this is the easy case. The delay is from the end of the phrase to its last word as text.

| Setting | Delay, median | Delay, worst | Exact phrases |
|---|---|---|---|
| Pieces of 80 ms | 98 ms | 330 ms | 17 of 20 |
| Pieces of 160 ms | 124 ms | 421 ms | 17 of 20 |
| Pieces of 560 ms | 303 ms | 891 ms | 17 of 20 |

- The memory is 2.4 GiB. We take pieces of 80 ms: a longer piece does not help here.
- "stop" became "top" with each setting, "squat" became "fat" or "flat", and one "no" became "know". So the brain must
  train on the text that the hearing gives, not on perfect text. The word for an emergency stop needs its own test.

The sum, from three separate measurements: hearing 98 ms, brain beside its training 80 ms, and a wait of at most 100 ms for
the next plan. This is about 0.3 s in the usual case, against the gate of 0.5 s. The worst cases together are about 0.55 s.
The parts have not run together yet, so the gate is not passed yet.

## 5. The brain and its practice

`brain.py` is Qwen3.5-0.8B with a small output layer. Each 0.2 s it gets one picture (320x384, section 5.3), the words since the last touch, the
list of touched boards, and 11 numbers of the body: place, heading, height, speed, and hand. It gives one command: the place to stand,
low or not, a heading, a place for the right hand, and press or not. `Legs` in `words.py` turns the place into steps and does the press. `Legs` is not learned, and each
robot of the comparison uses it.

`practice.py` teaches it to obey, before any lesson. Robots run random routines with the person, and the person also says random words, so
that the robot obeys each word and not only the useful ones. The exact program gives the right command at each moment, also when the brain
drives and makes mistakes. In 35% of the attempts the words for each step are there as notes, for the comparison `notes`.

With no words and no notes, the robot leaves the board and waits. So a robot that does not know the next step shows it.

| | |
|---|---|
| Robots | 12 at one time, about 17 times real time, 87 labelled moments each second |
| SONIC | on the GPU: 6.6 ms for a plan against 45 ms or more on the CPU |
| GPU memory of the practice | 24 GiB with everything |

Gate before the lessons: with the person, the brain does the first touches of unseen scenes nearly always, and whole routines often. The
number of the gate is open.

A trap: `decode_jpeg` of torchvision 0.24 on the GPU damaged other memory on the RTX 5090, and the weights became NaN. Eleven of eleven
short runs failed with it, and three of three were good with decoding on the CPU. So the code decodes on the CPU.

### 5.1 Three practice runs that failed, and what they showed

| Run | Change | Result of the check (12 unseen scenes) |
|---|---|---|
| 1 | first form | weights NaN (the trap above) |
| 2, 92 minutes | decoding on the CPU | 0 routines, 0 touches |
| 3, 113 minutes | no last command in the input, the brain drives for 7 s at a time | 0 routines, 0 touches; some robots reach a board |

In run 2 the brain got its last command as input. The next command is nearly always the same as the last, so the brain learned to
repeat it. A robot that stood then stood for ever. The numbers on recorded data looked good for the same reason: 91% of the gaits right,
4 degrees of direction error, 4.6 cm of hand error. They are not the skill of the brain.

Run 3 has no last command in the input. On recorded data of the teacher the brain of run 3 has 78% of the gaits right, 10 degrees of
direction error in a walk, 18 to 29 degrees in a step, and 9 to 11 cm of hand error. Scenes that it never saw and scenes of the first
practice give the same numbers, so it does not remember rooms. When it drives, it walks to a board and then stands 0.5 to 0.9 m from
it, while the teacher says "walk" or "step".

Two causes are in the form of the command, not in the amount of practice:

- The command named a gait. One wrong "stand" does not change the picture or the body, so the next answer is "stand" again.
- The teacher used its last command to choose between "step" and "stand". When the brain drives, the brain cannot see that.

### 5.2 The command names a place (2026-12-17)

The command now names the place to stand. `Legs` walks to it, stops there, and squats there. `Legs` holds what a gait must remember,
so the teacher `obey` uses only the state and the words. The teacher names the place of the present stage at each moment: the line
in front of the board, then the place of the touch. So "stay here" is seldom the right answer. A robot that is 0.4 m from its place
still sees 0.4 m to go. The loss of the place is a squared error, so a brain that is not sure names a place on the way, and the robot
moves.

The exact program with the new command against the old one, same scenes, same person:

| Scenes | Old command | New command |
|---|---|---|
| 400 to 431 (used for the tuning) | 29 of 32 | 29 of 32 |
| 600 to 631 (new) | 29 of 32 | 28 of 32 |

Words and time for a routine are equal (46 to 47 words, 221 s). The failures are of the same two kinds as before: a touch beside the
spot, and no touch for 60 s.

### 5.3 The robot sees all round (2026-12-17)

The first practice with the new command (42 minutes) gave the first right touch: 1 touch in 12 scenes, no whole routine. The robots
move, and then they stand again. In two traced attempts the robot stands when the board of the step is 80 to 140 degrees to the side.

The camera saw 90 degrees ahead, and the brain has no memory. So a board at the side is not in the input at all. The teacher knows
each place and says "turn", but the brain cannot know to which side. The best answer that it can learn is the mean: the heading of the
body, and no step. No amount of practice changes this, with the old command or with the new one.

The picture now has two parts: the view ahead as before (320x320), and below it a strip of 320x64 with the views to the left, to the
back, and to the right. The real G1 has a sensor that sees all round, so the input is fair. The picture is 20% larger for the brain.
The loss of the heading is now a squared error, for the same reason as the place.

### 5.4 Each practice until now had a blind brain (2026-12-17)

The practice with the view all round (99 minutes) gave 0 routines again. In a traced attempt the robot stands 0.7 to 0.9 m from the
right board, with the right heading and the hand ready, while the teacher says "0.3 to 0.5 m ahead". All that it needs is in the
picture. So I gave the brain a black picture, and a picture of another moment. The command did not change in the second decimal.

| | Difference of the picture layers between two pictures | Difference of the command |
|---|---|---|
| Before any practice | 2.6 | 0.23 |
| After practice 5 | 0.29 | 0.00007 |

The picture reaches the model, and the pipeline is exact (the same numbers as the image processor of the model, to 6e-8). The cause
is the training. The first picture layer has weights near 0.005. Adam moves each weight by about the rate at each step, and there was
no warm-up. After the short test run of the first day the largest change of a picture weight was 0.001, and the picture layers told
pictures apart 70 times less. Each later run started from such weights or made its own.

So the results of sections 5.1 to 5.3 are results of a brain that had the words and the body only. The three faults found there are
real, and their fixes stay. They could not show an effect.

The fix:

- The picture layers do not learn. After a short run they are equal to the original, and the practice needs 13 GiB in place of 15.
- The rate of the other layers grows from zero in the first 200 steps.
- The practice starts from the original weights.
- Each round prints the loss of some samples, and their loss with the pictures of other samples. Equal numbers mean a blind brain.

### 5.5 The first practice of a brain that sees (2026-12-18)

Practice 6: 203 minutes from the original weights, 168000 labelled moments, 13 rounds. Checks on 12 unseen scenes during the run:

| Minutes | With speech: whole routines | With speech: touches | With notes: whole routines | With notes: touches |
|---|---|---|---|---|
| 42 | 0 | 0.2 | 0 | 0.0 |
| 85 | 1 | 3.5 | 0 | 1.1 |
| 132 | 8 | 10.1 | 0 | 2.3 |
| 180 | 4 | 7.9 | 0 | 4.0 |
| 203 | 8 | 9.8 | 0 | 4.1 |

The loss fell in each round after the first, to 0.24. With the pictures of other samples it is 12, so the brain uses the picture.
A check of 12 scenes is not exact: 4 and 8 routines are both possible for the same brain.

The last weights and the exact program on 36 scenes that no run used (700 to 735):

| | With speech | With notes |
|---|---|---|
| Brain | 23 of 36, 9.6 touches | 0 of 36, 5.4 touches |
| Exact program | 28 of 36, 10.8 touches | 25 of 36, 9.7 touches |

The exact program is the upper limit, and it is below 90%. So the gate "nearly always" must be read against it, and its own failures
(a touch 6 to 7 cm beside the spot, no touch for 60 s) limit each later result.

The failures of the brain with notes, in a second run on the same 36 scenes: 15 times it touched another board on the spot of that
board (less than 6 cm), 12 times it touched 6 cm or more beside a spot, and 9 times it did not touch for 60 s. The notes had the words
of all 12 steps, and the brain often took the note of another step. This is a fault of reading, and it makes the comparison `notes`
weak for the wrong reason. The text already has the number of the step, so the notes now show the words of the present step only.

### 5.6 The press is a signal (2026-12-18)

A practice of 6 hours from the weights of section 5.5 became worse: after 32 minutes 0 of 12 routines with speech, and the loss rose
from 0.33 to 0.68. I stopped it after 55 minutes. In two traced attempts the brain does all of the step right: it walks to the board,
turns, squats at a low board, and moves the hand as the words say. At "push" its hand stays 4 to 5 cm short, and the board does not
move.

The command named the place of the hand, and for a push this place was 4 to 10 cm ahead of the hand. The error of the brain is of the
same size. So the push was the one part of the task where a small error gives no result at all.

The command now has a signal "press". `Legs` then moves the hand ahead from its place at 0.1 m/s, in the direction of the heading,
until the signal ends. The brain names the place in front of the board and says when to press.

The exact program with the old push and with the signal, on the same 36 scenes (700 to 735):

| | With speech | With notes |
|---|---|---|
| Old push | 28 of 36 | 25 of 36 |
| Signal | 33 of 36 | 32 of 36 |

### 5.7 The practice with the press signal (2026-12-18)

Practice 8: 202 minutes from the weights of section 5.5, with the press signal and with the note of the present step only. The exact
program drives in the first round. I stopped it at 202 of 360 planned minutes, because the notes then got a new form (section 5.8).
Checks on 12 unseen scenes during the run:

| Minutes | With speech: whole routines | With speech: touches | With notes: whole routines | With notes: touches |
|---|---|---|---|---|
| 34 | 4 | 7.8 | 2 | 6.8 |
| 77 | 8 | 9.1 | 5 | 7.6 |
| 118 | 8 | 9.1 | 10 | 10.2 |
| 159 | 9 | 10.1 | 6 | 7.3 |
| 202 | 8 | 9.4 | 11 | 11.3 |

The loss fell from 0.41 to 0.16. The last weights on the 36 scenes that no run used (700 to 735):

| | With speech | With notes |
|---|---|---|
| Brain of section 5.5 | 23 of 36, 9.6 touches | 0 of 36, 5.4 touches |
| Brain of practice 8 | 27 of 36, 10.1 touches | 22 of 36, 9.1 touches |
| Exact program | 33 of 36 | 32 of 36 |

With speech, 8 of the 9 failures are "no touch for 60 s": the robot stands or searches, and it does not touch wrongly. With notes,
9 failures are a touch 6 to 14 cm beside a spot, and 5 are "no touch". With speech the person corrects the hand. With notes nobody does.

### 5.8 Notes as the robot heard them (2026-12-18)

A note of sections 5.5 to 5.7 was clean text that the program made from the hidden spot: "red, small left, push". A robot in a lesson
has only what it heard. So a note is now the list of the sentences of a person who talked the robot through the step, as the hearing
model gives them: "go to the read board behind you. a bit more to the left. yes push it". The words about the side ("behind you") are
old when the robot reads the note. Three notes of ten have a wrong first correction and its repair. One half of the practice attempts
has notes (before: 35%), and each practice attempt starts with a random heading and up to 15 cm from the middle of the mat.

The exact program with these notes on the same 36 scenes: 33 of 36 with speech and 30 of 36 with notes. A short test shows that the
brain of practice 8 already reads some of these notes. Practice 9 goes on from its weights with the new notes, for 4 hours.

### 5.9 Practice 9, and a push that the body does (2026-12-18)

Practice 9 ran for 261 minutes from the weights of practice 8. The loss fell from 0.24 to 0.08. On the 36 scenes its weights did 20 and
22 routines with speech and 21 and 25 with notes, in two runs. Different scenes failed in the two runs, so a failure is a rare slip
and not a scene that the brain cannot do. Each 100 steps had 4 to 5 failures. The exact program had 1 to 2.

The traces of the failed attempts show one cause. The place of the hand is right: the aim of the brain is 1 to 2 cm from the aim of the
exact program, also with notes. The moment of the push is wrong. The press output crosses 0 by a small amount (0.0 to 0.5; a sure press
is 4 to 7) before the hand is at its place, or while the robot still moves. The hand then hits the board some centimetres beside the
spot. The exact program had the same thin limit: it started a push with the palm up to 6 cm from the spot, and the task allows 6 cm.
In some poses the arm stays 3 to 6 cm from its aim.

Three changes, all in code that each robot and each person uses:

1. A press of the brain counts above the output 2 (`words.SURE`).
2. The push is a motion of the body (`Legs._push`). The command says only that the robot must push. The body starts the push when the
   robot stands still and the palm is within 3 cm of the line of the push. It keeps that line until the hand is back. A palm that
   leaves the line by 4 cm goes back and does not touch.
3. A step can take 120 s (before: 60 s). A push that does not start costs about 40 s, and the second try of the person then fits.

A fourth change did not work and is not in the code: a correction that moves the aim of the arm until the palm is at its place. The arm
code has such a correction already. Two of them make the arm swing, and the hand hits the board when the place is out of reach.

Whole routines of 36, on scenes 700 to 735, with the weights of practice 9 and no new practice:

| | exact program, speech | exact program, notes | brain, speech | brain, notes |
|---|---|---|---|---|
| before | 33 | 30 | 20, 22 | 21, 25 |
| change 1 | | | 28 | 27 |
| changes 1 and 2 | 30 | 32 | 27 | 28 |
| changes 1, 2, and 3 | 36 | 33 | 34 | 31 |

With change 2 a wrong touch becomes a push that does not start, and with change 3 the step gets a second try. The failures that stay
with notes are touches 6 to 12 cm beside the spot. Each number is one run of 36 scenes, and two runs of the same setting differ by up
to 4.

### 5.10 Two views: all round, and forward only (2026-12-19)

Munish decided on 2026-12-18 to compare two views ("I guess we can A/B test 360 view vs only forward."). Two brains practise for 4
hours each, from the original weights, with the code of commit `5d69101` and the same seeds. The first gets the forward camera only
(`--view ahead`: the strip with the views to the sides and to the back is black). The second gets the view all round. Then each does
the 36 scenes 700 to 735.

| view | whole routines with speech | touches of 12, speech | whole routines with notes | touches of 12, notes |
|---|---|---|---|---|
| forward only | 32 of 36 | 11.4 | 29 of 36 | 10.7 |
| all round | 32 of 36 | 11.4 | 23 of 36 | 9.6 |

Checks on 12 scenes during the practice, speech and notes, at about 40, 80, 120, 160, 200, and 240 minutes:

| view | 40 min | 80 | 120 | 160 | 200 | 240 |
|---|---|---|---|---|---|---|
| forward only | 0, 0 | 0, 0 | 5, 2 | 8, 4 | 11, 12 | 10, 6 |
| all round | 5, 1 | 2, 0 | 10, 9 | 7, 8 | 8, 8 | 9, 9 |

- The view all round gives no gain in this task. With speech the two brains are equal. With notes the brain with the forward view is
  ahead by 6 routines of 36. Two runs of one setting differ by up to 4 (section 5.9), so this is not a clear difference.
- The brain with the view all round starts to touch earlier in the practice (5 of 12 at 40 minutes against 0). After 4 hours the
  difference is gone.
- Each view has one practice and one measurement. A claim about the views needs more than one practice for each view.
- Both brains practised with the push of section 5.9 from the start. After 4 hours they do 32 of 36 routines with speech. The
  practice before needed 11 hours in three runs for 34 of 36.

### 5.11 A push that does not land gets a new start (2026-12-19)

The failures of the robot with notes alone are mostly stalls at one step of a room (`LESSONS.md` section 9.9). The hand pushes beside
the board or in front of it, and the body keeps the same push until the time is over. The body rule `Legs` now counts the time of a
push at one place. After `AGAIN` = 10 s with no end, the body takes the hand back, steps back from the place for at most `AWAY` = 8 s,
and starts the approach again. A new place starts the count again. The rule is part of the body, as the push of section 5.9. It is
the same for each arm and each person, and no brain learns it.

| who acts, scenes 700 to 735 | whole routines with speech, before and after | whole routines with notes, before and after |
|---|---|---|
| the exact program | 36 and 36 | 33 and 33 |
| the brain of practice 9 | 34 and 35 | 31 and 31 |

- The rule does no harm on the scenes of the practice. It gives no gain there: the failures on these scenes are touches beside the
  spot, not stalls.
- The gain is in the lessons, where the robot acts alone from notes in a hard room: 14 stalls against 63 (`LESSONS.md` section 9.9).
- The person that shows has an own step back in `practice._show`. Two rules for one fault stay until the showing arm runs again.

### 5.12 A second practice of each view (2026-12-22)

The comparison of section 5.10 again: 4 hours of practice for each view from the original weights, then the 36 scenes 700 to 735.
The code is that of commit `d05938f`, so the body has the step back of section 5.11. The first practices did not have it.

| view | practice | whole routines with speech | whole routines with notes |
|---|---|---|---|
| forward only | first | 32 of 36 | 29 of 36 |
| forward only | second | 31 of 36 | 26 of 36 |
| all round | first | 32 of 36 | 23 of 36 |
| all round | second | 29 of 36 | 22 of 36 |
| forward only | both | 63 of 72 | 55 of 72 |
| all round | both | 61 of 72 | 45 of 72 |

- With speech the two views are equal: 63 against 61 of 72.
- With notes the forward camera is ahead in both practices, by 6 and by 4 routines of 36. In the lessons it is ahead too (`LESSONS.md`
  section 9.16). Two runs of one setting differ by up to 4, so two practices do not prove a gain of the forward camera.
- In no measurement does the view all round give a gain. The strip with the views to the sides and to the back costs input and
  gives nothing in this task. Munish decides if the paper keeps the comparison and which view the next brains get.

## 6. What is open

- The first lessons run with the weights of practice 9 (`LESSONS.md`).
- The goal "80% of whole routines alone" is near the ceiling of the task: the exact program does 33 of 36 with notes. Munish decides if
  the goal stays.
- The lessons use the weights of practice 9. The two brains of section 5.10 practised with the push of section 5.9 and are not
  yet in a lesson.
- The view all round gives no gain in two practices for each view (section 5.12). Munish decides if the paper keeps the comparison.
- The words of the practice are the texts that the hearing model gives for 325 sentences, each from 8 random voices with some noise
  (`heard.py`, `heard.json`): 80% exact, 0.5% silent, and 15% of the color words wrong ("red" becomes "read"). The voices are
  synthetic.
- The comparison `notes` can be strong: the order and the rough spots are easy to write down. If it is as good as the lessons, the claim
  about training falls (`PLAN.md` section 3b).
- The room has no obstacles. The task "Writing" is not started.
