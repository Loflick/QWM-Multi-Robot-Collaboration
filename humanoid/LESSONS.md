# The lessons: talking against showing on the humanoid

Status: design of 2026-12-17, changed on 2026-12-18 before the first lesson. No lesson has run. `PLAN.md` section 4 orders this test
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

## 8. Open, for Munish and Logan

- Is the routine with hidden spots the right first task? A note can hold all of it (section 5.1).
- Who are the real people later, and does the university have a rule for tests with people?
