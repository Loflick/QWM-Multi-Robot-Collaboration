# The lessons: talking against showing on the humanoid

Status: draft design of 2026-12-17, written before any code and before any result. `PLAN.md` section 4 orders this test and has its
gate. The task is in `ROUTINE.md`.

## 1. The question

A robot that understands words meets a routine that only one person knows. How much time of this person does it need until it does the
whole routine alone, with the person silent? We compare live speech, late speech, showing, and notes.

## 2. One lesson

- One seed is one room with one routine: the places, the order, and the hidden spots stay the same in all attempts. The robot starts each
  attempt on the mat, with a random heading and a small random shift.
- All arms start from the same practised brain (`practice.py`). It never saw this room.
- The robot tries the routine again and again. An attempt ends at a wrong touch, at a fall, after 60 s without a touch, or when the routine
  is complete.
- After each 5 minutes of human time, the robot does 12 attempts alone in the same room, with other starts. These attempts cost no human
  time and give no training.

## 3. The arms

| Arm | What the person does | What the robot keeps | Weights change |
|---|---|---|---|
| `live` | Speaks when the robot visibly needs it | Its own commands while it obeyed | During the attempt |
| `live_late` | The same | The same | After the attempt |
| `after` | Watches. Then says one sentence for each wrong part, at most 5, with the exact moment | The commands that the brain gives when it gets these words at these moments | After the attempt |
| `show` | Takes the control when the robot visibly needs it | The commands of the person | During the attempt |
| `notes` | Speaks as in `live` | The words of each step as text in the input | Never |

One rule gives the label in all arms that train: **the input without the words of the person, and the command that was right at that moment.**
In `live` this is the command of the robot itself with the words in its input. So the robot learns to do alone what it did with help.
A moment in which the robot acted alone and the person did not object also counts.

All arms get the same number of training steps for each labelled moment, the same batch, and the same share of old practice samples. The
old samples keep the robot from forgetting how to obey.

## 4. The person

The person sees the robot and not its commands. It speaks, or takes the control, when one of these is visible:

| What the person sees | What it says |
|---|---|
| The robot stands for 2 s and its hand is not at a board | "go to the red board, behind you" |
| The robot is closer than 1.2 m to a wrong board and faces it | "no, the red one, on your left" |
| The hand is still in front of the right board, beside the spot | "higher", "a bit left" |
| The hand is still in front of the spot for 1.5 s | "push" |
| A push or a search takes longer than 20 s | "step back" |

- The reaction is 0.5 s or 1 s, then the time to say the words, then the text as the hearing model gives it, with its errors.
- In some runs each tenth word is wrong.
- The person who shows reacts with the same delay. It moves the robot through the same limiter. Two qualities: exact, and with an error
  of 3 cm at the hand and 10 degrees in the direction.

Human time is the time of watching, plus the time to say sentences after the attempt. A second of showing counts c times, and each result
is given for all c from 1 to 10. The sources for c are in `TALK_TEST.md` section 4.

## 5. What decides

The main measure is the human time until the silent robot does 80% of the whole routines. The rules of `PLAN.md` section 4 hold. Two more
rules, written now:

1. If `notes` needs the same or less human time than `live`, the claim about training falls, and the paper says so.
2. Before the test: the practised brain alone solves less than 50% of the routines (it must need the lesson), and with the person it solves
   more than 90%. If not, there is no test.

Because rule 1 can end the claim, `live` and `notes` run first, with 3 seeds. These seeds are for the design and do not count later.

## 6. What can go wrong

| Failure | Answer |
|---|---|
| The robot forgets how to obey during a lesson | Old practice samples in each batch. Check obedience after each lesson |
| The words arrive late, so the first moments have the wrong label | A moment counts as approved only if no word arrives in the next 2 s |
| The robot learns from its own wrong commands while it obeys | It is part of `live`, and the paper reports it. `show` with errors has the same problem |
| `notes` gets perfect text and `live` gets heard text | `notes` gets the heard text too. The practice must then use heard notes |
| The lesson needs too much GPU time | See section 7 |

## 7. Cost on this machine, estimated

One lesson has 30 minutes of human time and about 9000 labelled moments. One training step of 16 samples takes about 0.25 s. With one step
for each 4 moments, the training takes 10 minutes, the robot time 10 minutes, and the attempts alone 10 minutes. So one arm with one seed
takes about 30 minutes, and 5 arms with 10 seeds take about 25 hours for one routine length. The measurement of the first lesson replaces this
estimate.

## 8. Open, for Munish and Logan

- Is the routine with hidden spots the right first task? The order alone can be said in one sentence (`ROUTINE.md` section 1).
- Who are the real people later, and does the university have a rule for tests with people?
