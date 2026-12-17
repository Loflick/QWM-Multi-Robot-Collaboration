# The two-day test: talking against showing in the 2D world

Status: stopped by Munish on 2026-12-17 ("Drop the 2D and do the humanoid."). The test has no result about talking and showing. The arms, the
human time, and the gate of sections 3 to 5 move to the humanoid. The code is in the history: `humanoid/talk_test.py` at commit `15013b1`.

## 1. The question

At equal human time, does live speech teach a changed task faster than showing, and faster than the same speech after
the attempt? And for which kind of change?

Prior work that came up after the plan was accepted, read in part:

- Zero2Skill (arXiv 2607.14047, July 2026, a real arm): language feedback needs 4.8 minutes of human time for 50 episodes
  and full teleoperation needs 30.0, with the same final success. So "language saves human time" is known for an
  autonomous system that collects data. It is not live speech that trains the policy during the motion.
- RT-H (arXiv 2403.01823): training on language corrections beats training on teleoperated corrections, at an equal count
  of episodes and not at equal human time.

So a plain "talking wins" is a weak claim. The open part is when it wins. This test has three kinds of change for that.

## 2. The world and the routines

Munish set this on 2026-12-16: "These all have to be long horizon complex tasks though." So only the long routines give results.

The world is Deliver of `qwm/workshop.py`, body `omni`, 3 crates, no pillar, 0.25 s for a step. It has six marks: three spots, and three
homes where the crates start. A routine has rounds. In each round each crate goes to one mark that only the person knows. When the
round is complete, a light changes and the next round has another order. Three more facts are hidden:

- There is a wall with a door. The robot does not see the wall.
- The true place is 0.7 m to the left of each mark.
- The robot sees the light, but it does not know what the light means.

| Routine | Deliveries | Time with exact words | Words | Solved with exact words |
|---|---|---|---|---|
| `routine3` | 3 | 31 s | about 38 | 99% |
| `routine6` | 6 | 60 s | about 74 | 98% |
| `routine12` | 12 | 120 s | about 148 | 96% |

The numbers come from 256 scenes each. An attempt ends after 75, 135, or 255 s. The order of the crates inside a round is free.

The robot sees its place, the crate that it holds, the light, the gap to each crate and each mark, and the gap of each crate to each
mark. Small gaps come in a second, finer scale.

Before the test the robot learns two things:

- The base task with no word: crate k goes to spot k, there is no wall, and the light means nothing.
- 15 words: crate 1 to 3, spot 1 to 3, home 1 to 3, door, left, right, up, down, drop. A word holds until the next word. The practice
  uses random plans, with and without the wall. The robot never acts there without a word.

The robot has two parts. The body turns a word into a motion and stays fixed after the practice. The habit picks the word when
nobody speaks. All arms train only the habit, with the same loss on the action. So a shown action and an obeyed word give the
same kind of label.

Three short tasks, `swap`, `door`, and `shift`, change one fact each. They only find faults of the code and are never a result.

## 3. The arms

| Arm | The person | Weights change |
|---|---|---|
| `live` | Speaks when the robot is wrong, until the crate is taken or delivered | At each step |
| `live_late` | The same | After the attempt |
| `after` | Watches. After the attempt, says one sentence for each wrong part, at most 5, with the exact moment | After the attempt |
| `show` | Takes the control when the robot is wrong, until the crate is taken or delivered | At each step |

- In `live`, `live_late`, and `after` the label is the action of the robot itself with the word in its input. In `show` it is the
  action of the person.
- The person speaks 0.5 or 1 s after the robot is visibly wrong. In some runs each tenth word is a wrong word.
- The person who shows reacts in 0.25 s and acts on the present state, with no noise or with noise of 0.3. This favours
  `show`.
- `after` stops an attempt that is wrong for 10 s, so that it does not waste the time of the person.
- One training step for each label in all arms, with the same batch. 10 seeds for each arm.

## 4. Human time

Human time is the time of watching, plus 1.5 s for each sentence after an attempt. A second of showing counts c times.
c stands for a slower motion under remote control, the equipment, and the resets. Each result is given for all c.

Sources for c on a humanoid. They compare remote control with a person who does the task alone, so they are a guide only:
EgoHumanoid-V2 (arXiv 2609.37181) has 2.92 and 5.45 on two tasks and 4.2 on average. DexViTac (arXiv 2603.17851) has 112.3 s
against 13.1 s for hands. TWIST2 (arXiv 2511.02832) collects 100 demonstrations in 15 minutes, so c can also be near 1.

## 5. Measure and gate

The main measure is the human time until the silent robot does 80% of the whole routines without a fault (100 scenes for each run). A
run that does not reach it in the budget counts as "not reached", and its time is the budget. The second measure is the share of
the deliveries that the silent robot does.

Checks before the runs count: the silent robot solves less than 50% of each routine, and the robot with perfect words solves more
than 90%. If a check fails, the routine is changed and the change is written here.

Go on with the hypothesis if 1 and 2 hold:

1. `live` needs at least 25% less human time than `after`, at both delays, on `routine12` and on one more length.
2. `live` needs less human time than `show` with noise at a c of 2.9 or less, on `routine12` and on one more length.
3. The prediction about length: the human time of `after` divided by the human time of `live` is larger on `routine12` than on
   `routine3`, at both delays. If only 3 fails, live speech helps, but not more for a longer task, and the prediction is dropped.

Also written down: the help for each attempt (seconds with a word or with the person in control), which shows if the help fades; and
`live` against `live_late`. If they are equal, the weight change during the motion is not a part of the claim.

## 6. What this test cannot show

`after` has a limit of 5 sentences and stops a stuck attempt. A long routine then shows only its first steps at the start. This is
the reason for rule 3, and it is also a choice of this design. A person who resets the robot to a later step is not tested.

The person is a script, the words are perfect text, and the world is flat. The test can end the idea. It cannot prove it for a
humanoid. The result for `show` depends on c, and c is not measured here.

## 7. Faults of the first versions

No GPU run used them.

- The robot practised too few pairs of a crate and a spot. With words it solved 0% of `swap`. Now the plans are random.
- The person said "drop" only within 0.2 m of the true place. The task accepts 0.35 m, so the robot and the person waited for
  each other. Now the limit is 0.3 m.
- 12,000 practice steps were not enough. Now there are 24,000.
- One network learned the motion and the plan together. It needed more than 100,000 exact labels for `swap`, and 15 minutes of a person
  give about 1,200. No arm learned anything. Now the body is fixed and only the habit learns.

- The loss had almost no gradient for a habit that is sure and wrong. Now it is the likelihood of the action under all words.
- The robot forgot its good steps, because it trained only on faults. Now a step with no visible fault counts as approved, in all arms.
- The person stayed silent when the robot went back and forth. Now the person also helps after 20 s with no delivery.
- The habit read raw coordinates. Now it reads facts, such as "crate 2 is at spot 3", as a trained eye gives them.

## 8. Results

There is no result about talking and showing. The test is not ready, and no GPU run started.

State on 2026-12-17, 00:05. One seed on the CPU, 15 minutes of robot time, 4 training steps for each label. Share of the deliveries that the
silent robot does after the lessons, with the full success in brackets:

| Task | `live` 0.5 s | `after` | `show` | `show` with noise | Full success with perfect words |
|---|---|---|---|---|---|
| `swap` (a check) | 49% (14%) | 41% (0%) | 48% (2%) | 70% (45%) | 79% |
| `door` (a check; 49% to 58% before the lessons) | 46% (23%) | 26% (10%) | 44% (23%) | 47% (30%) | 96% |
| `shift` (a check) | 31% (10%) | 13% (0%) | 8% (1%) | 33% (3%) | 99% |
| 6 deliveries, only the order is hidden | 17% (0%) | 11% (0%) | 23% (0%) | 17% (0%) | 60% |
| 12 deliveries, only the order is hidden | 5% (0%) | 1% (0%) | 8% (0%) | 7% (0%) | 44% |

Two checks fail. No arm comes near 80% on a routine, and the robot with perfect words is under 90%. On `door` the lessons even make the
robot worse. So a difference between arms in this table means nothing.

The cause, as I read it: the robot starts from almost nothing. It never saw a routine with a hidden order before the lessons, so it must
learn in 15 minutes what a routine is, and not only this routine. A child and a large trained model already know that.

Proposal, not decided: before the lessons the robot practises many random routines from scripted words, with no person. The lessons then
teach only the new routine. This also gives the `notes` robot of `PLAN.md` section 3b. Limit: one day of work, on the CPU. If it fails
too, the 2D test is dropped and the question moves to the humanoid with a trained model.
