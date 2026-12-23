# Labels that shorten the training (2026-12-16)

Status: built, and the pilot ran (sections 8 and 9). It shows no shorter training. Sections 1 to 7 were
written before the build. Section 10 is the second pilot: two other ways to use the label. Neither meets its
gate. Section 11 is the follow-up for the second machine, not run yet.

## 1. The question

Munish set the goal on 2026-12-16 (`LABELS.md` decision 44): each robot can train to completion, and
the question is how quickly. So the labels act during the training, and the measure is the cost to
reach a given success. The pilot (`STUCK_PILOT.md`) and the plain second tries (`SECOND_TRY.md`) used
robots whose training had ended. They do not answer this question.

## 2. What the plain training shows

The logs of the 15 plain trainings on the first machine (seed 0, 256 scenes at once, one evaluation
of 512 scenes each 500 steps). A level is reached when the mean of 4 evaluations in a row is at or
above it, because one evaluation is noisy.

| Task | Body | Steps to 0.80 | Steps to 0.90 | Minutes to 0.90 | Steps to 0.95 |
|---|---|---|---|---|---|
| Deliver | `omni` | 4,000 | 6,500 | 12 | 9,000 |
| Deliver | `diff` | 5,000 | 7,000 | 13 | 11,500 |
| Deliver | `car` | 8,500 | 11,500 | 19 | 13,000 |
| Deliver | `reach` | 7,500 | 13,000 | 24 | not reached |
| Deliver | `fork` | 7,500 | 11,500 | 22 | 30,000 |
| Route | `omni` | 3,500 | 4,000 | 10 | 5,000 |
| Route | `diff` | 4,000 | 5,000 | 13 | 5,000 |
| Route | `car` | 7,000 | 9,500 | 19 | 17,500 |
| Route | `reach` | 9,500 | 18,500 | 44 | not reached |
| Route | `fork` | 6,500 | 12,500 | 30 | 35,000 |
| Cook | `omni` | 4,000 | 4,500 | 8 | 5,500 |
| Cook | `diff` | 5,000 | 5,500 | 10 | 6,500 |
| Cook | `car` | 9,500 | 10,500 | 17 | 15,500 |
| Cook | `reach` | 6,000 | 13,500 | 25 | 17,500 |
| Cook | `fork` | 6,500 | 11,000 | 20 | 12,000 |

A training on Deliver has about 2,500 to 5,400 failed episodes in its first 20,000 steps (an estimate
from the logged success and episode length). At the end of the training a body fails 25 to 88 of
2,048 scenes. So the failures that a label can use are in the training.

## 3. The method

1. The robot trains as in the plain training: sampled actions, the same learner, the same prior data.
2. An episode ends as failed. The labeller gives it labels from the list.
3. The next episode of that row is the same scene from its start, and not a new scene. The penalties
   of its labels are on. With a penalty on, the robot takes the action with the least cost among its
   own sampled action and 8 more samples of its policy.
4. A retry that fails gets labels again, and the penalties add up (decision 33). After the third
   failed retry, or after a success, the row gets a new scene.
5. Each attempt goes into the replay buffer as it does today. The learner then learns from the
   corrected attempt. This is the step that makes the training shorter, if the idea holds.

The evaluation has no penalty and no label. It measures what the robot learned.

The same draws (the other half of decision 33) do not exist here: 256 rows share one random stream,
and the policy changes at each step. A retry has the same scene and other draws.

## 4. The arms

| Arm | Retry of a failed scene | Penalty in the retry | What it answers |
|---|---|---|---|
| A, plain | no | no | the cost today |
| B, retry only | yes, at most 3 | no | does more practice on failed scenes help by itself |
| C, label | yes, at most 3 | of the labels | does the label make the training shorter |

The result of the labels is C against B. C against A alone does not show that the label is the cause.
Arm B is the "strong plain baseline" of `LABELS.md` section 5. A shuffled label (the same section)
needs two or more labels with a penalty, so it waits for the list.

## 5. The measure

- Main: steps until the mean of 4 evaluations in a row reaches 0.90. Each of the 15 trainings above
  reaches 0.90, and two do not reach 0.95. Steps of a retry count like each other step.
- Second: the mean evaluation success over the first 20,000 steps. It uses the whole curve and does
  not depend on one level.
- Third: minutes of the clock to 0.90, with the time of the labeller and of the penalty in it. Fewer
  steps with more minutes is not a shorter training.
- A run that does not reach 0.90 in 20,000 steps counts as "not reached", and not as 20,000.

## 6. Parts to build, and their failure modes

| Part | What it does | Failure mode and answer |
|---|---|---|
| World | Keeps the start state of each row. At a reset, a retry row gets its start state back | The retry is not the same scene: a test compares the state in full. A plain run must draw the same scenes as today: the golden test |
| Labeller | Reads the frames of the failed episode with the exact written tests | A hosted model needs a request for each failure, thousands for each training. The first pilot sends none |
| Motion model | The penalty reads the predicted pose (decision 19). The network changes at each step, so a model trained once becomes stale | It trains along with the robot on the replay buffer and does not change the robot. The log gives its error. No penalty is on while the error is above the limits of the hook |
| Buffer | No change | The penalty picks actions that the policy rates as less likely. The learner is off-policy, so this is allowed, but it can slow the learner: arm B shows it |
| Stop and restart | As `train.py` today: a stopped training starts again from step 0 | No partial result is read |

Arm A with the new code must give the log of the plain training in its first evaluations. If not, arm
A runs again with the new code.

## 7. The pilot

- Deliver, body `reach`: the slowest body on Deliver to 0.90, and a body for which the draft penalty
  seemed to help in `STUCK_PILOT.md`. This is a choice in favour of the idea. A gain here needs a check
  on other bodies. No gain here is bad news for the idea.
- The label `stuck` with the draft penalty (decision 42). The list is not final.
- Arms A, B, and C with the training seeds 0, 1, and 2, each 20,000 steps. Arm A with seed 0 exists.
  That is 8 new trainings of about 37 minutes, about 5 hours of GPU time on the first machine.
- How much the steps to 0.90 change from seed to seed is not known. Three seeds show a large effect
  only. The pilot decides if more seeds and bodies are worth the time. It is not a result for the paper.

## 8. The build (2026-12-16)

Munish gave the go and replaced decision 3 (`LABELS.md` decision 45).

- `jev/workshop/practice.py`: the world with retries, the motion model that trains along, and the counts.
  `scripts/train.py --practice {none,retry,label}` uses it. The arms A, B, and C are these three values.
- `jev/workshop/practice_runs.sh` runs the trainings, and `jev/workshop/practice_summary.py` gives the
  measures of section 5.
- The exact written tests label the failures. Only `stuck` has a penalty. The other labels are counted.

Checks before the pilot, on the GPU with `reach` on Deliver and seed 0:

- `--practice none` gives the log of the plain baseline digit for digit in its first 1,000 steps. So the
  saved baseline of seed 0 is arm A of seed 0.
- The motion model is below its limits (0.05 m and 0.08 m) before step 1,000 and has an error of 0.026 m
  and 0.038 m at step 2,000. Another body needs its own check.
- Arm C takes about 8% more time for each step than arm A.
- In the first 2,000 steps only 1 to 5 of about 256 to 512 failures in 500 steps have the label `stuck`.
  So the penalty acts late in the training. If `stuck` stays rare, arm C is almost arm B, and the pilot
  cannot show a gain of the label. The log counts this.

## 9. Results (2026-12-16)

**The labels do not make the training shorter in this pilot.** The label arm reaches 0.90 later than the
retry arm in two seeds and at the same step in one. `jev/workshop/results/faster_training_reach.json` holds the
numbers and the evaluation curves. The run used commit `43822e2` and took 5 hours.

| Measure | Seed | A, plain | B, retry only | C, label |
|---|---|---|---|---|
| Steps to 0.90 | 0 | 13,000 | 16,000 | 16,500 |
| | 1 | 15,000 | 13,000 | 13,000 |
| | 2 | 13,500 | 12,000 | 12,500 |
| | mean | 13,833 | 13,667 | 14,000 |
| Mean success over 20,000 steps | 0 | 0.728 | 0.723 | 0.730 |
| | 1 | 0.736 | 0.744 | 0.732 |
| | 2 | 0.736 | 0.744 | 0.727 |
| | mean | 0.733 | 0.737 | 0.729 |
| Minutes to 0.90 | mean | 25.5 | 24.7 | 26.4 |

One evaluation step is 500 training steps, so a difference of 500 is the smallest that the log can show.
The seeds of one arm differ by 2,000 to 4,000 steps. Three seeds cannot exclude a small gain or a small
loss. They show no large gain, and the pilot looked for a large one (section 7).

The arms are also close in the early part. Each of the nine trainings reaches 0.60 between steps 4,500
and 5,000.

### The penalty helps the retry

Success of the first retry of a failed scene, range of the three seeds:

| Training steps | B, retry only | C, label |
|---|---|---|
| 0 to 5,000 | 13% to 17% | 19% to 27% |
| 5,000 to 10,000 | 52% to 55% | 78% to 79% |
| 10,000 to 20,000 | 65% to 68% | 77% to 80% |
| All | 41% to 44% | 55% to 60% |

So the label and its penalty repair more scenes at the first retry, in each seed and in each part. This
comparison is between robots that trained apart. The repair does not become faster learning.

### What the counts say about the cause

- The label `stuck` is not rare. It is 29% to 31% of the labels of arm C. The expectation of section 8 was
  wrong: it came from the first 2,000 steps only.
- The motion model is below its limits from step 1,500 on, and its error stays below 0.032 m and 0.049 m.
- A penalty is on in 7% to 8% of the training steps of arm C, and it changes the action in about half of
  them. So the label changes 3.5% to 3.9% of the actions in the training data.
- Retries are not rare early: they are about half of the attempts that end in the first 5,000 steps. Arm B
  has no clear gain from them. So more practice on failed scenes does not shorten this training by itself.

The cause is not tested. The small share of changed actions is one possible cause. Another is that the
learner gets little new information from a repaired attempt.

### Limits

One body, one task, one label, a draft penalty, the exact labels of the written test, and three seeds.
The result is about this method. It does not speak about a label that the learner reads directly.

## 10. The next pilot: two other ways to use the label (2026-12-16)

Munish ordered both (`LABELS.md` decision 46). This section was written before the runs.

### The arms

| Arm | Retry | What the label or its penalty does | What it answers |
|---|---|---|---|
| D, `always` | no | The `stuck` penalty is on in each scene of the training, from the step at which the motion model is ready | Can this penalty shorten the training at all, when it changes many more actions |
| E, `learn` | no | No penalty. The label changes what the learner reads: the steps of a failed episode from its label on get the value 0 | Can the learner use the place of the fault directly |

Both compare with arm A of section 9 (plain, the same three seeds). Neither has a retry, so arm B is not
their comparison. Arm D uses no label to decide anything. It is a ceiling test of the penalty.

### How arm E works

The critic learns the value of a step from the value of the steps after it. An episode that fails ends by the
time limit, and the learner then continues with its own estimate of the last state. So no step of a failed
episode tells the critic that nothing follows. The label gives the step at which the robot got stuck. From
that step on the episode earned 0, so 0 is its true return. The code sets `terminated` for these steps in the
buffer, and the learner reads that as "no value follows". A step whose 5-step window reaches a marked step
gets the value 0 too. The learner, the reward, and the scenes do not change.

| Failure mode | Answer |
|---|---|
| The value of a marked state becomes too low, because a solved episode through the same state uses the estimate of the critic and a failed one uses 0 | Accepted for the pilot. A loss against arm A shows it |
| The wrong steps get the mark | A test compares the marked steps with the label step, and the target of the learner |
| The collection changes by itself | A test: before the learner updates, the actions are those of a plain training |
| In arm D the robot learns the value of actions that the penalty chose, and the evaluation has no penalty | Accepted: this is the question of arm D |

### The pilot and its gate

- `reach` on Deliver, seeds 0, 1, and 2, 20,000 steps each: 6 trainings, one after the other.
- The measure is section 5.
- The gate, set before the runs: an arm goes on if it reaches 0.90 before plain in each of the three seeds and
  by 2,000 steps or more on average. Section 9 shows that a smaller difference is inside the spread.
- A gain of arm E needs a control before any claim: the same count of marks at places that no label gave. The
  control shows if the place matters or only the mark.

### Results

**No arm meets the gate.** `learn` comes near it, and `always` makes the training worse. The six trainings ended on
2026-12-17 at 01:07, at commit `11ec178`. `jev/workshop/results/faster_training_direct_reach.json` holds the numbers.

| Measure | Seed | A, plain | E, `learn` | D, `always` |
|---|---|---|---|---|
| Steps to 0.90 | 0 | 13,000 | 11,500 | not reached |
| | 1 | 15,000 | 11,500 | not reached |
| | 2 | 13,500 | 13,500 | not reached |
| | mean | 13,833 | 12,167 | |
| Minutes to 0.90 | mean | 25.5 | 23.9 | |
| Mean success over 20,000 steps | 0 | 0.728 | 0.742 | 0.676 |
| | 1 | 0.736 | 0.750 | 0.692 |
| | 2 | 0.736 | 0.744 | 0.697 |
| | mean | 0.733 | 0.746 | 0.689 |
| Mean of the last 4 evaluations | 0 | 0.916 | 0.938 | 0.794 |
| | 1 | 0.909 | 0.948 | 0.833 |
| | 2 | 0.918 | 0.924 | 0.849 |

- `learn` is 1,667 steps earlier on average, and the gate needs 2,000. It is not earlier in seed 2, and the gate
  needs all three seeds.
- `learn` has a higher mean success and a higher end than plain in each seed. The gate does not count these two
  measures, so they are a reason for more seeds and not a result.
- Plain seeds differ by 2,000 steps, and the arms of section 9 by up to 4,000. A gain of 1,667 can be chance.
- No run of this pilot has the control `end`. A real gain of `learn` can still come from the mark and not from the
  label.
- `always` changes 37% of the actions in the training, and the robot learns less. The ceiling test fails, so more use
  of this draft penalty does not shorten the training.

The condition of Munish for the follow-up is met: section 11 goes to the second machine, and the first machine
goes to the humanoid (`humanoid/PLAN.md`).

## 11. The follow-up on the second machine (prepared on 2026-12-16)

Munish ordered this follow-up for the case that section 10 gives no clear signal. This section was written
while the trainings of section 10 ran, with one of the six known (`learn`, seed 0).

Two questions are open after section 10, whatever it shows. Three seeds cannot show a gain below about 2,000
steps. And a gain of `learn` can come from the mark alone, with no use of the label.

| Arm | What the learner reads of a failed episode | What it answers |
|---|---|---|
| `none` | As today | The cost today, on this machine |
| `end` | Its last step has the value 0. No label | Is a failure mark without a label enough |
| `learn` | The steps from the label `stuck` on have the value 0 | More seeds of arm E |
| `learnall` | The steps from the first of all three labels on have the value 0 | Does a label that comes earlier in the training help more |

- Why all labels: in the first 4,000 steps of `learn` seed 0, 191 labels are `stuck` and 580 are `fumbles`.
- `reach` on Deliver, seeds 3, 4, 5, and 6, 20,000 steps each: 16 trainings. All arms of a seed run on the second
  machine (decision 27), so the comparison is inside one machine.
- The gate, set before the runs: a signal is `learn` or `learnall` at 0.90 at least 1,500 steps before `none` and
  before `end` on average, and before both in at least 3 of the 4 seeds.
- If no arm meets the gate, the label work on Deliver stops.
- The labels are draft labels of the exact written tests. No model gives a label here.

## 12. Result of the follow-up (runs of Logan, 2026-12-18; scored on 2026-12-22)

Logan ran the 16 trainings on the second machine. The record of the runs is on branch `jev-logan` in
`jev/workshop/results/faster_training_followup/` (`REPORT.md`, one `train_belief.jsonl` for each training).
That report has the versions and the times and no scoring. This section scores the runs with the measures of
section 5. Each training has 40 evaluations, one each 500 steps.

| Measure | Arm | Seed 3 | Seed 4 | Seed 5 | Seed 6 | Mean |
|---|---|---|---|---|---|---|
| Main: steps until 4 evaluations in a row have a mean of 0.90 | `none` | 12,500 | 12,000 | 20,000 | 14,500 | 14,750 |
| | `end` | 12,000 | 13,000 | 14,500 | 12,000 | 12,875 |
| | `learn` | 13,500 | 11,000 | 11,000 | 12,000 | 11,875 |
| | `learnall` | 11,000 | 10,000 | 11,500 | 10,000 | 10,625 |
| Second: mean evaluation success over 20,000 steps | `none` | 0.728 | 0.743 | 0.704 | 0.739 | 0.729 |
| | `end` | 0.716 | 0.753 | 0.727 | 0.742 | 0.735 |
| | `learn` | 0.724 | 0.754 | 0.729 | 0.744 | 0.738 |
| | `learnall` | 0.753 | 0.765 | 0.752 | 0.761 | 0.758 |
| Third: minutes of the clock to the main level | `none` | 45 | 44 | 73 | 54 | 54 |
| | `end` | 44 | 48 | 149 | 44 | 71 |
| | `learn` | 49 | 40 | 43 | 46 | 44 |
| | `learnall` | 40 | 37 | 44 | 36 | 39 |

- `learnall` meets the gate of section 11. It is 4,125 steps before `none` and 2,250 steps before `end` on
  average, and it is before both in 4 of the 4 seeds. The gate needs 1,500 steps and 3 seeds.
- `learn` does not meet the gate. It is 2,875 steps before `none` and only 1,000 steps before `end`, and in
  seed 3 it is behind both.
- `learnall` has the highest mean success in each seed and the fewest minutes in three of the four seeds.
- The control `end` is 1,875 steps before `none` on average. A part of the gain comes from the failure mark
  alone. The part that needs the label is the 2,250 steps between `end` and `learnall`.

Limits of this result:

- `none` reaches the level in seed 5 only at the last evaluation. Without seed 5, `learnall` is 2,667 steps
  before `none` and 2,000 steps before `end`. The gate still holds.
- The reading depends on the measure. The first single evaluation at 0.90 comes at 10,625 steps for `none`
  and at 9,625 steps for `learnall`. That gain of 1,000 steps does not meet the gate. Section 5 set the main
  measure before the runs, so the main measure decides.
- The 149 minutes of `end` in seed 5 are most likely a pause of the machine and not a cost of the arm.
- One task (Deliver), one body (`reach`), four seeds, and draft labels of the exact written tests. No model
  gives a label in these runs. The audit of `LABELS.md` section 12.4 is not on the branch.

The gate says that the label work on Deliver continues. The next step of this direction is a decision of
Munish and Logan: more seeds and a second task for `learnall`, or labels of a model in place of the exact
tests.
