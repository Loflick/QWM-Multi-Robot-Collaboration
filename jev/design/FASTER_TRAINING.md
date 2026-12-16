# Labels that shorten the training (2026-12-16)

Status: built, and the pilot runs (sections 8 and 9). Sections 1 to 7 were written before the build.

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

## 9. Results

The pilot runs.
