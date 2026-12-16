# The plain second try: where the tasks have room (2026-12-16)

Status: Route, Cook, and Deliver are measured (section 6). Sections 1 to 5 were written before the first
run (commit `10df557`). Fetch and Build run on the second machine and are not measured yet.

The claim changed after these runs (`LABELS.md` decision 44: the speed of the training). The robots here
had ended their training, so the result does not speak about the new claim. The run of section 7 is on
hold.

## 1. The question

The pilot on Deliver shows that a plain second try solves most failed scenes (`STUCK_PILOT.md`
section 9.2). A retry with a penalty can only show a gain on scenes that a plain try does not solve.
So the question for each task and each body is: how many failed scenes stay failed when the robot
tries again with no label and no penalty?

Munish ordered this measurement on 2026-12-16 (`LABELS.md` decision 43). He did not decide that a
plain second try becomes the comparison of each loop number. This file measures only.

## 2. Definitions

- **Plain second try.** The same scene, the same checkpoint, and the same action rule, with other
  random draws for the actions. No label, no penalty, no hook.
- **Try 0.** The baseline evaluation again, with the draws of the baseline. It must give the outcome
  of the baseline in each scene. It shows that this code and this device repeat the baseline.
- **Tries 1 to 3.** Three plain tries with other draws. The loop has three retries, so this is the
  same count.
- **Stays failed.** The scene fails in the baseline and in each of the tries 1 to 3.
- **Room after one try.** The share of all scenes that fail in the baseline and again in one plain
  try, as the mean over the three tries. This is the most that one retry with a penalty can gain
  above a plain second try.
- **Room after three tries.** The share of all scenes that stay failed.

The world draws its scenes from its own generator, and the actions draw from the global generator
of torch. The evaluation set both from one seed. The new argument `--action-seed` of
`scripts/evaluate.py` sets the second one alone. Without it nothing changes.

The control `reroll` of the pilot is not used here. It takes a candidate by chance. For the rules of
Deliver that is a plain try. For the search with the critic it takes the choice away from the
critic, so it is a worse robot and not a second try.

## 3. A body with the mean action

The mean action makes no draw. A second try of such a robot repeats the failed attempt step by step,
so each failure stays. That is a property of the rule and says nothing about the scene. For such a
body (`reach` and `diff` on Route) the script refuses tries with the own rule and needs
`--rule sample`: the try takes sampled actions. The report names these tries apart.

The three Route bodies with failures also run with `--rule sample`, so that the rows of `car` and
`fork` (search with the critic) and of `reach` can be compared with one common kind of try.

## 4. The script

`jev/workshop/second_try.py [--rule RULE] [--tries N] <body folder> [...]` needs
`results/eval_development.json` (from `rule_scenes.py`) and the checkpoint. It knows no task and
reads no label. It writes `results/eval_second_<rule>_<k>.json` and `results/second_try_<rule>.json`.
Try k of the scenes with the seeds s has the action seed s + 10,000 k.

Failure modes:

| Failure | What happens |
|---|---|
| The code or the device does not repeat the baseline | Try 0 differs. The script stops, gives the count of scenes, and writes no summary |
| A result file of another run, rule, seed, or checkpoint | `check_result` names the argument and stops |
| An evaluation with an action seed is read as a baseline | `check_result` and `record_scenes.py` refuse it |
| `--action-seed` with the hook | `scripts/evaluate.py` refuses: the retry loop needs the draws of the failed attempt (decision 33) |
| The run stops in the middle | An evaluation that exists does not run again, so the same command continues |
| A body with no failed scene | The script runs nothing for it and reports 0 |

## 5. What the result can say (fixed before the run)

- The runs are on the development scenes. No rule, no label, and no task is selected with them here.
- A task with a small room cannot show a large gain of the loop, whatever the penalty is.
- A scene that stays failed is not a proof that a penalty can solve it.
- The baseline failures are selected: part of each "fixed" count is chance. The script also counts
  the solved scenes that a try breaks, and the scenes by the count of their failed attempts.
- Deliver runs with the same script, so that one method gives each row. Its count of scenes that
  stay failed must be near the 13 of 250 of the pilot.

## 6. Results

The runs are of 2026-12-16 with commit `10df557` on the first machine, on copies of the baseline
folders. The numbers are in `jev/workshop/results/second_try_plain_s0.json`. Try 0 gives the outcome
of the baseline in each scene for each of the 13 bodies with a failed scene.

### 6.1 Route, Cook, and Deliver

| Task | Body | Action rule | Failed of 2,048 | Fixed by try 1, 2, 3 | Solved scenes broken | Room after one try, % of scenes | Stay failed |
|---|---|---|---|---|---|---|---|
| Route | `car` | search, critic | 15 | 14, 14, 15 | 22, 18, 22 | 0.03 | 0 |
| Route | `reach` | mean action | 36 | 29, 25, 33 | 98, 90, 111 | 0.34 | 0 |
| Route | `fork` | search, critic | 22 | 21, 20, 21 | 20, 27, 20 | 0.07 | 0 |
| Cook | `omni` | search, random scorer | 27 | 21, 18, 17 | 16, 12, 13 | 0.41 | 2 |
| Cook | `diff` | sampled action | 12 | 8, 8, 9 | 8, 10, 12 | 0.18 | 2 |
| Cook | `car` | search, random scorer | 15 | 14, 12, 13 | 14, 12, 11 | 0.10 | 1 |
| Cook | `reach` | search, random scorer | 74 | 54, 52, 59 | 42, 67, 58 | 0.93 | 8 |
| Cook | `fork` | sampled action | 22 | 21, 19, 17 | 22, 15, 12 | 0.15 | 0 |
| Deliver | `omni` | search, random scorer | 25 | 14, 17, 19 | 19, 20, 19 | 0.41 | 1 |
| Deliver | `diff` | sampled action | 25 | 18, 18, 19 | 25, 16, 25 | 0.33 | 3 |
| Deliver | `car` | search, random scorer | 46 | 41, 42, 40 | 26, 22, 21 | 0.24 | 1 |
| Deliver | `reach` | search, random scorer | 88 | 62, 57, 62 | 72, 78, 78 | 1.35 | 12 |
| Deliver | `fork` | sampled action | 66 | 52, 51, 51 | 57, 57, 49 | 0.72 | 7 |

`omni` and `diff` on Route have no failed scene. The tries of `reach` on Route take sampled actions
(section 3). With its own rule each of its 36 failures stays, because the rule makes no draw.

| Task | Scenes (5 bodies) | Failed | Fail again in one plain try (mean) | Room after one try | Stay failed after three | Room after three |
|---|---|---|---|---|---|---|
| Route | 10,240 | 73 | 9.0 (12%) | 0.09% | 0 | 0.00% |
| Cook | 10,240 | 150 | 36.0 (24%) | 0.35% | 13 | 0.13% |
| Deliver | 10,240 | 250 | 62.3 (25%) | 0.61% | 24 | 0.23% |

The room after one try is the most that one retry with a perfect penalty can gain above a plain
second try. The room after three tries is the same limit for the three retries of the loop.

The `car` and `fork` rows of Route again, with sampled actions in the tries:

| Task | Body | Action rule | Failed of 2,048 | Fixed by try 1, 2, 3 | Solved scenes broken | Room after one try, % of scenes | Stay failed |
|---|---|---|---|---|---|---|---|
| Route | `car` | search, critic | 15 | 10, 12, 13 | 77, 66, 61 | 0.16 | 1 |
| Route | `fork` | search, critic | 22 | 19, 21, 19 | 79, 75, 87 | 0.11 | 0 |

Of the 150 failed scenes of Cook, 108 end by the time, 14 by a wrong order, 7 by a raw dish, and 21
by a burnt dish. Of the 13 that stay failed, 11 ended by the time and 2 by a wrong order in the
baseline.

### 6.2 The check against the pilot

Section 5 says that the count of Deliver must be near the 13 of the pilot. It is 24, so this
expectation did not hold. Scene by scene:

- One plain try agrees. The mean count of scenes that fail again is 62.3 of 250 in both sets.
- The counts for three tries differ: 24 here and 13 in the pilot, with 8 scenes in both. When the six
  tries of each scene change places at random, a difference of 11 or more has p = 0.024. That is
  more than chance alone gives often. The cause was not looked for. One difference is known: the tries
  of the pilot start with the draws of the baseline, and the tries here have their own draws.
- The six tries together give an expected 18.8 scenes that fail three tries. 8 scenes fail all six.

So the room of Deliver after three tries is between 13 and 24 scenes of 10,240. No reading below
depends on which of the two is right.

### 6.3 Reading (of Claude)

1. Most failures of these baselines do not stay with the scene. Some scenes are harder: a failed scene
   fails again in 12% to 25% of the plain tries, and a solved scene fails in 0.4% to 4% of them (tries
   with the rule of the baseline). But a plain second try solves about three of four failed scenes or
   more, on each of the three tasks.
2. No task of the three has much room for a loop that retries the same scene. Over the five bodies a
   perfect penalty gains at most 0.61% of the scenes above one plain try, and about 0.2% above three.
   The largest cell is `reach` on Deliver with 1.35% after one try and 0.59% after three.
3. The practice data of the slow loop become few. Decision 3 makes a failure practice data after
   three failed retries. Plain tries leave 0 to 12 such scenes for each body out of 2,048.
4. Fetch and Build are not measured. Their better of two rules solves 0.972 to 1.000 on the rule
   selection scenes (`WORKSHOP.md` sections 17.2 and 17.6). The room is always smaller than the
   share of failures, so it is below about 3% for each body there before a try runs.

### 6.4 Limits

- One training seed for each body, and the development scenes only.
- Each baseline is trained until it is flat. The result says nothing about a robot with less training,
  or about scenes that differ from the training.
- The measure is for a retry of the same scene. It does not speak about the success of the first
  attempt on a new scene, where each failure counts.
- A scene that stays failed can still be a scene that no penalty solves.

## 7. Fetch and Build on the second machine

The checkpoints of Fetch and Build are on the second machine, so these tries run there. They come
after the steps of decision 39: each body folder must hold `results/eval_development.json` from
`rule_scenes.py`. The code is branch `jev` at commit `10df557` or later, in its own checkout. No code
changes. The tries add files to the body folders and change none.

For each task, with the path of its run folder (`workshop_plain_fetch`, then `workshop_plain_build`):

```
export QWM_PYTHON=<python of the QWM environment>
export PYTHONPATH=$PWD:$PWD/jev/workshop
for b in omni diff car reach fork; do
  "$QWM_PYTHON" jev/workshop/second_try.py <run folder>/${b}_s0
done
```

- A body whose selected rule is the mean action stops with the message "Give --rule sample". Run that
  body again with `--rule sample` before the folder name.
- "scenes have another outcome" after try 0 means that the code of branch `jev` does not repeat the
  baseline on that machine. Stop there and report the count.
- Time, from the step times of the saved evaluations: at most 45 minutes for Fetch and 2 h 15 min for
  Build. A body with no failed scene takes no time.
- Results to branch `jev-logan`: each `results/second_try_<rule>.json`, as
  `jev/workshop/results/<task>_plain_s0/<body>/second_try_<rule>.json`.
