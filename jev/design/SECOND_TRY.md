# The plain second try: where the tasks have room (2026-12-16)

Status: design, written before the first run. Section 6 gets the results.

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

Not run yet.
