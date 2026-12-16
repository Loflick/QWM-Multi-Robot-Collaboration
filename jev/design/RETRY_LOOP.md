# Retry loop: the fast loop for one body

Status on 2026-12-16: built, with tests on the CPU. No penalty of a label exists yet, so no retry
with a real penalty has run. Section 9 holds the state of the checks.

## 1. Purpose and the decisions that bind it

The robot fails a scene. A labeller gives the failure its labels. The robot tries the same scene
again with the penalty of each label. This file specifies the code that does this for one body of
one task. It changes no weight. The practice of the slow loop is not part of it.

- Decision 2: a label switches on a penalty in the planner.
- Decision 3: a failure becomes training data after three failed retries with the label.
- Decision 11: the penalty is off after the retry. Here a penalty is on only in a retry of a
  scene that has its label.
- Decision 32: a retry starts at the beginning of the scene.
- Decision 33: a retry uses the same random draws as the failed attempt. The labeller labels each
  failed retry again. The next retry carries the penalties of each label so far.
- Decision 10: one penalty for each label. A label name is the name of its penalty.

Before this build the parts existed, and nothing joined them. `hook.py` switches a penalty on for
single scenes from a rule file. `record_scenes.py` recorded a baseline only. No code turned labels
into a rule file or kept the chain of attempts of a scene.

## 2. Boundary

- One body folder of `first_run.sh`, the task Deliver, the development scenes (seeds 4000 to 4007).
- The pose source is the motion model (B of decision 19). Source C refuses the world of a record,
  so a retry with source C cannot be recorded. The loop refuses it.
- The label source is a function. This build has one source: the written tests of
  `deliver_labels.py`. The labelling model (`gemini-decision-2`, decision 41) is a second source
  of a later build.
- The loop writes new files into `results/` of the body folder. It changes no file that exists.

## 3. Terms

- Attempt 0 is the baseline run of the scene. Attempt r, for r of 1 or more, is retry r.
- The carried penalties of retry r are the labels of attempts 0 to r - 1 of that scene.
- A copy is a retry whose carried penalties equal the penalties of the attempt before it. With
  the same draws and the same penalties, a copy repeats that attempt bit for bit
  (`PLANNER_HOOK.md` section 7). So a retry is new only when the last label added a penalty.

## 4. Data model

All files are in `<body folder>/results/`. `<name>` is the name of the loop.

| File | Writer | Content |
|---|---|---|
| `loop_<name>.json` | `retry_loop.py` | The setting and the chain of each failed scene |
| `loop_<name>_rules<r>.json` | `retry_loop.py` | The rule file of retry r, in the format of the hook |
| `eval_loop_<name>_r<r>.json` | `scripts/evaluate.py` | The evaluation of retry r, with the hook counters |
| `scenes_loop_<name>_r<r>.npz` | `record_scenes.py --hook-run` | The record of retry r |

A scene has the key `<batch>:<row>`. Its chain holds two lists:

- `labels[a]`: the labels of attempt a. An empty list means "none of these".
- `outcome[r - 1]`: true when retry r solved the scene.

The state of a scene follows from the two lists. The file does not store it.

| State | Rule |
|---|---|
| `fixed` | A retry solved the scene |
| `no_label` | Attempt 0 has no label. No penalty exists, so each retry is a copy. No retry runs |
| `practice` | The scene failed each retry of the loop |
| `open` | None of the above |

## 5. Flow

```mermaid
flowchart TD
  A[Baseline record: the failed scenes] --> B[Label attempt r - 1 of each open scene]
  B --> C[Write the rule file of retry r: the carried penalties of each open scene]
  C --> D[Evaluate the whole set with the hook and that rule file]
  D --> E[Record the retry]
  E --> F[Check the retry, then take the outcome of each open scene]
  F --> G{Open scene left, and r below the count of retries?}
  G -- yes --> B
  G -- no --> H[Write the summary]
```

- A retry runs each batch of the set again with its seed. This is how a scene gets the same
  draws. The scenes with no active penalty repeat the baseline.
- A copy is not labelled again. It takes the labels of the attempt that it repeats.
- The loop saves `loop_<name>.json` after the labels, and after the outcomes, of each retry.

## 6. Checks of a retry

The loop stops with a message when one of these fails. It takes no outcome of that retry.

1. The evaluation holds the arguments of this loop: the scenes, the checkpoint, the action rule,
   the hook arguments, and the rule file.
2. The counter `active_steps` is above 0 in exactly the scenes of the rule file.
3. Each scene with no active penalty has the outcome of the baseline.
4. Each copy has the outcome and the length of the attempt before it.

Checks 3 and 4 test the identity property on the real run. A failure means that the code, the
device, or the batch size is not the one of the baseline.

## 7. Failure modes

| Failure | What the loop does | What the user does |
|---|---|---|
| A stop in the middle | Each file is written under another name and then moved. The state file holds the finished steps | Run the same command again. A file that exists is not made again |
| A second run of the same loop at the same time | The lock file `loop_<name>.lock` refuses it | Wait, or remove the lock when no loop runs |
| Other arguments than the saved loop | Stop. Nothing runs | Give another loop name |
| A label with no penalty | Stop before the first retry | Write the penalty of the task card |
| A rule file on the disk that differs from the chain | Stop | Remove the files of that retry, then run again |
| The evaluation or the record fails | Stop with the log file | Read the log. Run again |
| A check of section 6 fails | Stop | Run the baseline record again with this code, then a new loop |

A run again is safe: an evaluation with the same seeds gives the same result.

## 8. Counts for the budget

The state file holds for each retry: the scenes with an active penalty, the copies among them,
the calls of the label source, and the steps of the active scenes. The hook counters of the
evaluation hold the planner calls of each scene.

## 9. State of the build (2026-12-16)

- `jev/workshop/retry_loop.py`: the loop.
- `jev/workshop/record_scenes.py`: the flag `--hook-run` records an evaluation that ran with the
  hook. Without the flag the script records a baseline only, as before.
- `tests/test_retry_loop.py`: the chain logic with a stand-in for the evaluation.

The GPU check (2026-12-16, the RTX 5090 of the first machine, the code of commit 5fade97, copies
of the baseline folders of `car` and `diff`). The check ran `readout.py --eval eval_development`
for the motion file, then one retry with an empty rule file through the code of the loop: the
evaluation with the hook (the motion model as source, 2 steps of look-ahead, the weight form
`rank` with a tolerance of 0; 8 extra candidates for `diff`), and its record with `--hook-run`.

| Body | Rule | Scenes of 2,048 with another outcome than the baseline evaluation | Record of the retry against the baseline record |
|---|---|---|---|
| `car` | `search_random` | 0 | 0 outcomes and 0 lengths differ |
| `diff` | `sample` | 0 | 0 outcomes and 0 lengths differ |

So the record of a retry works on the GPU, and the code of today repeats the baseline of commit
224ed82 scene by scene for these two bodies. The check also found one defect, which is fixed: the
loop refused the baseline records of Deliver, because they come from before the task seam and
hold no task name.

No retry with an active penalty has run on the GPU. Checks 2 to 4 of section 6 ran with the
stand-in only.

Not built:

- The penalties. `penalties_of("deliver")` is empty until the label list is accepted.
- The labelling model as a label source.
- A control with new draws and no label (a proposal of Claude in decision 33).
- The slow loop.
