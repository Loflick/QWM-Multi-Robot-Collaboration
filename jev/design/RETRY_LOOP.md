# Retry loop: the fast loop for one body

Status on 2026-12-16: built, with tests on the CPU. The first retries with a real penalty ran in
the pilot of `STUCK_PILOT.md`: one label, one retry, five bodies. Section 9 holds the state of the
checks.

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
  `deliver_labels.py`. `--only` takes a part of its list; a scene with no label of the part has
  the state `no_label`. The labelling model (`gemini-decision-2`, decision 41) is a second source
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
| `eval_loop_<name>_r<r>.json` | `scripts/evaluate.py` | The evaluation of retry r, with the hook counters and the sha256 of its rule file (`rules_sha256`) |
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
   the hook arguments, and the path of the rule file. Its `rules_sha256` is the sha256 of the rule
   file on the disk, and the loop has compared that file with the chain.
2. The counter `active_steps` is above 0 in exactly the scenes of the rule file.
3. The record is a record of a run with the hook on the scenes of the baseline, and the outcome of
   each scene in it is the outcome in the evaluation.
4. Each scene with no active penalty has the outcome and the length of the baseline.
5. Each copy has the outcome and the length of the attempt before it.

Checks 4 and 5 test the identity property on the real run. A failure means that the code, the
device, or the batch size is not the one of the baseline.

The setting of the loop holds the sha256 of the checkpoint and of the motion file. A loop that
continues with another checkpoint or another motion file stops as "another loop".

Limit. The loop does not check the code of a penalty. The entry of each retry holds the commit of
the checkout that made its record. Do not change the code of a penalty while a loop is not
complete.

## 7. Failure modes

| Failure | What the loop does | What the user does |
|---|---|---|
| A stop in the middle | Each file is written under another name and then moved. The state file holds the finished steps | Run the same command again. A file that exists is not made again |
| A second run of the same loop at the same time | The lock file `loop_<name>.lock` refuses it and names the process of the first run | Wait, or remove the lock when that process does not run |
| A value that the hook refuses (not finite, below 0, a gate above 0, a value of another weight form) | Stop before the first step | Give the value that the message names |
| A loop file that is cut or changed by hand | Stop | Remove the loop file, then run again. The loop builds the chain from the files of the retries, after their checks |
| Other arguments than the saved loop | Stop. Nothing runs | Give another loop name |
| A label with no penalty | Stop before the first retry | Write the penalty of the task card, or give the labels that have a penalty with `--only` |
| A rule file on the disk that differs from the chain | Stop | Remove the files of that retry, then run again |
| The evaluation or the record fails | Stop with the log file | Read the log. Run again |
| A check of section 6 fails | Stop | Run the baseline record again with this code, then a new loop |

A run again is safe: an evaluation with the same seeds gives the same result.

## 8. Counts for the budget

The state file holds for each retry: the scenes with an active penalty, the copies among them,
the scenes that the retry fixed, the steps of the active scenes, and the commit of the checkout.
`label_calls` holds the calls of the label source for each attempt. The hook counters of the
evaluation hold the planner calls of each scene.

`summary` holds the count of each state, the count of scenes that each retry fixed, and
`first_labels`: for each label, the scenes that have it at attempt 0 and how they ended.

A copy costs one more evaluation of its batch today, and it changes no outcome. A count of the
compute of the method can leave the copies out: the entry of a retry names them.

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

After the review fixes the check ran again with the code of commit 82eb1df, through the checks of
the loop on the real files: checks 1 to 3 pass for both bodies, and 0 of 2,048 scenes differ from
the baseline in outcome or length.

At that time no retry with an active penalty had run on the GPU, and checks 2 to 5 of section 6
had run with the stand-in only. The pilot of `STUCK_PILOT.md` (the same day, commit 99d5778) ran
one retry with the draft penalty `stuck` for each of the five bodies. Checks 1 to 4 passed on each
real retry. Check 5 did not apply: with one label and one retry, no retry is a copy.

The review (2026-12-16). One reviewer tried to refute six claims about the code of commit
cda40af. It could not break three: a loop that stops at each point continues to the same loop
file and makes no file again; the chain of labels and penalties; and the record of a retry runs
the hook of its evaluation. Its findings, each fixed and each with a test:

| Finding | Fix |
|---|---|
| A record that another evaluation left on the disk passed as the record of a retry | Check 3: the loop compares each outcome of the record with the evaluation |
| A motion file that was made again at the same path passed between two retries | The setting holds the sha256 of the motion file |
| The evaluation was bound to the scenes of the rule file, and not to its penalties | `scripts/evaluate.py` writes `rules_sha256`, and check 1 compares it |
| A missing checkpoint, and a baseline evaluation from older code with a missing argument, gave a traceback | The loop checks both before the first step and stops with a message |
| A loop file that was changed by hand gave a traceback | The loop checks the form of the file and of each chain |
| A value that is not finite passed the edge, and the next run named "another loop" | The loop refuses a value that is not finite or below 0, a gate above 0, and a value of another weight form |
| The lock file did not name its process | It holds the process number, and the message shows it |
| A scene with no penalty was compared in its outcome only | Check 4 compares the length also |

Not built:

- The penalties of the task card. `penalties_of("deliver")` holds a draft penalty for `stuck`
  (`STUCK_PILOT.md`). The argument `--only` limits a loop to the labels that have a penalty.
- A loop with plain tries only, as the comparison of the whole method (`STUCK_PILOT.md` section 9.4).
- The labelling model as a label source.
- A control with new draws and no label (a proposal of Claude in decision 33).
- The slow loop.
