# Pilot: a draft penalty for `stuck`, and the first loop with a real penalty

Status on 2026-12-16: built, and the pilot ran. Section 9 holds the results.

The result in three lines. One retry with the draft penalty fixes 115 of the 142 failed scenes
that have the label `stuck`. A plain second try of the same scenes, with other random draws and no
penalty, fixes 107, 92, and 97 of them. So most of a fixed count is the second try, and the gain
of the penalty is about 16 scenes of 142.

## 1. Purpose and the decisions that bind it

No retry with a real penalty has run (`RETRY_LOOP.md` section 9). The pilot gives the label `stuck`
a draft penalty and runs the fast loop on the development scenes of the five bodies of Deliver.
It measures one thing: does a penalty of a label fix a failure with no training.

- Munish ordered the pilot on 2026-12-16 ("Start the loop now, we can wait a little on
  experiments"). The proposal was a pilot with `stuck` only, on development scenes, with a draft
  penalty that Munish and Logan can change.
- Decision 1 and decision 10: the persons write the label list and the penalty of each label. The
  penalty of this file is a draft of Claude. It is not the penalty of the task card.
- Decision 30: the experiment follows the frozen list. The pilot is preparation work. It uses no
  report scene and no agreement scene, and no number of it is a result of the paper.
- Decision 19: the penalty reads the robot's own prediction through the motion model (B). The true
  state of the simulator (C) is a control.

## 2. Facts: where the robot is stuck

The 250 failed development scenes of the baseline (seeds 4000 to 4007). The written test `stuck`
holds in 142 of them. The table shows the span of 60 steps that the test finds: the part with the
least free gap, the obstacle, and the side of the target (the bay of the held crate, else the
nearest crate outside its bay).

| Body | `stuck` | At the wall | At a pillar | At the edge | The robot holds a crate | At the wall, and the target is behind the wall |
|---|---|---|---|---|---|---|
| `omni` | 22 | 7 | 15 | 0 | 22 | 7 |
| `diff` | 12 | 11 | 1 | 0 | 1 | 11 |
| `car` | 22 | 21 | 0 | 1 | 19 | 19 |
| `reach` | 57 | 53 | 4 | 0 | 30 | 44 |
| `fork` | 29 | 23 | 6 | 0 | 11 | 23 |
| All | 142 | 115 | 26 | 1 | 83 | 104 |

So `stuck` is mostly one failure: the target is behind the wall, and the robot pushes at the wall
and does not take the door (104 of 142). A cost for a small gap alone cannot fix it. It keeps the
robot off the wall, and it does not send the robot to the door.

The part that touches is the held crate in 40 of the 142 scenes (`omni` 9, `diff` 1, `reach` 19,
`fork` 11).

## 3. The draft penalty

`jev/workshop/deliver_penalties.py`, the function `stuck`. The cost is in metres. It is the sum of
two terms.

1. The door term. It is on when the goal of the robot is beyond one face of the wall. It goes off
   when the centre of the robot is beyond that face. The goal is the goal of the observation: the
   bay of the held crate, else the target crate. The cost is the distance from the predicted place
   of the robot, after the last step of the look-ahead, to the door point. The door point is in
   the middle of the door, beyond the face by the radius of the body plus the margin.
2. The gap term. The cost is `max(0, margin - gap)`. The gap is the free distance from the body
   disc to the nearest wall, pillar, or edge at the predicted place. For a body that grips, the
   held crate counts also: its predicted place turns with the body as a rigid part. The term
   takes the largest value of the look-ahead steps.

The margin is 0.2 m (`MARGIN_M`). It is the one number of the penalty.

What the penalty reads:

- The observation row of the robot: its place, the goal, the place of each crate, the held crate,
  and the pillars.
- The wall boxes of the layout, and three sizes: the body, a crate, and a pillar.
- The predicted poses of the candidates.

It reads no state of the simulator that the robot does not observe. Question 8 of
`PLANNER_HOOK.md` section 16 (may the penalty know the wall map) stays open for the persons.

Limits of the draft:

- The motion model predicts the pose of the robot and no contact. A predicted place can be inside
  a wall. The gap term gives such a place a cost of the margin plus the radius, so the door term
  cannot pull the robot through the wall.
- A towed crate (`car`) has no gap term: it follows the body and does not turn with it.
- The door term knows one wall with one door (the layout `door`). With no wall it is 0. It
  refuses another wall count.
- The penalty picks among the candidates of the action rule. The search has the mean action and
  8 policy samples. The rule `sample` has the sampled action and the extra candidates. The penalty
  cannot give an action that the policy does not propose.
- The door term can pull the body into a door jamb. A reviewer gave an `omni` body 72 moves from
  each of some places near the door, with the true poses. At 3 places the move with the least cost
  puts the body up to 0.08 m into the jamb. The gap term and the door term have the same slope, so
  the gap term does not always win.

## 4. Changes of the code

- `jev/workshop/hook.py`: `SceneView` gets `body`, `crate_radius`, and `pillar_radius`. A penalty
  needs the sizes for a free gap. `penalties_of("deliver")` returns the penalties of
  `deliver_penalties.py`.
- `jev/workshop/deliver_penalties.py`: new.
- `jev/workshop/retry_loop.py`: the argument `--only <label> ...`. The loop then uses a part of
  the list of the label source. A scene with no label of that part has the state `no_label`. The
  setting of the loop holds the part, so a loop with another part is another loop.
- `jev/workshop/penalty_control.py`: new, section 6.
- `jev/workshop/hook.py`: the control penalties `reroll`, `reroll_2`, and `reroll_3` (section 6,
  control 3). They belong to no label and to each task.
- `jev/workshop/penalty_summary.py`: new. It prints the tables of section 9 from the control files.

## 5. The loop of the pilot

For each body: a copy of the baseline folder in `runs/stuck_pilot/`, the motion file of
`readout.py --eval eval_development`, and then

```
retry_loop.py <body folder> <name> --motion results/motion_eval_development.pt --only stuck
    --lookahead 2 --weight-form rank --tol 0 --retries 1 [--extra-candidates 8]
```

- The labels are the exact labels of the written tests. No request goes to a hosted model.
- `--retries 1`: with one label in the list, a second retry carries the same penalty, so it is a
  copy (`RETRY_LOOP.md` section 3).
- The weight form `rank` with a tolerance of 0: the rule keeps the candidates with the least cost,
  and then picks as the baseline does. A scene acts as its baseline until a candidate gets a cost.
- 2 steps of look-ahead, and 8 extra candidates for `diff` and `fork` (the rule `sample`). These
  are the settings of the GPU checks. They are not selected.

## 6. Controls

`penalty_control.py` runs one evaluation with a penalty active in a set of scenes that the user
names, and compares each scene with the baseline. It makes no record and changes no chain.

1. The penalty in each scene, with source B. It answers three questions.
   - Does the penalty fix a failed scene that has no label `stuck`? If it fixes these as often as
     the scenes with the label, the label does no work.
   - Does the penalty break a solved scene? If it breaks none, a rule "always on" needs no label.
   - Does each scene of the loop get the outcome of the loop? A penalty in one scene does not
     change another scene (`PLANNER_HOOK.md` section 7), so the two runs must agree.
2. The penalty in the scenes of the loop, with source C. The difference to the loop is the cost of
   the error of the motion model.
3. A plain second try: the control penalty `reroll` in each scene. Its cost has nothing to do
   with the task, so the rule takes one of its candidates by chance. The scene runs again with
   other draws and no guidance. For the rule `sample` this is another sample of the policy. For
   the search with the random scorer it is another candidate of the same 9. The controls
   `reroll_2` and `reroll_3` give two more tries with other draws.
   - It answers the main question: how many failed scenes does a second try fix with no label
     and no penalty? A retry with a penalty counts only above this number.
   - A reading of Claude for the reason, not measured. The retry of the loop has the draws of the
     failed attempt (decision 33). The first action that the penalty changes moves the robot to
     another place, and from that step the same draws give other actions. So the rest of the
     retry can be a new try. The step at which a retry leaves its failed attempt, and how far it
     goes from it, are not measured.

The first build of the pilot had no control 3. Control 1 showed that the penalty fixes failed
scenes without the label as often as scenes with it. Claude added control 3 to explain that.

## 7. Failure modes

| Failure | What the code does | What the user does |
|---|---|---|
| A wall map with another count of boxes than 0 or 2 | `stuck` raises `ValueError` with the count. The run stops | Write the door term for that wall map |
| An observation row with a count of pillar columns that is not even | `stuck` raises `ValueError`. The run stops | Use the penalty with the task Deliver only |
| A cost that is not finite | The hook stops the run and names the scene and the step (`PLANNER_HOOK.md` section 12) | Correct the penalty |
| `--only` with a label that the source does not have | The loop stops before the first step and names the labels of the source | Give a label of the list |
| A control run whose scenes with no penalty differ from the saved baseline | `penalty_control.py` stops and names the count. A control with `--all` has no scene with no penalty, so it has no such check | Run the baseline record again with this code. Beside a control with `--all`, run a control with `--rules` with the same code on the same device |
| A rule file with a wrong form, or a `--split` label that the written tests do not have | `penalty_control.py` stops before the evaluation and names the cause | Give a rule file of the hook, or a label of the list |
| Controls that do not hold the same scenes | `penalty_summary.py` stops and names the labels and the sizes | Run each control with `--all` and the same `--split` label |

Each run of the pilot writes new files into a copy of a body folder. A run again is safe: an
evaluation with the same seeds gives the same result.

## 8. What the pilot can and cannot show

- It can show the share of the `stuck` failures that one retry with the draft penalty fixes, for
  each body, with B and with C, and the cost of the penalty in a scene that it does not fit.
- The numbers of the written test were set on 60 clips of these scenes, and the penalty was
  designed with the table of section 2. So the scenes are not fresh. A number of the pilot is too
  high as an estimate for a new scene.
- It cannot show a gain of the whole method: one label, no hosted labeller, no practice, no report
  scene.

## 9. Results (2026-12-16)

The RTX 5090 of the first machine. Copies of the five baseline folders in `runs/stuck_pilot/`.
The loops ran with the code of commit 99d5778, the controls with the code of commits 681fe85 to
2703e65. The penalty and the hook settings did not change between them. After the review
(section 9.6) the count file of each control was made again from its saved evaluation with the
code of commit a858fad. Each number below comes from `penalty_summary.py` or from the loop files.

### 9.1 The loop

One retry, the motion model as source, exact labels of the written test `stuck`.

| Body | Rule | Failed | With `stuck` | Fixed by the retry | Failed again | Steps with the penalty on | Of these, with another action |
|---|---|---|---|---|---|---|---|
| `omni` | `search_random` | 25 | 22 | 18 | 4 | 3,803 | 1,779 |
| `diff` | `sample` | 25 | 12 | 12 | 0 | 1,655 | 575 |
| `car` | `search_random` | 46 | 22 | 21 | 1 | 3,530 | 1,191 |
| `reach` | `search_random` | 88 | 57 | 44 | 13 | 11,482 | 5,513 |
| `fork` | `sample` | 66 | 29 | 20 | 9 | 6,539 | 3,483 |
| All | | 250 | 142 | 115 | 27 | 27,009 | 12,541 |

- The checks of `RETRY_LOOP.md` section 6 passed for each body on a retry with a real penalty.
  Each of the 1,991 to 2,036 scenes with no penalty has the outcome and the length of the
  baseline.
- The 27 scenes that failed again get these labels from the written tests on the record of the
  retry: `stuck` in 11, `knocks_out` or `fumbles` and not `stuck` in 6, and no label in 10. The
  loop cannot use the 6: their penalties do not exist.
- Control 1 gives each scene of the loop the outcome of the loop, for each body. So a penalty in
  one scene does not change another scene on the GPU.
- The check of the baseline for the controls. A control with the penalty in each scene has no
  scene with no penalty, so it cannot show that the code and the device still give the baseline.
  A control with the rule file of the loop ran for each body with the code of commit a858fad. It
  fixes the scenes of the loop, and each scene with no penalty has the outcome of the baseline.
  The evaluations of 9.2 ran on the same day on the same device, with code between the two.

### 9.2 The penalty against a plain second try

Each column is one evaluation of the 2,048 development scenes of each body with a penalty on in
each scene: the draft penalty `stuck`, and the three plain tries of control 3. A failed scene is
"fixed" when the evaluation solves it. A solved scene is "broken" when the evaluation fails it.

| Scenes of the baseline | Count | Penalty `stuck` | Plain try 1 | Plain try 2 | Plain try 3 |
|---|---|---|---|---|---|
| Failed, with `stuck`: fixed | 142 | 115 | 107 | 92 | 97 |
| Failed, with another label or none: fixed | 108 | 84 | 88 | 86 | 93 |
| Solved: broken | 9,990 | 274 | 173 | 189 | 199 |
| Failed scenes after the evaluation | 250 before | 325 | 228 | 261 | 259 |

The failed scenes with `stuck`, for each body:

| Body | Count | Penalty | Plain tries | Penalty minus the mean of the plain tries | p |
|---|---|---|---|---|---|
| `omni` | 22 | 18 | 17, 14, 16 | +2.3 | 0.28 |
| `diff` | 12 | 12 | 8, 7, 8 | +4.3 | 0.006 |
| `car` | 22 | 21 | 21, 18, 17 | +2.3 | 0.28 |
| `reach` | 57 | 44 | 41, 35, 34 | +7.3 | 0.07 |
| `fork` | 29 | 20 | 20, 18, 22 | 0.0 | 1.0 |
| All | 142 | 115 | 107, 92, 97 | +16.3 | 0.003 |

The test: for each scene the outcome of the penalty and the outcomes of the three plain tries
change places at random, 200,000 times. The p value is the share of these draws with a difference
as large as the measured one, on both sides.

What this shows:

1. A second try alone fixes most failures. A plain try fixes 0.69 of the failed scenes with
   `stuck` and 0.82 of the other failed scenes. The three plain tries leave 250 failed scenes at
   228, 261, and 259, so a plain try is a fair copy of the baseline. A failure of the baseline is
   mostly not a property of the scene: 13 of the 250 failed scenes fail each of the three plain
   tries (10 of them with `stuck`).
2. The penalty fixes more failed scenes with `stuck` than a plain try: 115 against a mean of 98.7
   (p 0.003). The size of the gain is not well known.
   - The penalty column is one run, and a plain try gives 92 to 107 from run to run.
   - Against plain try 1, 2, and 3 alone, a test of the pairs gives p 0.27, 0.0008, and 0.010.
   - `diff` and `reach` give 11.7 of the 16.3 scenes, and `fork` gives 0. Without `diff` the gain
     is 12.0 scenes.
3. With and without the label. For a failed scene with `stuck`, the penalty fixes it 0.115 more
   often than a plain try. For a failed scene without `stuck` it fixes it 0.046 less often (84
   fixed scenes against 88, 86, and 93; p 0.26). The two differ (p 0.004, with the label of each
   scene changed at random inside its body). So the data agree with a gain that follows the
   label, as the idea of `LABELS.md` section 2 predicts. They do not show it for each body:
   - For `omni` the gain for a scene is 0.11 with the label and 0.11 without. For `car` it is
     0.11 and 0.06.
   - For `diff` it is 0.36 and 0.05, for `reach` 0.13 and -0.05, and for `fork` 0.00 and -0.15.
     On `fork` the penalty fixes fewer scenes without the label than a plain try (28 against 36,
     32, and 33; p 0.02).
4. The penalty harms `fork` when it is on with no need. It breaks 154 of 1,982 solved scenes of
   `fork`, and a plain try breaks 47 to 71. For the four other bodies the penalty breaks 120
   solved scenes and a plain try 124 to 142. So the draft is not a rule for each scene, and the
   failure and its label must say where it is on.
5. The order of the looks. The first analysis had plain try 1 only: 115 against 107, p 0.27
   with a test of the pairs. Tries 2 and 3 were added after that look, to measure the spread of
   a plain try. Try 1 is the best of the three. No p value is corrected for the second look.

### 9.3 The true poses (control 2)

For `car` only. With the true poses of the simulator the retry fixes 21 of the 22 scenes, as with
the motion model. 20 of the 21 scenes are the same. The run took 586 s, and the loop of `car`
took 112 s. The four other bodies did not run: the result does not change the reading of 9.2, and
the runs need about 40 minutes of the GPU.

### 9.4 What follows for the plan (proposals of Claude, no decision)

- A fixed count of a retry says little alone. Each number of a loop needs a plain second try of
  the same scenes beside it. Section 5 of `LABELS.md` ("What the claim needs") does not have this
  control yet.
- The room on Deliver is small. The baseline fails 250 of 10,240 development scenes (0.024). The
  gain of the penalty above a plain try is 16 scenes, 0.0016 of the scenes. A task whose failures
  stay failed on a second try has more room. The share of such failures is not measured for
  Route, Cook, Fetch, and Build.
- The plain tries were made with a control penalty in each scene. A retry loop with plain tries
  only (try a failed scene again, up to three times) is the simplest comparison for the whole
  method. It is not built.

### 9.5 Limits

- The penalty is a draft of Claude with one value of the margin. No value was tuned.
- The scenes are not fresh (section 8). The labels are the exact labels of the written test, and
  not the answers of the hosted model.
- One label, one retry. The chain of decision 33 (a second label after a failed retry) did not
  run: no second penalty exists.
- A plain try takes a candidate by a fixed function of its predicted pose. It is a stand-in for
  new random draws, and the count of failed scenes after it (228 to 261) is the check of that.
  The function changes with the last bit of a pose. Another device or another batch gives other
  picks, so a plain try is a valid draw that cannot be made again exactly on another machine.
- The p values are not corrected for the five bodies. The test of all bodies is the main one.
- The penalty run and a plain try differ in more than the guidance. A penalty run keeps the
  draws of the failed attempt until its first changed action; it has another action in 0.29 to
  0.53 of its steps. A plain try has another action in 0.89 of its steps. The effect of this on
  the comparison is not measured.
- A control cost that is smooth and has nothing to do with the task did not run. So the pilot
  cannot tell a gain of the pull to the door from a gain of any smooth cost.
- The control file of `car` for the penalty in each scene is from the commit before the key
  `split`. Its groups are the same.

### 9.6 The review

Two reviewers checked the pilot after the first write-up. Neither saw the report of the other.
Both had the order to refute.

The first reviewer checked the experiment. What held: a plain try gives the action distribution
of the baseline rule (the rule `sample` and the search with the random scorer); the test of
section 9.2 is valid, and an exact count gives the same p values; each number of sections 9.1 to
9.3 matches the files. What changed in this file:

| Finding | Change |
|---|---|
| "In the 43 scenes that at most 1 of the 3 plain tries fixes, the penalty fixes 29" selects the scenes by the outcome of the controls. With no gain the expected count is already 19 of 34 | The sentence is removed |
| "The penalty adds nothing where the label does not hold" rests on a p value of 0.26, which shows no difference and does not show that none exists | Point 3 of section 9.2 gives a test of the difference (p 0.004) and the gain for each body. `fork`, `reach`, and `diff` drive it; for `omni` and `car` the gain is about equal with and without the label |
| The result depends on the plain try: p 0.27, 0.0008, and 0.010 against tries 1, 2, and 3. The second look is not corrected | Points 2 and 5 of section 9.2 say so |
| `diff` and `reach` give 11.7 of the 16.3 scenes | Point 2 says so |
| "The rest of the retry is a new try" is not measured | Section 6 marks it as a reading |
| A penalty run keeps the draws of the failed attempt until its first changed action, and a plain try does not | Section 9.5 |

The second reviewer checked the code. What held: the penalty reads the observation row, the wall
boxes, the sizes, and the poses only, and its columns are the columns of Deliver; the free gap,
the gripped crate, and the door term agree with the true state of the world over 5 bodies, 48
scenes, and 120 steps; `--only` lets no label with no penalty into a retry. Its findings:

| Finding | Fix |
|---|---|
| A control with `--all` has no scene with no penalty, so its check of the baseline cannot fail | Section 9.1: a control with the rule file of the loop ran for each body. The table of section 7 says so |
| A plain try changes with the last bit of a pose | Section 9.5 and the text of `reroll_with` say so |
| A `--split` label with a wrong spelling gave a table with an empty group and no message | The control stops and names the labels |
| A rule file with a wrong form gave a traceback | The control reads it with the check of the hook and stops with a message |
| The summary paired controls by the size of a group only | The control file holds its label. The summary refuses controls with another label, another size, a penalty that is off in a scene, or more changed scenes than a group holds |
| The door term can pull the body into a door jamb | Section 3, limits of the draft. The penalty is not changed |
| A p value could be 0 | The measured order counts as one draw |
| A message of the loop spoke of a loop file in a control; the usage text said that no file is made again | Both texts are corrected |

Not changed: `part_of` in `retry_loop.py` has one caller and stays a function, because the other
form is a function that is defined again inside a branch.
