# Planner hook: a penalty of a label that reads the motion model

Status on 2026-12-13: design. Not built. No learner has trained on it.

## 1. Purpose and the decisions that bind it

A label of a failure switches on a penalty in the planner of the robot for a retry of the same
scene. No weight changes (jev/LABELS.md decisions 2, 10, 11). This file specifies the hook that
each later penalty uses. It does not specify a penalty: the penalties need the label list.

- Decision 19: the penalty reads the robot's own prediction of its place through a small trained
  read-out (B). The true state of the simulator is a control only (C).
- Decision 25: the read-out is `move_action` of jev/workshop/readout.py. The present pose is the
  pose that the robot observes. The model predicts the move for an action.
- Decision 26: an ablation must later show that a gain comes from the labels and not from the
  motion model. Section 15 gives the facts that this design makes available for it.
- Decision 18: omni, car, and reach act with `search_random`. diff and fork act with `sample`.
- FD2, FD3 of the main session: a task is an object in qwm/workshop_tasks/<task>.py. Each task
  keeps columns 0:9 of `local`. The task columns follow them. Snapshot and restore hold the task
  tensors.

With the hook off, the code path of the baseline does not change.

## 2. Facts of the present code

I read the line numbers on 2026-12-13, before FD1. FD1 changed qwm/evaluate.py line 43: success
now comes from info["success"].

### 2.1 The four action rules

`Runner.step` (qwm/rollout.py:37-68) runs the rule. Every rule first calls the critic for `unc`
(rollout.py:52). This call makes no random draw.

| Rule | Where | Random draws |
|---|---|---|
| `mean` | `actor.mean(b)`, rollout.py:55-56 | none |
| `sample` | `actor.sample(b)`, rollout.py:53-54; `randn_like` on `[E,K,3]`, qwm/nets.py:120-124 | global torch stream |
| `search_random` | `search` -> `search_rows` -> `_search_rows`, qwm/search.py:208, 120, 137 | `sample_n` (nets.py:131-134) and `torch.rand` (search.py:68-69), global stream |
| `search_critic` | as above; critic mean minus 2.0 std (search.py:65-67; `--lcb`, scripts/evaluate.py:46) | `sample_n`, global stream |

The search, step by step:

- Candidate 0 is the mean action. Candidates 1 to 8 are policy samples (search.py:81-98).
- The root score is at search.py:159.
- Each depth adds `beta^d` times a node score (line 182). The beam `topk` is at line 183.
- The final pick is the `argmax` over the paths, mapped to the root candidate (lines 199-200).
- Settings of the four rules: depth 2, 8 candidates, beam 4, beta 0.5, gate 0
  (jev/workshop/action_rules.py:31-36, scripts/evaluate.py:32-46).
- With one robot (K = 1) the chunk of rows is 18,432 (search.py:129). One chunk holds all scenes.

### 2.2 The random generators

- `evaluate` seeds the global torch stream for each batch with `seed + i` (qwm/evaluate.py:83).
- The world has its own generator (qwm/workshop.py:151-152). It draws the scene layouts (lines 201,
  249). `snapshot` saves its state (lines 597-600).
- With gate 0, each draw of the planner has a shape that E alone fixes. The state of a scene does
  not change the shape.
- jev/workshop/record_scenes.py replays a scene by a rerun of its whole batch with the same seed
  (lines 157-159). It compares the outcome of each scene (line 162).

### 2.3 `move_action`

- Input (readout.py:210-213): `cat(b0 [64], pose [4], a0 [3], a1 or zeros [3], k [1])`, 75 values.
  - `b0` is the present belief from the robot's own encoder (readout.py:126-128, 172-174).
  - The pose is `local[..., 0:4]`: x / A, y / A, cos and sin of the heading. A is the arena half
    size, 4.5 m. One step is dt = 0.25 s.
  - For k = 1, the second action is zero.
- Network: `mlp(75, 4)`, two hidden layers of 256 with ReLU (nets.py:23, 28-35). It has no dropout
  and no input norm. The pose is already divided by A, and the actions are in [-1, 1].
- Output: the change of the pose. The predicted pose is `pose + change` (readout.py:292). The code
  does not renormalize the heading. A reader takes `atan2(sin, cos)`.
- Held crate: the belief is the only input that holds it. The held flag decodes right in each test
  row (measured, WORKSHOP.md section 15.8). The model gives no place of a crate.
- Training (readout.py:185-196, 218-220, 283):
  - Adam 1e-3, 4,000 updates, batch 4,096, mean squared error, seed 0.
  - The rows come from seed 6000: 256 scenes for 600 steps, about 148,000 rows (measured).
  - The robot acts with the rule of the saved evaluation `--eval`.
  - The 2-step rows use `a1` = the next action that the robot took (lines 175-182).
  - A row counts only when the scene goes on for 2 more steps and the step is past `GUARD`
    (lines 164-167).
- Test: seed 7000. The pick test uses 16 candidates: 8 policy samples and 8 uniform random
  actions, at each 40th step. Its 2-step form holds the action, `a1 = a0` (lines 130-138, 243).
- Save (readout.py:303-305): `results/readout_<name>.pt` holds four state dicts, `eval`, and
  `train_seed`. It holds no body, layout, checkpoint, commit, error, or input layout. The errors go
  only to the JSON output (line 306).

What follows from the input:

- The model reads `b0`, so it is tied to the checkpoint of the robot.
- A training of the slow loop (decision 3) changes the encoder. The saved motion model is then
  stale. It must train again on the new checkpoint, or the hook refuses it (section 12).
- FD3 keeps columns 0:4 and the 64 values of the belief, so the input layout holds for each task.
  The encoder input changes with each task, so each task and each body needs its own model.

### 2.4 Measured errors (WORKSHOP.md section 15.8, baseline of each body, pick candidates)

| Body | Median error 1 step / 2 steps (m) | Regret 1 / 2 steps (m) | Random-pick regret 1 / 2 (m) |
|---|---|---|---|
| omni | 0.017 / 0.028 | 0.005 / 0.009 | 0.267 / 0.536 |
| diff | 0.027 / 0.039 | 0.008 / 0.010 | 0.184 / 0.381 |
| car | 0.032 / 0.052 | 0.009 / 0.013 | 0.226 / 0.457 |
| reach | 0.025 / 0.040 | 0.011 / 0.018 | 0.123 / 0.250 |
| fork | 0.028 / 0.041 | 0.007 / 0.011 | 0.175 / 0.362 |

All values are measured. The 2-step form holds the action.

### 2.5 CPU checks of this design (measured, 2026-12-13)

The checks used a random agent, 32 scenes of `car` on the layout `door`, and 40 to 60 steps.

1. In both search scorers, a motion model call plus a zero cost in each node score gives actions
   and observations that are equal bit for bit.
2. A cost in scene 0 only changes scene 0. Scenes 1 to 31 stay equal bit for bit.
3. `randn [E,1,3]` is not column 0 of `randn [E,1,8,3]`. So `sample_n` cannot give the plain
   sampled action as its first candidate.
4. Extra draws from the global stream change all scenes from step 2. Extra draws from a separate
   `torch.Generator` change nothing.
5. `argmax` gives the first index on a tie.

## 3. The saved motion model

- File: `<body folder>/results/motion_<eval>.pt`, next to the existing read-out file.
- Command: `readout.py <body folder> <out.json> --eval <eval of the selected rule>`. This is the
  command of WORKSHOP.md section 15.8. The build adds the write of this file.
- Content (a dict):
  - `format`: 1.
  - `state_dict`: the weights of `move_action`.
  - `input`: the list `["belief 64", "pose 4", "a0 3", "a1 3", "k 1"]`, `hidden` 256, `layers` 2.
  - `norm`: none. The file says so explicitly.
  - `arena_half`, `dt`, `body`, `task`, `QWM_WS_OPTS`.
  - `checkpoint`: its path and its sha256. `eval`: its name and the rule arguments.
  - `commit`: `git rev-parse HEAD`, with "dirty" when the tree has changes.
  - `train_seed` 6000, `test_seed` 7000, `envs`, `steps`, `train_rows`, `test_rows`.
  - `error`: the median and the 90th percentile of the place error, in m, for 1 and 2 steps, on
    the taken actions and on the pick candidates. Also the pick regret, in m.
- One definition of the input: the new jev/workshop/motion.py holds `action_input`, `save`,
  `MotionModel.load`, and `MotionModel.predict`. readout.py imports `action_input` from it and does
  not keep its own copy.
- Refusal threshold. Proposal of this design: the median error on the pick candidates must not be
  above 0.05 m after 1 step and 0.08 m after 2 steps. The measured maxima are 0.032 m and
  0.052 m. The radius of a robot is 0.20 to 0.25 m. The build takes both values as arguments
  (`--max-error-1 0.05`, `--max-error-2 0.08`).

## 4. The scene view and the penalty interface

```python
@dataclass(frozen=True)
class SceneView:                 # jev/workshop/hook.py; knows no task
    pose: Tensor                 # [E, 3] x, y in m, heading in rad, from local[:, 0:4]
    held: Tensor                 # [E] bool, from local[:, 4]
    local: Tensor                # [E, D] the raw row of the robot; a penalty decodes its own task
    arena_half: float            # m
    walls: Tensor                # [W, 4] boxes x0, y0, x1, y1 in m, constants of the layout
    gates: Tensor                # [G, 4] boxes in m, constants of the layout (FD4)

def rel_metres(view: SceneView, col: int) -> Tensor:
    """[E, 2]: the vector local[:, col:col + 2] in m (a thing minus the robot, as FD3 stores it)."""

Poses = Tensor   # [E, n, k, 3] x, y in m, heading in rad, after step 1..k
Valid = Tensor   # [E, n, k] bool; false after the scene ended in the look-ahead
Penalty = Callable[[SceneView, Poses, Valid], Tensor]    # -> cost [E, n], finite, in task terms
```

- A penalty of a task card decodes the columns of its own task. The Deliver crate columns, for
  example, are task columns under FD3. The view holds no name of a task.
- The view comes from `runner.obs["local"][:, 0]` at the present step, and from the layout. The
  gate states are columns of `local` (FD3). A penalty reads them there.
- `PlannerHook` (jev/workshop/hook.py):
  - It holds `source: PoseSource`, `penalties: dict[str, Penalty]`, `active: dict[str, Tensor[E]]`,
    the look-ahead, the weight form and its value, and the counters.
  - `cost(view, b0 [E,L], actions [E,n,3]) -> Tensor[E,n] | None` sums the active penalties with
    `torch.where(active, cost, 0)`. It does not multiply, because 0 * inf is nan.
  - It returns None when no scene has an active penalty.
- The hook builds the actions of the look-ahead: k = 1 gives `[E,n,1,3]`. k = 2 with a held action
  gives `a0` twice, `[E,n,2,3]`.
- The rule file and the task card are not part of this build. The build reads a JSON file with a
  list `active` of entries `{"penalty": name, "batch": i, "row": e}`. An empty list is the empty
  rule file. Penalties come from `penalties_of(task) -> dict`. It is empty now. Test penalties live
  in the tests.

## 5. The pose sources B and C

```python
class PoseSource(Protocol):
    def poses(self, view: SceneView, b0: Tensor, actions: Tensor) -> tuple[Poses, Valid]: ...
```

- B, `MotionSource`: one batched call of `MotionModel.predict` on `[E*n, 75]`. `valid` is all
  true. The model is in eval mode and makes no random draw.
- C, `SimSource(env)`, the control of decision 19:
  1. It takes `before = env.snapshot()`.
  2. For each candidate j it calls `env.restore(before)` and steps k times with `a[:, j]`.
  3. It reads `info["final_local"][:, 0, :4]` after each step.
  4. It calls `env.restore(before)` at the end. The snapshot holds the generator of the world
     and the task tensors (FD2).
  - It calls `WorkshopEnv.step(env, a)` of the base class, so a record wrapper does not log these
    steps.
  - After an end (`terminated | truncated`), `valid` is false, and the hook gives the last valid
    pose.
  - Cost: n * k world steps for each planner call.
- The penalty does not know the source. The same penalty runs with B and with C.

## 6. How the cost enters each action rule

Let `c = hook.cost(...)`. When `c` is None, each rule runs the code of today.

- `search_random` and `search_critic`:
  - `search` and `search_rows` pass an optional `cost_fn(rows, a [R,P,3]) -> [R,P] | None` to
    `_search_rows`.
  - The cost enters at the root, after search.py:159, on the 9 root candidates (k = 1, or k = 2
    with the held action).
  - The beam and the final pick then see it.
  - The shapes of all draws do not change.
- `sample`:
  - Candidate 0 is `actor.sample(b)`, from the global stream, as today.
  - Candidates 1 to n-1 are `tanh(mu + std * eps)`. `eps` comes from a separate
    `torch.Generator(device)`, seeded with `batch seed + HOOK_SEED_OFFSET`.
  - When the hook is on, the hook draws `[E, n-1, 3]` at each step, so the candidates of a scene
    depend only on the seed and the step.
  - The number n is an argument. The proposal is 9, the 1 + 8 of the search.
- `mean`: candidate 0 is `actor.mean(b)`. The other candidates come as in `sample`.
- The pick for `sample` and `mean` is in section 9.

## 7. The identity property: proof and limits

Property: with the hook on and an empty rule file, the actions are equal to the baseline bit for
bit, random draws included. So the result equals the baseline scene by scene.

Proof:

1. With the hook off, the code is unchanged.
2. With the hook on and an empty rule file:
   - `cost` returns None, and each rule takes the code of today.
   - The hook still calls the motion model, which makes no draw.
   - The extra candidates use a separate generator.
   - The global stream gets the same draws in the same order. Measured in section 2.5, checks 1
     and 4.
3. With a penalty active in some scenes, the other scenes keep their actions bit for bit. The
   shapes of the draws depend only on E, and the hook does not touch the generator of the world.
   Measured in section 2.5, check 2.
4. A retry with a penalty uses the same draws as the baseline. The penalty is the only change.

Limits:

- When a scene ends at another step, the generator of the world gives other layouts for the later
  episodes of the other scenes. The evaluation counts only first episodes (qwm/evaluate.py:42-47).
- Bit equality needs the same device, the same code, and the same batch size.
- A saved result from older code (before FD1 and FD3) can differ. The identity test compares the
  hook on and the hook off in the same code.
- A gate above 0 makes the draws depend on the state (search.py:168). With the hook on, the code
  refuses a gate above 0.

## 8. Look-ahead options (no decision)

| Option | Measured error, median | Measured regret | Cost for each planner call |
|---|---|---|---|
| 1 step | 0.017 to 0.032 m | 0.005 to 0.011 m | one call, 9 rows for each scene |
| 2 steps, held action | 0.028 to 0.052 m | 0.009 to 0.018 m | one call (k is an input) |
| 2 steps along the search path (a1 = the child action) | not measured on candidates; 0.045 m on the taken actions of `car` (development run, section 15.3) | not measured | one call on 36 paths |

- More than 2 steps: not trained (k is 1 or 2) and not measured. It needs a new training, or a
  chain with a stale `b0`.
- In 2 steps the robot moves only 0.25 to 0.50 m (measured, the "no move" guess).
- The build implements 1 step and 2 steps with a held action. The argument `--lookahead {1,2}` has
  no default.

## 9. Weight options (no decision)

1. Fixed weight w: `score -= w * cost`.
   - The scale of the score differs for each rule. `random` gives [0, 1.75). `q` gives units of
     return. A value of w needs a selection on scenes that are not report scenes.
2. Hard filter: a candidate with a cost above `reject` gets the score -inf.
3. Rank: the code keeps the candidates with a cost of at most `min + tol`, then the scorer picks.
   - For `random`, this is "the least cost, then a random tie".

Arguments, with no default: `--weight-form {fixed,filter,rank}`, `--weight w`, `--reject r`,
`--tol t`.

The pick in `sample` and `mean` (no scorer):

- fixed and rank: candidate 0, unless a candidate has a cost lower by more than `tol`. Then the
  candidate with the least cost (0 for fixed).
- filter: candidate 0 when it is not rejected. Else the first candidate that is not rejected.

When the filter rejects every candidate of a scene, that scene acts with the plain choice and
counts `all_rejected`.

## 10. Arguments of the build (scripts/evaluate.py)

- `--hook` (off by default; off is the baseline path).
- `--motion <file>`, `--source {model,sim}`, `--rules <file>`.
- `--lookahead`, `--weight-form`, `--weight`, `--reject`, `--tol`, `--extra-candidates`.
- `--max-error-1 0.05`, `--max-error-2 0.08` (proposal values).

When the hook is on, the run refuses a missing value.

## 11. Counters

The counters are per scene and cover the first episode only:

| Counter | Meaning |
|---|---|
| `planner_calls` | steps at which the rule ran |
| `candidates_scored` | candidates that got a cost |
| `motion_calls`, `motion_rows` | calls and rows of the motion model |
| `penalty_calls` | calls of the active penalties |
| `sim_steps` | world steps of source C |
| `active_steps` | steps with an active penalty |
| `changed_steps` | `sample`, `mean`: the pick is not candidate 0. Search: the action differs from the action of a search with no cost and the same draws, and the scene is active |
| `plain_searches` | steps at which the search ran a second time with no cost, to measure `changed_steps` |
| `all_rejected` | steps at which the filter rejected each candidate |
| `ms_per_step` | wall time |

They go into the result JSON next to `per_batch_success`.

## 12. Failure modes

The run stops, with a message that names the cause, when:

- the motion file is missing (the message names the command of section 3);
- the file is an old `readout_*.pt`, or a file with no `format`;
- the body, the task, `QWM_WS_OPTS`, or the checkpoint sha256 is another one;
- the error is above `--max-error-1` or `--max-error-2`;
- the input dimension is not 75;
- a predicted pose or a cost is not finite (the message names the penalty, the scene, and the
  step);
- a cost has a shape that is not `[E, n]`;
- the hook is on with K != 1, a leader mode, `obs_mode` full, or a gate above 0;
- source C has more rows than one chunk of the search.

The run does not stop when the filter rejects each candidate. It acts as in section 9.

## 13. Files

The build changes:

- qwm/search.py: the optional `cost_fn`. With None, the code is unchanged.
- qwm/rollout.py: `Runner.step` takes an optional `hook`.
- qwm/evaluate.py: it passes the hook through and writes the counters.
- jev/workshop/readout.py: it imports `action_input` and writes the motion file.
- scripts/evaluate.py: the arguments of section 10.

The build adds:

- jev/workshop/motion.py
- jev/workshop/hook.py
- tests/test_planner_hook.py
- tests/test_motion_model.py

## 14. Acceptance criteria

1. Identity:
   - For each of the four rules and each of the five bodies, on the CPU, the hook on with an empty
     rule file (the motion model called) gives actions, observations, and `per_env_success` equal
     bit for bit to the hook off.
   - On the GPU, for each body with its selected rule on the development scenes, the result is
     equal scene by scene with the hook on and the hook off.
2. Isolation: a penalty active only in scene 0 leaves scenes 1 to E-1 equal bit for bit.
3. `sample`: candidate 0 equals the plain action. The global stream state is equal before and
   after the extra draws. The separate generator does not give the draws of the global stream.
4. Pull: the cost "distance of the pose to a point" picks the best candidate of B. With C, its
   regret is 0.
5. C restore: after a call of `SimSource`, the snapshot of the world shows 0 differences,
   generator and task tensors included.
6. Refusals: each case of section 12 stops with its message.
7. Parity: `MotionModel.predict` equals `pose + move_action(action_input(...))` of readout.py.
8. Counters: the counts equal the formula for known E, n, k, and T.

## 15. Facts for the ablation of decision 26

- The identity check of the main session (motion model on, empty rule file) is criterion 1. It
  needs no other build.
- A control with a wrong label is the same scene with the same draws and another penalty active.
  It gives a paired difference.
- A penalty that comes from no label can run through the same hook.
- B and C share the interface. `move_model` (the world model of the planner) can be a third
  source: the search already computes the predicted beliefs (`bp`, search.py:179).
- `move_action` reads the encoder belief `b0`. So it is not fully separate from the robot's
  learned model, and a training of the slow loop makes it stale (section 2.3).

## 16. Open questions for the user

1. Q11 of LABELS.md section 9: which rule the robot uses inside the loop. The hook works with each
   of the four rules.
2. Q8: the same draws or new ones for a retry. This design gives the same draws at no cost.
3. Q7: when "off after the retry" applies. The mask is set for each run.
4. Q6, Q9, Q10, Q12 (which counter is the unit of the budget), and Q13. No decision of the main
   session answers them.
5. The answer to the objection that the motion model is a second model beside the planner.
6. Which look-ahead (section 8) and which form of the weight (section 9).
7. The refusal threshold, a proposal of 0.05 m and 0.08 m.
8. Does a wall map and a gate map that the robot knows agree with decision 15? The main session
   puts the walls and the gates in `SceneView` (FD4, FD7). The question to the user stays.
9. When does the motion model train again after a training of the slow loop?
10. The number of extra candidates for `sample` and `mean`. The proposal is 9.

## 17. State of the build (2026-12-13)

The hook is built: `jev/workshop/hook.py`, `jev/workshop/motion.py`, and the changes of section 13.
`tests/test_planner_hook.py` and `tests/test_motion_model.py` hold 70 tests, and they pass on the
CPU. The GPU part of criterion 1 passed for two robots (below).

Two reviewers checked the build. Neither saw the report of the other.

- The first reviewer tried to refute the identity property. It compared the build with the code
  of commit 0ddc250 on the CPU in 24 cases: the bodies `car` and `omni`, the four rules, the hook
  off, the hook on with source B, and the hook on with source C, each with an empty rule file.
  The scenes ended two times inside each run. The actions, the observations, the rewards, the end
  flags, and the state of both random generators were equal bit for bit. It found no case that
  breaks the property.
- The second reviewer checked the behaviour of a penalty. It found the defects below. Each is
  fixed, and each fix has a test that fails without it.

| Finding | Fix |
|---|---|
| `changed_steps` of the search compared the pick only inside the beam that the cost had already changed. In one check the action changed in 62 of 64 scenes and the counter showed 0 | On a step with an active scene the code saves the global random stream, runs the search with no cost, restores the stream, and runs the search with the cost. The draws of the costed search do not change. The counter `plain_searches` counts the second search |
| The hook took a weight, a reject limit, or a tolerance that was below 0 or not finite | The hook refuses the value and names the argument |
| Source C ran the reset of a subclass of the world (the record wrapper), whose state the snapshot does not hold | Source C refuses a world that is not a plain `WorkshopEnv` |
| A motion file of another action rule, arena size, or step time loaded with no error. A file with a missing key stopped with a bare `KeyError` | The load compares them and refuses, with the key name |
| A rule row above the real scene count of the world gave an `IndexError` | The check uses the scene count of the world |
| A result file of a run with the hook passed as a baseline file | `action_rules.py`, `record_scenes.py`, and `rule_scenes.py` refuse a file whose saved arguments have the hook on |

Choices of the build where this file left one:

- `--extra-candidates` is the count of the extra candidates of `sample` and `mean`, with no
  default.
- The seed offset of the separate generator is 7919.
- A search mode other than the independent one is refused with the hook on.
- For `sample` and `mean` the weight form `fixed` does not read `--weight`. The help text says so.
- The task name in the motion file is "deliver" until the task seam gives the name.

The GPU part of criterion 1 (2026-12-13, the RTX 5090 of the first machine, the code of commit
36bdee1, copies of the baseline run folders of `car` and `fork`):

1. `readout.py --eval eval_development` trained and wrote the motion file of each robot.
2. `scripts/evaluate.py` ran the selected rule of each robot on the 2,048 development scenes two
   times: with the hook off, and with the hook on, the motion model as source, 2 steps of
   look-ahead, and an empty rule file.

| Robot | Rule | Baseline file (commit 224ed82) | Hook off | Hook on, empty rule file | Motion model rows |
|---|---|---|---|---|---|
| `car` | search, random scorer | 0.9775 | 0.9775 | 0.9775 | 5,655,384 |
| `fork` | sampled action | 0.9678 | 0.9678 | 0.9678 | 6,193,026 |

For each robot the three result files are equal in each key, with the outcome of each of the
2,048 scenes, except the error bar of the wall time. So the hook with an empty rule file gives
the baseline scene by scene on the GPU, while the motion model is called at each planner step.
`omni`, `diff`, and `reach` did not run in this check.

Open: a motion file for `omni`, `diff`, and `reach`; whether the rule arguments that the load
compares must hold the world model argument `wm`; the task name of the motion file, which is the
constant "deliver" and must come from the world before another task gets a motion model.
