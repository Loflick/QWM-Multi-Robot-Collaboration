# The kit and the task seam of the workshop world

Status on 2026-12-13: design. Not built. No learner has trained on it.

This file is the specification of phase 0: one change of the core, so that four build agents can
then add Route, Fetch, Cook, and Build in separate files with no merge conflict. The decisions FD1
to FD10 of the main session (2026-12-13) bind this file. The task rules are in jev/design/ROUTE.md,
FETCH.md, COOK.md, and BUILD.md. This file does not hold them.

## 1. Problem and limits

- The world (qwm/workshop.py) has one task, Deliver, built into the class WorkshopEnv.
- Deliver must not change. With the same options and seed, the new code gives the tensors of the
  present code bit for bit, for each body. So the baseline and its checkpoints stay valid.
- The baseline ran at commit 224ed82 (runs/workshop_plain, five bodies). Measured with git:
  `git diff 224ed82 aec4ff3 -- qwm/` changes only qwm/evaluate.py. So qwm/workshop.py and
  qwm/workshop_script.py at aec4ff3 are the code of the baseline.
- The contract with the learner (jev/WORKSHOP.md section 2.1) does not change: action [E,1,3], obs
  dict, reward 1 at success only, state() with decoder_target [E,1,6]. Columns 0:9 of local keep
  their meaning (qwm/rollout.py line 63 reads 5:9).
- No Python loop over scenes. Each new state tensor is part of snapshot and restore.

## 2. Findings: where the code assumes Deliver

Line numbers are those of commit aec4ff3. Each item: place; what it assumes; what the seam does.

- qwm/workshop.py:16-19, MAX_CRATES, LOCAL_DIM=28, TARGET_DIM. Deliver columns. LOCAL_DIM and
  MAX_CRATES move to deliver.py. TARGET_DIM=6 stays core.
- qwm/workshop.py:79-90, `_door_walls`, LAYOUTS. One shared list of maps. The maps move to the
  task file (FD7).
- qwm/workshop.py:119-125. Checks of num_crates and layout. Task checks (sizes, layouts).
- qwm/workshop.py:142-149. `bays` is core, and N comes from cfg. `bays` is a Deliver tensor, and
  N comes from sizes().
- qwm/workshop.py:166 in_bay, :170 _target, :535 _target_vectors. The Deliver goal. Deliver
  methods.
- qwm/workshop.py:194, :204-208. Points = 1 + 2N + M, one gap for all points. Points = 1 + P + M,
  a gap for each point.
- qwm/workshop.py:232-239. The fixed ring alternates crates and bays. task.fallback().
- qwm/workshop.py:253-255. The reset writes crates and bays. task.reset() writes them.
- qwm/workshop.py:296-308. Success = each crate in its bay and none held; gap; final_in_bay.
  task.success, task.progress, the failed end (FD1).
- qwm/workshop.py:396, :522. cfg.num_crates; each crate takes part in contact. env.num_crates;
  `& crate_on`.
- qwm/workshop.py:545-564. Columns 9:27 are Deliver, 27 is time, pillars come last. The core
  frame with T task columns (FD3).
- qwm/workshop.py:566-591. state() has bays, in_bay, target. Core keys + task.extra_state().
- qwm/workshop.py:595, `_SAVED` (a class constant). A fixed list of names. An instance attribute:
  core names + task names.
- qwm/workshop_script.py:80-88, `_scene`. The target crate and its bay. The Subgoal of the task
  (FD8).
- qwm/workshop_script.py:87, :98, :328. cfg.num_crates. env.num_crates.
- qwm/workshop_script.py:145 (`_unjam`), :331 (`_fork`). env._target(), env.in_bay(). The
  subgoal crate or point; Subgoal.settled.
- qwm/workshop_script.py:358, :399. zeros_like(env.in_bay()) for the shape. zeros [E, N] bool.
- qwm/evaluate.py:43, scripts/train.py:109, scripts/collect_offline.py:50,
  scripts/record_episodes.py:68, scripts/run_controls.py:56. terminated = success. They read
  info["success"]. Done by the main session (FD1).
- qwm/search.py:72-76, scorer "decoded". The decoded crate is compared with columns 5:9. No
  change. The baseline rules do not use this scorer.
- jev/workshop/record_scenes.py:98-175. Records crates, held, bays0, and computes `solved` from
  the bays. A generic record (section 9).
- jev/workshop/failure_page.py:73-74, 197-235. Draws bays and counts crates in bays. Stays a
  Deliver tool and refuses other tasks.
- jev/workshop/notes_page.py:72, 90. The text "task Deliver". Stays a Deliver tool and refuses
  other tasks.
- tests/test_workshop.py:14, 162, 165. LOCAL_DIM from qwm.workshop; env.in_bay(). Import from
  deliver; env.task.in_bay(env).

These tools need no change: rule_scenes.py, action_rules.py, first_run_summary.py, first_run.sh
(they pass QWM_WS_OPTS through), and readout.py (it reads local columns 0:4 and decoder value 4).

## 3. Files

- qwm/workshop.py: the core: bodies, drive, handles, contacts, gates, movers, crate_on, the step
  order, the contract, snapshot and restore.
- qwm/workshop_tasks/__init__.py: `load_task(name) -> Task` by
  importlib.import_module(f"qwm.workshop_tasks.{name}"). The module has the attribute TASK.
  `task_names()` lists the modules with pkgutil, except base. There is no registry dict, so there
  is no shared line to edit.
- qwm/workshop_tasks/base.py: Task, Sizes, Subgoal, the kind constants, ScriptTools, the helper
  on_pad.
- qwm/workshop_tasks/deliver.py: Deliver, moved from the core with no change of its arithmetic.
  It holds LOCAL_DIM=28, MAX_CRATES=3, and the layouts "open" and "door".
- qwm/workshop_script.py: the shared script. It reads a Subgoal.
- tests/workshop_golden.py: the golden script (section 7).
- tests/test_workshop_golden.py: the golden test.
- tests/test_workshop_kit.py: the probe task and the tests of the kit (section 8).

## 4. The task interface

A task is a stateless object (FD2). Its tensors live on the env as attributes. So snapshot,
restore, and getattr(env, name) work for them as for core tensors. A task method reads and
writes env.

```python
Box = tuple[float, float, float, float]  # x0, y0, x1, y1 in metres
Layout = tuple[tuple[Box, ...], tuple[Box, ...], tuple[Box, ...]]  # walls, doors, gates

@dataclass(frozen=True)
class Sizes:
    crates: int               # N, 1 or more
    points: int               # P, points that the sampler places after the robot
    obs: int                  # T, task columns of local
    movers: int = 0           # V
    mover_radius: float = 0.0 # m, for mover_touch
    strict_contact: bool = False  # the strict contact rule of section 5.9; False keeps the core bit for bit

CARRY, GO, WAIT, TAKE, CUSTOM = 0, 1, 2, 3, 4

@dataclass
class Subgoal:
    kind: Tensor     # [E] long
    crate: Tensor    # [E] long, the crate of CARRY and TAKE (other kinds: any valid index)
    point: Tensor    # [E, 2] m, the drop point of CARRY, the goal of GO
    settled: Tensor  # [E, N] bool, crates that the robot must not knock
    speed: Tensor    # [E] float, a cap from 0 to 1

class Task:
    name: str
    fields: frozenset[str]   # WorkshopConfig fields that the task reads, other than CORE_FIELDS
    layouts: dict[str, Callable[[WorkshopConfig], Layout]]
    def sizes(self, cfg: WorkshopConfig) -> Sizes          # raises ValueError for a bad value
    def tensors(self, env) -> dict[str, Tensor]            # zeros [E, ...] of the task tensors
    def regions(self, env) -> Tensor | None                # [1 + P, 4] boxes; None = whole arena
    def gaps(self, env) -> Tensor | None                   # [1 + P, 2] m: wall gap, point gap
    def fallback(self, env) -> Tensor | None               # [1 + P, 2] fixed layout, or None
    def reset(self, env, mask: Tensor, points: Tensor) -> None  # mask [E] bool, points [C, P, 2]
    def rules(self, env) -> Tensor                         # [E] bool: failed
    def success(self, env) -> Tensor                       # [E] bool
    def progress(self, env) -> tuple[Tensor, Tensor]       # error m [E], share done 0..1 [E]
    def target(self, env) -> tuple[Tensor, Tensor, Tensor] # vec_a, vec_b, goal, each [E, 2] m
    def observe(self, env) -> Tensor                       # [E, T], scaled by the task
    def extra_state(self, env) -> dict[str, Tensor]        # copies, added to state()
    def final(self, env) -> dict[str, Tensor]              # [E] values of the ended scene, for info
    def subgoal(self, env) -> Subgoal
    def script(self, env, tools: ScriptTools) -> Tensor    # [E, 3]; only a task that uses CUSTOM
    def draw(self, state: dict[str, Tensor], spec) -> DrawList   # FD9, types of qwm/camera.py
```

Rules for each member:

- `tensors`: the names must not be attributes of the env. The constructor raises ValueError for
  a collision. A stage, a timer, and each memory of a rule are task tensors (FD6, FD8).
- `final`: a method that returns a dict of name to an [E] tensor. At each step the core puts a
  copy of each value into info["final_<name>"], before the reset writes over the task tensors. A
  name whose key the core already sets (local, full, pos_error, angle_error, in_bay) raises
  ValueError in the constructor, which calls final() one time after the first reset. Deliver:
  the base method, {}.
- `regions`: a tensor [1 + P, 4], one box (x0, y0, x1, y1) for the robot and each of the P points.
  The pillars always use the whole arena. None keeps the present formula
  `(rand * 2 - 1) * limit`, bit for bit.
- `gaps`: a tensor [1 + P, 2], one row for the robot and each of the P points. Column 0 is the gap
  from the walls, doors, and gates. Column 1 is the gap from the other points. A point p is valid
  when its distance to each earlier point q is at least max(gap[p, 1], gap[q, 1]). The pillars
  keep pillar_gap from the walls and min_gap as their point gap. None keeps the present code:
  wall_gap and min_gap for each point.
- The constructor calls `regions` and `gaps` one time before the first reset. A value that is not
  None and not a tensor of the shape above raises ValueError that names the task and the method.
- `fallback`: the core uses it only with no walls, no gates, and no pillars, when the sampler
  finds no place. None means: sample the scene again, as with walls.
- `reset`: writes the rows of `mask` of crates, task tensors, and when needed crate_on,
  gate_closed, mover_track, mover_s, mover_v. It may draw from env._gen after the core draws.
- `rules`: runs after the physics and after step_count + 1. It updates task tensors and may call
  env.set_gates and env.set_crates_on. It returns failed: a state from which no action leads to
  success (FD1).
- `target`: goal is the vector "next target minus robot" in metres. It fills columns 5:9.
  vec_a and vec_b fill decoder_target 0:4 (FD3).
- `observe`: only the T task columns. The core adds the rest.
- `script`: a task that never gives CUSTOM does not define it (section 11).
- `draw`: the draw list for the camera (FD9): discs, rings, boxes, segments, each with a colour.
  A state with no geometry (gate, pad, stage, timer) gets a visible sign.

Deliver, moved from the core:

| Member | Deliver |
|---|---|
| fields | num_crates, bay_tol, door_half, wall_half |
| layouts | "open": no box. "door": `_door_walls` as now, no gate |
| final | {} (the base method) |
| sizes | crates = cfg.num_crates (1 to 3, else ValueError), points = 2N, obs = 18 |
| tensors | {"bays": zeros [E, N, 2]} |
| regions, gaps | None, None |
| fallback | The ring of workshop.py:233-238, with 1 + 2N points |
| reset | crates = points[:, :N], bays = points[:, N:2N] |
| rules | zeros [E] bool, writes nothing |
| success | in_bay().all(1) & (held < 0) |
| progress | (norm(crates - bays).mean(1), in_bay().float().mean(1)) |
| target | the present `_target_vectors`: crate - robot, bay - crate, goal |
| observe | cat(per_crate.flatten(1), one_hot) of workshop.py:551-556 |
| extra_state | bays, in_bay, target |
| subgoal | kind CARRY, crate = _target(), point = bays[target], settled = in_bay(), speed 1 |
| methods | in_bay(env), _target(env) as now |

## 5. The core

### 5.1 New core state

| Tensor | Shape | Meaning |
|---|---|---|
| crate_on | [E, N] bool | False: the crate is absent: no contact, no latch, not drawn |
| gates | [G, 4] | Gate boxes of the layout, constant |
| gate_closed | [E, G] bool | A closed gate is a wall for a body and a crate |
| mover_track | [E, V, 4] | Ends a and b of the track |
| mover_s | [E, V] | Place on the track in m from a |
| mover_v | [E, V] | Signed speed in m/s |
| mover_touch | [E, V] bool | Robot disc or present crate overlapped the mover (section 5.3) |

`env.num_crates`, `env.num_gates`, `env.num_movers` hold N, G, V. `env.task` holds the task.
`_SAVED` becomes an instance attribute: robot, crates, crate_on, pillars, held, hold_offset,
step_count, gate_closed, mover_track, mover_s, mover_v, mover_touch, and the task tensor names.
`_static` is true with walls, pillars, or gates.

### 5.2 Gate (FD4)

- `_out_of_walls`: after the loop over static walls, a second loop over the gates with the same
  formula, then `pos = torch.where(gate_closed[:, g, None, None], moved, pos)`. With G = 0 the
  loop does not run, so Deliver does not change.
- `_keep_out` gets the gate boxes, so no point of a scene starts in a gate.
  `_wall_distance(points)` without doors measures the static walls only.
- The constructor applies MIN_WALL to the gates.
- `env.set_gates(want: Tensor[E, G] bool) -> None`. A gate opens where want is false. It closes
  where want is true and its box is free. A box is not free when one of these is true:
  - the distance from the box to the robot centre is below body radius + 0.02;
  - the distance to a present crate centre is below crate_radius + 0.02;
  - with a towed crate, a point at 0.25, 0.5, or 0.75 of the line from the hitch to the crate is
    within 0.02 of the box.
  Otherwise the close waits. A task reads gate_closed, not its own wish. The arm of a grip passes
  above a gate. task.reset may write gate_closed directly, because the sampler keeps points out
  of the gate boxes.

### 5.3 Mover (FD5)

- No contact. A mover pushes nothing and nothing pushes it. `_out_of_static` gets no mover loop.
  The script does not go round a mover.
- Before each physics step: `s = s + v * h`. Where s > L: s = 2L - s, v = -v. Where s < 0: s = -s,
  v = -v. L = norm(b - a). The position is a + s * unit(b - a).
- After each physics step: mover_touch |= norm(robot - mover) < body radius + mover_radius, or
  any present crate with norm(crate - mover) < crate_radius + mover_radius. mover_touch is set
  to false after the action check of each control step.
- A task rule decides what a touch does, for example a failed end.

### 5.4 Absent crate (FD6)

- `_latch`: in_range & crate_on.
- `_physics`: free = (index != held) & crate_on. This mask drives the push-out, the spread, the
  bound, and the push-back of the robot. With crate_on all true the values do not change.
- `env.set_crates_on(on: Tensor[E, N] bool) -> None` writes crate_on. Where the held crate becomes
  absent, held = -1.
- A crate that becomes present on the robot or on a crate leaves it in the next contact step.

### 5.5 Observation and state (FD3)

local = [xy / A, cos, sin, holding, goal / A, unit(goal) | task.observe (T) | step / horizon |
(pillar - robot) / A for each pillar | gate_closed for each gate | (mover - robot) / A and
v * unit(b - a) / A for each mover]. A is the arena half size. So
local_dim = full_dim = 10 + T + 2M + G + 4V. Deliver: 10 + 18 + 2M = 28 + 2M, as now.

decoder_target = [vec_a / A, vec_b / A, holding, share][:, None, :].

state() returns copies of robot, crates, crate_on, pillars, walls, gates, gate_closed, movers
[E, V, 2], mover_touch, held, decoder_target, and task.extra_state(env).

### 5.6 The order inside one control step

1. Check the shape and the finite values of the action. On an error, no state changes.
2. mover_touch = false. Latch (present crates only).
3. For each substep: move the movers; the physics of today, in its order (closed gates are walls,
   absent crates take no part); update mover_touch.
4. Check that robot, crates, and mover_s are finite. Else RuntimeError with the name.
5. step_count + 1.
6. failed = task.rules(env). A result that is not [E] bool raises RuntimeError.
7. success = task.success(env) & ~failed. terminated = success | failed. truncated =
   (step_count >= horizon) & ~terminated. reward = success as float.
8. error, share = task.progress(env). info: success, failed, final_local, final_full,
   final_pos_error = error, final_angle_error = zeros, final_in_bay = share, and
   final_<name> for each item of task.final(env). failed, error, share, and the final values are
   copies, because the task can return its own tensors and the reset writes over them.
9. `_reset_masked(terminated | truncated)`. RecordingEnv needs this call before the new scene.
10. Return the observation.

### 5.7 The reset

1. Sample 1 + P + M points: regions or the present formula, and gaps or the present gaps
   (section 4). The pillars come last, as now.
2. Handle a failed place: resample (with walls, gates, or pillars, or with fallback None), or use
   task.fallback.
3. Draw the heading as now.
4. Write the rows of the mask: robot, pillars, held = -1, hold_offset = 0, step_count = 0,
   crate_on = true, gate_closed = false, movers = 0, mover_touch = false.
5. Call task.reset(env, mask, points[:, 1:1 + P]).
6. Run the loop that moves the robot out of the walls, as now.

When regions and gaps are None, the sampler runs the present code, so Deliver draws the same
random numbers in the same order.

### 5.8 Constructor

`WorkshopEnv(num_envs, body, device, cfg, seed, task=None)`. The keyword task takes a Task object
for the tests. Then cfg.task must equal task.name, else ValueError. The steps:

1. Check the body.
2. Load the task.
3. Check the fields.
4. Check the layout.
5. Call sizes().
6. Build the layout boxes and check their thickness.
7. Allocate the core tensors and the task tensors, with the name check.
8. Set up the generator and the link limit.
9. Build `_SAVED`.
10. Check the shapes of regions() and gaps() (section 4).
11. Reset.
12. Call final() one time and check its names (section 4).
13. Call `_observe()` one time. A width other than local_dim raises ValueError that names the task.

### 5.9 Strict contact (Sizes.strict_contact)

Problem: the contact of section 3 of WORKSHOP.md lets bodies overlap when a wall squeezes one of
them. The move back from a crate is one shift, and `_settle` can push the robot back into the
crate. So in a channel of inner width 0.9 m, a robot passes a crate, and a held crate passes a
free crate. A task that rests on the order of crates in a channel turns this rule on.

The rule runs at the end of each physics step, after the last `_settle` (`_strict` in
qwm/workshop.py). STRICT_ROOM is 0.01 m.

- A body is the robot group (the robot and a gripped crate) or one other crate. A towed crate is a
  body of its own.
- A pair is the robot disc and a present crate that it does not grip, or two present crates.
- A pair breaks the rule when its overlap at the end of the physics step is above STRICT_ROOM.
- Each pass sends both bodies of each pair that breaks the rule back to their poses at the start
  of the physics step. The core runs 1 + N passes.
- A towed crate that went back and has a link longer than tow_link + tow_slack breaks the link.
- set_crates_on refuses a crate that becomes present with an overlap above STRICT_ROOM with the
  robot disc or with a present crate. It raises ValueError and changes no crate. The task must
  move the crate to a free place first.
- Crate contact runs STRICT_ROUNDS (16) rounds in each physics step, not one. Each round pushes
  the free crates out of the robot disc and the held crate, and then pushes each two free crates
  apart. In a round, each pair of crates moves from the same poses (`_spread_all`), so the result
  does not depend on the labels of the crates.

Why each pair starts a physics step within STRICT_ROOM: the last physics step held the rule, a
reset keeps the points 1.1 m apart, and set_crates_on refuses an overlap. A state that a caller
writes directly (a test, or a snapshot of an env with the rule off) can break this. Then a pair
with an overlap above STRICT_ROOM goes back at each step until the contact rounds take it apart in
one step.

Why the state holds the rule after the step when it held it before: two bodies at their start
poses keep their start overlap, which is within STRICT_ROOM. So a pair that breaks the rule has a
body that is not back yet, and each such pass sends back one more body. With 1 + N bodies, no pair
breaks the rule after 1 + N passes. A body at its start pose is out of the walls, as a body that
stays is.

Why 16 rounds: with one round, the pass over the pairs in label order left half of a push as an
overlap on an earlier pair. Then the rule sent the train back. A robot could push a train of 3
touching crates in 3 of the 6 label orders, and in the other 3 the front crate did not move.
With 16 rounds, a robot at full speed that pushes a train of 3 crates leaves an overlap of
0.004 m or less, and the front crate gains the same distance in each label order.

Results on the channel probe of tests/test_workshop_kit.py:

- A robot that drives along a crate stops behind it. With the rule off it ends up to 1.26 m ahead.
- A robot that the rule sends back stops up to one physics step of motion (0.19 m) short of the
  crate. A drive away from a contact always moves it, because the overlap shrinks.
- A towed crate that the rule holds back stretches the link. Without the last item of the list
  above, `_tow_past_walls` breaks the link one physics step later, and only with walls. Between
  the two steps the link was up to 1.03 m long.
- With the rule off, the core gives the tensors of the present code bit for bit (the golden test).

## 6. Failure modes

Each item: the failure; what the code does.

- A gate closes on the robot, a crate, or a tow link. The close waits until the box is free. No
  error.
- A gate closes while the link already crosses a wall. The present rule breaks the link. No
  error.
- A mover meets the robot at a wall. No contact, so nothing is stuck. mover_touch is true. The
  task rule decides.
- A crate becomes present inside the robot or a crate. The next contact step pushes it out.
- The held crate becomes absent. held = -1.
- A failure and a success occur in the same step. Failure wins: reward 0 (FD1).
- A restore of a snapshot of another task. The snapshot holds "task": name. restore raises
  ValueError.
- A snapshot with a missing or extra key. restore raises ValueError with the key.
- A task tensor or a name of final() that collides. The constructor raises ValueError.
- regions() or gaps() of a wrong shape. The constructor raises ValueError.
- observe() of a wrong width. The constructor raises ValueError.
- rules() of a wrong shape. step raises RuntimeError.
- A CUSTOM row and a task with no script method. act() raises RuntimeError with the task name.
- script() of a wrong shape. act() raises RuntimeError.
- A value that is not finite. step raises RuntimeError with the tensor name.
- The sampler finds no layout in 50 rounds. RuntimeError, as now. Large gaps make this more
  likely.

## 7. Deliver does not change: the golden test

- tests/workshop_golden.py is a plain script. It uses only the API that exists at 224ed82 and
  after the change: WorkshopEnv(n, body, device, cfg, seed), WorkshopConfig, WorkshopScript(env,
  noise, seed), step, state(), snapshot, restore, and the attributes robot, crates, bays, pillars,
  held, hold_offset, step_count, fallback_layouts.
- Cases: each of omni, diff, car, reach, fork, with three option sets: open with 3 crates; open
  with num_crates=1; layout=door, arena_half=5.0, horizon=300, num_pillars=2.
- Each case: 64 scenes, seed 5, 320 control steps. The script with noise 0.2 (seed 5) acts on even
  steps, random actions (generator seed 7) on odd steps. The steps cross a reset.
- At step 100 the script takes a snapshot. After step 320 it restores and replays steps 101 to 320
  with the same actions.
- At each step it hashes with SHA-256: robot, crates, bays, pillars, held, hold_offset,
  step_count, local, the action, reward, terminated, truncated, success, final_local,
  final_pos_error, final_in_bay, and each key of state() of Deliver (bays, in_bay, target,
  decoder_target). At the end it hashes fallback_layouts. It prints one hash for each case and
  the path of the qwm package that it imported.
- tests/test_workshop_golden.py:
  1. Runs `git archive 224ed82 qwm` and extracts it into tmp_path.
  2. Runs the script two times in subprocesses on the CPU (CUDA_VISIBLE_DEVICES empty,
     OMP_NUM_THREADS=2): with PYTHONPATH = the extract, then with PYTHONPATH = the repository.
  3. Asserts that each run imported qwm from its own folder.
  4. Asserts that the hashes are equal.
  When git or the commit is missing, the test fails with a message. It does not skip.
- Time. Measured on 2026-12-13 on the CPU with 2 threads: the 10 cases of open and door with 64
  scenes and 320 steps took 13.2 s. Estimate for the 15 cases with the replay: 25 s for each run,
  so about 50 s for the test.
- The test is in place and passes before the first edit of the core, and after each step of
  phase 0.
- The one-time GPU check (the main session, one job at a time, when no training runs):
  1. Run the same script with device cuda at 224ed82 and after phase 0. The hashes are equal.
  2. Run record_scenes.py for one body on runs/workshop_plain/<body>_s0 with the development set,
     without --allow-diff. It reports 0 scenes with another outcome. Each array of the old npz
     equals the new array of the same key.
  3. Write the result into jev/WORKSHOP.md.
- tests/test_workshop.py keeps its tests. Only the import of LOCAL_DIM (from
  qwm.workshop_tasks.deliver) and the two calls env.in_bay() (now env.task.in_bay(env)) change.

## 8. Tests of the kit: the probe task

tests/test_workshop_kit.py holds a small task class, Probe, given to the constructor by the
keyword task. Probe has:
- 2 crates, 1 gate, 1 mover, a stage tensor, and a point with a large gap. A subclass returns the
  stage from final().
- A layout of one wall with a gate box as its door.
- A rule that fails the scene on a flag tensor.
- A CUSTOM subgoal on a flag, with a script method that returns a fixed action.

The tests, on the CPU, each under 60 s:

1. local_dim = 10 + T + 2M + G + 4V, and each column of the core frame and of decoder_target has
   the value of section 5.5.
2. A closed gate stops each body and a crate, and an open gate lets them pass. reach takes a crate
   across a closed gate with its arm.
3. set_gates waits while the robot, a crate, or a tow link is in the box. It closes in the first
   step after the box is free. It opens at once.
4. A mover follows its track, turns at both ends, and is at the computed place after k steps. A
   robot in its path keeps its place. mover_touch is true in the step of an overlap and false in
   the next step without one.
5. An absent crate: the robot passes through it, the latch does not take it, other crates do not
   push it, and it does not move. set_crates_on(false) on the held crate sets held = -1. A crate
   that becomes present inside the robot is outside after one step.
6. A failed end: terminated, reward 0, info failed true, info success false, and the scene
   resets. When success and failure occur in the same step, failure wins. info["final_stage"]
   holds the stage before the reset.
7. Snapshot, 50 steps across a reset, restore, the same actions: each tensor of `_SAVED` is equal,
   task tensors and kit tensors included. A snapshot of Deliver given to Probe raises ValueError.
   A snapshot with a missing key raises ValueError.
8. Errors at the edge: each case of section 10 and of section 6 raises its error, with the list
   of valid values where one exists.
9. Gaps: in 4,096 resets, each point keeps its wall gap from the walls, doors, and gates, and the
   gap max(point_gap[p], point_gap[q]) from each other point.
10. Bounds with gates that open and close at random: in 1,000 random steps of 64 scenes for each
    body, no body disc and no crate overlaps a closed gate or a wall by more than 0.07 m.
11. Script: for each body, GO ends within 0.5 m of the point in an open arena (estimate of the
    step limit: 60 steps). WAIT moves nothing. TAKE holds the crate and then stands still. With
    speed 0.3, no step moves the robot more than 0.3 * v_max * dt + 0.01 m. The rows of CUSTOM
    get the action of script(), and the other rows do not change.

## 9. The record tool

jev/workshop/record_scenes.py, class RecordingEnv:

- Per frame, as now: robot, crates, held, action. New, per frame: crate_on; gate_closed when
  G > 0; mover positions and mover_touch when V > 0; each task tensor under the key
  "task_<name>". So a stage and a timer are recorded (FD6, FD9).
- New per scene: success, failed, and each final_<name> from info of the step that ends the
  first episode.
- New in the file: task (the name), gates (the boxes), mover_radius.
- The Deliver check (solved from the last frame, workshop.py rule) stays for Deliver. For each
  task the tool asserts that the recorded info success equals per_env_success.
- The Deliver keys keep their names and shapes, so failure_page.py and notes_page.py read new
  Deliver records.
- failure_page.py and notes_page.py stay tools of Deliver. load_record stops with a message for a
  record whose task (key "task", absent means deliver) is not deliver. A page of clips from the
  camera is a later step.
- Update of 2026-12-16: with `--hook-run` the tool records an evaluation that ran with the planner
  hook (a retry, RETRY_LOOP.md). Such a record holds hook = 1. A baseline record holds hook = 0,
  and a record from before this date has no key hook.

## 10. Task selection and errors at the edge

- WorkshopConfig gets one field: task: str = "deliver". The run options are, for example,
  QWM_WS_OPTS="task=route,layout=<a layout of route>". The layout name and task are the only new
  run options. The constants and the wall maps of a task are in its file (FD7).
- local_dim follows from sizes() and the layout (section 5.5). Deliver keeps 28 + 2M, so its
  checkpoints load.
- CORE_FIELDS in qwm/workshop.py: arena_half, edge_margin, min_gap, crate_radius, dt, substeps,
  horizon, carry_slow, wheel_base, tow_link, layout, wall_gap, pillar_gap, num_pillars,
  pillar_radius, tow_step, tow_slack, task.
- The errors at the edge, each a ValueError that lists the valid values:
  - The task is not a module of qwm/workshop_tasks.
  - The layout is not a key of task.layouts. The default "open" is not valid for a task without
    it, so the user names the layout.
  - A field that is neither in CORE_FIELDS nor in task.fields has a value other than its default.
    Example: num_crates=2 with task=route.
  - sizes() refuses a value, for example num_crates=4 for Deliver.
  - num_pillars is outside 0 to 4, or a wall or gate is thinner than MIN_WALL, as now.
  - An unknown key in QWM_WS_OPTS. scripts/common.py parse_opts raises AttributeError today. It
    raises ValueError with the field names after phase 0.

## 11. The script seam (FD8)

- act() reads sub = env.task.subgoal(env) one time and gives it to the routines.
- CARRY: the present `_grip` or `_tow` path. In it, crate = crates[rows, sub.crate],
  bay = sub.point, others = (index != sub.crate) & crate_on, and `_fork` reads sub.settled in
  place of in_bay().
- GO: hold = -1. omni: the velocity of the present omni path to the point. diff and reach:
  `_goto` on the routed way. car and fork: forward = (dist / 0.5).clamp(max=1), with dist the
  distance to the point, and steer = (2 * err).clamp(-1, 1) on the routed way, as the far branch
  of `_tow`. Two more rules for car and fork:
  - On the last leg (the routed way is the point), a point inside the turn circle (radius
    wheel_base / tan(turn), plus FORK_ROOM = 0.1 m) makes the car reverse at FORK_TURN = 0.6 with
    the steering at the other limit, so that its heading turns to the point. On an earlier leg
    the car does not reverse. A reverse there takes the car back past the waypoint at a door
    corner, and the route then changes between the two sides of the door.
  - Within GO_STOP = 0.25 m of the point, forward = 0.
  Measured: 256 scenes, 200 steps, random starts and points, share within 0.5 m at the end. Each
  body gets 1.00 in an open arena with 2 pillars, through a gate, through two gates, and round a
  U-turn in a corridor of 2.4 m (tests/test_workshop_kit.py).
- WAIT: zero motion. hold = +1 where the robot holds a crate, else -1.
- TAKE: the CARRY path while no crate is held. Then zero motion and hold = +1.
- CUSTOM: the rows of this kind get the action [E, 3] of task.script(env, tools). The script
  calls it only when a row has this kind. `tools` is a ScriptTools object of base.py that wraps
  the shared routines of the script:
  - `tools.route(xy, goal, holding) -> [E, 2]`: the next point of the way round the walls
    (`_route_held`).
  - `tools.detour(xy, way, active, clearance) -> [E, 2]`: the way round crates and pillars
    (`_detour`).
  - `tools.goto(xy, theta, way) -> (forward [E], turn [E])`: the steering of a heading body
    (`_goto`).
  - `tools.fork(xy, theta, way, direct, offset, holding) -> (forward [E], steer [E])`: the
    steering of the car drive with a front grip (`_fork`).
  - `tools.go(point) -> [E, 3]`: the full action of GO for the body.
  - `tools.body`, `tools.clear_free`, `tools.clear_hold`: the body row and the clearances.
  Build uses CUSTOM for the insert routine of each body.
- speed: omni caps the length of (a0, a1). The other bodies cap |a0|. The turn and the steering do
  not change. The cap acts before the noise, and also on the rows of CUSTOM.
- The jam rule is off in WAIT, TAKE, and CUSTOM, and in a GO row within GO_STOP of its point. In
  those rows its memory restarts (ref = xy, still = 0, escape = 0). In `_unjam` for omni, the anchor is the subgoal crate (CARRY, TAKE) or
  the point (GO).
- `_detour` masks absent crates. It does not go round movers (FD5). The routing graph holds the
  static walls only, and treats a gate as a door (FD4). The task orders its subgoals, so that a
  gate is open before the robot must pass.
- So that Deliver does not change: the script computes GO, WAIT, TAKE, and CUSTOM only when some
  row has that kind, applies the speed cap only when some speed is below 1, and draws the noise
  as now.
- Specific to Deliver, in deliver.py: the choice of the nearest crate that is not in its bay.

## 12. Build order

Phase 0, one agent. The tasks in this order:

1. Write the golden script and test (section 7). They pass before any edit.
2. Write base.py and `__init__.py`. Move Deliver into deliver.py. The core calls the task. The
   golden test passes.
3. Add the kit to the core: crate_on, gates, set_gates, movers, mover_touch, the gaps of each
   point, the failed end with info["failed"], task.final(), the snapshot key "task". The golden
   test passes.
4. Add the script seam with ScriptTools (section 11). The golden test passes.
5. Write the probe task and the kit tests (section 8).
6. Change scripts/common.py: parse_opts raises ValueError for an unknown key. Update the comment
   of make_env.
7. Change the record tool, and add the Deliver refusal of failure_page.py and notes_page.py
   (section 9).
8. Add a section to jev/WORKSHOP.md that points to this file.
9. Last, and only when qwm/camera.py exists (another agent builds it now; phase 0 does not import
   it before this step): Deliver.draw(state, spec). It draws walls as boxes, pillars and present
   crates as discs (a colour for each crate index), bays as rings in the colour of their crate,
   the robot disc with a heading segment, and the handle point. A test renders one state.

Phase 1, four agents in parallel. Each agent owns these files and no other (FD10):

| Agent | Files |
|---|---|
| Route | qwm/workshop_tasks/route.py, tests/test_task_route.py, jev/design/ROUTE.md |
| Fetch | qwm/workshop_tasks/fetch.py, tests/test_task_fetch.py, jev/design/FETCH.md |
| Cook | qwm/workshop_tasks/cook.py, tests/test_task_cook.py, jev/design/COOK.md |
| Build | qwm/workshop_tasks/build.py, tests/test_task_build.py, jev/design/BUILD.md |

Each task test holds: the contract for each body, a restore across a reset, the floor of the
scripted success for each body, and the failed end. A need for a core change goes to the core
owner as a request, not an edit.

## 13. Acceptance criteria of phase 0

1. The golden test passes on the CPU for the 15 cases, with the replay after a restore.
2. The one-time GPU check of section 7 passes, and its result is in jev/WORKSHOP.md.
3. tests/test_workshop.py passes with only the import and the two in_bay lines changed.
4. Each kit test of section 8 passes, each under 60 s.
5. Each error of section 10 raises ValueError with the valid values.
6. `load_task` finds deliver with no registry edit. A new file in qwm/workshop_tasks with TASK is
   found with no other change.
7. info holds failed for each task, and final_<name> for each name of task.final(env).
8. record_scenes.py writes the new keys, and failure_page.py and notes_page.py refuse a record of
   another task with a message.
9. The other tests of the repository pass on the CPU.
10. After qwm/camera.py exists: Deliver.draw renders one state, and its test passes.

## 14. The design that was rejected

A subclass for each task (RouteEnv(WorkshopEnv) that overrides `_reset_masked`, step, and
`_observe`). Rejected for four reasons:
- Each subclass copies the step order.
- RecordingEnv already subclasses the env, so the tools would need one record class for each task.
- The kit physics needs the core change anyway.
- Deliver would stay special code in the base class, so the proof that it does not change would be
  weaker.

## 15. Risks and open questions

Risks:
- The golden test needs commit 224ed82 in the history. A shallow clone breaks it.
- The CPU test does not prove equality on CUDA. The one-time GPU check covers that.
- A gate that closes on the way of the robot can stop the script. The subgoals of a task must
  prevent that.
- For car and fork, GO to a point inside the turn circle can loop. A task gives GO a tolerance of
  0.5 m or more (estimate).
- Large gaps of each point make a failed layout more likely. Each task test runs 4,096 resets.
- final_in_bay keeps its name. For a new task it holds the share of the chain done.

Open questions for the user:
1. Are the constants of a task run options? Answered by FD7: no, they are fixed in the task file.
2. Does one network train on more than one task? Then local_dim must be equal across tasks. Open.
3. Does a mover turn back at the robot, or does the scene fail? Answered by FD5: the mover has no
   contact. A task rule decides what mover_touch does.
4. Does failure or success win in the same step? Answered by FD1: failure wins.
5. What does the decoder target hold for a task with no crate to carry? Answered in part by FD3:
   the task gives vec_a and vec_b in target(). Each task file says what they are.
6. Does the speed cap of a Subgoal also cap the turn rate? This file says no. Open.
7. Is the jam rule off in CUSTOM rows? This file says yes, so that an insert routine is not cut
   by an escape. Open.

## 16. Additions of the main session (2026-12-13)

These points are part of phase 0. They answer questions that the task designs raised.

1. Script memory. `subgoal` and `script` can write task tensors that are memory of the script (the
   side of Route, the phase of Build). A learner episode does not call them, so such a tensor
   must not change the physics, the observation, the success, or a failed end. A reset sets it
   to 0.
2. The failed ends of a task. FD1 names the dead state as the rule. A task can also name another
   failed end in its specification, with a reason. Route does: a touch of the mover.
3. `env.set_gates` opens a gate at the call. The state of a gate does not change inside the
   physics steps of one control step.
4. Run options. The arena half size, the horizon, the pillar count, and the edge margin stay run
   options of the world (CORE_FIELDS). A task specification gives the full option line of its
   runs. A task refuses a value that it cannot use.
5. The jam rule is off in the rows of CUSTOM (question 7 of section 15): the routine of the task
   owns the action. A task that wants the jam rule there calls it through `tools`.
6. The speed cap of a subgoal does not cap the turn rate (question 6 of section 15).
