# The workshop world: design

Status on 2026-12-12: the build exists and its tests pass (sections 10 and 12.6). Two runs of plain
training with seed 0 ended: the open arena (section 11) and the layout `door` with walls and pillars
(section 13). The failed scenes of the car are drawn on a page (section 13.3). A review of the code
ended and its fixes are in (section 13.4). A longer training of the car and a measurement of each
action rule ran (sections 13.5 and 13.6). On 2026-12-13 the body `fork` took the place of the dozer in
the grid of the five bodies (section 14). `LABELS.md` section 8 holds the decision for this world, the
five bodies, and the five tasks, and its section 9 holds the open questions before the next build. This document is the specification of the first build: the
world, the five bodies, the task Deliver, and its scripted controllers. Phase 0 added the task seam, the
kit, and the camera (section 16); the four other tasks, the labels, and the loop are not built.

## 1. Problem

The idea of `LABELS.md` needs robots of different body that each learn a long task from scratch, with a
plain training that reaches a real ceiling. No public simulator gives that inside our compute
(`LABELS.md` section 8.1). This world gives it in the stack of this repository, so that the present
learner trains one robot with no change to its code.

## 2. System boundary

### 2.1 The contract with the learner

The learner already trains a team of one robot (checked on 2026-12-12 with the team `p1g0s0`). The world
keeps the contract of `qwm/env.py`, so `qwm/rlpd.py`, `qwm/nets.py`, `qwm/search.py`, `qwm/belief.py`,
`qwm/buffer.py`, and `qwm/rollout.py` do not change.

| Item | Contract |
|---|---|
| Robots | `K = 1`. `env.types` is a tensor `[0]`. |
| `reset()` | Returns `obs`. |
| `step(action)` | Returns `obs, reward, terminated, truncated, info`. A scene that ends resets inside `step`. |
| `obs` | A dict: `local` `[E, 1, local_dim]`, `full` `[E, 1, full_dim]` (equal to `local`), `comm` `[E, 1, 1]` bool, true. |
| `action` | `[E, 1, 3]`, each value in -1 to 1. A wrong shape or a value that is not finite raises `ValueError`. |
| `reward` | `[E]`, 1 at the step of success, else 0. The critic of the learner clamps its target to 0 to 1. |
| `terminated`, `truncated` | `[E]` bool. Success terminates. The horizon truncates. |
| `info` | `success`, `final_local`, `final_full`, `final_pos_error`, `final_angle_error` (zeros), `final_in_bay` (the share of crates in their bays). The `final_*` values hold the state before the reset. |
| `state()` | A dict with `decoder_target` `[E, 1, 6]`, the physical tensors `robot`, `crates`, `bays`, `pillars`, `walls`, `held`, and the derived `in_bay` and `target`. It is the state after a reset when the scene ended in the last step. |
| Attributes | `num_envs`, `device`, `types`, `local_dim`, `full_dim`, `cfg` with `horizon`, `dt`, `arena_half`. The top speed is in the body table (`env.body.v_max`), not in `cfg`. Only the option `--message-record` of `scripts/train.py` reads `cfg.v_max`, and this world does not support that option. |

Two scripts get one new branch each: `scripts/common.py` (`make_env` builds this world when
`QWM_SIM=workshop`; `QWM_BODY` names the body) and `scripts/collect_offline.py` (it builds the scripted
controller of this world).

### 2.2 Data model

The state is a set of tensors with the scene as the first dimension. No Python loop runs over scenes.

| Tensor | Shape | Meaning |
|---|---|---|
| `robot` | `[E, 3]` | x, y, heading |
| `crates` | `[E, N, 2]` | centre of each crate, `N = cfg.num_crates` (default 3) |
| `bays` | `[E, N, 2]` | centre of the bay of each crate |
| `held` | `[E]` long | index of the crate that the robot holds, or -1 |
| `hold_offset` | `[E, 2]` | position of the held crate in the robot frame (grip), unused for tow |
| `step_count` | `[E]` long | control steps since the reset |

`snapshot()` returns a copy of these tensors and of the state of the random generator.
`restore(snapshot, env_ids=None)` writes them back. After a restore of every scene, equal actions give
equal states, bit for bit, also when a scene ends and a new one starts. A restore of some rows leaves
the generator as it is, because the rows share it. `state()` returns copies. The loop of `LABELS.md` needs this for a retry and
for a restart before the first fault.

### 2.3 Failure modes

| Failure | What the code does |
|---|---|
| An action of a wrong shape, or with a value that is not finite | `step` raises `ValueError` with the shape or the count of bad values. No state changes. |
| A body name that the table does not hold | The constructor raises `ValueError` and lists the valid names. |
| The sampler of scenes finds no valid place for a point in 20 tries | That scene gets a fixed layout that is valid for each body. A counter `fallback_layouts` counts these scenes. A test asserts that the share is below 1 percent. |
| A crate or the robot ends inside a wall after the contact steps | The contact code moves it to the nearest free point. A test asserts that no centre is outside the arena after 2,000 random steps. |
| A restore with a snapshot of another scene count | `restore` raises `ValueError`. |
| A value that is not finite in the state | `step` raises `RuntimeError` at the end of the step, with the name of the tensor. This is a bug, not an expected failure. |

## 3. The world

- The arena is a square with half size 4.5 m and walls at its edge. Deliver has no inner wall.
- A crate is a disc of radius 0.3 m. A crate moves only when a robot pushes, carries, or tows it.
- A bay is a point. A crate is in its bay when its centre is within 0.35 m of the bay.
- A control step is 0.25 s and holds 2 physics steps. The horizon is 200 control steps (50 s).
- Order of one physics step: move the robot by its drive model; move the held crate with it; push the
  robot out of the arena edge, and when a gripped crate is past the edge, move the robot and the crate
  back together; push each free crate out of the robot (the body disc and a held crate); push each free crate out of the edge; push free crates apart; push the robot out of each crate
  that could not move. Each contact is a disc against a disc or a disc against the arena edge.
- The arm of `reach` is not a body in this build. Only the crate at its end touches things.

## 4. The five bodies

One table holds each body. A new body is a new row.

| Body | Drive | Top speed | Turn | Radius | Handle | Detail |
|---|---|---|---|---|---|---|
| `omni` | In each direction: velocity = top speed times (a0, a1), and an action vector longer than 1 is cut to length 1, so the top speed is the same in each direction. The heading does not change | 1.5 m/s | none | 0.20 m | grip | Grips a crate whose edge is within 0.15 m of the body, in each direction |
| `diff` | Forward speed a0, turn rate a1 | 1.5 m/s | 2.0 rad/s | 0.20 m | grip | The grip point is 0.5 m ahead of the centre; it grips a crate whose centre is within 0.2 m of that point |
| `car` | Forward speed a0, steering a1, wheel base 0.5 m, steering limit 0.6 rad | 1.8 m/s | radius of 0.73 m or more | 0.25 m | tow | The hitch is 0.25 m behind the centre; it takes a crate whose centre is within 0.45 m of the hitch; the crate follows at 0.6 m from the hitch |
| `reach` | Forward speed a0, turn rate a1 | 1.0 m/s | 1.5 rad/s | 0.25 m | grip | The grip point is 1.2 m ahead of the centre; it grips a crate whose centre is within 0.2 m of that point |
| `fork` | As `car`: forward speed a0, steering a1, wheel base 0.5 m, steering limit 0.6 rad | 1.5 m/s | radius of 0.73 m or more | 0.25 m | grip | As `diff`: the grip point is 0.5 m ahead of the centre; it grips a crate whose centre is within 0.2 m of that point |

The five bodies since 2026-12-13 are `omni`, `diff`, `car`, `reach`, and `fork` (`LABELS.md` decision
20, and section 14 of this document).

The first build had the body `dozer` in the place of `fork`: forward speed a0 and turn rate a1, 1.2 m/s,
1.6 rad/s, a radius of 0.35 m, and a blade of 5 discs of radius 0.12 m across 1.0 m on a curve, with
no grip. Its handle rule was push: no latch, the blade and the body push a crate by contact. The
first two runs used it (sections 11 and 13). Its code left the world on 2026-12-13 (section 14.5).
The sections 10 to 13 are records of that time and still name it.

Rules for a handle.

- grip: when a2 is above 0, nothing is held, and a crate is in range, the robot holds the nearest such
  crate. The crate keeps its position in the robot frame. When a2 is 0 or less, the robot releases it and
  the crate stays where it is. With a crate, the top speed is 0.6 times the value of the table.
- tow: the same latch rule at the hitch. The crate then moves to the point at 0.6 m from the hitch on the
  line from the hitch to the crate. The angle of that line from the line straight behind the robot stops
  at 1.96 rad, where the crate touches the body. With a crate, the top speed is 0.6 times the value of the table.
- Each body pushes a crate that it does not hold by contact with its body disc. So a robot can knock a
  crate out of its bay.

## 5. The task Deliver

- A scene has `N` crates and `N` bays. Crate `i` belongs to bay `i`.
- Success: each crate is in its bay at the same step and the robot holds none. The scene terminates with
  reward 1.
- A crate in its bay is not fixed. The robot can push it out again.
- Layout: the start of the robot, the crates, and the bays are uniform in the arena, each at 1.8 m or more
  from the arena edge and at 1.1 m or more from each other point of the scene. The sampler places one
  point after the other, with up to 20 tries for a point. The margin from the edge
  left room for the dozer of the first build to get behind a crate, and it leaves room for the car
  to pull past a bay. The value stays, so that the scenes do not change.
- The heading of the robot at the start is uniform.

## 6. Observation

`local` has 28 columns. Positions are divided by the arena half size.

| Columns | Content |
|---|---|
| 0:2 | position of the robot |
| 2:4 | cos and sin of the heading |
| 4 | 1 when the robot holds a crate |
| 5:7 | vector to the next target: the bay of the held crate, else the nearest crate that is not in its bay |
| 7:9 | unit vector of columns 5:7 |
| 9:24 | for each of 3 crates: crate minus robot (2), bay minus crate (2), 1 when the crate is in its bay |
| 24:27 | one-hot of the held crate |
| 27 | step count divided by the horizon |

With fewer than 3 crates the unused columns are 0. Columns 5:9 keep the place of the goal columns of
`qwm/env.py`, because `qwm/rollout.py` reads them there.

`decoder_target` has 6 values for the crate of columns 5:7 (the held crate, else the nearest crate that is
not in its bay): crate minus robot (2), bay minus crate (2), the held flag, the share of crates in their
bays.

## 7. Scripted controllers

One class, `WorkshopScript(env, noise, seed)`, with `act()` that returns `[E, 1, 3]`. It reads `env.state()`. It
has one routine for each handle. Each routine works on the nearest crate that is not in its bay, and
it keeps no memory. Only the jam rule of section 12.5 keeps counters.

- grip: go to the crate until it is in grip range (a body with a heading turns to face it first), hold,
  move until the crate is within 0.15 m of the bay, release. A body with the drive of a car (`fork`)
  cannot turn on the spot, so it has its own steering rule (section 14.2).
- tow: turn by driving forward until the back points at the crate, then reverse onto the crate; hold
  when the crate is in range of the hitch; drive toward the point 0.85 m past the bay on the line from
  the crate through the bay (the hitch distance plus the link, so that the crate comes to rest on the
  bay); release when the crate is within 0.25 m of the bay.

`noise` adds Gaussian noise to the action, as `qwm/scripted.py` does. The controllers have two uses: their
success shows that the scenes have a solution for each body (`LABELS.md` decision 8), and their episodes
are the prior data of the learner.

## 8. Tests (the acceptance criteria)

`tests/test_workshop.py`, on the CPU, each under 60 s.

1. Contract: the shapes and keys of section 2.1 for each body; a bad action raises `ValueError`.
2. Drive: `omni` moves in each direction; `diff` and `reach` do not move sideways; the path of
   `car` and of `fork` at full steering has a radius within 5 percent of 0.73 m (wheel base divided by
   the tangent of the steering limit), and neither turns on the spot.
3. Handle: a grip holds and releases; a towed crate stays at 0.6 m from the hitch; a robot knocks a
   free crate out of a bay; a held
   crate slows `omni`, `diff`, `reach`, `car`, and `fork` to 0.6 of the top speed.
4. Bounds: at each of 2,000 random steps in 64 scenes, the centre of the robot keeps its radius from the
   arena edge, a crate that the robot does not hold keeps 0.3 m, a held crate passes that limit by at
   most 0.01 m, and each value is finite.
5. Restore: a snapshot, 50 steps, a restore, and the same 50 actions give equal tensors.
6. Seeds: the same seed gives the same scenes.
7. Layout: the share of fallback layouts in 4,096 resets is below 1 percent.
8. Script: for each body, the scripted success on 256 scenes is 0.9 or more with 1 crate and 0.7 or more
   with 3 crates, with no noise. The measured values go into section 10.
9. Learner: for each body, 5 updates of the learner run on the CPU with this world and prior data of 20
   scripted steps.
10. Observation (added on 2026-12-12 after the review of section 13.4): for each body, each column of
    `local` and each value of `decoder_target` equals the value that the test computes from the state
    tensors and the table of section 6, in scenes with and without a held crate.

## 9. The first run

After the tests pass: for each body, collect the prior data with the script (as `scripts/collect_offline.py`
does), train with seed 0 for 12,000 steps, and evaluate the best checkpoint with the search at depth 2 on
2,048 scenes. One job at a time on the GPU. The run reports for each body: the scripted success, the
success of the learner with and without the search, the training curve, and the time.

What the run decides.

- Each body learns the task, and the success is below 1: the world fits the claim. The next build is the
  camera, the labels, and the loop.
- A body stays near 0: the task is too hard for a plain training with the reward at the end. Then the
  options are a shorter chain (2 crates), a discount nearer to 1, or a share of the reward for each
  crate. This is a decision for Munish.
- Each body reaches 1: the task has no failure to label. Then the options are a harder layout (inner
  walls, a mover) or the next task.

## 10. Measured values

Build of 2026-12-12. `tests/test_workshop.py`: 52 tests pass on the CPU in 24 s.

Scripted success on 256 scenes, seed 1, no noise, and the mean count of control steps of a solved scene:

| Body | 1 crate | 3 crates |
|---|---|---|
| `omni` | 1.000, 23 steps | 0.996, 70 steps |
| `diff` | 1.000, 26 steps | 1.000, 80 steps |
| `car` | 1.000, 25 steps | 0.984, 95 steps |
| `dozer` | 1.000, 32 steps | 0.762, 117 steps |
| `reach` | 1.000, 27 steps | 1.000, 83 steps |

With the action noise of the prior data (0.2), 3 crates: `omni` 1.000, `diff` 1.000, `car` 0.938,
`dozer` 0.629, `reach` 1.000 (measured before the fixes of the review below).

The sampler used no fixed layout in these runs.

What the build changed against the first design.

- Contacts have no friction. A flat blade let a crate slide off its end in a straight push, so the
  blade is a curve now.
- A turn on the spot at the first place behind the crate (0.97 m) knocked the crate with the end of the
  blade. The place is at 1.37 m now, and the edge margin is 1.8 m so that this place is inside the
  arena.
- The dozer was too slow for three crates in 200 steps at 0.9 m/s. Its top speed is 1.2 m/s and its
  turn rate is 1.6 rad/s.

Known limit: the script of the dozer. It fails 24 percent of the scenes with three crates. A reviewer
measured the failures before the fixes below (69 of 256 scenes): in 29 of them the robot stands still
for the last 50 steps. The dozer had knocked a crate outward, the point 1.37 m behind that crate is then
outside the arena, and the script waits at a point that it cannot leave. In 4 of the 69 a crate is at
the arena edge. A failed scene has 1.23 knocks of a crate out of its bay, a solved scene 0.39. So the
script does not show a solution for each scene of the dozer, and the prior data of the dozer hold fewer
solved scenes than those of the other bodies. A crate near the edge is a dead end for a body that only
pushes and turns on the spot.

### Review of 2026-12-12

Two agents reviewed commit `975a5fb`, each told to refute, with a different lens.

The lens of the learner found no defect on the default path: the collection, the training, and the
evaluation with the search ran on the CPU for `diff` and `dozer`, and each item of section 2.1 holds.
Its points and what was done:

| Point | Action |
|---|---|
| No file records the body, and `QWM_BODY` had the default `omni` | `make_env` now stops when `QWM_BODY` is not set or `QWM_ENV_OPTS` is set. `jev/workshop/first_run.sh` writes one folder for each body with the settings in `run.env` |
| The options `--lag`, `--no-roll`, `--no-messages`, `--dropout`, `--mode`, `--team` have no effect with one robot | The run script does not set them |
| `--scorer decoded` and `--message-record` read columns with another meaning | Do not use them on this world. The default scorer does not read these columns |
| `--obs full` gives no more than `--obs belief`, because `full` equals `local` | Not used |

The lens of the physics found defects. Fixed:

| Defect | Fix |
|---|---|
| A towed crate could pass through the body of the car (2,069 scene steps in 102,400 random steps) | The link angle stops where the crate touches the body. A test checks it |
| A restore did not repeat a scene that started inside the replay, because the snapshot did not hold the random generator | The snapshot holds it. A test checks a replay across a reset |
| `state()` returned the tensors of the world, and a later step changed them in place | `state()` returns copies. A test checks it |
| A restore of a snapshot from another device moved the state to that device | `restore` moves the values to the device of the world |
| The push script stopped at 0.35 m from the bay, not at 0.2 m, so a small knock took the crate out | A crate in the blade stays the target until 0.2 m |
| A physics step waited for the GPU twice to test whether a crate is held | Removed |

Not fixed, and accepted for the first run:

- The counter of the push script is not in a snapshot. A retry with that script can differ.
- Two free crates can overlap by up to 0.06 m for two steps, and by up to 0.11 m when the dozer pushes
  them into a corner. No robot passes through a free crate.
- After the arena edge stops a towed crate, the link has a wrong length (up to 0.04 m) until the next step.
- The scripts of `omni` and `car` can loop in rare scenes (the success values above include them).
- In the last observation of a solved scene the target columns name crate 0.

## 11. Result of the first run (2026-12-12)

The run of section 9, with `jev/workshop/first_run.sh` at commit `d3dd8c3`: plain training, seed 0,
12,000 steps, task Deliver with three crates. No label and no loop ran. The five bodies took 80 minutes
on the GPU, about 16 minutes for each body. `jev/workshop/results/first_run_s0.json` holds the numbers,
and `jev/workshop/first_run_summary.py` writes that file from the run folder.

Success of the best checkpoint on 2,048 scenes (evaluation seed 1000), with its standard error:

| Body | Prior data (script, noise 0.2) | With the search (depth 2) | Without the search | Failed scenes, with the search | Steps of a solved scene |
|---|---|---|---|---|---|
| `omni` | 1.000 | 1.000 | 0.998 ± 0.001 | 0 | 75 |
| `diff` | 1.000 | 0.9995 ± 0.0005 | 1.000 | 1 | 80 |
| `car` | 0.979 | 0.979 ± 0.002 | 0.973 ± 0.004 | 43 | 104 |
| `dozer` | 0.547 | 0.170 ± 0.009 | 0.042 ± 0.004 | 1,699 | 143 |
| `reach` | 1.000 | 0.990 ± 0.002 | 0.992 ± 0.003 | 21 | 87 |

The evaluation inside the training, one at each 500 training steps (256 scenes in 2 batches, the mean
action of the policy, no search):

| Body | Step 500 | Step 2,000 | Step 4,000 | Step 8,000 | Step 12,000 | Range of the last 4,000 steps |
|---|---|---|---|---|---|---|
| `omni` | 0.914 | 0.980 | 0.980 | 0.996 | 1.000 | 0.996 to 1.000 |
| `diff` | 0.723 | 0.969 | 1.000 | 1.000 | 1.000 | 1.000 |
| `car` | 0.000 | 0.457 | 0.902 | 0.945 | 0.949 | 0.918 to 0.980 |
| `dozer` | 0.000 | 0.000 | 0.000 | 0.008 | 0.043 | 0.012 to 0.059 |
| `reach` | 0.098 | 0.633 | 0.961 | 0.992 | 0.984 | 0.941 to 0.996 |

Two notes on the columns (review of section 13.4). "Prior data" is the rate over the episodes that
ended in the collection, so a short solved episode counts more often than a long failed one; over the
first episode of each scene the rate is at most 1 point lower. "Without the search" is the mean action
of the policy, with no noise.

What the run shows.

- Four bodies learn the task in 12,000 steps. The dozer does not.
- `omni` and `diff` solve each scene or all but a few: with the search they fail 0 and 1 of 2,048
  scenes, without it 4 and 0. For these two bodies the task has no failure to label.
- `reach` fails 1 percent of the scenes and `car` fails 2 percent. The claim of `LABELS.md` (a higher
  final success than plain training gives) has a room of 1 and 2 points on these bodies.
- The training of the dozer did not end. Its evaluation is 0 until step 4,500 and still rises at step
  12,000. So 0.170 is not the ceiling of the dozer.
- The search lifts the dozer from 0.042 to 0.170. For the other four bodies the search changes the
  success by less than 1 point.
- The prior data of the dozer hold a solved scene in 55 percent of the episodes, those of the other
  bodies in 98 to 100 percent.

What the run does not show.

- The noise of one training. The run has one seed.
- The kind of each failure. No analysis of the failed scenes ran.
- The plateau of `car` and `reach`. The evaluation of `car` moves between 0.92 and 0.98 in the last
  4,000 steps.
- Whether the dozer learns the task with a longer training.

Against the rule of section 9, the outcome is a mix that the rule does not name as one case. Two bodies
reach 1, two bodies are 1 and 2 points below 1, and one body is near 0. The world in this form does
not fit the claim yet: four bodies leave too few failures, and the failures of the dozer are those of
a training that did not end. The options of section 9 stay as written. The decision is for Munish:

- for the four bodies: a harder layout (inner walls, a mover) or the next task;
- for the dozer: a longer training first (12,000 steps cost 16 minutes), then a shorter chain, a
  discount nearer to 1, or a share of the reward for each crate.

## 12. Walls and pillars: the layout `door` (design of 2026-12-12)

Munish after the first run: "Let's make the tasks harder with walls and obstacles. Then try again."

### 12.1 Problem

Deliver in the open arena leaves too few failures on four bodies (section 11). The world gets inner
walls and obstacles, so that a robot must find a way, pass a door, and go round things that change
from scene to scene. The open arena stays as it is: no body changes there, and the numbers of
section 11 stay valid for the present code.

### 12.2 Data model

| Item | Form | Meaning |
|---|---|---|
| `cfg.layout` | `"open"` or `"door"` | The name of the wall map. `LAYOUTS` holds one function for each name. It returns the walls and the doors. A new map is a new entry |
| `walls` | `[W, 4]`, constant | Each wall is a box with sides along the axes: x0, y0, x1, y1 in metres. The same boxes in each scene |
| doors | boxes, constant | A door is the open box between two walls. Nothing stops there. No point of a scene starts there |
| `pillars` | `[E, M, 2]`, `M = cfg.num_pillars` | Centre of each pillar. A pillar is a fixed disc of radius 0.3 m at a random place of the scene. Part of a snapshot |
| `local` | `28 + 2 M` columns | The new columns hold pillar minus robot for each pillar, divided by the arena half size. They follow the time column |

The layout `door`: one wall along the line x = 0, 0.6 m thick, from the lower arena edge to the upper
one, with a door of 2.4 m in its middle. The run uses an arena half size of 5.0 m, a horizon of 300
steps, and 2 pillars: `QWM_WS_OPTS="layout=door,arena_half=5.0,horizon=300,num_pillars=2"`. The
larger arena gives the two rooms the room that the open arena has. The longer horizon gives the time
for the longer ways.

The observation does not hold the walls. They are equal in each scene, so the learner can learn them
from the position of the robot.

### 12.3 Rules of the physics

- A wall and a pillar stop the body disc, each disc of the blade, and each crate. The arm of a grip
  (the line from the body to the grip point) passes above them. So `reach` can take a crate from the
  other side of a wall, and no other body can.
- The robot with its blade and a gripped crate is one rigid group. A wall or a pillar moves the group
  out by the largest overlap of its parts, two times in a physics step. When the group still overlaps
  after that (a place between two walls, or a wall and a pillar, that is too narrow), the robot goes
  back to its pose at the start of the physics step.
- A free crate leaves a pillar, then a wall, then the arena edge. So a wall wins against a pillar.
  A crate that a wall holds stops the robot, by the rule of section 3.
- A towed crate moves at most 0.25 m toward its place on the link in one physics step, and then leaves
  the walls and the pillars. When it is then more than 0.15 m past the link length from the hitch, the
  link breaks: the robot holds no crate, and the crate stays. So a towed crate cannot pass through a
  wall, and a car that pulls its crate against a door post loses the crate.
- The blade passes the arena edge, as before. This is a known limit: the edge stops the body and a
  crate only.

The wall is 0.6 m thick because a part moves at most 0.33 m in one physics step (the end of the blade
in a turn). So a part that enters a wall is nearer to the side that it came from, and the wall moves
it back to that side.

### 12.4 Layout rules and failure modes

The robot, each crate, and each bay start 0.8 m or more from each wall and each door. A pillar is
1.6 m or more from them: the blade is 1.24 m wide, and it must pass between a pillar and a door post.
The points keep the gap of 1.1 m from each other. The pillars are the last points of the sampler.
A crate in a door would close the door for a body that cannot lift it over, so no crate and no bay
starts there. A crate that a robot loses can still end in a door.

| Failure | What the code does |
|---|---|
| A layout name that `LAYOUTS` does not hold | The constructor raises `ValueError` and lists the names |
| `num_pillars` below 0 or above 4 | The constructor raises `ValueError` |
| A wall that is thinner than 0.5 m | The constructor raises `ValueError`: a part could pass through it |
| The sampler finds no place for a point in 20 tries | With walls or pillars, the scene is sampled again, up to 50 times. `fallback_layouts` counts these scenes. The fixed layout of the open arena does not fit a wall map, so it is not used. After 50 times the reset raises `RuntimeError`: the map has no room for the points |
| The robot group finds no free place in a physics step | The robot goes back to its pose at the start of that step (rule above). No error |
| A wall stretches the tow link | The link breaks (rule above). No error. A later label can name this event |

### 12.5 Scripted controllers

- A way round the walls: the script holds the corners of the walls, moved out by the clearance of the
  body, as nodes, and the shortest way between each pair of nodes. For a robot and a goal it tests
  which nodes each of them sees (a straight line that crosses no wall, with the clearance). It goes
  straight to a goal that it sees, else to the node with the shortest way.
- A robot or a goal that is nearer to a wall than the clearance is seen with the clearance that it has.
- The detour of section 7 round a crate also goes round a pillar. When a wall holds the detour
  point, the script takes the other side of the crate or pillar. With no free side it goes straight.
- grip, `omni`: with a crate, the script plans the way of the point between the body and the crate
  from which both reach equally far, so that both keep the clearance.
- The jam rule, for each body: a robot that moved less than 0.3 m in 16 steps lets go of its crate
  and moves away for 6 steps, to the left and to the right in turn. It then comes back from another
  side. This rule is a second memory of the controllers (a place, two counters, and the count of
  the jams of the scene). It is active with walls or pillars only, so the controllers of the open
  arena are as before.
- push (the dozer of the first build, removed on 2026-12-13): the script planned the way of the
  crate, with the half width of the blade as the clearance.
- tow: with a crate, the car drives to the point past the bay as before. When a wall holds that
  point, the script turns the direction in steps of 30 degrees until the point is free, and the car
  first drives over the bay.

### 12.6 Tests (the acceptance criteria)

1. Contract: the shapes of section 2.1 with `28 + 2 M` columns, for each body. A bad layout name, a
   bad pillar count, and a thin wall raise `ValueError`.
2. Walls: at each of 2,000 random steps in 64 scenes of the layout `door`, for each body: no body disc
   and no crate overlaps a wall or a pillar by more than 0.07 m, the robot and the crates keep the
   edge limits of section 8 item 4, and the robot and each crate change the room only inside the
   door. The test measures the walls with its own function, from the constants of the layout.
3. Tow: the link pulls a crate round a door post and not through it, and the link holds. A link that
   is too long breaks, and the crate stays in its room (a taut link of 0.6 m cannot span the wall, so
   this state does not occur in a run). A car that reverses a crate against a wall keeps the crate in
   its room. Free towing with random drive
   actions for 600 steps does not break the link. `reach` takes a crate from the other side of a wall
   and cannot pull it through.
4. Layout: in 4,096 resets each point keeps the gaps to the walls, to the doors, and to the other
   points, and no reset raises.
5. Restore: a snapshot, 50 steps, a restore, and the same 50 actions give equal tensors, pillars
   included. The same holds across a reset in the layout `door` (`diff`, `car`, `fork`).
6. Open arena: with the layout `open` and no pillar, 300 random steps give the tensors of the code
   before this change, bit for bit, for each body (checked once against commit `68483fe`).
7. Script: for each body, the scripted success on 256 scenes of the layout `door` is at or above a
   floor: 0.9 for `omni`, `diff`, and `car`, 0.85 for `reach`, 0.05 for `dozer`. The measured values
   are in section 13.1.
8. Learner: for each body, 5 updates of the learner run on the CPU with the layout `door`.

### 12.7 Review of 2026-12-12 (walls and pillars)

Two agents reviewed the build before the run, each told to refute, with a different lens.

The lens of the physics found no part that passes through a wall or a pillar: 500 to 700 random steps
in 256 scenes for each body on two seeds, and aimed cases (`reach` in a turn with its crate at a wall,
the car round a door post, the dozer into a post corner, a crate between two pillars). The largest
overlap with a wall or a pillar was 0.01 m. No robot was stuck with no way out. Free towing gave no
break of the link. A replay across a reset and a link break was equal bit for bit.

| Finding | Action |
|---|---|
| The sampler tests the centre of the robot, so a blade started inside a pillar or a wall in 3.6 percent of the dozer scenes, and the first step moved the dozer with no action | The reset moves the robot out before the first observation. A test checks it |
| Near a door post corner the way-finding measured the clearance by the straight distance, and its line test grows a wall to a box. A robot on the diagonal saw no node and drove at the post | The clearance of a point is now the measure of the line test. The case of the reviewer gives the door point |
| The run script records the commit of HEAD, and the tree had changes that were not committed | The run starts from a clean checkout of the commit, as the first run did |

Known limits, accepted for the run:

- The dozer script. In 22 percent of its steps the place behind the crate is at a wall or in it, so
  the dozer cannot push from there. Its prior data hold a solved scene in 7 percent of the episodes.
  The design has no rule for this case. It belongs to the dozer question that Munish parked.
- A towed crate is not pushed out of the body of the car. A car that reverses its crate into a wall
  sinks up to 0.23 m into the crate. The open arena does the same at its edge.
- A crate in the pocket where the wall meets the arena edge stops the dozer in part only: the blade
  ends a step up to 0.33 m inside it. The points of a scene start 1.8 m from that pocket.
- The blade passes the arena edge (section 12.3), so above the edge it can enter the range of the wall.
- A towed crate that overlaps a free crate that cannot move shifts the car by that overlap, sideways
  too (found in the review of section 13.4). The largest such shift in 256 scenes of 600 random steps
  was 0.035 m.
- A scene that starts after a reset depends on which other scenes reset at the same step, because all
  scenes share one random generator. The first scene of each row is equal for each body and each
  policy, and each evaluation scores only that first scene. So this adds no bias.

The lens of the learner ran the collection, the training, and both evaluations on the CPU with the
layout `door` and found no place that assumes 28 columns, a horizon of 200, or an arena half size of
4.5. In the open arena the controllers give the same actions as before (largest difference 0 in
32 scenes and 420 steps, with and without noise).

## 13. Result of the door run (2026-12-12)

Munish: "Let's make the tasks harder with walls and obstacles. Then try again." This is the run of
section 9 again, in the layout `door` of section 12.

### 13.1 Measured values of the scripted controllers

Scripted success on 256 scenes of the layout `door` (seed 1, arena 10 m by 10 m, horizon 300, 2 pillars):

| Body | No noise | Noise 0.2 | Steps of a solved scene, no noise |
|---|---|---|---|
| `omni` | 0.977 | 0.992 | 106 |
| `diff` | 0.969 | 0.949 | 112 |
| `car` | 0.988 | 0.996 | 126 |
| `reach` | 0.938 | 0.949 | 132 |
| `dozer` | 0.152 | 0.070 | 199 |

In the open arena the controllers give the same actions as before (section 12.7), so the values of
section 10 stay.

### 13.2 The run

`jev/workshop/first_run.sh` at commit `7f4774e`, with the settings
`QWM_WS_OPTS="layout=door,arena_half=5.0,horizon=300,num_pillars=2"`: plain training, seed 0, 12,000
steps, task Deliver with three crates. No label and no loop ran. The five bodies took 129 minutes on
the GPU: 21 to 25 minutes for each of four bodies and 34 minutes for the dozer.
`jev/workshop/results/door_run_s0.json` holds the numbers.

Success of the best checkpoint on 2,048 scenes (evaluation seed 1000), with its standard error. The
column of the open arena repeats section 11.

| Body | Prior data (script, noise 0.2) | With the search (depth 2) | Without the search | Failed scenes, with the search | Steps of a solved scene | Open arena, with the search |
|---|---|---|---|---|---|---|
| `omni` | 0.992 | 0.943 ± 0.004 | 0.891 ± 0.007 | 117 | 114 | 1.000 |
| `diff` | 0.970 | 0.933 ± 0.005 | 0.873 ± 0.006 | 137 | 132 | 0.9995 |
| `car` | 0.989 | 0.686 ± 0.012 | 0.775 ± 0.011 | 644 | 145 | 0.979 |
| `dozer` | 0.095 | 0.000 | 0.000 | 2,048 | none | 0.170 |
| `reach` | 0.950 | 0.840 ± 0.011 | 0.643 ± 0.006 | 328 | 155 | 0.990 |

The evaluation inside the training, one at each 500 training steps (256 scenes in 2 batches, the mean
action of the policy, no search):

| Body | Step 500 | Step 2,000 | Step 4,000 | Step 8,000 | Step 12,000 | Range of the last 4,000 steps |
|---|---|---|---|---|---|---|
| `omni` | 0.207 | 0.461 | 0.805 | 0.867 | 0.914 | 0.848 to 0.914 |
| `diff` | 0.121 | 0.559 | 0.695 | 0.848 | 0.855 | 0.805 to 0.895 |
| `car` | 0.000 | 0.008 | 0.480 | 0.645 | 0.770 | 0.582 to 0.773 |
| `dozer` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| `reach` | 0.000 | 0.141 | 0.227 | 0.570 | 0.637 | 0.480 to 0.645 |

What the run shows.

- Four bodies learn the task and fail a part of the scenes. With the search they fail 117, 137, 328,
  and 644 of 2,048 scenes (6, 7, 16, and 31 percent). In the open arena they failed 0 to 2 percent.
- The learner ends below its prior data on each of the four bodies: 5 points for `omni`, 4 for `diff`,
  11 for `reach`, and 30 for `car`, with the search. In the open arena the learner ended at the level
  of its prior data.
- The search lifts `omni` by 5 points, `diff` by 6 points, and `reach` by 20 points. The search lowers
  `car` by 9 points (0.775 to 0.686).
- The dozer solves no scene. Its prior data hold a solved scene in 9.5 percent of 537 episodes.
  Section 12.7 names the limit of its script.
- One body takes 21 to 25 minutes for four bodies (the collection, the training, and both
  evaluations; the training alone takes 20 to 22 minutes), against 16 minutes in the open arena.

What the run does not show.

- Whether the failures stay after a longer training. The evaluation of `omni` and `car` has its best
  value in the last 1,000 steps, and the script solves 98 to 99 percent of the scenes for these two
  bodies. So a part of the gap can come from a training that did not end.
- The noise of one training. The run has one seed. The evaluation of `reach` moves between 0.48 and
  0.65 in the last 4,000 steps.
- The kind of each failure. Section 13.3 holds a look at the failed scenes of the car. No such look
  exists for the other bodies.
- The cause of the loss that the search gives the car. Section 13.5 holds a measurement on it.

Against the rule of section 9, the outcome is a mix again. Four bodies are in the first case of the
rule: each learns the task, and its success is below 1. The limit of this reading is the first point
above: no longer training ran. The dozer is in the second case (it stays at 0). Munish parked the
dozer question on 2026-12-12 ("We can wait on 2 and 3."), and the question of more seeds with it.

The next step is a decision of Munish. The options, in the order of their cost:

- a look at the failed scenes of one body, to see what kinds of failure the layout gives (no GPU time);
- a longer training of one body, to see whether its failures stay (36,000 steps of `car` cost about
  65 minutes);
- the next build of section 9: the camera, the labels, and the loop, for the four bodies.

Munish answered on 2026-12-12. The look at the failed scenes is section 13.3. On the longer training:
"I don't know if it's worth training the car 3 times longer, only because I don't see the point in
that. I think if we find successes in our method using the car, then we should train the car to find
success on classic training with that." So no longer training runs now. The comparison with a longer
plain training comes after the method shows a success with the car. On the next build: "Let me see
the scenes and then wait for me on number 3. I think that's probably the next probable step."

### 13.3 The failed scenes of the car

Munish asked to see the failed scenes on GitHub. The page is
[`workshop/failures/door_car_s0/README.md`](workshop/failures/door_car_s0/README.md): one sheet with
the traces of 12 failed scenes, 10 failed scenes in motion, and one solved scene.

- `jev/workshop/record_scenes.py <run folder of one body>` runs the saved evaluation again and keeps
  each step of each scene. For the car, each of the 2,048 scenes has the outcome of the saved
  evaluation. The record is a file in the run folder. It is not in the repository.
- `jev/workshop/failure_page.py <record> <page folder>` draws the scenes and counts the facts below.
  It picks the scenes by a fixed rule (the first failed scenes in scene order), not by their look.

Facts over the 644 failed scenes of the car (with the search), at the end of the scene:

| Fact | Failed scenes |
|---|---|
| 0, 1, or 2 of 3 crates in the bay | 193, 215, 233 |
| 3 of 3 crates in the bay, and the car still holds one | 3 |
| The car holds a crate | 456 |
| The car is less than 0.6 m from a wall | 491 |
| The car holds a crate whose bay is in the other room | 415 |
| Both: it holds a crate for the other room and is less than 0.6 m from a wall | 392 |
| The car is less than 1.0 m from where it was 50 steps before | 496 |
| A crate that the car does not hold is less than 1.0 m from its bay, but not in it | 88 |

The success falls with the number of crates that must pass the door: 0.968 with no such crate (216
scenes), 0.791 with one (698), 0.613 with two (796), and 0.459 with three (338).

The outcome of a scene is not fixed by the scene. Of the 644 scenes that fail with the search, 447 are
solved without the search, and 197 fail both ways. 263 other scenes fail only without the search.

The reading of the pictures (by Claude; this is not a label list, and Munish has not confirmed it):

- The main kind. The car tows a crate whose bay is in the other room. It drives at the wall on the
  straight line to the bay and stays there, with short moves forward and back, until the steps end.
  It does not go round through the door. The other crates then stay where they are.
- A second kind. The car lets a crate go beside its bay, and the crate stays out of the bay.
- Some scenes show no stop at the end: the car lost its time at a wall earlier in the scene.

Not known: the cause inside the learner (the policy, the critic, or the learned model), and the kinds
of failure of the other three bodies. No record of `omni`, `diff`, or `reach` exists yet.

### 13.4 Review of 2026-12-12 before the build of the loop

Munish asked for a review of all the code and of the readiness for the build: "I don't want any
logical or coding errors." Five agents reviewed, each with its own part and each told to refute a
claim: the world, the learner pipeline, the tests and the scripted controllers, the run scripts and
the numbers, and the readiness for the build. Two agents then made the fixes of the tests and of the
run scripts. Claude checked each finding and each change. After the fixes, 114 tests pass
(`tests/test_workshop.py`, `tests/test_eval_rng.py`, `tests/test_learning.py`).

What the review could not refute.

- The world. No defect that changes a training or evaluation result of `omni`, `diff`, `car`, or
  `reach`. Checked by runs: 256 scenes of 600 random steps for each body (nothing enters a wall or a
  pillar, no change of room outside the door), each observation column and each decoder value against
  a hand computation (largest difference 0), the end of an episode, and the snapshot and restore
  across a reset (bit for bit).
- The update of the learner on this world. The stored data hold the observation before the reset at
  the end of an episode, a success does not bootstrap, the return window stops at the end of an
  episode, and the one-robot message table is consistent.
- The scripted controllers. No error that gives wrong or biased prior data. The jam memory is clear
  at each start of a scene.
- The numbers. About 250 numbers of sections 11, 13.2, 13.3, of `LABELS.md` section 8.5, of
  `README.md`, and of the page of the failed scenes equal the raw result files.

Findings and actions.

| Finding | Action |
|---|---|
| An evaluation inside the training set the global random state to one fixed value. So after each evaluation, each run drew the same exploration noise and the same minibatch indices, and two training seeds differed less than they must | `qwm/evaluate.py` now leaves the random state of its caller as it found it. `tests/test_eval_rng.py` checks it and fails on the old code. A later run does not repeat the runs of sections 11 and 13 bit for bit |
| The scenes that pick the best checkpoint (seeds 1000 and 1001, 128 scenes each) and the scenes of the report (seeds 1000 to 1007, 256 scenes each) used the same seed numbers. No scene is in both sets (0 of 128, on the CPU and on the GPU), but only because the batch sizes differ | `scripts/train.py` has the option `--eval-seed`, and `first_run.sh` sets it to 2000 (`SELECT_SEED`) and records it |
| The column "Without the search" is the mean action of the policy. In the layout `door` a sampled action of the same checkpoint solves many more scenes, and for `car` the search is worse than a random choice between its own candidates | Section 13.5. The numbers of section 13.2 are correct for the action rule that they name |
| The tests passed a world with a robot or a crate inside the arena edge, with a wrong observation column, and with no speed limit for a held crate (`omni`, `diff`, `reach`). One tow test did not need its wall | The tests of section 8 items 2, 3, 4, 10 and of section 12.6 items 2, 3, 5 are new or stronger. For each of 10 planted defects the named test now fails |
| The plan point of the scripted `omni` between its body and its crate had a wrong sign, so the controller kept 0.1 m more clearance than its design | Corrected. The scripted success in the layout `door` goes from 0.977 to 0.984, and with noise 0.2 from 0.992 to 1.000. The prior data of a later `omni` run differ from those of section 13.2 |
| A second start of `first_run.sh` continued on the code of the present checkout with no warning. A tree with changes that are not committed could run. The lock held for one output folder only. `run.env` did not hold the evaluation size. A relative output path failed. A smoke run collected its data again at each start | Corrected: a start stops on another commit, on other settings, and on a tree with changes (a smoke run marks itself `dirty`); one lock for the machine; `run.env` holds `EVAL_ENVS`, `EVAL_BATCHES`, `SELECT_SEED`. A folder of an older run is refused as "other settings" |
| A killed write could leave a part of a result file, and the next start took the step as done | `write_json` writes a temporary file and renames it |
| `first_run_summary.py` gave 0.0 for values that are measured on solved scenes only when no scene was solved (dozer), and a traceback for a missing or broken file | It writes null, stops with a message, checks that the bodies share the commit and the settings, and takes a list of bodies |
| `record_scenes.py` wrote its record also when a scene had another outcome than in the saved evaluation | It stops then, unless `--allow-diff` is given, and it warns when the code differs from the commit of the run |
| `failure_page.py` counted a crate that moved and came back as "did not move" (523, correct 522), skipped the scenes with each crate in its bay and one still held, and took any wall set with one x span as two rooms | Corrected. The page has a row for the arena edge and stops when its folder holds old pictures |
| Six wording errors in sections 11, 13.2, 13.3 (for example "`omni` and `diff` solve each scene": `diff` fails 1 of 2,048) and stale statements in `LABELS.md` and `README.md` | Corrected in place |
| The contract of section 2.1 named `cfg.v_max`, which this world does not have. The text of section 7 gave an old form of the tow and grip routines | The text now gives the built form |

Left as they are, with the reason.

- A truncated scene continues the value estimate (the learner bootstraps), and the observation holds
  the time. The effect is not measured. It is question 15 of `LABELS.md` section 9.
- The world model learns the latent state of the target encoder, and the search rolls the latent state
  of the online encoder. The reviewer measured a gap of 0.27 against a step size of 1.09 for `car`.
  It is not the cause of the loss of section 13.5, which shows at search depth 0.
- The check that the open arena equals the code before the walls, bit for bit, ran once and is not a
  test (section 12.6 item 6).
- The dozer controller in the layout `door` (section 12.7).

What the build of the loop still needs is in `LABELS.md` section 9.

### 13.5 The action rule decides a large part of the success

The review found that the success of one checkpoint depends on how the robot picks its action. The
logs of the two runs show it. At step 12,000:

| Body | Open arena: sampled action in training | Open arena: mean action | Layout `door`: sampled action in training | Layout `door`: mean action |
|---|---|---|---|---|
| `omni` | 0.998 | 1.000 | 0.986 | 0.914 |
| `diff` | 1.000 | 1.000 | 0.972 | 0.855 |
| `car` | 0.961 | 0.949 | 0.922 | 0.770 |
| `reach` | 0.999 | 0.984 | 0.889 | 0.637 |

The sampled column is the rate over the episodes that ended in the last 500 training steps, on the
scenes of the training. The mean column is the evaluation inside the training (256 scenes). The two
columns do not use the same scenes, and a rate over ended episodes counts a short solved episode
more often. So the size of the gap needs the direct measurement below.

The reviewer measured the `car` checkpoint of section 13.2 on the CPU, on 128 scenes (seeds 1004 to
1011, 16 scenes in each batch), with each action rule on the same scenes:

| Action rule | Success |
|---|---|
| Mean action | 0.82 |
| Sampled action | 0.93 |
| Search at depth 2, a random choice between the candidates | 0.94 |
| Search at depth 0, critic | 0.75 |
| Search at depth 2, critic (the rule of section 13.2) | 0.65 |

The reading. In the layout `door` the mean action can repeat one move at a wall, and the noise of a
sampled action breaks that loop. This fits section 13.3: the car stays at a wall with short moves
forward and back. For `car` the critic ranks the candidates of the search worse than chance, and it
does so at depth 0, where the learned model plays no part. For `reach` the reviewer found the
opposite on 64 scenes: the critic helps (0.89 against 0.78 for a random choice).

What this means for sections 13.2 and 13.3. The numbers are correct for their action rule. The 644
failed scenes of the car are failures of the search with the critic. They are not a measure of what
the policy learned. A measurement of each action rule on the 2,048 scenes of the report is in
section 13.6.

### 13.6 The longer training of the car, and each action rule on the scenes of the report

Munish on the failed scenes of the car (2026-12-12): "Honestly from what I can tell with these car
scenes, more training would solve it. It's not because of a form factor or anything. It looks like
it's just trying to drive through a wall." Then: "Run the car training now."

The run: `first_run.sh car` at commit `7f4774e` (the code of section 13.2) with `STEPS=36000`, and
each other setting equal. It took 64 minutes. The 24 evaluations of its first 12,000 steps equal
those of the run of section 13.2, so this run repeats that training and adds 24,000 steps.
`jev/workshop/results/door_long_car_s0.json` holds its numbers.

`jev/workshop/action_rules.py` then measured the best checkpoint of each run with four action rules
on the 2,048 scenes of the report (seeds 1000 to 1007). The car:

| Action rule | 12,000 steps | 36,000 steps |
|---|---|---|
| Mean action of the policy | 0.775 ± 0.011 | 0.886 ± 0.007 |
| Sampled action | 0.889 ± 0.005 | 0.955 ± 0.004 |
| Search at depth 2, the critic picks (the rule of section 13.2) | 0.686 ± 0.012 | 0.936 ± 0.003 |
| Search at depth 2, a random pick between the same candidates | 0.897 ± 0.009 | 0.961 ± 0.004 |

With the rule of section 13.2, 132 scenes fail after 36,000 steps, against 644 after 12,000. 78
scenes fail in both runs, 54 fail only after 36,000 steps, and 566 fail only after 12,000. The
evaluation inside the training (mean action) still moves between 0.75 and 0.875 in the last 12,000
steps, and the best checkpoint is from step 35,000.

The four bodies at 12,000 steps (`jev/workshop/results/action_rules_door_s0.json`):

| Body | Mean action | Sampled action | Search, the critic picks | Search, a random pick |
|---|---|---|---|---|
| `omni` | 0.891 ± 0.007 | 0.960 ± 0.005 | 0.943 ± 0.004 | 0.960 ± 0.005 |
| `diff` | 0.873 ± 0.006 | 0.883 ± 0.008 | 0.933 ± 0.005 | 0.892 ± 0.005 |
| `car` | 0.775 ± 0.011 | 0.889 ± 0.005 | 0.686 ± 0.012 | 0.897 ± 0.009 |
| `reach` | 0.643 ± 0.006 | 0.727 ± 0.006 | 0.840 ± 0.011 | 0.741 ± 0.010 |

What the measurements show.

- The reading of Munish holds. A longer training removes most of the car failures of section 13.3:
  644 go to 132 with the rule of the report.
- The action rule moves the success of one checkpoint by up to 21 points (`car` at 12,000 steps:
  0.686 to 0.897).
- The mean action is the worst rule for three bodies and the second worst for `car`. Noise in the
  action adds 1 to 11 points.
- The critic helps `diff` (4 points above a random pick) and `reach` (10 points). It harms `omni`
  (2 points) and `car` (21 points at 12,000 steps, 2.5 points at 36,000).
- The measurement of the reviewer on 128 scenes (section 13.5) gave the same order for the car. Its
  value for the sampled action (0.93) is above the value on 2,048 scenes (0.889).

What they do not show.

- The noise of one training: each run has one seed. The sampled action and the random pick use one
  set of draws for each scene.
- Whether `omni`, `diff`, and `reach` gain from a longer training as `car` does.
- The cause of the harm that the critic does to the car.

For the claim of `LABELS.md` decision 12. With its best rule, a body fails 4 (`omni`), 7 (`diff`), 10
(`car`), and 16 (`reach`) percent of the scenes after 12,000 steps, and `car` fails 4 percent after
36,000 steps. So the room above a plain training gets small when the plain training is long and uses
its best rule. The action rule and the length of the plain training in the comparison are decisions
of Munish (`LABELS.md` section 9, questions 11 and 12).

## 14. The body `fork` (2026-12-13)

Munish: "Swap the dozer for something else." (`LABELS.md` decision 20). `LABELS.md` section 10.2 holds
the choice and its reasons. This section is the specification.

### 14.1 The body

`fork` is a forklift. It is one new row of the table of section 4: the drive of `car` and the handle
of `diff`. The world has no new rule of physics for it, and no line of the other four bodies changes.

- Drive: forward speed a0 and steering a1, with the wheel base and the steering limit of `car`. It
  does not turn on the spot. It reverses.
- Handle: a grip point 0.5 m ahead of the centre, with a catch of 0.2 m. The body disc has a radius of
  0.25 m, so a free crate touches the body at 0.55 m. A crate is in range between 0.55 m and 0.7 m
  straight ahead, and up to 21 degrees to each side at the touch distance (`diff`: 23 degrees).
- Top speed 1.5 m/s, and 0.6 of it with a crate, as each body with a grip.

What differs for a learner. `diff` lines up with a crate by a turn on the spot. `fork` must line up
on an arc, or reverse and come again. The crate is fixed at the front, so the load leads through a
door and swings wide in a turn. `car` has the same drive, and its crate follows on a link behind.

### 14.2 The scripted controller

The routine `_grip` of `qwm/workshop_script.py` plans the way as for `diff`. The steering comes from
`_fork`. It is a function of the present state, with no memory.

- To the crate or the bay, with a free straight way: the body steers its hold point, which is the
  grip point or the held crate. That point moves as a steered front wheel does, so the steering that
  moves it along the line to the goal has a closed form. The speed falls near the goal.
- A goal that needs more than the steering limit: when the goal is outside the turn circle of the hold
  point, the body drives forward at the limit, at 0.6 of the speed. When the goal is inside that
  circle, no forward arc reaches it: the body reverses with the steering at the other limit, and its
  front swings to the goal.
- A point of a way round a wall, a pillar, or a crate is a point for the centre of the body. The
  centre drives forward to it, as `car` does.
- After a release the crate lies just ahead, in its bay. A forward arc from there pushes it out. With
  a crate in its bay nearer than 1.15 m ahead and less than 0.65 m to a side, a body with no crate
  reverses, and its front swings to the side of the next point. A reviewer measured from which
  distance an arc at the steering limit touches the crate: up to 0.95 m for a crate straight ahead,
  1.07 m for a crate 0.2 m to the side of the turn, 1.13 m at 0.4 m, and 1.17 m at 0.64 m. So the
  rule covers each case but a crate at the far side limit, where 0.02 m are missing.
- The jam rule of section 12.5 gives this body an escape that reverses and drives forward in turn,
  because a wall can be behind it or ahead of it.

### 14.3 Measured values

Scripted success on 256 scenes with seed 1, no learner, on the CPU:

| Scenes | No noise | Noise 0.2 | Steps of a solved scene, no noise |
|---|---|---|---|
| Open arena, 1 crate | 1.000 | not measured | 32 |
| Open arena, 3 crates | 0.992 | 0.996 | 99 |
| Layout `door`, 3 crates, 2 pillars | 0.977 | 0.984 | 139 |

Layout `door` with seeds 2 and 3, no noise: 0.984 and 0.973. The values of the other bodies in the
layout `door` are 0.938 to 0.988 (section 13.1), so the scenes have a solution for `fork` as for them.
This is the evidence for `LABELS.md` decision 8. It is not a proof for each scene: the script fails 6
of 256 scenes of seed 1, each with 1 or 2 crates in their bays and no crate held at the end. A
reviewer looked at these 6 scenes. In each the robot drives in a loop: about 16 m in the last 60
steps, within 0.3 m to 1.1 m of one point. The jam rule does not see a loop, because the robot
moves. With noise 0.2 the script solves each of the 6 scenes with one of 8 noise seeds or more, so
these scenes have a solution, and the failures are a limit of the script. The script stays as it
is: the prior data of the baseline run come from it.

Two faults of the first two versions, found in traces and fixed before these values:

- The body steered its hold point to each point of a way. A point of a way is for the centre, so the
  body swung forward and back at a door post with no end. Success in the layout `door`: 0.566.
- After a release the body reversed in a straight line until the crate was 1.15 m ahead, then drove
  forward, came nearer than 1.15 m, and reversed again, with no end. Success: 0.934. The reverse now
  swings the front, so the crate leaves the way.

### 14.4 Tests

The tests of section 8 and 12.6 that run for each body run for `fork`. The floor of the script in the
layout `door` is 0.9. Tests that name the body: the drive does not turn on the spot and has the turn
radius; the grip holds and releases; a held crate slows the body; a restore repeats a reset in the
layout `door`.

### 14.5 The code of the dozer left the world

The same day the body `dozer`, its blade, the handle `push`, and its scripted routine left
`qwm/workshop.py` and `qwm/workshop_script.py`, with the tests that only they had. The last commit
with the dozer is `ec7d198`. One agent made the change in its own copy, and the main session read
each line of it and repeated the checks.

- The states of `omni`, `diff`, `car`, `reach`, and `fork` are equal bit for bit before and after the
  change: 20 hashes of 320 steps in 64 scenes, with scripted actions with noise and with random
  actions, in the open arena and in the layout `door`, on the CPU. So a result of a run before the
  change holds for the code after it.
- The constants `edge_margin` and `pillar_gap` keep their values. They were set for the dozer, and a
  new value would change each scene.
- The reset keeps the loop that moves a robot out of a wall. For the five bodies its shift is 0:
  the agent measured 61,440 resets for each body in the layout `door`, and the test that was made
  for the blade now runs for each body with 4,096 scenes. It asserts that no body starts in a wall
  or a pillar, and that a first step with no action moves no robot.

## 15. The baseline of decision 18, the clips for the notes, and the read-out (2026-12-13)

Status: the baseline run is in progress. This section holds the settings, the steps that follow the
run, and one development result of the read-out. The results of the run are not in yet.

### 15.1 The baseline run

`LABELS.md` decision 18: the plain baseline has the best action rule of each body and a training
that is long enough to flatten. `LABELS.md` section 10.4 holds the sets of scenes and the stop rule.

| Setting | Value |
|---|---|
| Bodies, in this order | `fork`, `car`, `omni`, `diff`, `reach` |
| World | `QWM_WS_OPTS="layout=door,arena_half=5.0,horizon=300,num_pillars=2"`, task Deliver |
| Training seed | 0 |
| Longest training | `STEPS=144000` |
| Stop rule | `STOP_WINDOW=12000`, `STOP_GAIN=0.01` |
| Evaluation during the training | `EVAL_POLICY=sample`, on the scenes of `SELECT_SEED=2000` (256 scenes at each 500 steps) |
| Evaluations after the training | `EVAL_SEED=3000` (2,048 scenes: the rule selection) |
| Code | commit `224ed82`, a pinned checkout |
| Output | `runs/workshop_plain/` (not in git) |

A first start at commit `ec7d198` evaluated the mean action during the training. Claude stopped it
after 21 minutes (`LABELS.md` section 10.4 holds the reason). For `fork`, at each 500 steps from
step 4,000 to 9,500, the share of solved training episodes (sampled actions) and the evaluation
with the mean action were: 0.18 and 0.02, 0.51 and 0.04, 0.81 and 0.11, 0.84 and 0.16, 0.86 and
0.46, 0.87 and 0.35, 0.85 and 0.39, 0.89 and 0.54, 0.87 and 0.38, 0.87 and 0.45, 0.89 and 0.55,
0.91 and 0.35. So `fork` learns the task, and the mean action hides it.

### 15.2 The steps after the run

Each step needs the GPU and runs alone.

1. `action_rules.py runs/workshop_plain <rules file>`: the four action rules on the scenes of the
   rule selection (seeds 3000 to 3007), and the selected rule of each body.
2. `rule_scenes.py runs/workshop_plain <rules file> development`: each body with its selected rule
   on the development scenes (seeds 4000 to 4007), and the record of each scene.
3. `notes_page.py <page folder> 12 <the five records>`: the page of clips and the notes template
   for the two persons (`LABELS.md` section 10.3, step 2).
4. `readout.py <body folder> <output file> --eval eval_development`: the read-outs of each body.

### 15.3 The read-out: method, and one development result

`LABELS.md` decision 19: a penalty reads the robot's own prediction of its place through a small
trained read-out (B), and the true state of the simulator is a control (C). `readout.py` is the
first measurement. The learned model of the robot is frozen. The docstring of the script holds the
method: four read-outs, the error of the predicted pose 1 and 2 steps ahead, and a pick test
between 16 candidate actions against the true states of the world.

One development result exists. It is not a result of the baseline: the robot is the `car` of the
door run with 12,000 steps (section 13.2), it acts with sampled actions, and the run was on the
CPU. 148,830 rows train the read-outs (seed 6000), the same count tests them (seed 7000), and
3,584 states of the world test the pick (3,549 for 2 steps: a state in which a candidate ends the
scene at its first step is left out). The numbers are those of the script after the review of
section 15.4.

| Read-out | Error of the place after 1 step, median | After 2 steps | Pick: regret after 1 step, mean | After 2 steps | Picks the best of 16, after 1 step |
|---|---|---|---|---|---|
| Guess: no move (error), and a random pick (regret) | 0.251 m | 0.485 m | 0.219 m | 0.431 m | 1 of 16 by chance |
| `place_now`: belief to place | 0.949 m | 1.084 m | 0.199 m | 0.394 m | 0.107 |
| `place`: the same, trained also on predicted beliefs | 0.900 m | 0.954 m | 0.188 m | 0.361 m | 0.119 |
| `move_model`: sensed present pose, and the learned model gives the change | 0.080 m | 0.112 m | 0.049 m | 0.093 m | 0.428 |
| `move_action`: sensed present pose, and a small motion model gives the change | 0.030 m | 0.045 m | 0.011 m | 0.016 m | 0.668 |

The candidates of one state end 0.445 m apart from the best to the worst after 1 step, and 0.892 m
after 2 steps. The control with the true state has a regret of 0 by definition.

The two error columns are on the actions that the robot took. The robot chose its second action
from the true state after the first step, so the 2-step error can be a little too good. On the 16
candidate actions of the pick test, which have no such input and are half random, the median error
after 1 step and after 2 steps is 1.141 m and 1.307 m (`place_now`), 1.061 m and 1.153 m (`place`),
0.113 m and 0.165 m (`move_model`), and 0.042 m and 0.066 m (`move_action`).

What this development result shows.

- The belief of this robot does not hold its place: the read-out of the present step has a median
  error of 0.875 m on the test scenes and 0.805 m on its own training scenes. It holds the heading
  (4.3 degrees) and the held flag (each row right).
- So a penalty cannot read the place from a predicted belief. Its pick is near a random pick.
- A penalty can read the place when the present pose comes from the sensors of the robot and only
  the change comes from a model. With the learned model of the planner (`move_model`) the regret is
  about a fifth of that of a random pick.
- A small motion model that learns from the same data and does not use the learned model of the
  planner (`move_action`) is 2 to 3 times more exact, and its pick is near the control.

What it does not show: the baseline robots, the other four bodies, and a penalty. Which of
`move_model` and `move_action` is the read-out of decision 19 is a question for Munish. Both use
only what the robot senses and learns.

### 15.4 Review of 2026-12-13 (the new code)

Two agents reviewed the code of this day while the baseline ran. Each had the instruction to
refute and its own domain: the pipeline of the baseline and of the clips, and the read-out
measurement with the body `fork`. Neither saw the report of the other. No finding changes a result,
and no finding touches the run of section 15.1. The main session checked each finding and made the
fixes below.

| Finding | Action |
|---|---|
| `action_rules.py` could select a rule on the scenes of a report: the older run folders hold evaluations at seed 1000, and that seed was the default of `first_run.sh` | It selects a rule only on the scenes of the rule selection. On other scenes it writes the success of each rule and selects nothing. The default `EVAL_SEED` of `first_run.sh` is 3000 |
| `rule_scenes.py` took a first seed, refused two sets only, and used a result file or a record that was there with no check | It takes the name of a set (development or agreement) and reads the seeds from one table. It checks the seed, the size, the rule, the checkpoint, and the age of each file |
| `action_rules.py` took a result file of another checkpoint or of another rule when the seed and the scene count were equal | It checks the size, the checkpoint path, the rule, and that the file is not older than the checkpoint |
| `notes_page.py` named its scenes development scenes with no check | It refuses a record with other scenes. The notes of a person in the folder stop a new page there, because they name the clips of the page that exists |
| With a stop window, a longest training that is not a multiple of 500 steps gives a last window with an evaluation at another step | `train.py` refuses that value |
| A stopped record was a cut file that counted as done; a cut record gave a traceback; a stopped page left an old text beside new clips; some messages named another script | The record is written under another name and then moved. A cut record gives a message. The page text is removed first and written last. The messages name the script that ran |
| `run.env` did not name the software | A third line names the Python version, the torch version, and the device |
| Read-out: the 2-step error on the taken actions has an input from the true state (the second action) | The docstring says it. The pick test is the 2-step number with no such input (section 15.3) |
| Read-out: in the 2-step pick, the read-out could not pick a candidate that ends the scene at its first step | Such a state is left out of the 2-step pick (35 of 3,584 states in the development result) |
| Read-out: the docstring did not say that `move_action` gets the count of steps | The docstring says it |
| `fork`: the sentence on 1.15 m in section 14.2 was wrong | Corrected with the measured distances |
| `fork`: the 6 failed scenes of the script are loops, not blocked scenes | Recorded in section 14.3. The script stays as it is |

What the two agents could not refute, with their own runs on the CPU.

- The stop rule: a window holds 24 evaluations, the first possible stop is at step 24,000, and the
  final file names the cause of the end. The best checkpoint is saved before a stop, and a tie
  goes to the later checkpoint.
- An evaluation with a sampled action during a training does not change the weights of that
  training: two runs with 4 and with 1 evaluation have equal checkpoints (114 tensors). For the
  GPU this was read in the code and not run.
- The read-out script pairs the belief of a step with the poses of the next 2 steps of the same
  scene (3,232 rows checked, and each of 96 rows at a scene end differs, so the mask is necessary).
  It rolls the belief as the search does. No input of a read-out is a value that the robot cannot
  sense or predict.
- The pick test restores the world: 0 differences in 2,304 checks of 2 steps against a second
  world with no test, for `car`, `fork`, and `diff`.
- `fork`: the 7 values of section 14.3 repeat, the 18 tests that name it pass, and the change adds
  one row and changes no other body.

Left as they are, with a question for Munish each.

- A body whose evaluation stays at 0 for 24,000 steps stops as flat. Does "flat" need a least
  success? Munish on 2026-12-13: "We do need a success before training can stop." This is
  `LABELS.md` decision 22, and the stop rule has it since the commit after this review
  (`--stop-min` of `train.py`, `STOP_MIN` of `first_run.sh`).
- The page of clips describes each body, for example "The arm passes above a wall" for `reach`.
  Is that a hint for the notes, or a fact that a person needs to read a clip? Munish on
  2026-12-13: "Go with 1." (keep the lines). This is `LABELS.md` decision 23.

### 15.5 Result of the baseline run

The run folder is `runs/workshop_plain/` (not in git). The run uses the commit `224ed82`. This
commit is older than the rule of decision 22, so the check "a flat stop has a success" is done by
hand for each body. This section gets one row when a body ends.

The columns: the step and the cause of the stop; the best checkpoint by the sampled evaluation on
the 256 scenes of the checkpoint selection; the success of that checkpoint on the 2,048 scenes of
the rule selection (seeds 3000 to 3007) with the two rules that `first_run.sh` measures. The other
two rules and the selected rule follow from `action_rules.py` when the five bodies are done.

| Body | Stop | Time | Best checkpoint | Mean action | Search with the critic |
|---|---|---|---|---|---|
| `fork` | step 50,500, flat | 95 min | step 40,000 (0.984) | 0.880 +- 0.007 | 0.970 +- 0.005 |
| `car` | step 39,000, flat | 65 min | step 19,500 (0.996) | 0.910 +- 0.006 | 0.946 +- 0.005 |
| `omni` | step 32,500, flat | 63 min | step 28,000 (1.000) | 0.978 +- 0.003 | 0.979 +- 0.004 |
| `diff` | step 34,000, flat | 64 min | step 28,500 (0.996) | 0.984 +- 0.001 | 0.976 +- 0.003 |
| `reach` | step 43,500, flat | 82 min | step 39,000 (0.965) | 0.912 +- 0.005 | 0.936 +- 0.006 |

The curve of `fork` (mean of the sampled evaluation for each 12,000 steps): 0.557, 0.909, 0.948,
0.960. The rule stops the training when the last 12,000 steps are 0.0094 above the 12,000 steps
before (limit 0.01). The stop has a success, so decision 22 holds for this body.

A fact for the claim: the plain training brings `fork` to 0.970. The room above the baseline is
0.030 for this body, that is about 60 failed scenes in 2,048.

The curve of `car`: 0.585, 0.958, 0.976. The last 12,000 steps are 0.0081 above the 12,000 steps
before. The stop has a success. The room above the baseline is 0.054, about 110 failed scenes.

The curve of `omni`: 0.785, 0.986 (the last 24 evaluations: 0.989). The last 12,000 steps are
0.0086 above the 12,000 steps before. The stop has a success. The room above the baseline is
0.021, about 43 failed scenes.

The curve of `diff`: 0.711, 0.977 (the last 24 evaluations: 0.982). The last 12,000 steps are
0.0094 above the 12,000 steps before. The stop has a success. The mean action is the better of
the two rules for this body. The room above the baseline is 0.016, about 32 failed scenes.

The curve of `reach`: 0.607, 0.904, 0.924. The last 12,000 steps are 0.0099 above the 12,000
steps before. The stop has a success. The room above the baseline is 0.064, about 130 failed
scenes.

The run ended on 2026-12-13 at 07:21 after 6 hours and 20 minutes. Each of the five trainings
stops as flat, and none comes near the limit of 144,000 steps.

A limit of the checkpoint choice, seen on `car`: the best checkpoint is from step 19,500, which is
half of the training. One evaluation has 256 scenes, so its standard error is near 0.01. On a flat
curve near 0.975 the highest of many evaluations is partly noise. The value 0.996 of that
evaluation is thus too high as an estimate, and a later checkpoint can be as good or better. The
rule of the choice does not change without a decision of Munish. A measurement of the last
checkpoint (`belief.pt`) on the scenes of the rule selection shows the size of this effect.

The measurement (the selected rule of section 15.6, the 2,048 scenes of the rule selection; the
files are `results/diag_last_selected_rule.json` in each body folder of the run):

| Body | Best checkpoint | Last checkpoint |
|---|---|---|
| `omni` | step 28,000: 0.992 +- 0.002 | step 32,500: 0.991 +- 0.001 |
| `diff` | step 28,500: 0.988 +- 0.002 | step 34,000: 0.985 +- 0.002 |
| `car` | step 19,500: 0.987 +- 0.002 | step 39,000: 0.986 +- 0.003 |
| `reach` | step 39,000: 0.952 +- 0.003 | step 43,500: 0.945 +- 0.007 |
| `fork` | step 40,000: 0.973 +- 0.003 | step 50,500: 0.974 +- 0.003 |

The two checkpoints are equal within the standard errors for each body. The limit thus has no
effect that these scenes can show, and the best checkpoint stays the checkpoint of the baseline.
For `car` it also shows that the training is flat from step 19,500 on.

### 15.6 The action rule of each body (rule selection scenes)

`action_rules.py` measures the best checkpoint of each body with the four rules on the 2,048 scenes
of the rule selection (seeds 3000 to 3007). The file is `workshop/results/action_rules_plain_s0.json`.
The value after +- is the standard error across the 8 batches.

| Body | Mean action | Sampled action | Search, random scorer | Search, critic | Selected rule |
|---|---|---|---|---|---|
| `omni` | 0.978 +- 0.003 | 0.986 +- 0.002 | 0.992 +- 0.002 | 0.979 +- 0.004 | search, random scorer |
| `diff` | 0.984 +- 0.001 | 0.988 +- 0.002 | 0.985 +- 0.002 | 0.976 +- 0.003 | sampled action |
| `car` | 0.910 +- 0.006 | 0.986 +- 0.002 | 0.987 +- 0.002 | 0.946 +- 0.005 | search, random scorer |
| `reach` | 0.912 +- 0.005 | 0.947 +- 0.003 | 0.952 +- 0.003 | 0.936 +- 0.006 | search, random scorer |
| `fork` | 0.880 +- 0.007 | 0.973 +- 0.003 | 0.969 +- 0.006 | 0.970 +- 0.005 | sampled action |

What the table shows:

- The baseline of decision 18 solves 0.952 to 0.992 of the scenes. The room above it is 0.008 for
  `omni`, 0.012 for `diff`, 0.013 for `car`, 0.027 for `fork`, and 0.048 for `reach`.
- The mean action is the worst rule for three bodies (`car`, `reach`, `fork`). A sampled action is
  0.035 to 0.093 better for them. The rule of the action matters more than the search.
- The search with the critic is below the search with a random scorer for four bodies and equal for
  `fork`. The critic does not help the choice between the plans of the search.
- The sampled action and the search with a random scorer are equal within two standard errors for
  each body. The selected rule is the highest value, as `LABELS.md` section 10.4 says.

A consequence for the claim, for Munish and Logan to decide: with 1 to 5 failures in 100 scenes,
a gain from labels is small in absolute value on this task. Eight report batches give a standard
error near 0.002 to 0.003, so a gain of 0.01 is at the limit of what the report scenes can show.

### 15.7 The development scenes and the page of clips

`rule_scenes.py` runs each body with its selected rule on the 2,048 development scenes (seeds 4000
to 4007) and records them. Each record gives the same outcome as its evaluation for each scene.

| Body | Rule | Success | Failed scenes |
|---|---|---|---|
| `omni` | search, random scorer | 0.988 | 25 |
| `diff` | sampled action | 0.988 | 25 |
| `car` | search, random scorer | 0.978 | 46 |
| `reach` | search, random scorer | 0.957 | 88 |
| `fork` | sampled action | 0.968 | 66 |

The page of clips is `workshop/notes/deliver_door_s0/`. It holds one solved scene and the first 12
failed scenes of each body in scene order, and the template for the notes. The page gives no
reading of a failure. Munish and Logan write their notes alone (step 2 of `LABELS.md` section 10.3).

### 15.8 The read-out on the baseline of each body

`readout.py` runs for each body with its selected rule (`--eval eval_development`). The scenes of
the training are from seed 6000 and the scenes of the test from seed 7000: about 148,000 rows each,
3,584 states for the pick test, and 3,524 to 3,542 of them for 2 steps. The result files are
`workshop/results/readout_plain_<body>_s0.json`. Section 15.3 gives the method.

The belief of the present step (test scenes):

| Body | Place of the robot, median error | Heading, median error | Held flag right |
|---|---|---|---|
| `omni` | 0.469 m | 0.1 degrees | 1.000 |
| `diff` | 0.694 m | 4.2 degrees | 1.000 |
| `car` | 0.796 m | 3.2 degrees | 1.000 |
| `reach` | 0.703 m | 3.8 degrees | 1.000 |
| `fork` | 0.842 m | 4.8 degrees | 1.000 |

The place error on the 16 candidate actions of the pick test (median, after 1 step / after 2
steps). No input of a read-out comes from the true state of a later step here.

| Body | `place_now` | `place` | `move_model` | `move_action` |
|---|---|---|---|---|
| `omni` | 0.654 / 0.750 | 0.601 / 0.669 | 0.080 / 0.127 | 0.017 / 0.028 |
| `diff` | 0.886 / 1.008 | 0.838 / 0.933 | 0.082 / 0.140 | 0.027 / 0.039 |
| `car` | 1.096 / 1.298 | 0.985 / 1.112 | 0.105 / 0.155 | 0.032 / 0.052 |
| `reach` | 0.848 / 0.899 | 0.832 / 0.878 | 0.061 / 0.103 | 0.025 / 0.040 |
| `fork` | 1.035 / 1.096 | 0.993 / 1.040 | 0.091 / 0.138 | 0.028 / 0.041 |

For comparison, the guess "the robot does not move" has a median error of 0.13 to 0.25 m after 1
step and 0.25 to 0.50 m after 2 steps on the taken actions.

The regret of the pick (mean, in m, after 1 step / after 2 steps). The regret is the distance that
the picked action loses against the best of the 16 actions.

| Body | Random pick | `place_now` | `place` | `move_model` | `move_action` | Best to worst |
|---|---|---|---|---|---|---|
| `omni` | 0.267 / 0.536 | 0.182 / 0.351 | 0.167 / 0.304 | 0.027 / 0.053 | 0.005 / 0.009 | 0.527 / 1.048 |
| `diff` | 0.184 / 0.381 | 0.148 / 0.293 | 0.145 / 0.290 | 0.027 / 0.065 | 0.008 / 0.010 | 0.377 / 0.777 |
| `car` | 0.226 / 0.457 | 0.203 / 0.395 | 0.187 / 0.352 | 0.067 / 0.120 | 0.009 / 0.013 | 0.461 / 0.929 |
| `reach` | 0.123 / 0.250 | 0.107 / 0.205 | 0.101 / 0.197 | 0.018 / 0.047 | 0.011 / 0.018 | 0.251 / 0.509 |
| `fork` | 0.175 / 0.362 | 0.146 / 0.278 | 0.142 / 0.273 | 0.034 / 0.063 | 0.007 / 0.011 | 0.362 / 0.743 |

The share of the states in which the read-out picks the best of the 16 actions (after 1 step /
after 2 steps):

| Body | `place_now` | `place` | `move_model` | `move_action` |
|---|---|---|---|---|
| `omni` | 0.192 / 0.185 | 0.212 / 0.222 | 0.605 / 0.621 | 0.802 / 0.836 |
| `diff` | 0.131 / 0.134 | 0.136 / 0.132 | 0.515 / 0.503 | 0.733 / 0.787 |
| `car` | 0.107 / 0.111 | 0.117 / 0.128 | 0.400 / 0.406 | 0.712 / 0.761 |
| `reach` | 0.120 / 0.118 | 0.125 / 0.131 | 0.514 / 0.490 | 0.640 / 0.694 |
| `fork` | 0.116 / 0.127 | 0.124 / 0.140 | 0.455 / 0.483 | 0.713 / 0.764 |

What the tables show. The development result of section 15.3 holds for each of the five bodies:

- The belief does not hold the place of the robot in the room. The error is 0.47 to 0.84 m, which
  is 2 to 4 times the radius of a robot. The two read-outs of the place (`place_now`, `place`) are
  worse than the guess "the robot does not move", and their pick is near a random pick.
- A read-out of the move works when the present pose comes from a sensor. With the world model of
  the planner (`move_model`) the error is 0.06 to 0.11 m after 1 step, and the pick loses 0.02 to
  0.07 m of 0.25 to 0.53 m.
- A small motion model on the same data (`move_action`) is 2 to 5 times more exact (0.02 to 0.03 m)
  and loses 0.005 to 0.011 m.

The open point for Munish stays the same: which of the two is the read-out of decision 19. With
`move_model` the penalty acts on the prediction of the world model of the robot. With `move_action`
it acts on a separate small model, which is more exact but is not the model that the planner uses.

## 16. Phase 0: the task seam, the kit, and the camera (2026-12-13)

The specification is in `jev/design/`: `KIT.md` holds the task seam and the kit, and `CAMERA.md`
holds the camera. This section states what phase 0 built and how it was checked. The sections above
stay the record of the first build.

### 16.1 What phase 0 built

- A task is a stateless object in a file of `qwm/workshop_tasks/`. The field `task` of
  `WorkshopConfig` names the file, and the constructor of the world loads it. The default is
  `deliver`. A new task file needs no registry edit (`load_task`).
- Deliver is in `qwm/workshop_tasks/deliver.py`. Its arithmetic is the arithmetic of commit 224ed82.
- The core holds the kit: gates, movers, absent crates (`crate_on`), the failed end
  (`info["failed"]`), and the finals of a task (`final_<name>`). The script follows the subgoal of
  the task (`KIT.md` section 11).
- `qwm/camera.py` draws a batch of scenes from above. `Deliver.draw` gives the draw list of
  Deliver (`CAMERA.md` section 7.2). The world loads the camera only when a draw is asked for.
- A run selects a task with `QWM_WS_OPTS="task=<name>,layout=<layout>"`. A bad task, layout, field,
  or size raises ValueError with the valid values (`KIT.md` section 10). `scripts/common.py` also
  raises ValueError with the field names for an unknown key of `QWM_WS_OPTS`.
- `jev/workshop/record_scenes.py` keeps the kit parts and the task tensors of each frame, and the
  success, the failed end, and the finals of each scene (`KIT.md` section 9). The Deliver keys keep
  their names and shapes. `failure_page.py` and `notes_page.py` stay tools of Deliver: they stop
  with a message for a record of another task.

### 16.2 Checks

- The golden test (`tests/test_workshop_golden.py`) runs Deliver with the package of commit 224ed82
  and with the present package, in two processes on the CPU. It compares the hashes of each step for
  15 cases (5 bodies, 3 option sets, 64 scenes, 320 steps, a restore and a replay). The hashes are
  equal. The test took 53 s on the CPU with 2 threads.
- The tests of the kit (`tests/test_workshop_kit.py`) use a probe task with 2 crates, 1 gate, and 1
  mover. `tests/test_record_scenes_kit.py` records the probe task and a Deliver batch, and checks
  the refusal of the two pages. `tests/test_common_opts.py` checks the option line.
- The whole folder `tests/` on the CPU with 2 threads: 251 passed and 2 skipped in 221 s. The
  CUDA test of the camera skips with no GPU, and `tests/test_env_mjlab.py` skips with no `mujoco_warp`.

### 16.3 The one-time GPU check (2026-12-13)

The check of `KIT.md` section 7 ran on the RTX 5090 of the first machine, with the package of
commit 224ed82 and the package of commit 65d4bc0.

- The golden script on CUDA (`QWM_GOLDEN_DEVICE=cuda`): the hashes of the 15 cases are equal.
- `record_scenes.py --eval eval_development` on copies of the baseline run folders of `car` and
  `fork` (`runs/workshop_plain`), with the new world and no `--allow-diff`: 0 of 2,048 scenes have
  another outcome (success 0.9775 and 0.9678, as section 15.7). Each of the 30 arrays of the new
  record equals the array of the baseline record, except the label of the commit.

So the baseline of section 15 stays valid for the present code.

### 16.4 Reviews of the seam (2026-12-13)

Two agents reviewed commit 65d4bc0, each with its own lens, and neither saw the report of the
other.

The first lens tried to refute "Deliver did not change". It compared the old and the new package
on the CPU, tensor by tensor at each step, in 50 cases that the golden test does not hold: 2
crates, the layout `door` with 0, 1, and 4 pillars, other arena sizes and seeds, a restore of some
rows, 1 scene and 256 scenes, the jam rule over 700 steps, and the learner path of
`tests/test_workshop.py` (equal losses, actions, and weights after 5 updates). Each case was equal
bit for bit. A changed value of 1e-7 in one saved file made the comparison fail, so the comparison
works.

The second lens looked for defects of the kit. What holds: no robot and no free, held, or towed
crate crossed a closed gate in 256 scenes of 2,000 steps for each body; the gaps and the regions of
the sampler; the mover; the absent crate; the snapshot; the independence of the scenes; a failure
wins over a success. What it found, all in parts that Deliver does not use, with one old defect:

| Finding | State |
|---|---|
| The jam rule fires on a robot that stands at the point of a GO subgoal, and drives it away | Fixed, with a test that fails without the fix |
| The core reads the failed flag, the progress, and the finals of an ended scene after the reset wrote over them | Fixed, with a test that fails without the fix |
| Old defect: with pillars and no wall, the tow routine of the script takes a minimum over zero wall boxes and stops with an IndexError (for example the car in the open arena with 2 pillars) | Fixed, with a test that fails without the fix |
| GO for `car` and `fork` can loop at a door corner: through a gate the fork arrives in 0.86 of 256 scenes | Fixed, with a test that fails without the fix |
| No check of the shapes that `regions` and `gaps` return | Fixed, with a test that fails without the fix |
| A mover leaves its track when one physics step is longer than two track lengths | Fixed, with a test that fails without the fix |

### 16.5 The fix round (2026-12-13)

One agent fixed the six findings of the table and one unclear error text. `tests/test_workshop_kit.py`
has 58 tests now. The whole folder `tests/` passes on the CPU: 343 passed and 2 skipped in 298 s,
with the golden test.

- GO for `car` and `fork`: the body reverses inside its turn circle on the last leg only, not at a
  routed waypoint. Measured on 256 scenes of 200 steps, seeds 0 and 1: each of the five bodies
  arrives within 0.5 m and stays there in 1.00 of the scenes, in the open arena with 2 pillars,
  through one gate, through two gates, and round a U-turn in a corridor of 2.4 m.
- A GO row within 0.25 m of its point is calm for the jam rule.
- The core copies the failed flag, the progress, and the finals of an ended scene before the reset.
- A mover track that is shorter than one physics step of the mover is refused.
- Two new tests hold what the review asked for: no body and no free, held, or towed crate crosses
  a gate that opens and closes at random, and 4,096 resets keep the regions and the gaps.

### 16.6 Open

- Phase 1 builds the four other tasks: Route, Fetch, Cook, and Build (`KIT.md` section 12).

## 17. The baselines of Route, Cook, and Fetch (2026-12-14)

Status: the plain baseline of decision 18 is done for Route and Cook on the first machine and for
Fetch on the second machine. Build followed Fetch on the second machine; its result arrived on
2026-12-15 and is in section 17.6. No label and no loop is in these runs.

### 17.1 The runs

The settings are those of the Deliver baseline (section 15.1): training seed 0, at most 144,000
steps, the stop rule with a window of 12,000 steps and a gain of 0.01, a sampled action in the
evaluation during the training, the checkpoint selection scenes of seed 2000, and the rule
selection scenes of seed 3000. The settings lines of the `run.env` files of the two machines are
equal apart from the task options.

| Task | Machine | Commit | Task options | Time of the run |
|---|---|---|---|---|
| Route | first | `f46c7cb` | `task=route,layout=route,arena_half=5.0,horizon=300,num_pillars=2,edge_margin=0.8` | 2026-12-13 13:56 to 21:08 |
| Cook | first | `f46c7cb` | `task=cook,layout=door,arena_half=5.0,horizon=300,num_pillars=2` | 2026-12-13 21:08 to 2026-12-14 03:05 |
| Fetch | second | `cb8ba6a` | `task=fetch,layout=fetch,arena_half=5.0,edge_margin=1.0,horizon=200,num_pillars=1` | ends 2026-12-14 07:21, 11 h 48 min without a pause |

The files of Fetch are in `workshop/results/fetch_plain_s0/`, with a report of the second machine
(`REPORT.md`). That report gives the 15 hashes of the golden script on the GPU of the second
machine. They are equal to the hashes of the first machine
(`workshop/results/golden_gpu_first_machine.txt`). The training of `diff` on Fetch was paused for
100 minutes in memory and went on; it did not start again.

### 17.2 Result of each training

Each training stops as flat, and the mean of its last window is above 0, so decision 22 holds for
each body. The columns are those of section 15.5: the best checkpoint is the last step with the
highest sampled evaluation on the 256 scenes of the checkpoint selection, and the two last columns
are the success of that checkpoint on the 2,048 scenes of the rule selection.

| Task | Body | Stop | Training time | Best checkpoint | Mean action | Search with the critic |
|---|---|---|---|---|---|---|
| Route | `omni` | step 26,500 | 67 min | step 26,500 (1.000) | 0.980 +- 0.002 | 1.000 +- 0.000 |
| Route | `diff` | step 27,000 | 68 min | step 24,000 (1.000) | 1.000 +- 0.000 | 1.000 +- 0.000 |
| Route | `car` | step 37,500 | 77 min | step 22,500 (0.984) | 0.986 +- 0.003 | 0.992 +- 0.001 |
| Route | `reach` | step 36,500 | 87 min | step 32,500 (0.965) | 0.984 +- 0.002 | 0.972 +- 0.004 |
| Route | `fork` | step 47,000 | 114 min | step 46,500 (0.984) | 0.965 +- 0.003 | 0.993 +- 0.001 |
| Cook | `omni` | step 29,000 | 55 min | step 28,500 (1.000) | 0.982 +- 0.003 | 0.973 +- 0.003 |
| Cook | `diff` | step 30,000 | 57 min | step 27,000 (1.000) | 0.992 +- 0.002 | 0.535 +- 0.011 |
| Cook | `car` | step 40,000 | 67 min | step 37,000 (1.000) | 0.986 +- 0.002 | 0.954 +- 0.004 |
| Cook | `reach` | step 47,500 | 89 min | step 44,000 (0.996) | 0.948 +- 0.006 | 0.950 +- 0.007 |
| Cook | `fork` | step 42,000 | 78 min | step 40,500 (1.000) | 0.984 +- 0.002 | 0.901 +- 0.008 |
| Fetch | `omni` | step 27,500 | | | 0.998 +- 0.001 | 0.995 +- 0.001 |
| Fetch | `diff` | step 28,500 | | | 0.998 +- 0.001 | 0.995 +- 0.002 |
| Fetch | `car` | step 35,000 | | | 0.997 +- 0.001 | 0.997 +- 0.001 |
| Fetch | `reach` | step 38,000 | | | 0.954 +- 0.006 | 0.972 +- 0.005 |
| Fetch | `fork` | step 39,500 | | | 0.958 +- 0.005 | 0.994 +- 0.001 |

The search with the critic of `omni` on Route solves 2,047 of 2,048 scenes (0.9995). The rows of
Fetch come from the report of the second machine, which gives no training time for a body alone
and no best checkpoint.

### 17.3 The action rule of each body (rule selection scenes)

`action_rules.py` with the code of commit `f46c7cb`, on the 2,048 scenes of the rule selection. The
files are `workshop/results/action_rules_route_plain_s0.json` and
`workshop/results/action_rules_cook_plain_s0.json`.

| Task | Body | Mean action | Sampled action | Search, random scorer | Search, critic | Selected rule |
|---|---|---|---|---|---|---|
| Route | `omni` | 0.980 +- 0.002 | 0.994 +- 0.001 | 0.994 +- 0.002 | 1.000 +- 0.000 | search, critic |
| Route | `diff` | 1.000 +- 0.000 | 0.992 +- 0.002 | 0.998 +- 0.002 | 1.000 +- 0.000 | mean action |
| Route | `car` | 0.986 +- 0.003 | 0.967 +- 0.002 | 0.971 +- 0.003 | 0.992 +- 0.001 | search, critic |
| Route | `reach` | 0.984 +- 0.002 | 0.948 +- 0.005 | 0.953 +- 0.005 | 0.972 +- 0.004 | mean action |
| Route | `fork` | 0.965 +- 0.003 | 0.959 +- 0.003 | 0.961 +- 0.004 | 0.993 +- 0.001 | search, critic |
| Cook | `omni` | 0.982 +- 0.003 | 0.989 +- 0.002 | 0.992 +- 0.002 | 0.973 +- 0.003 | search, random scorer |
| Cook | `diff` | 0.992 +- 0.002 | 0.995 +- 0.001 | 0.992 +- 0.002 | 0.535 +- 0.011 | sampled action |
| Cook | `car` | 0.986 +- 0.002 | 0.994 +- 0.002 | 0.996 +- 0.001 | 0.954 +- 0.004 | search, random scorer |
| Cook | `reach` | 0.948 +- 0.006 | 0.956 +- 0.005 | 0.961 +- 0.004 | 0.950 +- 0.007 | search, random scorer |
| Cook | `fork` | 0.984 +- 0.002 | 0.988 +- 0.003 | 0.986 +- 0.003 | 0.901 +- 0.008 | sampled action |

The action rules of Fetch and Build came later from the second machine (section 17.7).

### 17.4 The development scenes

`rule_scenes.py` runs each body with its selected rule on the 2,048 development scenes (seeds 4000
to 4007) and records them. Each record gives the same outcome as its evaluation for each scene.

| Task | Body | Rule | Success | Failed scenes |
|---|---|---|---|---|
| Route | `omni` | search, critic | 1.000 | 0 |
| Route | `diff` | mean action | 1.000 | 0 |
| Route | `car` | search, critic | 0.993 | 15 |
| Route | `reach` | mean action | 0.982 | 36 |
| Route | `fork` | search, critic | 0.989 | 22 |
| Cook | `omni` | search, random scorer | 0.987 | 27 |
| Cook | `diff` | sampled action | 0.994 | 12 |
| Cook | `car` | search, random scorer | 0.993 | 15 |
| Cook | `reach` | search, random scorer | 0.964 | 74 |
| Cook | `fork` | sampled action | 0.989 | 22 |

The task Cook sets a fault when a scene ends as failed (`design/COOK.md`). Of its 150 failed
development scenes, 108 end by the time with no fault, 14 by a wrong order, 7 by a raw dish, and
21 by a burnt dish.

No page of clips exists for these tasks. `notes_page.py` draws the task Deliver only.

### 17.5 What the three baselines show

- The room above the baseline is small on each new task. With the selected rule on the rule
  selection scenes, the baseline solves 0.984 to 1.000 on Route and 0.961 to 0.996 on Cook. On
  Fetch the better of the two measured rules solves 0.972 to 0.998. Deliver has 0.952 to 0.992
  (section 15.6).
- Route gives no failed scene for two bodies: `omni` and `diff` solve each of the 2,048
  development scenes. A scene with no failure gets no label, so these two cells cannot show a gain.
- The best rule changes with the task. The search with the critic is the best rule for three
  bodies on Route, and it is equal to the best rule for `diff`. On Cook it is the worst rule for each body but `reach`, and it solves 0.535 for
  `diff`, whose mean action solves 0.992. The cause was not looked for.
- A consequence for Munish and Logan to decide: point 1 of `LABELS.md` section 10.5 (the room for
  the claim) holds for each new task, and more than for Deliver. Decision 24 keeps the task
  Deliver as it is; it does not speak about the four other tasks.

### 17.6 The baseline of Build (2026-12-15)

The second machine ran the plain baseline of Build after Fetch (decision 37 of `LABELS.md`): commit
`6541582` in its own checkout, with the task options
`task=build,layout=frame,arena_half=5.0,horizon=400,num_pillars=2,edge_margin=1.3`, from 2026-12-14
07:21 to 2026-12-15 05:09. That is 21 h 47 min, with no pause and no failed step. The settings line
of its `run.env` files is equal to that of the other baselines apart from the task options. The
files are in `workshop/results/build_plain_s0/`, with a report of the second machine (`REPORT.md`).
The 15 hashes of the golden script in that checkout are equal to the hashes of the first machine.

Each training stops as flat, and the mean of its last window is above 0, so decision 22 holds for
each body. The columns are those of section 17.2.

| Body | Stop | Training time | Best checkpoint | Mean action | Search with the critic |
|---|---|---|---|---|---|
| `omni` | step 27,000 | 194 min | step 27,000 (1.000) | 0.999 +- 0.001 | 1.000 +- 0.000 |
| `diff` | step 28,000 | 202 min | step 26,500 (1.000) | 1.000 +- 0.000 | 0.958 +- 0.005 |
| `car` | step 43,500 | 291 min | step 40,500 (0.992) | 0.884 +- 0.007 | 0.986 +- 0.003 |
| `reach` | step 37,000 | 339 min | step 30,500 (0.996) | 0.974 +- 0.004 | 0.987 +- 0.002 |
| `fork` | step 29,000 | 207 min | step 29,000 (1.000) | 0.978 +- 0.002 | 0.996 +- 0.001 |

The search with the critic of `omni` solves 2,047 of 2,048 scenes (0.9995), and its mean action
solves 2,046.

What this baseline shows:

- The room above the baseline is small on Build also. The better of the two measured rules solves
  0.986 to 1.000 on the rule selection scenes.
- The best rule changes with the body. The mean action of `diff` solves each of the 2,048 scenes,
  and its search with the critic solves 0.958. For `car` the mean action solves 0.884 and the
  search solves 0.986. The cause was not looked for.
- The run took 2.7 times the estimate of 8 hours. The report says that one step of training took
  1.7 to 2.8 times as long as in Fetch on that machine, and that a browser and other programs used
  the GPU a little. The cause was not looked for.
- The action rules and the development scenes of Build came on 2026-12-16 (section 17.7).

### 17.7 The action rules and the development scenes of Fetch and Build (2026-12-16)

The second machine ran `action_rules.py` and `rule_scenes.py` (decision 39 of `LABELS.md`) with the commits
of its baselines. The files are `action_rules_<task>_plain_s0.json` and `<body>/eval_development.json` in the
result folder of each task. The settings are equal to those of Cook apart from the task options and the commit.
The message of its commit says that each record gives the same outcome as its evaluation for each scene. The
records stay on that machine.

The rules on the 2,048 scenes of the rule selection:

| Task | Body | Mean action | Sampled action | Search, random scorer | Search, critic | Selected rule |
|---|---|---|---|---|---|---|
| Fetch | `omni` | 0.998 +- 0.001 | 0.998 +- 0.001 | 0.996 +- 0.001 | 0.995 +- 0.001 | mean action |
| Fetch | `diff` | 0.998 +- 0.001 | 0.993 +- 0.002 | 0.996 +- 0.002 | 0.995 +- 0.002 | mean action |
| Fetch | `car` | 0.997 +- 0.001 | 0.996 +- 0.001 | 0.996 +- 0.001 | 0.997 +- 0.001 | mean action |
| Fetch | `reach` | 0.954 +- 0.006 | 0.982 +- 0.003 | 0.981 +- 0.003 | 0.972 +- 0.005 | sampled action |
| Fetch | `fork` | 0.958 +- 0.005 | 0.986 +- 0.001 | 0.987 +- 0.002 | 0.994 +- 0.001 | search, critic |
| Build | `omni` | 0.999 +- 0.001 | 1.000 +- 0.000 | 0.999 +- 0.001 | 1.000 +- 0.000 | sampled action |
| Build | `diff` | 1.000 +- 0.000 | 0.999 +- 0.001 | 0.999 +- 0.001 | 0.958 +- 0.005 | mean action |
| Build | `car` | 0.884 +- 0.007 | 0.968 +- 0.005 | 0.975 +- 0.001 | 0.986 +- 0.003 | search, critic |
| Build | `reach` | 0.974 +- 0.004 | 0.995 +- 0.002 | 0.995 +- 0.001 | 0.987 +- 0.002 | search, random scorer |
| Build | `fork` | 0.978 +- 0.002 | 0.994 +- 0.002 | 0.996 +- 0.001 | 0.996 +- 0.001 | search, critic |

The selected rule on the 2,048 development scenes:

| Task | Body | Rule | Success | Failed scenes |
|---|---|---|---|---|
| Fetch | `omni` | mean action | 0.997 | 6 |
| Fetch | `diff` | mean action | 1.000 | 1 |
| Fetch | `car` | mean action | 0.999 | 3 |
| Fetch | `reach` | sampled action | 0.978 | 45 |
| Fetch | `fork` | search, critic | 0.988 | 25 |
| Build | `omni` | sampled action | 1.000 | 1 |
| Build | `diff` | mean action | 1.000 | 1 |
| Build | `car` | search, critic | 0.987 | 26 |
| Build | `reach` | search, random scorer | 0.997 | 7 |
| Build | `fork` | search, critic | 0.997 | 7 |

Fetch fails 80 of 10,240 development scenes, and Build fails 42. On Deliver it is 250, on Cook 150, and on
Route 73. So the finished robots of each of the four new tasks fail less often than those of Deliver.
