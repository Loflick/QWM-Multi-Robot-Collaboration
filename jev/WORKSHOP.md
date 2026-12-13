# The workshop world: design

Status on 2026-12-12: the build exists and its tests pass (sections 10 and 12.6). Two runs of plain
training with seed 0 ended: the open arena (section 11) and the layout `door` with walls and pillars
(section 13). The failed scenes of the car are drawn on a page (section 13.3). `LABELS.md` section 8
holds the decision for this world, the five bodies, and the five tasks. This document is the specification of the first build: the
world, the five bodies, the task Deliver, and its scripted controllers. The other four tasks, the camera,
the labels, and the loop are not in this build.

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
| `info` | `success`, `final_local`, `final_full`, `final_pos_error`, `final_angle_error` (zeros). |
| `state()` | A dict with `decoder_target` `[E, 1, 6]` and the physical tensors of section 3. |
| Attributes | `num_envs`, `device`, `types`, `local_dim`, `full_dim`, `cfg` with `horizon`, `dt`, `v_max`, `arena_half`. |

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
  back together; push each free crate out of the robot (the body disc, the blade discs, and a held
  crate); push each free crate out of the edge; push free crates apart; push the robot out of each crate
  that could not move. Each contact is a disc against a disc or a disc against the arena edge.
- The arm of `reach` is not a body in this build. Only the crate at its end touches things.

## 4. The five bodies

One table holds each body. A new body is a new row.

| Body | Drive | Top speed | Turn | Radius | Handle | Detail |
|---|---|---|---|---|---|---|
| `omni` | In each direction: velocity = top speed times (a0, a1). The heading does not change | 1.5 m/s | none | 0.20 m | grip | Grips a crate whose edge is within 0.15 m of the body, in each direction |
| `diff` | Forward speed a0, turn rate a1 | 1.5 m/s | 2.0 rad/s | 0.20 m | grip | The grip point is 0.5 m ahead of the centre; it grips a crate whose centre is within 0.2 m of that point |
| `car` | Forward speed a0, steering a1, wheel base 0.5 m, steering limit 0.6 rad | 1.8 m/s | radius of 0.73 m or more | 0.25 m | tow | The hitch is 0.25 m behind the centre; it takes a crate whose centre is within 0.45 m of the hitch; the crate follows at 0.6 m from the hitch |
| `dozer` | Forward speed a0, turn rate a1 | 1.2 m/s | 1.6 rad/s | 0.35 m | push | A blade of 5 discs of radius 0.12 m across 1.0 m on a curve: the middle is 0.45 m ahead and the ends are 0.3 m further ahead. No grip. a2 has no effect |
| `reach` | Forward speed a0, turn rate a1 | 1.0 m/s | 1.5 rad/s | 0.25 m | grip | The grip point is 1.2 m ahead of the centre; it grips a crate whose centre is within 0.2 m of that point |

Rules for a handle.

- grip: when a2 is above 0, nothing is held, and a crate is in range, the robot holds the nearest such
  crate. The crate keeps its position in the robot frame. When a2 is 0 or less, the robot releases it and
  the crate stays where it is. With a crate, the top speed is 0.6 times the value of the table.
- tow: the same latch rule at the hitch. The crate then moves to the point at 0.6 m from the hitch on the
  line from the hitch to the crate. The angle of that line from the line straight behind the robot stops
  at 1.96 rad, where the crate touches the body. With a crate, the top speed is 0.6 times the value of the table.
- push: no latch. The blade and the body push a crate by contact.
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
  leaves room for the dozer to get behind a crate and for the car to pull past a bay.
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

One class, `WorkshopScript(env, noise)`, with `act()` that returns `[E, 1, 3]`. It reads `env.state()`. It
has one routine for each handle. Each routine works on the nearest crate that is not in its bay.

- grip: go to the crate until it is in grip range (a body with a heading turns to face it first), hold,
  move until the crate is within 0.15 m of the bay, release, back off 0.6 m.
- tow: drive to a point 0.9 m past the crate on the line from the robot through the crate, so that the
  hitch passes the crate; hold when the crate is in range; drive toward a point 1.2 m past the bay on the
  line from the crate through the bay; release when the crate is within 0.2 m of the bay.
- push: go to the point 1.37 m behind the crate on the line from the bay through the crate, turn to face
  the bay, drive forward with a limited turn until the crate is within 0.2 m of the bay, then reverse for
  three steps. When the crate is more than 0.35 m off the line, go to the point behind the crate again.
  The distance of 1.37 m keeps the crate outside the circle that the ends of the blade sweep in a turn
  on the spot. The reverse needs a counter, which is the only memory of the controllers.

`noise` adds Gaussian noise to the action, as `qwm/scripted.py` does. The controllers have two uses: their
success shows that the scenes have a solution for each body (`LABELS.md` decision 8), and their episodes
are the prior data of the learner.

## 8. Tests (the acceptance criteria)

`tests/test_workshop.py`, on the CPU, each under 60 s.

1. Contract: the shapes and keys of section 2.1 for each body; a bad action raises `ValueError`.
2. Drive: `omni` moves in each direction; `diff`, `dozer`, and `reach` do not move sideways; the path of
   `car` at full steering has a radius of 0.70 m or more.
3. Handle: a grip holds and releases; a towed crate stays at 0.6 m from the hitch; a blade pushes a crate
   forward; a `dozer` that reverses leaves the crate; a robot knocks a free crate out of a bay.
4. Bounds: after 2,000 random steps in 64 scenes, each centre is inside the arena and each value is finite.
5. Restore: a snapshot, 50 steps, a restore, and the same 50 actions give equal tensors.
6. Seeds: the same seed gives the same scenes.
7. Layout: the share of fallback layouts in 4,096 resets is below 1 percent.
8. Script: for each body, the scripted success on 256 scenes is 0.9 or more with 1 crate and 0.7 or more
   with 3 crates, with no noise. The measured values go into section 10.
9. Learner: for each body, 5 updates of the learner run on the CPU with this world and prior data of 20
   scripted steps.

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

The evaluation inside the training (256 scenes, each 500 steps):

| Body | Step 500 | Step 2,000 | Step 4,000 | Step 8,000 | Step 12,000 | Range of the last 4,000 steps |
|---|---|---|---|---|---|---|
| `omni` | 0.914 | 0.980 | 0.980 | 0.996 | 1.000 | 0.996 to 1.000 |
| `diff` | 0.723 | 0.969 | 1.000 | 1.000 | 1.000 | 1.000 |
| `car` | 0.000 | 0.457 | 0.902 | 0.945 | 0.949 | 0.918 to 0.980 |
| `dozer` | 0.000 | 0.000 | 0.000 | 0.008 | 0.043 | 0.012 to 0.059 |
| `reach` | 0.098 | 0.633 | 0.961 | 0.992 | 0.984 | 0.941 to 0.996 |

What the run shows.

- Four bodies learn the task in 12,000 steps. The dozer does not.
- `omni` and `diff` solve each scene. For these two bodies the task has no failure to label.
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
- push: the script plans the way of the crate, with the half width of the blade as the clearance. It
  pushes the crate to the next node of that way, and gets behind it again for the next leg.
- tow: with a crate, the car drives to the point past the bay as before. When a wall holds that
  point, the script turns the direction in steps of 30 degrees until the point is free, and the car
  first drives over the bay.

### 12.6 Tests (the acceptance criteria)

1. Contract: the shapes of section 2.1 with `28 + 2 M` columns, for each body. A bad layout name, a
   bad pillar count, and a thin wall raise `ValueError`.
2. Walls: after 2,000 random steps in 64 scenes of the layout `door`, for each body: no body disc and no
   crate overlaps a wall or a pillar by more than 0.07 m, each centre is inside the arena, and the
   robot and each crate change the room only inside the door.
3. Tow: a wall between the hitch and the crate breaks the link, and the crate stays in its room. A car
   that reverses a crate against a wall keeps the crate in its room. Free towing with random drive
   actions for 600 steps does not break the link. `reach` takes a crate from the other side of a wall
   and cannot pull it through.
4. Layout: in 4,096 resets each point keeps the gaps to the walls, to the doors, and to the other
   points, and no reset raises.
5. Restore: a snapshot, 50 steps, a restore, and the same 50 actions give equal tensors, pillars
   included.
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

The evaluation inside the training (256 scenes, each 500 steps, without the search):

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
- One training takes 21 to 25 minutes for four bodies, against 16 minutes in the open arena.

What the run does not show.

- Whether the failures stay after a longer training. The evaluation of `omni` and `car` has its best
  value in the last 1,000 steps, and the script solves 95 to 99 percent of these scenes. So a part of
  the gap can come from a training that did not end.
- The noise of one training. The run has one seed. The evaluation of `reach` moves between 0.48 and
  0.65 in the last 4,000 steps.
- The kind of each failure. No analysis of the failed scenes ran.
- The cause of the loss that the search gives the car.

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
the traces of 12 failed scenes, 8 failed scenes in motion, and one solved scene.

- `jev/workshop/record_scenes.py <run folder of one body>` runs the saved evaluation again and keeps
  each step of each scene. For the car, each of the 2,048 scenes has the outcome of the saved
  evaluation. The record is a file in the run folder. It is not in the repository.
- `jev/workshop/failure_page.py <record> <page folder>` draws the scenes and counts the facts below.
  It picks the scenes by a fixed rule (the first failed scenes in scene order), not by their look.

Facts over the 644 failed scenes of the car (with the search), at the end of the scene:

| Fact | Failed scenes |
|---|---|
| 0, 1, or 2 of 3 crates in the bay | 193, 215, 233 |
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
