# Obstacles: the experiment and how to test it

The base task has an empty arena. This experiment adds obstacles the team must move the payload
around (walls) or push it across at a higher cost (rough patches). It asks whether the H1 and H2
findings survive a harder, cluttered task, and whether the robots need to sense obstacles at all.
Every obstacle option defaults to off, so every earlier result reproduces unchanged.

## 1. Questions

| ID | Question | Measure |
|---|---|---|
| O1 | Does search still beat the policy with obstacles? | depth 2 minus sampled policy, lag 1, per setting |
| O2 | Does the world model roll matter more with obstacles? | g(1) = depth 2 minus depth 0, lag 1, obstacle setting minus the obstacle free control |
| O3 | Does sensing the obstacles matter? | depth 2 success, sensing agent minus blind agent, lag 1 |
| O4 | How much does an obstacle free agent lose? | zero shot success of a run0 checkpoint, descriptive |

The staleness contrast of H2, g(1) minus g(4), is reported for every setting beside them.

## 2. The task with obstacles

Code: `qwm/env.py` (2D) and `qwm/env_mjlab.py` (mjlab). Fields of `EnvConfig`:

| Field | Default | Meaning |
|---|---|---|
| `num_walls` | 0 | walls per env |
| `num_rough` | 0 | rough patches per env |
| `wall_half` | (0.8, 0.15) m | wall half extents; each wall is turned 90 degrees with probability 0.5 |
| `rough_half` | 0.8 m | half side of a square patch |
| `rough_mult` | 1.5 | friction factor on a patch |
| `obstacle_clear` | 0.5 m | gap every wall keeps from the payload at start and at goal |
| `obstacle_on_path` | 0.7 | share of obstacles placed on the start to goal path |
| `obstacle_sense` | true | adds the 6 obstacle features to each robot's observation |

Set them without code changes: `QWM_ENV_OPTS="num_walls=2,num_rough=1,rough_mult=2.0"`
(`wall_half=1.0:0.2` for a tuple). Every script reads it through `scripts/common.py`.

**Placement.** At reset each obstacle draws up to 16 candidate centers. With probability
`obstacle_on_path` the center is at a point $s + t(g - s) + u\,n$ with $t \sim U(0.2, 0.8)$,
$u \sim U(-0.6, 0.6)$, where $s$ and $g$ are the start and goal centers and $n$ is the unit normal
of the path; otherwise it is uniform in the arena. A wall keeps the first candidate whose box, grown
by `obstacle_clear`, misses the payload at both start and goal (test below). A wall with no valid
candidate is parked outside the arena and inactive (under 1 percent at 4 walls). Patches keep the
first draw. Obstacles are drawn after every other reset sample, so zero obstacles leave the random
stream, and with it every earlier episode, unchanged.

**Overlap test.** The payload is a box with half extents $(h_x, h_y)$ turned by $\theta$; an
obstacle is an axis aligned box with center $c$ and half extents $(b_x, b_y)$. With
$d = c - p$, $C = |\cos\theta|$, $S = |\sin\theta|$, the boxes overlap if and only if all four
separating axis tests fail:

$$|d_x| < h_x C + h_y S + b_x,\qquad |d_y| < h_x S + h_y C + b_y,$$
$$|d \cdot u| < h_x + b_x C + b_y S,\qquad |d \cdot v| < h_y + b_x S + b_y C,$$

where $u = (\cos\theta, \sin\theta)$ and $v = (-\sin\theta, \cos\theta)$ are the payload axes.

**Walls, 2D.** The payload's proposed step $\Delta = (\Delta x, \Delta y, \Delta\theta)$ from
equations (4) to (6) of `math.md` is tried in this order: the full step, $(\Delta x, 0, \Delta\theta)$,
$(0, \Delta y, \Delta\theta)$, $(\Delta x, \Delta y, 0)$, $(\Delta x, 0, 0)$, $(0, \Delta y, 0)$,
$(0, 0, \Delta\theta)$, rest. The first pose whose payload clears every wall grown by one robot
diameter (0.4 m) is taken. So the payload slides along a wall, and a robot always fits between the
payload and a wall. In the momentum variant the payload velocity becomes the taken step over $dt$.
Robots are pushed out of walls along the shortest exit before the payload projection. A robot pushed
out of the payload into a wall, or into the corner of two overlapping walls, can stay inside it;
this happens for about 0.02 percent of robot positions.

**Walls, mjlab.** Each wall is a mocap box of fixed size `wall_half` and height 0.6 m, placed per
world at reset and turned by a 90 degree yaw. The payload and the robots collide with it through
MuJoCo contacts; the floor does not. Parked walls sit outside the arena.

**Rough patches.** While the payload center is inside an active patch, the slip threshold of
equation (5) becomes $\mu_r F_{slip}$ with $\mu_r$ = `rough_mult`, and the torque threshold scales
with it. On mjlab the env adds a downward force $(\mu_r - 1)(m g - F_{lift})$ at the payload center,
which multiplies the normal force, and so the floor friction, by $\mu_r$. With $\mu_r = 1.5$ the
three pushers alone stall at 3.5 N × 1.5 = 5.25 N; with two latched grippers the threshold is
2.25 N, so the full team still gets across. $\mu_r = 2.0$ makes a patch a hard barrier for the
default team (3.0 N threshold against 3.6 N of pushers and pulls).

**Sensing.** Walls block the payload line of sight and every message link that crosses them (the
slab test of the payload occlusion, applied per wall). With `obstacle_sense` on, each robot's local
observation gains 6 columns after the 16 of `design.md` section 3.5:

| Columns | Content |
|---|---|
| 16 to 18 | nearest active wall: vector from the robot to its closest point / 5, seen flag |
| 19 to 21 | nearest active patch: the same |

A feature is zero and its flag 0 beyond the robot type's sensing range. The full state observation
of the centralized baseline gains (center, half extents, active) of every obstacle. The learner reads
the width from `RLPDConfig.local_dim` (22 with sensing, 16 without), so earlier checkpoints load
unchanged.

**Episode replay.** `scripts/record_episodes.py` stores the active obstacles of each episode and
`viewer/index.html` draws walls as grey blocks and patches as brown tiles.

## 3. Settings

| Name | `QWM_ENV_OPTS` | Role |
|---|---|---|
| none | (empty) | control, same pipeline |
| walls2 | `num_walls=2` | light clutter |
| walls4 | `num_walls=4` | heavy clutter |
| rough | `num_rough=1` | one patch, passable |
| rough_hard | `num_rough=1,rough_mult=2.0` | one patch, near barrier |
| mixed | `num_walls=2,num_rough=1` | both |
| mixed_blind | `mixed` plus `obstacle_sense=false` | O3 |

## 4. Protocol and pre-registered rules

Per setting and training seed (0, 1, 2): scripted offline data from seed 0 with the setting's
obstacles (800 steps × 256 envs), RLPD training with `n_step = 5` (12,000 steps on 2D, 24,000 on
mjlab), then the `obst` sweep: mean action, sampled policy, depth 0, and depth 2 at lags 1 and 4,
`lcb = 2.0`, 256 envs × 6 batches, env seeds 1000 to 1005. Within one setting every arm scores the
same 1,536 first episodes. A blind run uses the same env seeds and the same obstacle draws, because
sensing consumes no random numbers, so O3 is paired too. Across settings the envs differ, so O2 uses
an unpaired bootstrap. Statistics are those of `methodology.md` section 7b: 10,000 bootstrap draws,
95 percent intervals, each seed counted once.

| ID | Confirmed when | Refuted when |
|---|---|---|
| O1 | the per seed interval lies above 0 in every seed of the setting | otherwise |
| O2 | the interval of g(1) in the setting minus g(1) in none lies above 0 | it lies below 0 |
| O3 | the pooled interval of sensing minus blind lies above 0 | it lies below 0 |
| O4 | descriptive | |

Anything else is not resolved. The scripted controller does not see obstacles, so the offline data
holds its failures on obstacle settings; the agent must improve on it online. That is part of the
task, and the "none" control goes through the same pipeline.

## 5. How to test it

**Unit tests** (minutes). They check that zero obstacles change nothing, that walls keep clear of
start and goal, that the payload never enters a wall, that walls block messages and sight, that a
patch slows the push, the observation widths, a learner update on obstacle observations, and the
team spec. The mjlab file adds a wall that stops a pushed payload and a patch that slows it.

```
python -m pytest tests/test_obstacles.py -q
python -m pytest tests/test_env_mjlab.py -q -k "obstacle or rough"
```

**Smoke run** (about 25 minutes on 2D, 35 on mjlab). Every setting at 16 envs and 60 training steps,
seed 0, into `runs/obst_smoke_<sim>_*`. It checks the chain end to end; its numbers mean nothing.

```
SMOKE=1 bash scripts/obstacles.sh
SMOKE=1 SIM=mjlab bash scripts/obstacles.sh
```

**Full run.** Writes `runs/obst_<sim>_<setting>_s<seed>/` and `runs/obst_<sim>_analysis.md`. Every
step skips when its output exists, so a stopped run resumes.

```
bash scripts/obstacles.sh                                   # 2D
SIM=mjlab ZS_CKPT=results/run0/final_mjlab_s0/checkpoints/belief_best.pt bash scripts/obstacles.sh
SETTINGS="none: walls4:num_walls=4" SEEDS="0" bash scripts/obstacles.sh   # a subset
python scripts/analyze_obstacles.py --root runs --sim 2d    # the analysis alone
```

`ZS_CKPT` adds O4: the obstacle free checkpoint is evaluated blind on every setting. Use a
checkpoint of the same simulator.

**Cost** on one RTX 5090 (`docs/methodology.md` section 2):

| | per training run | per `obst` sweep | full run |
|---|---|---|---|
| 2D | about 1.5 hours | about 10 minutes | 21 runs, about 35 hours |
| mjlab | 2.5 to 3.4 hours | about 8 minutes | 21 runs, about 2.5 to 3 days |

## 6. Not controlled

- Wall size is fixed per run (`wall_half`); only the position and the 90 degree turn vary.
- The mjlab patch is a friction model through extra normal force, not a separate floor material.
- The 2D slide rule is a discrete choice of seven candidate steps, not a contact solver.
- The obstacle free control trains on its own data, so O2 compares two trained agents, not one agent
  on two tasks; O4 is the one agent comparison.
