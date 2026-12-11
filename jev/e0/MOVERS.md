# The mover option: design before code

Status on 2026-12-11: the base option of section 3 is built and tested (`qwm/env.py`,
`tests/test_movers.py`). Section 3.6 holds what was measured. Section 4 holds two points that Munish and
Logan must decide before the first run of E0b. No training with movers has run.

`DESIGN.md` section 6.3 defines the option in five lines. This document makes it exact, and it states a
problem that those five lines do not solve.

## 1. Problem

E0b tests J0: with the exact velocity, a forward move with velocity gives more team success than the
present QWM roll. J0 can only hold in a task where two things are true:

1. A robot needs to know where a moving object is now, and it cannot sense that object itself.
2. The team has a behaviour that uses this knowledge.

The task of `DESIGN.md` section 6.3 does not make either one true by itself.

## 2. Facts that the design must respect

These come from the repository, read on 2026-12-10.

| Fact | Source | Consequence |
|---|---|---|
| On `mjlab` the team success at depth 0 is 0.875 at lag 1 and 0.880 at lag 4. At depth 2 it is 0.883 and 0.867. | `results/run1/mjlab_nstep5/results/h2.json`, seed 0 | The present task loses 0 to 2 points of success between lag 1 and lag 4. It has no headroom. `DESIGN.md` section 6.2 says so; the numbers confirm it. |
| The scripted controller does not see obstacles. The agent must learn to pass them online. | `docs/obstacles.md` section 4 | The offline data holds no behaviour that uses an obstacle. The actor has a cloning term on that data. |
| The repository holds no result of the obstacle experiment (O1 to O4). | `results/`, `docs/results.md` | There is no evidence that this learning system uses a sensed obstacle. Logan is asked (`LOGAN.md`, task 0). |
| A pusher and a gripper sense to 3.0 m. The scout senses to 15 m. | `docs/design.md` section 3.5 | At 1.5 m/s a mover needs 2 s to cross 3.0 m. A robot that only reacts sees every near mover itself, fresh. Then a stale message about that mover has no use. |
| The search looks 2 steps ahead (0.2 s). | `docs/design.md` section 7 | The team does not plan seconds ahead. Knowledge about a mover that is far away does not change an action. |
| With movers that only block, the scripted controller keeps its success: 0.992 with no movers, 0.967 with 4 slow movers, 0.987 with 4 fast movers, 0.979 with 8 fast movers (`2d`, 256 envs, 300 steps, noise 0.2). | Measured on 2026-12-11 with the base option | A mover that only blocks costs the team 0.5 to 2.5 points. Then no knowledge about a mover can give 5 points of headroom. Option A of section 4.1 cannot pass J0. |
| One training with walls takes about 1.5 h on the 2D simulator. Without obstacles it takes about 35 min. | `docs/obstacles.md` section 5; the run of 2026-12-10 | A training with movers can cost 1.5 h. Five seeds of E0b and E4 are then 10 to 15 GPU days on one machine. |

## 3. The base option (no decision needed)

Every variant of section 4 needs this part.

### 3.1 Config

New fields of `EnvConfig`. With `num_movers = 0` nothing changes, and the random stream of a reset is
the same as before.

| Field | Default | Meaning |
|---|---|---|
| `num_movers` | 0 | Movers in each env |
| `mover_radius` | 0.3 m | A mover is a disc |
| `mover_speed` | (0.3, 0.6) m/s | Range of the speed. The fast set is (0.9, 1.5). |
| `mover_turn` | 0.01 | Probability in each step that a mover takes a new random direction |
| `mover_sense` | true | Adds the mover columns to the local observation |
| `mover_range` | (0, 0, 0) | Sensing range for movers of each type. 0 means the range of the type (3.0, 3.0, 15.0 m). |
| `mover_stun` | 0 | Steps for which a robot cannot act after a mover hits it. 0 means that a mover only blocks. |

### 3.2 Motion

- A mover moves with a constant velocity. It reflects at the arena limit.
- A mover reflects at the payload. It never enters the payload and it does not move the payload.
- A robot that overlaps a mover is pushed out along the line from the center of the mover. A robot
  cannot stop a mover. The projection out of the payload stays the last word, as for a wall. So a robot
  between a mover and the payload can stay inside the mover for a step. A latched gripper stays at its
  latch point.
- A mover does not interact with a wall, a rough patch, or another mover.
- The payload cannot enter a mover. Its step uses the slide rule of the walls (`docs/obstacles.md`
  section 2) with a test of a turned box against a disc.
- At reset a mover starts at a random place that is clear of the payload and of each robot (0.7 m from
  the payload face and from each robot center, in up to 8 draws). The movers are drawn after the
  obstacles, so zero movers keep the old random stream.
- A mover takes a new random direction with the chance `mover_turn` in each step and keeps its speed.

### 3.3 Sight and messages

- A mover blocks the line of sight and each message link that crosses it, as a wall does.
- The env decides what each robot sees. `env.state()` gives `mover_pos`, `mover_vel`, `mover_radius`,
  `seen_payload`, `seen_robot`, and `seen_mover` (`LOGAN.md` section 3.1 holds the shapes).

### 3.4 Observation

With `mover_sense` on, the local observation gains 3 columns for each of the 2 nearest seen movers: the
vector from the robot to the mover divided by 5, and a seen flag. The learner reads the width from
`RLPDConfig.local_dim`, as for the walls.

Point P1 of `DESIGN.md` section 4.2 adds the object record to these columns: the relative velocity (2
columns) and the spread (1 column) of each of the 2 movers and of the payload.

### 3.5 Tests

- With `num_movers = 0` each old test passes, and 60 steps of the scripted controller with a fixed
  seed give the same sums as before the change, on `2d`, on `2d_momentum`, and with walls.
- A mover never enters the payload or leaves the arena. The payload never enters a mover.
- A free robot is inside a mover after a step in less than 2 percent of the cases (section 3.6).
- A mover between two robots blocks their link. A mover between a robot and the payload blocks the sight.
- The speed of each mover stays in its range. The shapes of the state keys are as `LOGAN.md` states.

### 3.6 What was measured on 2026-12-11

On the CPU, with the scripted controller (noise 0.2), 64 envs, 300 steps:

| Setting | A mover inside the payload | A free robot inside a mover | A mover outside the arena | Speed range |
|---|---|---|---|---|
| `2d`, 4 slow movers | 0 | 0.31 % | 0 | 0.300 to 0.600 |
| `2d`, 4 fast movers | 0 | 0.38 % | 0 | 0.900 to 1.500 |
| `2d_momentum`, 4 fast movers | 0 | 0.30 % | 0 | 0.900 to 1.500 |

The env runs at about 100 steps in one second on the CPU with 64 envs and 4 movers. `tests/test_movers.py`
holds 13 tests. The full test suite passes (59 passed, 1 skipped for `mjlab`).

How to switch the option on, with no code change: `QWM_ENV_OPTS="num_movers=4,mover_speed=0.9:1.5"`.
The `mjlab` simulator has no movers; `scripts/common.py` stops with a message.

## 4. Two points to decide

### 4.1 What does a mover cost the team?

| Option | Rule | For | Against |
|---|---|---|---|
| A | Blocking only, as `DESIGN.md` section 6.3 states. The scripted controller ignores movers. This is what the base option does today. | No new rule. | Measured: the scripted team loses 0.5 to 2.5 points (section 2). No behaviour uses the knowledge. J0 cannot pass. |
| B (recommended) | Blocking, and a robot that a mover hits cannot act for 10 steps. The scripted controller avoids movers with the exact state: a robot steps aside if a mover comes within 0.6 m in the next 5 steps. | The offline data holds a behaviour that needs the present position of a mover. A wrong position has a cost. | One new rule and one new part of the scripted controller. |
| C | A mover that touches the payload ends the episode as a failure. The scripted controller waits for a gap. | The largest effect. | A new task ("cross the traffic"). The payload is slow, so the controller must plan a crossing of 3 s or more. Most work, and far from the present task. |

### 4.2 Who senses a mover?

With the present ranges a pusher senses each near mover itself (section 2). Then the messages do not
matter and point P2 of the design cannot help.

| Option | Rule | For | Against |
|---|---|---|---|
| R1 | Each type senses movers at its present range (3.0, 3.0, 15.0 m). | No change. | Expected: no headroom for P2. Only P1 can help, and the frame stack can already hold a velocity. |
| R2 (recommended, with R1 as the contrast) | A pusher and a gripper sense a mover only to 1.0 m. The scout senses to 15 m. | The team depends on the perception of the scout, which arrives late. At 1.5 m/s and lag 4 the position is wrong by 0.6 m, which is 3 robot radii. This is the setting of cooperative perception with delay (`LITERATURE.md` section 6.1). | The claim is then about a team that shares perception. The paper must say so. A reviewer can call the short range a choice that favours the method; the R1 result beside it answers this. |

### 4.2a What a test without training says (2026-12-11)

`README.md` of this folder holds a test with the scripted controller, the cost rule, and a step-aside
rule. Its result changes the recommendation of sections 4.1 and 4.2:

- Option A cannot pass J0 (a mover costs 0.5 to 2 points).
- Option B makes the movers matter (9 to 13 points), but the knowledge of the movers gives the scripted
  team at most 4.1 points, and a forward move of an old message gives 0 to 1.4 points at lag 4. The
  step-aside rule as written in the table above makes the team worse.
- R2 against R1: the lag has an effect only with R2, as expected, and it is small.

So the recommendation "B with R2" is withdrawn. Option C, or another rule that makes the team commit
for seconds, is the candidate now. It needs the same test without training before any training.
The decision stays with Munish and Logan.

Result of that test (2026-12-11, `README.md` of this folder). Option C as the table states it fails: with
"any touch ends the episode" the exact knowledge gives nothing (0.317 against 0.324 with fast movers),
because the payload rests in most touches. A repaired form works: a touch counts only in a step in
which the team moves the payload. Then a forward move of a message gains 4.8 points at lag 4 and 23.8
points at lag 8 with fast movers. This form is not a variant of E0b yet. That needs a decision, a
fixed list of variants, and a scripted controller that waits, for the offline data.

### 4.3 Proposal for the variants of E0b

This proposal is from 2026-12-10, before the test of section 4.2a. It is not valid as written, because
it rests on cost rule B. It stays here as a record.

`DESIGN.md` section 8 names four variants: `2d`, `2d_momentum`, movers slow, movers fast. The proposal
keeps the count at four trained variants and makes the mover variants exact:

| Variant | Simulator | Movers | Cost rule | Mover range of a pusher and a gripper |
|---|---|---|---|---|
| V0 | `2d` | none | none | not used |
| V1 | `2d` | 4, fast | B | 3.0 m (R1) |
| V2 | `2d` | 4, slow | B | 1.0 m (R2) |
| V3 | `2d` | 4, fast | B | 1.0 m (R2) |

`2d_momentum` without movers leaves the list, because the outside push is decided against (`DESIGN.md`
section 15, number 4) and its present task has no headroom either. V2 against V3 gives the dose response
of speed. V1 against V3 shows if the dependence on shared perception is necessary.

J0 says "in one environment variant or more". The list of variants must be fixed before the first run,
so that a variant is not added after a failure.

## 5. Failure modes of this design

| Failure | What the reader sees | What the system does |
|---|---|---|
| The mover option changes a result at `num_movers = 0` | The test of section 3.5 fails | No run starts before the test passes. |
| The scripted controller with the avoid rule has a low success | `offline.json` of the variant shows the success rate | Below 0.6 the variant is too hard for the budget. Lower the count of movers and record the change before any training. |
| The agent with the exact velocity is not better than the agent without it | E0b: headroom below 5 points | This is the stop rule of J0. It is a result, not a defect, if the test of the next row passes. |
| The agent cannot use a mover at all | A blind agent (`mover_sense` false) has the same success as the agent that senses | Then J0 is not testable in this variant. Report it and do not count the variant as a failure of the velocity. |
