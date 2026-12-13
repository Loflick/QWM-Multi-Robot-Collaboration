# Fetch: design of the task

Status on 2026-12-13: built, with the tests of section 13 (section 15). No learner has trained on it.

Files of the task (FD10): `qwm/workshop_tasks/fetch.py`, `tests/test_task_fetch.py`, and this file.
The decisions FD1 to FD10 of the main session of 2026-12-13 bind this design.

## 1. Summary

The robot puts a crate, the wedge, on the pad of the correct gate. The wedge on the pad opens the
gate. The robot then goes into the store room that holds the item, and it brings the item back
through that gate to the home bay B. When the wedge leaves its pad, the gate closes again. The task
uses two gates (a core part, FD4) and two pads (a task rule). It uses no mover, no timer, and no
absent crate.

How Fetch differs from Deliver in the layout `door`:

- The door. A gate starts closed. Only a crate on its pad opens it. The gate closes again when the
  pad is empty. So a robot that knocks the wedge off the pad closes the door.
- "Find". The item is in one of two store rooms. Each room has its own gate and its own pad. The
  robot must use the pad of the room that holds the item.
- "Back". The item must end at B in the start room. The robot passes the gate two times and the
  item passes it one time. The wedge must stay on its pad during this time.

## 2. Layout `fetch`

The arena half size is 5.0 m. Each wall is 0.6 m thick. The wall map is in the task file (FD7).

| Item | Box x0, y0, x1, y1 (m) |
|---|---|
| Wall W1 | -0.3, 3.4, 0.3, 5.0 |
| Wall W2 | -0.3, -1.6, 0.3, 1.6 |
| Wall W3 | -0.3, -5.0, 0.3, -3.4 |
| Wall W4 | 0.3, -0.3, 5.0, 0.3 |
| Gate G0 | -0.3, 1.6, 0.3, 3.4 |
| Gate G1 | -0.3, -3.4, 0.3, -1.6 |

Each gate is 1.8 m wide. Both gates are closed at reset. The rooms:

- H (home) is x < -0.3.
- S0 is x > 0.3 and y > 0.3.
- S1 is x > 0.3 and y < -0.3.

W4 separates S0 from S1. The only way into S0 is G0, and the only way into S1 is G1.

```
y=5 +---------------+#+---------------------+
    |  H: robot,    |#|  S0                 |
    |  wedge, P0,   G0   (y 1.6 to 3.4)     |
    |  P1, bay B,   |#|                     |
y=0 |  pillars      |#|#########W4##########|
    |               |#|  S1                 |
    |               G1   (y -3.4 to -1.6)   |
y=-5+---------------+#+---------------------+
  x=-5             x=0                   x=5
```

Start regions (`regions(env)`):

| Point | Region |
|---|---|
| Robot | H, with a uniform heading |
| Wedge (crate 0) | H |
| Pads P0 and P1 | H, each 2.2 m or more from each gate box |
| Home bay B | H |
| Item (crate 1) | S0 when `item_room` is 0, S1 when it is 1. Each value has a chance of 0.5 |
| Pillars (1, corrected from 2 by the build, section 15) | H only |

Gaps that each point keeps:

- 1.0 m or more from the arena edge.
- 0.8 m or more from each wall and each gate box.
- 1.1 m or more from each other point.

A pillar keeps 1.6 m from each wall and each gate box (the present `pillar_gap`).

Why the pads keep 2.2 m from the gate boxes: a robot of the body `omni`, `diff`, `car`, or `fork`,
or a load that it holds, in a gate box then cannot touch the wedge on its pad (section 4).

This is false for `reach`. Its arm holds the item up to 1.4 m ahead, so it would need a gap of
2.62 m. Measured by the review: the robot centre at (-0.56, 2.5) in the box of G0, the item gripped
1.39 m ahead, and the wedge at (-2.16, 2.5) on P0 at (-2.5, 2.5). A turn with a1 = -0.3 moves the
wedge off P0 in 5 steps. After a release and 5 steps in reverse, the scene ends as failed. The build
keeps the gap of 2.2 m. So the arm of `reach` can knock the wedge from the gate box, and this is one
way to the failed end "trapped" (section 4).

The fixed layout (`fallback(env)`) is an estimate that test 8 checks:

| Point | Place (m) |
|---|---|
| Robot | (-1.5, 0.0), heading 0 |
| Wedge | (-2.5, 1.0) |
| B | (-2.5, -1.0) |
| P0, P1 | (-3.5, 3.0), (-3.5, -3.0) |
| Pillars | (-3.6, 0.0), (-4.0, 1.6) |
| Item | (2.5, 2.5) when `item_room` is 0, (2.5, -2.5) when it is 1 |

## 3. Objects and state tensors

Core tensors that the task uses:

- `robot`, `held`, `hold_offset`, `pillars`, `step_count`.
- `crates` [E,2,2], with N = 2: index 0 is the wedge and index 1 is the item.
- `crate_on` [E,2]. It is always true in Fetch.
- `gate_closed` [E,2] (FD4).

Task tensors (`tensors(env)`). The snapshot holds each of them:

| Name | Shape | Meaning |
|---|---|---|
| `pads` | [E,2,2] | Centres of P0 and P1. P0 opens G0, and P1 opens G1 |
| `home_bay` | [E,2] | Centre of B |
| `item_room` | [E] long | 0 for S0, 1 for S1. Drawn at reset |

The stage and the pad state are not tensors. The task calculates them from the state in each step.

Constants of the task (FD7, a frozen dataclass in the task file):

| Constant | Value |
|---|---|
| Arena half size | 5.0 m |
| Gate half width | 0.9 m |
| Pad radius | 0.35 m, equal to `bay_tol` |
| Bay tolerance of B | 0.35 m |
| Pad gap to a gate box | 2.2 m |
| Edge gap | 1.0 m |
| Horizon | 200 control steps |
| Pillars | 1 (corrected from 2 by the build, section 15) |

Definitions:

- A point is in H when x < -0.3. A point is in a store room when x > 0.3.
- `pad_on[k]`: the centre of a present crate is within 0.35 m of `pads[k]`. The robot does not
  turn on a pad.
- The correct gate is `item_room`. The correct pad is `pads[item_room]`.
- Stage W applies when all three are true: `gate_closed[item_room]`, the item is not in H, and
  `held` is not 1. Else the stage is I.

## 4. Rules of one control step

The core runs first: the check of the action, the latch, and the physics substeps. A closed gate
is a wall for a body and a crate. The arm of a grip passes above it (FD4).

Then `rules(env)` runs:

1. Calculate `pad_on` for the two pads.
2. Call `env.set_gates(want_closed = not pad_on)`.
3. Calculate trapped: the robot centre is in store room k and `gate_closed[k]` is true, for k = 0
   or 1. Return `failed = trapped`.

The core then does the success, the failed end, the truncation, the observation, and the reset.

The gate rule:

- The core rule (FD4): the core closes a gate only when its box is free of the robot disc, of
  each present crate, and of a tow link. Else the close waits. So a gate never closes on a body,
  a crate, or a tow link.
- The task rule: only a crate turns a pad on.

A tow link cannot span a closed gate. With the robot and the crate on the two sides of a free gate
box, the distance from the hitch to the crate is 0.9 m or more. The link breaks above 0.75 m
(link 0.6 m plus slack 0.15 m). So the present break rule always acts first.

Assumption for the build: `set_gates` opens a gate in the same step, and the gate state does not
change inside the physics substeps of a control step. Confirm this with the core build.

How a robot becomes trapped. A robot becomes trapped only when it is in a store room when the pad
is off and the gate box is free. The robot cannot carry the wedge from its pad through the gate:
the pad is 2.2 m or more from the gate, so the gate closes when the wedge leaves the pad, unless a
part holds the box (a limit of this rule is in section 15.6). Each body can reach "trapped" from a
real reset. Two ways:

- A crate holds the box open. Test 7 drives this route for `omni` from a reset, on the seeds 1, 2,
  and 3: (1) the wedge onto the correct pad; (2) through the gate, a grip of the item, and a release
  at the centre of the gate box; (3) a pass beside the item (0.62 m off its line) back into H; (4)
  the wedge 1.2 m off the pad, while the item holds the gate open; (5) from the west, a push of the
  item east into the store room, and the robot follows it. The gate closes when the robot and the
  item leave the box, and the scene ends as failed.
- The arm of `reach` knocks the wedge off its pad from the gate box (section 2). The robot then
  reverses into the store room.

Nothing in a store room can move a crate onto a pad in H, so no action can then lead to success.
An earlier version of this section said that the example of a robot with the wedge in the open box
cannot happen from a reset. That was false: the route above reaches such a state.

A failure wins over a success in the same step. The task can make this state: `reach` holds the
item in B from the box of G0 while the wedge is off its pad, lets go, and reverses into S0 in one
step. Test 7 checks it.

## 5. Success, failed end, horizon, and step budget

- Success (`success(env)`): the item centre is within 0.35 m of B, and `held` is -1.
- Failed end (FD1): trapped. The scene terminates with reward 0. A failure wins over a success in
  the same step.
- Horizon: 200 control steps. The horizon truncates.
- `progress(env)`:
  - error: the distance from the item to B, in metres.
  - share: (correct gate open + item in H + item in B) / 3.

Step budget, measured on the CPU on 2026-12-13. The method:

- 256 scenes for each leg, seed 1, no noise, the present scripts of the layout `door`.
- The Fetch walls were added to the world in memory as static walls. The correct gate was always
  open and the other gate was a wall. So the gate did not close.
- Leg 1: the wedge from a random place in H to a random pad place in H.
- Leg 2: the wedge already on its pad, the robot 0.9 m from the pad, the item from S0 to B.

| Body | Leg 1 mean / p90 (measured) | Leg 2 mean / p90, 1.8 m gate (measured) | Chain mean: estimate / measured (section 15) |
|---|---|---|---|
| `omni` | 25 / 38 | 51 / 64 | about 76 / 79 |
| `diff` | 28 / 41 | 54 / 68 (2.4 m gate) | about 82 / 85 |
| `car` | 28 / 36 | 54 / 75 | about 82 / 81 |
| `reach` | 30 / 46 | 71 / 90 | about 101 / 104 |
| `fork` | 35 / 52 | 70 / 84 | about 105 / 107 |

- Leg success: measured 0.980 to 1.000 for each body, and the same with a 1.6 m gate.
- Leg 2, wedge off its pad during the leg (measured, 1.8 m gate): `car` 0.164, `reach` 0.043,
  `fork` 0.035, `omni` 0.012. The start pose of leg 2 makes these values too high (estimate).
- Path: about 6 m with no crate and 6 m with a crate in each scene (estimate).

## 6. Why each body can do it

| Body | How | Hard point |
|---|---|---|
| `omni` | It carries the item at its side | A skewed pass hits a gate post |
| `diff` | It turns on the spot | A turn after the release knocks the wedge (0.035 in leg 2, measured, 2.4 m gate) |
| `car` | It backs onto the wedge and the item, and tows them | The towed item cuts the post corner and the link breaks |
| `reach` | It is slow and has the longest chain (about 101 steps, estimate) | See the note below |
| `fork` | It does not turn on the spot | It must line up on an arc in a room of 4.7 m. After the release it reverses: the present `FORK_BACK` rule applies, because the wedge on its pad is settled |

The note for `reach`: its arm passes above a closed gate. The item starts 0.8 m or more from the
gate, so the arm cannot reach it at reset. A crate that the arm holds across a wall cannot come
through. A gate can close under the arm. So the arm does not break the task.

## 7. Observation and target

Task columns (`observe(env)`), T = 12. The task divides each position by the arena half size.

| Task column | Content |
|---|---|
| 0:2 | wedge minus robot |
| 2:4 | item minus robot |
| 4:6 | B minus robot |
| 6:8 | P0 minus robot |
| 8:10 | P1 minus robot |
| 10:12 | one-hot of the held crate (wedge, item) |

The core adds the time, the pillars, and `gate_closed` for the 2 gates (FD3). With 1 pillar (section
15), local has 9 + 12 + 1 + 2 + 2 = 26 columns.

`target(env)`, in metres:

| Stage | Held | vec_a | vec_b | goal (columns 5:9) |
|---|---|---|---|---|
| W | wedge | wedge minus robot | correct pad minus wedge | correct pad minus robot |
| W | no wedge | wedge minus robot | correct pad minus wedge | wedge minus robot |
| I | item | item minus robot | B minus item | B minus robot |
| I | no item | item minus robot | B minus item | item minus robot |

The goal is a straight line and does not follow the way round the walls, as in Deliver. The core
builds `decoder_target` from vec_a, vec_b, the held flag, and the share of `progress(env)` (FD3).

## 8. Script chain (FD8)

`subgoal(env)` gives one CARRY in each stage:

| Stage | Kind | Crate | Point | Settled [wedge, item] | Speed |
|---|---|---|---|---|---|
| W | CARRY | 0 (wedge) | correct pad | [false, false] | 1 |
| I | CARRY | 1 (item) | B | [wedge on correct pad, item in B] | 1 |

- The chain uses no GO, WAIT, or TAKE.
- The task keeps no memory. The jam counters are in the shared script.
- The present release distances are 0.15 m (grip) and 0.25 m (tow). Both are inside the pad radius
  of 0.35 m.
- The script never puts a crate on the wrong pad. So it never enters the wrong room.

The routing graph holds the static walls only and treats each gate as a door (FD4). This is safe
for this stage order:

- Stage W. The wedge, the correct pad, and the robot are in H. A robot that is in a store room
  while the correct gate is closed has ended as trapped. So no way of stage W passes a gate.
- Stage I with the item not in H. The only way from H into S_k is G_k, because W4 separates the
  store rooms. In stage I, G_k is open, or the robot holds the item. A robot that holds the item
  in the store room with the gate closed is trapped and the scene has ended. In the gate box the
  gate cannot close.
- Stage I with the item in H. The ways stay in H.

What the script does when the gate closes while the robot is on its way:

- At the next step, the stage changes from I to W. The subgoal changes to CARRY of the wedge to
  the correct pad. The robot turns back, puts the wedge on the pad again, and then goes on.
- When the robot is in the gate box, the gate cannot close.
- When the robot is in the store room, the scene has already ended as failed.
- When the item is in H, the stage stays I and the robot goes on to B.

Known limits (estimates, rare):

- A wedge that stops in a gate box holds the gate open with the pad off. The stage is I and the
  robot passes beside the wedge. When the wedge leaves the box, the gate closes.
- `reach` can hold the item across a wall from H after a knock of the wedge. The group cannot
  move. The jam rule releases the item, and the stage changes to W.

## 9. Failure kinds of a learner (expected, not measured)

The penalty reads the predicted place of the robot for the next 0.5 s.

| Kind | Can the penalty act on it? |
|---|---|
| F1: it knocks the wedge off the pad, and the gate closes | Yes: a predicted place near the wedge |
| F2: it drops the wedge short of the pad, then drives at the closed gate | Partly: do not go near a closed gate |
| F3: it uses the wrong pad, or goes into the wrong room | Yes. Columns 5:9 name the correct pad only while the robot holds the wedge (section 15.6). In the other steps the learner reads the room from the place of the item |
| F4: the load snags on a post, or the tow link breaks | Yes: a predicted place near a post |
| F5: it pushes the item into a corner or against a wall | Partly |
| F6: it is trapped (failed end) | Yes: a predicted place in the gate box while it holds the wedge |
| F7: it releases the item short of B, or in the gate | No: this is the latch, not the motion |
| F8: it loops, or the horizon ends the scene | Weak |

## 10. Risks and constants

Toward 1:

- Fetch has 2 carries only, a full observation, and a shorter chain than Deliver in the layout
  `door`. Deliver ended at 0.95 to 0.99. This is the main risk.
- Harder values: gate 1.6 m, horizon 160, a "tidy" rule (the wedge must leave the pad at the
  end), a decoy crate in the other store room.

Toward 0:

- Two steps give no reward before the reward at the end. The prior data and the observed gate
  columns make this risk smaller.
- Easier values: a gate that stays open after it opens, a pad radius of 0.6 m, one store room,
  horizon 300, gate 2.4 m.

The defaults are gate 1.8 m, horizon 200, and 1 pillar (corrected from 2 by the build, section 15). Each change of a value is a commit, not a
run option (FD7).

## 11. Events for a written label test (flags for each step)

The task calculates:

- `pad_on[2]`, `gate_opened[2]`, `gate_closed_now[2]`.
- `gate_held[2]`: want_closed is true and `gate_closed` is false.
- `wedge_left_pad`, with its cause `wedge_contact` (the body or the held crate touched it).
- `grip_taken` and `released`, with the crate index and its place.
- `robot_room` and `item_room_now`: H, S0, S1, or a gate.
- `wrong_room_entered`, `item_moved_unheld`, `trapped`, `timeout`.

These need the core, because they happen inside the physics:

- `link_broken`.
- `post_contact`: a wall or a gate box moved the robot group out.

## 12. Picture (FD9)

| Thing | Draw |
|---|---|
| Walls | Grey boxes |
| Gates | The colour of the gate (G0 and G1 differ). A filled box when closed, an outline when open |
| Pads | Rings in the colour of their gate. Filled when on |
| Wedge | A disc in its own colour |
| Item | A disc in a second colour |
| B | A ring in the colour of the item |
| Pillars | Discs in the grey of the static parts (the colour `static`, as the walls and the other tasks) |
| Robot | As the core draws it |

A record holds `gate_closed` and the task tensors. The picture calculates `pad_on` from them.

## 13. Tests (acceptance criteria)

`tests/test_task_fetch.py`, on the CPU, each test under 60 s.

1. Contract: local has 24 + 2M columns. `info` holds `failed`, and the task tensors are in
   `extra_state`.
2. A closed gate stops body discs and crates as a wall does: the overlap is 0.07 m or less in
   2,000 random steps in 64 scenes for each body. An open gate lets them pass.
3. A crate on a pad opens its gate in the same step. The robot centre on a pad does not open it.
4. A gate never closes while a disc or a tow link overlaps its box. It closes in the first step
   in which its box is free.
5. A tow link cannot span a closed gate.
6. `reach` grips the item across a closed gate when a test puts the item there. It cannot pull
   the item through. The gate closes under the arm.
7. Trapped from a reset: the route of section 4 for `omni` on the seeds 1, 2, and 3. The scene
   terminates with reward 0, `info["failed"]` true, and `info["success"]` false. A failure wins
   over a success in the same step. The script gives 0 trapped scenes in 256 scenes.
8. Layout: in 4,096 resets each point keeps its gaps. The share of each item room is
   0.5 +- 0.03. The share of fixed layouts is below 0.01. No reset raises. The fixed layout of
   section 2 keeps each gap.
9. Restore: the state is equal bit for bit after a snapshot, 50 steps, a restore, and the same
   actions. This holds across a gate close and across a reset.
10. The observation and the decoder target equal the tables of section 7, in both stages, with
    and without a held crate.
11. Script floor: 0.9 or more for each body, on 256 scenes, with no noise and horizon 200.
12. Learner: 5 updates run on the CPU for each body.
13. Deliver: the layouts `open` and `door` give the same states as before, bit for bit.
14. Each event flag of section 11 is true in an aimed case, and stays false in a near case.
15. A picture from a record frame equals the picture from the live state, pixel for pixel.

## 14. Open questions for the user

1. The world is fully observed, and the belief of the learner keeps no memory. Is "find" as "pick
   the correct one of two rooms" enough? Columns 5:9 name the correct pad while the robot holds the wedge. A hidden item needs
   memory and changes the claim. (Not answered.)
2. Is a wedge on a pad the right door mechanism? The task Route already uses timers. (FD4 gives
   the gate, not the pad rule. Not answered.)
3. Can "trapped" end a scene as failed? (Answered by FD1: yes.)
4. Must success also close the door again? (Not answered.)
5. Must the other store room hold a decoy crate? (Not answered.)
6. Is an edge gap of 1.0 m acceptable for a new task? (FD7 makes it a constant of the task, so
   the scenes of Deliver do not change. The value itself is not answered.)
7. Must one body (`reach` or `car`) train one time before the full grid? Only a training can show
   whether the result is between 0.80 and 0.98. (Not answered.)

## 15. State of the build (2026-12-13)

Files: `qwm/workshop_tasks/fetch.py` and `tests/test_task_fetch.py`. The build changed no core file.
The build corrected these places of this file: the status line, the pillar count (sections 2, 3,
7, and 10), the chain column of section 5, and the trapped example of section 4. The fixes of the
review corrected sections 2, 4, 9, 12, 13, and 14, and added section 15.6.

### 15.1 Option line

`QWM_WS_OPTS="task=fetch,layout=fetch,arena_half=5.0,edge_margin=1.0,horizon=200,num_pillars=1"`

- The task refuses an arena half size other than 5.0 m and an edge margin other than 1.0 m. The
  wall map and the regions are drawn for these values. So a run cannot get the core defaults (4.5
  and 1.8) by mistake.
- The task accepts `num_pillars` from 0 to 2 and a horizon of 1 or more.
- The gaps read the core fields `wall_gap` (0.8), `min_gap` (1.1), and `pillar_gap` (1.6). Their
  defaults are the values of section 2.

### 15.2 Measured scripted success

Method: 256 scenes, seed 1, horizon 200, the option line above, on the CPU. Steps is the mean
count of steps of a solved scene. Wedge off is the share of scenes in which the wedge left the
correct pad one time or more in the first scene. Each value is "success / steps / wedge off".

| Body | 1 pillar, no noise | 1 pillar, noise 0.2 | 2 pillars, no noise | 2 pillars, noise 0.2 |
|---|---|---|---|---|
| `omni` | 1.000 / 78.7 / 0.012 | 1.000 / 86.6 / 0.012 | 0.980 / 80.9 / 0.000 | 0.984 / 88.9 / 0.004 |
| `diff` | 0.988 / 85.3 / 0.004 | 0.988 / 94.6 / 0.008 | 0.941 / 87.1 / 0.016 | 0.949 / 96.8 / 0.047 |
| `car` | 1.000 / 80.5 / 0.055 | 1.000 / 90.6 / 0.059 | 1.000 / 81.5 / 0.062 | 1.000 / 92.4 / 0.086 |
| `reach` | 0.980 / 104.3 / 0.016 | 0.969 / 114.9 / 0.031 | 0.910 / 108.8 / 0.031 | 0.898 / 117.7 / 0.043 |
| `fork` | 1.000 / 106.8 / 0.020 | 1.000 / 118.2 / 0.016 | 0.996 / 110.6 / 0.023 | 0.984 / 121.6 / 0.043 |

The script gave 0 trapped scenes in each cell. With 2 pillars and no noise, `reach` gave 0.910,
0.910, 0.914, and 0.895 on the seeds 1 to 4.

### 15.3 Changes against the design

1. Pillars: 1, not 2. The failed scenes of `reach` with 2 pillars show the cause. In each one, the
   wedge or the item was near a pillar or against the arena edge, and the robot was in a jam. A
   pillar keeps 1.6 m from the walls, so both pillars stand in the strip x < -1.9 m, where the pads
   are too. The arm of `reach` (1.2 m) cannot turn a crate there. With 0 pillars `reach` gave 1.000.
   With 2 pillars it stays at the floor (above). Section 10 names the pillar count as a default.
   The option `num_pillars=2` gives the design value again.
2. A pad keeps 2.2 m from the wall W2 too. The sampler applies one gap to the walls and the gates.
3. The order of the points: P0, P1, the pillars, the wedge, B, the item. The most crowded points
   come first, so that a first try finds a place more often.
4. The item. A region is one box for each point, not for each scene. So the item lands in S0, and
   reset mirrors it into S1 when `item_room` is 1. Reset draws `item_room` from the generator of
   the world after the core draws.
5. The script. The pad turns on (0.35 m) before the script lets go of the wedge (0.15 m). With the
   subgoal of section 8, the script then steers to the item with the wedge in its grip. So in stage
   I, a robot that holds the wedge gets CARRY of the wedge to the correct pad. The target of section
   7 does not change.

### 15.4 Work-rounds and needs of the core

1. Pillars in H. The core places the pillars in the whole arena. So the task places its pillars as
   task points in H, and reset writes them over the pillars of the core. When a discarded pillar of
   the core finds no place, the core samples the whole scene again. Measured in 4,096 resets: 1.7%
   of the scenes with 1 pillar, 8.6% with 2. No scene gets a fixed layout. Need: rows of
   `regions` for the pillars, or a flag that the task places them.
2. Colours. `COLOURS` has one gate colour. G1 and P1 use the colour `mover`, because Fetch has no
   mover. Need: two checked gate colours.
3. Events. `Fetch.events(env, before, ended, failed, truncated)` gives the flags of section 11. It
   compares `env.state()` before the step with the state after it. In a row that ended, the world
   already holds the next scene, so the flags that compare two states are false there. Need:
   `link_broken` and `post_contact` come from the physics of the core.

### 15.5 Tests

Each test of section 13 exists and passes. Differences from the text of section 13:

- Test 2 runs the script with noise 1.0 in place of uniform random actions, because random actions
  seldom reach a gate. It takes about 26 s for each body. The wrong gate is always closed, so a
  count of closed gates proves nothing. The test counts the row steps in which a disc is within
  0.05 m of a closed gate box: measured 237 (`omni`) to 4,610 (`fork`), floor 100. The pass
  through an open gate runs for each of the five bodies.
- Test 4 also runs uniform random actions near G0 for `omni` and `car` (64 scenes, 300 steps). Every
  6 steps the test puts the wedge on P0 or takes it off. At each step no gate closes on a part, and
  no gate with a free box stays open. The test asks for 50 or more closes and 50 or more held steps.
- Test 6 also turns `reach` on the spot and drives it on arcs while it holds the item across the
  closed gate. At each step the item stays in S0 and the gate stays closed.
- Test 10 also checks the core columns: 0:9, the time, the pillar columns, and the gate columns.
- Test 14 has a near case for each flag, in which the flag must stay false.
- Test 15 runs `RecordingEnv` of `jev/workshop/record_scenes.py` for `reach`, with G0 open in one
  row. The record holds each value that `draw` needs, so `draw` needs no computed value.
- Test 8: with walls the core never uses a fixed layout, and the test makes `fallback` raise. The
  test also bounds the share of scenes that the core sampled again below 0.03 (measured 0.017).
- Test 13 calls `tests/test_workshop_golden.py`. It takes about 53 s.

### 15.6 Known limits (found by the review, no code change)

1. A crate that rests against the end of W1 or W2 on the store room side, within the margin of a
   gate box, holds that gate open for the rest of the scene. Seen: the item at (0.548, 1.996), 0.25
   m from the box of G0. The rule "the gate closes when the wedge leaves the pad" does not hold then.
2. The reason for the default of 1 pillar. The review measured `reach` with 2 pillars: 0.910 on two
   seeds. About 0.7 of the failed scenes are a crate at or near a pillar or at the arena edge. The
   others are loops with the item held near W2, and an item against a wall. With 1 pillar `reach`
   gave 0.980 and 0.977.
3. Columns 5:9 (the goal) name the correct pad only while the robot holds the wedge (section 7). In
   the other steps the goal points to the wedge or to the item, and the learner reads the room from
   the place of the item.
