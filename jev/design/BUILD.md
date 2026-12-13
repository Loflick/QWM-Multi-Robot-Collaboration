# Build: specification of the fourth task of the workshop world

Status on 2026-12-13: built (section 15). No learner has trained on it.

Sources: `LABELS.md` section 8.4 ("Three parts into a frame in the order that keeps the next slot
free"), `WORKSHOP.md` sections 3, 4, 12, 14, and the frame decisions FD1 to FD10 of 2026-12-13.
Files (FD10): `qwm/workshop_tasks/build.py`, `tests/test_task_build.py`, this file.

Tags. "Measured" marks a value from a run on the CPU. "Estimate" marks a value with no run.
Each measured value comes from temporary scripts that are not kept. Those scripts used routines
that exist only in them: the line follow of the car, the reverse law of the car, the insert of
each body, and the stage rules. Section 8 holds these routines in full. The build must write
them again and measure them again.

## 1. Summary

The frame is a narrow channel with one mouth and a dead end. It holds three packed slots in a
line. Each part belongs to one slot, so the parts must go in from the deepest slot outward. A part
in the channel closes each deeper slot, because two parts cannot pass each other and a robot
cannot pass a part. This claim rests on the strict contact rule of the core (`Sizes.strict_contact`,
KIT.md section 5.9), which Build turns on. Without the rule a side wall squeezes a robot past a
part and a held part past a free part (section 15.4). The car cannot place a part by a drive past a
slot in any frame form, so it reverses the part in on its link.

## 2. Layout (wall map `frame`, in the task file, FD7)

Run options: `task=build,layout=frame,arena_half=5.0,horizon=400,num_pillars=2,edge_margin=1.3`.

Constants of the task (a frozen dataclass, FD7):

| Name | Value | Meaning |
|---|---|---|
| `inner_half` | 0.45 m | half of the inner width of the channel (width 0.9 m) |
| `wall_thick` | 0.6 m | thickness of each side wall |
| `mouth_x` | 2.0 m | x of the mouth. The channel runs from x = 2.0 to the arena edge x = 5.0 |
| `slots` | (4.65, 0), (4.05, 0), (3.45, 0) | S3 for part 0, S2 for part 1, S1 for part 2 |
| `apron` | box (-1.0, -1.6, 2.0, 1.6) | keep-out box in front of the mouth |
| `stage_grip` | (0.4, 0) | stage point of the centre of omni, diff, reach (measured) |
| `fork_far` | (-1.0, 0) | start of the straight line of the fork |
| `car_turn` | (2.6, side * 2.0) | approach point of the car, above or below the frame |
| `drop` | (-2.0, side * 2.8) | the point where an undo leaves a part |

- Walls: top (2.0, 0.45, 5.0, 1.05) and bottom (2.0, -1.05, 5.0, -0.45). The arena edge is the
  back wall.
- Keep-out boxes (no start point): the channel (2.0, -0.45, 5.0, 0.45) and the apron.
- A part is in a slot when its centre is within 0.35 m of the slot (the bay tolerance). The
  slots are 0.6 m apart (one part diameter). A part that a robot pushes home rests 0.05 m from
  its slot. The neck from the mouth to the edge of the S1 part is 1.15 m long.
- Starts: the robot, three parts, two pillars. The sampler does not sample bays. The edge margin
  is 1.3 (Deliver keeps 1.8). Each point keeps 0.8 m from the walls and the keep-out boxes and
  1.1 m from each other point. A pillar keeps 1.6 m (the core rules of `WORKSHOP.md` 12.4).
- Fallback layout: none (corrected by the build). With walls the core samples a failed scene
  again and never uses a fixed layout. The build gives the keep-out boxes as the doors of the
  layout, because the sampler avoids a door and the physics ignore it.

```
 5 +--------------------------------------------+
   |  start zone        ##################       |
1.6|      +---apron----+##################       |
   |      |  stage line >mouth  neck  S1  S2  S3 |
 0 |      |  (axis y=0) |  .      (o)  (o)  (o)  |<- x=5 back
   |      +------------+##################       |
-5 +--------------------------------------------+
     -5   -1.0         2.0      3.45 4.05 4.65  5
```

Why a frame that is open on two sides fails. A car that drives past a slot ends 0.85 m beyond it,
inside the channel, between two parts or in front of a deeper part. So a through-channel allows one
placement and no more. A side gap for a body only needs a width of 0.5 to 0.6 m and a turn of
90 degrees in the channel. The car cannot do that turn.

Why the width is 0.9 m. Two parts need 1.2 m to pass each other, and a part and the smallest body
need 1.0 m. So nothing passes a part in the channel. An omni beside its part is 1.0 m wide, so the
part must lead.

## 3. Tensors and kit parts

| Tensor | Shape | Meaning |
|---|---|---|
| `bays` | [E, 3, 2] | the constant slots. The reset writes them |
| `phase` | [E] long | the step of the script chain (section 8). Task tensor, saved (FD8) |
| `side` | [E] float | +1 or -1: the side of `car_turn` and `drop`. Task tensor, saved (FD8) |

- Kit parts: static wall boxes and bays only. No gate, pad, mover, timer, or absent crate.
- The stage is derived, not stored: the count of slots filled in order from S3 (0 to 3).
- `phase` and `side` change only in `script()` (section 8). A learner episode leaves them at 0.
  They do not change the physics, the observation, or the success.

## 4. Rules of a control step

- The physics are those of Deliver with the strict contact rule on (KIT.md section 5.9). Nothing
  fixes a part. The walls and the deeper parts hold it.
- The strict contact rule: a robot or a part that would end a physics step with a new overlap
  above 0.01 m with a part goes back to its pose at the start of the step. So two parts in the
  channel keep their x order, and a robot stays behind the first part in its way. The rule also
  stops a body up to one physics step (0.19 m) short of a contact.
- `rules(env)` returns no failure: each wrong state can be undone (FD1 gives no dead state).
- A wrong order (measured, 64 scenes, `diff` and `car`, width 0.9, mouth 2.0). Part 2 rests in S1,
  and the robot brings part 0 in:
  - Part 2 ends in S3 in 64 of 64 scenes, which is a wrong slot.
  - Part 0 is never in S3 (0 of 64).
  - No part passes another part (0).
  - These counts are from the time before the strict contact rule. With the rule, tests 2 and 3
    hold them (section 15.4).
- Undo: take the outer part out through the mouth. A grip body grips it and backs out. The car
  reverses until its hitch catches the part, then drives out. `reach` can also grip a part in the
  channel over a side wall and slide it along the channel. This does not break the order rule,
  because a part enters only through the mouth.
- Each part has one slot. If each part fitted each slot, the next part would push a placed part
  home, and each order would succeed.

## 5. Ends and budget

- `success(env)`: each part in its own slot and the robot holds none. Reward 1, terminated.
- Failed end: none (FD1, see section 4). The horizon of 400 steps truncates.
- `progress(env)`: the mean distance of a part to its slot, and the stage divided by 3.
- Measured leg (256 scenes; start x in [-3.5, 0.5], |y| in [1.5, 3.8], random heading, part held,
  no pillar, no other part in the way). Mean control steps to release at the slot:

| Body | Leg to S3 | Leg to S1 |
|---|---|---|
| car (mouth 1.6, slots 4.3 and 2.7) | 66 to 68 | 56 to 58 |
| reach | 59 | 47 |
| fork | 49 | 42 to 43 |
| diff | 44 | 36 |
| omni | 31 | 26 |

- Estimate for a full scene, 3 x (leg + fetch + exit): car 260, reach 260, fork 210, diff 170,
  omni 125 steps. The full script must measure these values.

## 6. Why each body can do it

- `car`: reverse with the part on the link, guided by the channel (law in section 8).
  - Measured, staged start (on the axis within 0.15 m, 0.15 rad, link 0.15 rad): 256 of 256
    reach S1 and S3.
  - Measured, rough start (x 0.1 to 0.5, y within 0.2, heading pi within 0.25, link within 0.3;
    gains k 1 to 4, ky 1 to 3): 0.934 to 0.965, with link breaks 0.023 to 0.031.
  - Measured: a release and a push with the rear of the car gives 0.000 to 0.188. Do not use it.
- `fork`: it follows the axis toward +x for 3 m before the mouth. Measured: with a grip offset of
  up to 0.15 m to the side, 256 of 256 for S1 and for S3.
- `reach`: its base is at the slot minus 1.2, inside the channel (3.45 for S3). The arm passes
  above the walls, but the part does not. Measured: 256 of 256.
- `diff`: it turns on the spot at the stage point. Measured: 256 of 256.
- `omni`: with its part it is 1.0 m wide, which is more than 0.9. So the part must lead, with the
  offset within about 35 degrees of +x (estimate). It grips from the -x side. Measured, offset
  0.55 m ahead and up to 0.15 m to the side: 256 of 256.

## 7. Observation and target (FD3)

Task columns, T = 18:

| Columns | Content |
|---|---|
| 0:15 | for each part i: part minus robot (2), slot of part i minus part (2), 1 when it is in its slot |
| 15:18 | one-hot of the held part |

The core adds columns 0:9, the time, and the pillars. Positions are divided by the arena half size.

Definitions:
- The next part: the part of the deepest slot that does not hold its own part.
- A blocker: a part with x > `mouth_x` and |y| < 0.45 that is not in its own slot, or that is in
  its own slot while a deeper slot is empty.

`target(env)`:
- If the robot holds a part: the target part is the held part. Its goal is its slot if it is the
  next part, else `drop`.
- If the robot holds nothing and a blocker exists: the target part is the outermost blocker, and
  its goal is `drop`.
- Else: the target part is the next part, and its goal is its slot.
- vec_a = target part minus robot. vec_b = goal minus target part. goal = the goal when the robot
  holds the target part, else the target part.
- The share is the stage divided by 3.

`extra_state(env)`: stage [E], next part [E], blocker [E] (-1 for none), in own slot [E, 3],
holder of each slot [E, 3] (-1 for none).

## 8. Script chain (FD8 with the kind CUSTOM)

Subgoal kinds: TAKE, GO, and CARRY from the shared script. CUSTOM calls
`script(env, tools) -> [E, 3]` of the task, with `tools` = route round the walls, steering of a
heading body, and detour.

In each call, `subgoal()` first moves `phase` by the rules below, one step of the chain at most.
While phase is 0, it sets `side` = sign of the robot y (+1 at 0). A reset sets `phase` and `side`
to 0. (Corrected by the build: the shared script calls `script()` only for a CUSTOM row, so the
phase cannot move there.)

Notation:
- theta is the heading. wrap(a) = atan2(sin a, cos a).
- hp is the hold point: robot + rotate(hold offset, theta).
- h is the hitch: robot - 0.25 * heading vector.
- link = angle of (part - h). phi = wrap(link - theta - pi).
- Release when the part x is at least its slot x - 0.1 and the part is in the channel. (Corrected
  by the build: a part that starts beside the frame can be past its slot x.)

### 8.1 omni

| Phase | Kind | Rule |
|---|---|---|
| 0 | GO | point = next part - (0.55, 0) |
| 1 | TAKE | the next part. It ends when the part is held |
| 2 | CUSTOM | route of the robot to `stage_grip` round walls and pillars |
| 3 | CUSTOM | velocity = unit(1.0, -2.0 * part y) * min(1, length / 0.3). Latch on until release |
| 4 | CUSTOM | release. Move -x to x < 1.4, then phase 0 |

### 8.2 diff and reach

| Phase | Kind | Rule |
|---|---|---|
| 0 | TAKE | the next part |
| 1 | CUSTOM | route to `stage_grip` with the shared steering `tools.goto` (corrected by the build) |
| 2 | CUSTOM | turn: a1 = clip(2.5 * wrap(-theta)), a0 = 0, until abs(theta) < 0.08 |
| 3 | CUSTOM | insert: err = clip(-1.5 * hp y, -0.3, 0.3) - theta; a0 = 0.7; a1 = clip(2.5 * err) |
| 4 | CUSTOM | release. Reverse straight to x < mouth_x - reach - 0.5 (not measured), then phase 0 |

The test went to the stage point straight. The build uses the route.

### 8.3 fork

| Phase | Kind | Rule |
|---|---|---|
| 0 | TAKE | the next part |
| 1 | CUSTOM | the far branch of the list below. Phase 3 when the far rule is false |
| 3 | CUSTOM | the carrot branch of the list below, until release (added by the build) |
| 2 | CUSTOM | release. Reverse straight to x < mouth_x - 1.2, then phase 0 |

Phase 1 and 3 rules (the build latches the carrot branch in phase 3: without the latch the carrot
law lifts abs(y) above 0.5, the far branch turns the fork back, and the fork loops, measured
about 36 steps for each loop):
- With x > mouth_x - 2.6 and abs(y) >= 0.5: go to `fork_far` (shared steering `tools.fork`).
- Else: carrot = (max(x, mouth_x - 3.2) + 1.6, 0).
- Steer hp to the target: a1 = clip(2 * heading error of hp), a0 = 0.8.
- Release at the slot.

### 8.4 car

| Phase | Kind | Rule |
|---|---|---|
| 0 | TAKE | the next part (the shared tow routine reverses onto it) |
| 1 | CUSTOM | drive forward to `car_turn` (route), a1 = clip(2 * heading error). Phase 2 within 0.7 m |
| 2 | CUSTOM | follow the axis: carrot = (min(x, mouth_x - 0.4) - 1.0, 0), a0 = 1, a1 = clip(2 * err) |
| 3 | CUSTOM | reverse law (below) until release |
| 4 | CUSTOM | release. Drive forward along -x to x < mouth_x - 1.0 (not measured), then phase 0 |

- Staged (phase 2 to 3): abs(y) < 0.15, abs(wrap(theta - pi)) < 0.15, abs(phi) < 0.15, and
  x < mouth_x - 1.2. A limit of mouth_x - 2.0 also gave 256 of 256 (measured), and so did a
  look-ahead of 1.6 in place of 1.0.
- Reverse law: psi_d = clip(-1.0 * part y, -0.4, 0.4);
  a1 = clip(-4 * (phi + wrap(link - psi_d)), -1, 1); a0 = -0.6; latch on.
- At release: a0 = 0 and latch off.

### 8.5 Undo, each body

Phase 5 begins when a blocker exists.

| Step | Kind | Rule |
|---|---|---|
| 5 | GO | stage point (fork: `fork_far`; car: `car_turn`, then phase 9: the axis law of phase 2 with no part) |
| 6 | CUSTOM | in along the axis to the blocker and latch (car: reverse until the hitch catches) |
| 7 | CUSTOM | out along the axis with the latch on until the part x < 1.0 |
| 8 | CARRY | the blocker to `drop`, then phase 0 |

The undo is measured in section 15.

The jam rule of the shared script stays on in GO and CARRY. It is off in CUSTOM (`KIT.md`
section 16): a routine of this file that needs it calls it through `tools`.

## 9. Expected failures of a learner (can a penalty on the next 0.5 s act?)

1. The robot takes a wrong part in first. Yes: a penalty on motion toward the mouth with a part
   that is not the next part.
2. The robot releases a part short in the neck. Partly: a penalty on backing out while the part
   is not in its slot.
3. A jam at a mouth post. Yes: a penalty on the offset from the axis or the heading error in the
   last 1.5 m before the mouth.
4. The car jackknifes or breaks the link while it reverses. Yes: a penalty on reverse speed when
   abs(phi) > 0.4.
5. The omni grips from the side and cannot enter. Yes: a penalty on the side of approach before
   the latch.
6. The robot knocks a placed part out. Yes.
7. The robot brings parts while a blocker is in the channel. Yes.
8. A part is dropped in the apron. Weak.
9. Timeout. No.

## 10. Risks and options

- Risk of a result near 0: the car must learn a skill that Deliver does not have, which is to
  reverse a towed part. Options that make it easier:
  - inner width 1.1 (still below 1.2, so two parts cannot pass);
  - mouth at x = 2.6 (a shorter reverse);
  - horizon 500.
- Risk of a result near 1: omni and diff can end near 0.99. Options that make it harder:
  - assign the parts to the slots at random for each scene (default: fixed);
  - use the target rule "nearest part" (default: next part);
  - pillar gap 1.2;
  - a gate (FD4) that chooses between two frames for each scene.

## 11. Events for written label tests (flags for each step)

- a part entered the channel; it entered out of order
- released short (in the channel, more than 0.35 m from its slot)
- a wrong part in a slot [3]; blocked
- contact with a frame wall, or near a mouth post (the overlap before the settle step)
- link break while a2 > 0; link angle; reversing
- knocked [N]; pushed deeper [N]
- grip angle at the latch; stall; drop in the apron; stage

## 12. Draw list (FD9)

- Walls as boxes. The slots as rings, in the colour of their part.
- The parts as discs, each in its own colour.
- The stage as three small boxes beside the frame, filled up to the stage. `draw()` computes the
  stage from the parts, because a record keeps no derived value.
- `phase` and `side` are script memory and are not drawn.

## 13. Tests (`tests/test_task_build.py`)

1. The walls are as listed. An inner width of 1.2 or more, or below 0.7, raises `ValueError`.
2. Wrong order: with part 2 in S1, part 0 does not reach S3 and part 2 ends in a wrong slot, for
   each body.
3. The order of the parts (section 15.4): (a) a robot does not pass a free part, each body;
   (b) a held part does not pass a free part, diff; (c) two parts do not share S3, omni and diff.
   Each aimed case also shows the fault with the rule off. (d) In 64 scenes of 600 steps of strong
   persistent random actions, each body: no two parts in the channel change their x order, the
   largest overlap of two parts is 0.011 m or less, and no scene ends as a success with a pair
   that is in the channel in the wrong order.
4. `reach` grips a part over a wall, and the part stays inside the channel.
5. Car reverse from a staged start: 0.95 or more of 256.
6. Success when each part is in its slot. No success with a wrong part in a slot.
7. Restore: bit for bit, with `phase` and `side`, also across a reset.
8. In 4,096 resets: no start point in a keep-out box, and the gaps hold. With walls the core
   samples a failed scene again and uses no fixed layout. The share of scenes that needed a second
   round is below 0.06 (measured: 139 of 4,096, 0.034).
9. Script: 0.9 or more for each body (256 scenes, seed 1, no noise), and the 95th percentile of
   the steps is at most the horizon divided by 1.5.
10. Undo scenes: 0.8 or more for each body.
11. Each task column and each part of `target()`, with a blocker and with a wrong part held.
12. Five learner updates run on the CPU.

## 14. Open questions for the user

1. Do columns 5:9 give the correct order (the next part), or the nearest part? FD3 sets that the
   goal of `target()` fills them. The rule of the goal stays open.
2. Is the slot of each part fixed, or random for each scene?
3. Is a horizon of 400 acceptable? Deliver uses 300.
4. Do you accept that the car reverses its part into the frame, a skill that Deliver does not
   need? If the car ends near 0, see the options in section 10.
5. Can a wrong order be undone (the default), or does it end the scene as failed? FD1 allows a
   failed end only for a state with no way to success, so with the default there is none.
6. Is an edge margin of 1.3 for Build only acceptable?

## 15. State of the build (2026-12-13)

Files: `qwm/workshop_tasks/build.py`, `tests/test_task_build.py`. No core file changed.

### 15.1 Measured script (256 scenes, seed 1, run options of section 2)

This table is from the time before the strict contact rule. Section 15.4 has the table with the rule.

| Body | Success, no noise | Mean steps | p95 steps | Success, noise 0.2 | Mean steps | p95 steps |
|---|---|---|---|---|---|---|
| omni | 0.996 | 149 | 165 | 1.000 | 165 | 184 |
| diff | 1.000 | 186 | 200 | 1.000 | 199 | 217 |
| car | 1.000 | 236 | 259 | 1.000 | 254 | 281 |
| reach | 0.980 | 222 | 243 | 0.984 | 240 | 263 |
| fork | 0.996 | 208 | 232 | 0.992 | 223 | 249 |

- The floor of test 9 is 0.9 and p95 at most 400 / 1.5 = 267. Each body passes. The car p95 is
  the nearest to the bound (259).
- The estimates of section 5 were omni 125, diff 170, reach 260, fork 210, car 260 steps.
- Car reverse from a staged start (test 5, 256 starts, 120 steps): 1.000 into S3 and 1.000 into
  S1.
- Undo (test 10, 128 scenes, half with part 2 in S1 and half with part 1 in S3): omni 0.945,
  diff 0.992, reach 0.992, fork 0.945, car 0.945. The floor is 0.8.
- The failed scenes with no noise end at the horizon in a fetch or an insert phase (reach: 5 of
  256 in phase 1, the route to the stage point). No failed end exists.
- The sampler: 3.9 % of 4,096 first draws find no place. A pillar has the least room: 30 % of the
  sample box is free for a pillar and 55 % for another point. The core then samples the scene
  again. No scene uses a fixed layout.

### 15.2 Corrections against sections 2 to 8

- Section 2: the keep-out boxes are the doors of the layout `frame`. There is no fallback layout.
- Section 8: the phase moves in `subgoal()`, not in `script()`. `side` follows the robot y while
  phase is 0, so it is the side where the robot took its part.
- Section 8: a release needs the part in the channel. Without this rule the fork solved 0.859 of
  64 scenes: it let go of a part at once when that part started beside the frame past its slot x.
- Section 8.2: phase 1 uses `tools.goto`, which slows near the stage point. A rule of forward 1
  circles the point.
- Section 8.3: the fork has phase 3, the latched carrot branch. With the rule as written, the fork
  scored 0.996 with mean 250 and p95 310 steps, over the bound. With the latch: mean 208, p95 232.
- Section 8.5: the undo of each body, as built:
  - omni: GO to `stage_grip`, in along the axis at 0.6 with y to 0 and the latch on, out along -x.
  - diff and reach: GO to `stage_grip`, turn on the spot to heading 0, then the insert law at 0.7
    (0.35 within 0.8 m of the blocker) with the latch on. Out: reverse straight.
  - fork: GO to `fork_far`, then the carrot law (0.35 within 0.8 m of the blocker). Out: reverse.
  - car: GO to `car_turn`, phase 9 (the axis law with no part) to the staged pose, then reverse
    with the motion heading to clip(-1.0 * y, -0.4, 0.4) and the latch on. Out: forward along -x.
  - Phase 7 ends when the part x < 1.0. Phase 8 (CARRY to `drop`) ends when the robot lets go.
  - Phase 0 with a wrong part held goes to phase 8.
- Section 7: the drop of `target()` is always on the side +1. `target()` must not read `side`,
  because a learner episode leaves `side` at 0 (KIT.md section 16.1). Since the review of
  section 15.4 the script also carries to the drop on the side +1.
- Section 12: the stage boxes are 0.4 m by 0.3 m, 0.15 m above the top wall, one over each slot.

### 15.3 Findings

- Two parts pressed against the arena edge can stand at the same x, side by side, with centres
  0.3 m apart (random actions of the car, test 3). The bound of the arena and the side walls act
  after the spread of the parts. The old test 3 found no swap, but it compared only one step with
  the next. The review of section 15.4 showed that the claim was false, and the strict contact
  rule now holds it.
- Test 4: `reach` holds a part over a side wall, and the part stays in the channel in 100 random
  steps.

### 15.4 Review of 2026-12-13 and the strict contact rule

What the review found:

1. The claim of section 1 was false with the contact of the core. A robot that holds its y at
   -0.2 to -0.25 passes a free part at (3.4, 0): omni ends 1.26 m ahead of it, car 1.06 m, fork
   0.93 m, reach 0.49 m. A held part passes a free part: diff swings part 1 past free part 2 in 6
   steps, and after the release the scene is a success in the wrong order. Two parts lie side by
   side at the back wall, at (4.70, +0.15) and (4.70, -0.15), and both lie in S3.
2. Test 3 compared only one step with the next, with a threshold of 0.05 m. It did not check a
   robot that passes a part.
3. In undo scenes the script carried a wrong part to the drop on the side `side`, but `target()`
   shows the drop on the side +1. In diff 1,312 of 2,496 carry steps, and in car 2,482 of 4,644,
   went against the target.
4. Test 8 allowed 0.10 resampled scenes, and section 13 said "fallback below 1%". Measured: 139
   of 4,096 (0.034).
5. The failed scripted scenes with no noise: omni 1 (its approach point is 0.57 m from a pillar
   centre and the GO stalls), reach 5 (the part starts beside the frame, phase 1 does not count
   the 1.2 m arm, and the part is pinned on the outer face of a side wall), fork 1 (it latches
   phase 3 at once from y = 3.5 between two pillars and jams at the arena edge).

What changed:

- `sizes()` turns on `strict_contact`. `Build(strict=False)` exists only for the tests.
- The drop of an undo is always on the side +1, in the script and in `target()`. A new test 10 checks
  in each carry step that the point of the script equals the goal of `target()`.
- Test 8 holds the share of resampled scenes below 0.06. Section 13 says what the test holds.
- `draw()` computes the stage from the parts. "stage" is not in `DRAW_KEYS`, because a record
  keeps no derived value. A new test checks that a picture from a record equals the picture from
  the live state.
- The strict rule broke the car (success 0.203 with no other change). Each change, with its cause:
  - Phase 2: a turn above 90 degrees goes away from the frame. The short way swung the car onto
    the outer face of a side wall with the part beside it, and neither could then move.
  - `JACKKNIFE` = 1.2 rad: in phases 1 and 2 a forward turn that raises the link angle above it
    drives straight. Past about 1.98 rad the part touches the car. Near the mouth (x above
    mouth_x - 1.0 and |y| below 1.5) the car keeps its turn, so that it does not enter the channel.
  - `_staged()`: the link angle limit is 0.3 rad (was 0.15). With a pillar on the axis, the car
    reached the arena edge before its link was straight.
  - `REVERSE` = 0.8 in phase 3 (was 0.6). With 0.6 the p95 was 280 steps, above 267.
  - `FOLD_BACK` = 0.8 rad: phase 3 goes back to phase 2 when the link angle is above it and the
    car is in front of the mouth. With noise 0.2 and without this rule, 65 of 256 scenes failed
    in phase 3.
  - The release of the car: a towed part pushes no free part, so strict contact stops it up to
    0.19 m short of the part in the deeper slot. The car also releases a part that is in its slot
    and within 0.8 m (`STEP_SHORT` + two radii) of that deeper part. Without this rule the car held
    its part in phase 3 to the horizon. For the grip bodies the rule lowered reach to 0.445, so it
    applies to the car only.

Measured script with the rule on (256 scenes, seed 1, run options of section 2). The old values
of section 15.1, without the rule, are in brackets.

| Body | Success, no noise | Mean | p95 | Success, noise 0.2 | Mean | p95 | Undo (test 10) |
|---|---|---|---|---|---|---|---|
| omni | 0.996 (0.996) | 149 (149) | 165 (165) | 1.000 (1.000) | 165 (165) | 184 (184) | 0.961 (0.945) |
| diff | 1.000 (1.000) | 186 (186) | 200 (200) | 1.000 (1.000) | 199 (199) | 217 (217) | 0.992 (0.992) |
| car | 0.926 (1.000) | 231 (236) | 258 (259) | 0.922 (1.000) | 265 (254) | 303 (281) | 0.914 (0.945) |
| reach | 0.980 (0.980) | 222 (222) | 243 (243) | 0.984 (0.984) | 240 (240) | 263 (263) | 0.984 (0.992) |
| fork | 0.996 (0.996) | 208 (208) | 232 (232) | 0.992 (0.992) | 223 (223) | 249 (249) | 0.945 (0.945) |

- Each body passes the floors: success 0.9, p95 at most 267 with no noise, undo 0.8. The car is
  the nearest to each bound.
- The random check of test 3d: with the rule on, 0 swaps and a largest overlap of 0.0100 m for
  each body. With the rule off, 684 (reach) to 21,296 (omni) swaps and overlaps of 0.3 to 0.6 m.
- Open: the car fails 19 of 256 scenes with no noise. In phase 1 it stops at the end face of a
  side wall (x = 1.75, |y| about 0.7) with its part beside it on the outer side. It cannot turn
  and cannot drive on. A phase 1 route with more room round the wall corner, or a short reverse,
  can repair it.
- Open: the three causes of finding 5 (omni, reach, fork) are not repaired.

### 15.5 Second review of the strict contact rule

What changed (KIT.md section 5.9 has the core rules):

- Crate contact runs 16 rounds in each physics step under strict contact. With one round, a robot
  could not push a train of 3 touching parts in 3 of the 6 label orders, and the correct order of
  Build was among them. Now the front part gains the same distance in each order.
- A pair breaks the rule when its overlap is above 0.01 m. The old rule also allowed the overlap at
  the start of the step, and with a start overlap of 0.3 m one part passed another. set_crates_on
  now refuses a crate that would overlap the robot or a present crate. Build does not call it.
- The car stall. In phase 1 the car stopped at the end face of a side wall or in the mouth, with
  the towed part against the car body, and strict contact sent each step back. Now a car that has
  not moved for 3 calls in phase 1 reverses straight for 4 steps (`STALL_STEPS`, `UNSTALL_STEPS`).
  The task tensors `last_pose` and `stall` hold this memory. They are saved and reset with the
  scene. They change no physics, observation, or success.

Measured car (256 scenes, run options of section 2): seed 1, success 0.996, mean 232, p95 260 with
no noise, and 0.996, 266, 303 with noise 0.2. Seed 21, success 1.000, mean 229, p95 257 with no
noise, and 1.000, 262, 300 with noise 0.2. The other bodies on seed 1 keep the values of the table
of section 15.4.

Known limit: strict contact can send a constant action back at each step. So a robot that pushes
a held part into a wall face or a corner with one fixed action does not move. The scripts of reach
and fork did this in 1 and 2 of 256 scenes on seed 21, for more than 300 steps. A policy must
change its action to leave such a pose. The core does not repair it.

Where the change is: commit `af6ae28`. That commit has the title "Jev probe: first results with
the real service", because the files of this fix were staged when the Jev result was committed.
The title does not name the fix; this paragraph does. Check after the commit, on the CPU: the
golden test, the kit tests, and the Build tests pass (140 tests). The Deliver world is unchanged
bit for bit, so the Deliver, Route, Cook, and Fetch runs do not depend on this commit.
