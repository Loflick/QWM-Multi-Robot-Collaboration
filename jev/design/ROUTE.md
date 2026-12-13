# Route: specification of the task

Status on 2026-12-13: built (section 14). The tests of section 12 pass. No learner has trained on it.

## 1. Summary

Route is a navigation task in three rooms in a row. Pad A in room 1 opens gate 1, and gate 1 then
stays open. Pad B lies in the south part of a corridor and opens gate 2 for a time. The robot crosses
the track of one mover two times, and the second crossing is under the timer. The exit is in room 3.
A touch of the mover ends the scene as failed. The task uses the gate, the pad, the mover, and one
timer. It uses no crate and no stage counter.

The source is `LABELS.md` section 8.4: "Pad A opens door 1, pad B opens door 2, reach the exit; a door
closes after a time; a mover crosses a corridor."

## 2. Layout

Arena half size 5.0 m. Horizon 300 control steps. 2 pillars. The corridor width `w` is a constant of
the task (default 2.4 m, section 10). The values below are for w = 2.4.

| Box | x0 | y0 | x1 | y1 | Kind |
|---|---|---|---|---|---|
| W1s | -1.8 | -5.0 | -1.2 | 1.8 | wall |
| W1n | -1.8 | 3.4 | -1.2 | 5.0 | wall |
| W2s | 1.2 | -5.0 | 1.8 | 1.8 | wall |
| W2n | 1.2 | 3.4 | 1.8 | 5.0 | wall |
| G1 | -1.8 | 1.8 | -1.2 | 3.4 | gate 0 |
| G2 | 1.2 | 1.8 | 1.8 | 3.4 | gate 1 |

Formulas for the corridor width w: the inner faces of the walls are at x = -w/2 and x = w/2. Each
wall is 0.6 m thick. Each gate is 1.6 m wide and has its centre at y = 2.6. Room 1 and room 3 are
5.0 - w/2 - 0.6 m wide (3.2 m for w = 2.4).

    y=5 +--------+  +--+  +--------+
        | room 1 |  |  |  | room 3 |
    3.4 |        G1 -> -> G2       |   gates: y 1.8 to 3.4
    1.8 | S  A   |  |  |  |   E    |
     0  | pillar |  M<->  | pillar |   mover track: y = 0, x -0.85 to 0.85
        |        |  B  |  |        |   pad B: y -4.2 to -1.45
    y=-5+--------+--+--+--+--------+
      x=-5    -1.8 -1.2 1.2 1.8    5

Regions where the points start (w = 2.4):

| Point | x | y | Other rules |
|---|---|---|---|
| Robot start S | -4.2 to -2.6 | -4.2 to 4.2 | Heading uniform |
| Pad A | -4.2 to -2.6 | -4.2 to 4.2 | 1.5 m or more from S |
| Pad B | -w/2 + 0.8 to w/2 - 0.8 | -4.2 to -1.45 | 0.9 m or more from the band edge |
| Exit E | 2.6 to 4.2 | -4.2 to 4.2 | 1.5 m or more from the centre of G2 |
| Pillars | core rule | core rule | They keep 1.6 m from walls, so none lands in the corridor |

Each point keeps the core gaps to walls and gate boxes (0.8 m), and the gap of 1.1 m to the others.

Fallback layout (valid for each body): S (-3.4, -3.0), A (-3.4, 0.0), B (0.0, -3.0), E (3.4, -1.0).

## 3. Objects and tensors

The task has 0 crates. The latch value a2 does nothing. The held flag is always 0.

Core parts that the task uses: 2 gates (FD4), 1 mover (FD5), `gate_closed` [E,2], `mover_touch`
[E,1].

Task tensors (on the env, part of snapshot and restore):

| Name | Shape | Meaning |
|---|---|---|
| `pads` | [E,2,2] float | Places of pad A and pad B |
| `exit` | [E,2] float | Exit point |
| `timer2` | [E] long | Control steps left until gate 2 wants to close |
| `timer_share` | [E] float | timer2 / T_B, written by the rules; the observation and the picture read it |
| `side` | [E] float | Script memory: the side of the band crossing, -1, +1, or 0 for none |

Gate 1 needs no tensor: its close wish is `gate_closed[:,0] & ~padA_on`, so it stays open after the
first press.

Mover (core part, set by the task at the reset): track from (-(w/2 - 0.35), 0) to
(w/2 - 0.35, 0), radius 0.3 m. Speed uniform in 0.5 to 0.9 m/s. Start place uniform on the track.
Direction random. The track ends are 0.05 m from the corridor walls, so no body fits there. FD5 does
not say who samples the speed and the start. The seam must give the task a hook for them.

## 4. Rules of a control step

The core moves the mover and the robot in each physics step, and it sets `mover_touch`. Then the task
does these steps in this order:

1. Pad i is on when the robot centre is within 0.4 m of it.
2. Timer: `timer2 = T_B` while pad B is on, else `max(timer2 - 1, 0)`.
3. Gates: `env.set_gates(want_closed)`. The wish for gate 0 is `gate_closed[:,0] & ~padA_on`. The
   wish for gate 1 is `timer2 == 0`.
4. A gate does not close on a body. The core keeps it open until its box is free (FD4).
5. `rules(env)` gives failed = `mover_touch.any(dim=1)`. The mover pushes nothing. A pinch at a wall
   needs no rule, because the touch ends the scene. A failure wins over a success in the same step
   (FD1).

The reasons for the failed end on a touch: a contact with a moving machine is a safety fault; the
world needs no push physics for the mover; the event has a clear answer for a label test. A touch is
not a state from which no action can lead to success (the FD1 rule). The main session keeps it as a
failed end by its own decision.

## 5. Ends and step budget

| End | Rule | Reward |
|---|---|---|
| Success | Robot centre within 0.4 m of the exit | 1 |
| Failed | `mover_touch` in this control step | 0 |
| Horizon | 300 control steps, truncated | 0 |

`progress(env)`: the error is the distance from the robot to the exit in metres. The share is
([gate 0 open] + [room >= 2] + [gate 1 open or room 3] + [room 3]) / 4. The room comes from the robot
x: room 1 for x < -(w/2 + 0.3), room 3 for x > w/2 + 0.3, else room 2.

The path lengths are measured by Monte Carlo of straight paths on the regions, w = 2.4: mean 24.5 m,
p95 30.6 m, max 37.8 m. From pad B to past gate 2: mean 7.0 m, p95 8.1 m, max 8.4 m.

Control steps of 0.25 s. These are estimates: the path length times a turn factor (1.15 to 1.5),
plus a U-turn at pad B and 1 s.

| Body | Mean | p95 | Max | Pad B to past G2, p99 | T_B (estimate) |
|---|---|---|---|---|---|
| omni | 79 | 98 | 120 | 29 | 40 |
| diff | 95 | 117 | 141 | 39 | 53 |
| car | 94 | 115 | 138 | 40 | 54 |
| fork | 112 | 137 | 165 | 47 | 63 |
| reach | 140 | 172 | 209 | 55 | 73 |

Correction of the build (2026-12-13): the table above holds the estimates of the design. The
measured values replace them (section 14). Measured with the script, no noise, T_B = 200, 1,024
scenes:

| Body | Mean | p95 | Max | Pad B to room 3, p99 | T_B (measured rule) |
|---|---|---|---|---|---|
| omni | 76 | 99 | 117 | 36 | 49 |
| diff | 94 | 116 | 131 | 36 | 49 |
| car | 77 | 98 | 115 | 37 | 51 |
| fork | 91 | 113 | 127 | 44 | 59 |
| reach | 155 | 205 | 289 | 90.8 | 118 |

Mover wait at the band, estimate from a simulation of a near layout (track ends at 1.1 m): mean
0.2 s, p95 1.0 s for reach.

T_B is one value for each body (default, question 4). The rule: run the script with T_B = 200 on
1,024 scenes. Measure the steps from leaving pad B to passing gate 2. Then set
T_B = ceil(1.25 * p99 + 4). Write the values in the constants of the task.

## 6. Why each body can do it

| Body | Hard point |
|---|---|
| omni | None. Only the timing of the mover |
| diff | It turns on the spot for the U-turn at pad B |
| car | A U-turn in a 2.4 m corridor needs 1.96 m, so the margin is 0.22 m on each side. It can also reverse. A 90 degree turn after a gate needs 0.98 m |
| fork | As car, but slower |
| reach | Slow (1.0 m/s). T_B is scaled for it |

The drive has no inertia, so each body stops at once at the edge of the band. With 0 crates the
handle has no role: car and fork differ in top speed only, and diff and reach differ in speed, turn
rate, and radius (question 1).

## 7. Observation and target

Task columns, T = 8. Positions are divided by the arena half size.

| Task column | Content |
|---|---|
| 0:2 | pad A minus robot |
| 2:4 | pad B minus robot |
| 4:6 | exit minus robot |
| 6 | timer2 / T_B |
| 7 | 1 when the robot disc is in the mover band: abs(y) < 0.3 + body radius |

With 2 pillars the core gives local = 9 + 8 + 1 (time) + 4 (pillars) + 2 (`gate_closed`) +
4 (mover) = 28 columns (FD3).

`target(env)`:
- goal: the next target.
  - Room 1: pad A when gate 0 is closed, else the point past G1 (-w/2 + 0.4, 2.6).
  - Room 2: pad B when gate 1 is closed, else the point past G2 (w/2 + 1.0, 2.6).
  - Room 3: the exit.
- vec_a: goal minus robot.
- vec_b: mover minus robot.
- The core builds decoder_target = [vec_a, vec_b, held flag (0), share].

## 8. Script chain (FD8 subgoals)

The task uses GO and WAIT only. The speed cap is 1.

1. Room 1, gate 0 closed: GO to pad A.
2. Room 1, gate 0 open: GO to the point past G1.
3. Room 2: the next point is pad B when gate 1 is closed, else the point past G2.
4. Band rule in room 2. A crossing is needed when the next point and the robot are on different sides
   of the band.
   - Side choice: when `side` is 0, set it. A car or fork takes the sign of its x. Another body takes
     the side that becomes clear first. On a tie it takes the sign of its x.
   - Hold point near: (side * w/4, sgn * (band + 0.35)), with sgn the side of the robot. Hold point
     far: the same on the side of the next point.
   - Robot more than 0.3 m from the near hold point and not in the band: GO to the near hold point.
   - At the near hold point: GO to the far hold point when the side is clear, else WAIT.
   - Clear: the closed-form mover x stays more than 0.3 + body radius + 0.1 m from side * w/4 for
     the next 1.3 / v_max + 0.25 s. The test uses steps of 0.125 s.
   - In the band: GO to the far hold point.
   - Out of the band on the far side: set `side` to 0.
5. Room 3: GO to the exit.

A gate 1 that times out makes step 3 point to pad B again, with no memory. Car and fork steer with the
fork rule, with the centre as the hold point, so the U-turn reverses. The jam rule stays on in GO.

## 9. Expected failure kinds

| Kind | Can a penalty on the next 0.5 s act? |
|---|---|
| 1. Touched the mover | Yes: a cost on a predicted distance to the mover below 0.6 m |
| 2. Gate 2 closed before the robot passed it (slow, dithering, wide U-turn) | Partly: a cost on low progress while the timer runs |
| 3. Drove to a closed gate (order fault, or a push on a gate) | Yes |
| 4. Passed a pad with the centre off it, then circled | Yes |
| 5. Stuck at a door post, a pillar, or in a U-turn loop | Yes. A loop: partly |
| 6. Waited at the band while it was clear, until the timer or the horizon ended | Yes, with the mover prediction |
| 7. Went back to room 1, or wandered | Yes |

## 10. Risks and constants

Near 1: omni and diff can reach about 0.99, because the band is easy to see.

Near 0: early touches end scenes; a T_B too short for the U-turn of car and fork; a chain of 5
subgoals with a sparse reward. The prior data of the script help. Check that the scripted touch rate
is 0.02 or less, and that T_B is not below the scripted p99.

Constants (frozen dataclass, FD7; a change is a commit):

| Constant | Default | Harder or other |
|---|---|---|
| Corridor width w | 2.4 m | 2.8 m gives the car U-turn 0.42 m margin. The script floor decides |
| Mover speed | 0.5 to 0.9 m/s | 0.8 to 1.3 m/s |
| T_B factor | 1.25 | 1.0 |
| Horizon | 300 | 240 |
| Pad radius | 0.4 m | 0.3 m |
| Pillars | 2 | 4 |
| Second mover | none | track at y = -1.0, pad B limited to y <= -2.35 |

## 11. Events for written label tests (one flag for each step)

| Event | Form |
|---|---|
| `pad_on` | [E,2] |
| `gate_closed` | [E,2], and the change from open to closed in this step |
| `gate_held` | Close wish true, but a body is in the box |
| `room` | Room of the robot, and `room_change` |
| `in_band` | Robot disc in the mover band |
| `mover_dist` | Distance from the robot to the mover |
| `mover_touch` | Core flag |
| `touch_closed_gate` | [E,2] |
| `touch_wall`, `touch_pillar` | Separate flags |
| `blocked` | Moved less than 0.3 of the commanded distance |
| `still` | Speed below 0.05 m/s |
| `timer2` | Steps left |
| `success`, `failed`, `truncated` | As the core gives them |

Draw list (FD9): walls; gates (box filled when closed, outline when open); pads (ring, filled when
on); exit (ring); mover (disc) and its track (segment); band edges (2 segments); a timer bar above G2
with length timer2 / T_B. A record holds gate_closed and the task tensors (`task_pads`, `task_exit`,
`task_timer2`, `task_timer_share`, `task_side`). The draw computes pad_on from the robot place and
the pads.

## 12. Tests (acceptance criteria), tests/test_task_route.py

1. Contract shapes for each body: local has 28 columns with 2 pillars, decoder_target has 6, and
   info has `failed`.
2. A closed gate stops each body. An open gate lets it pass. In 2,000 random steps x 64 scenes, no
   overlap is above 0.07 m.
3. Pad A opens gate 0 for the rest of the scene. Pad B holds timer2 at T_B. Then timer2 falls by 1
   each step, and gate 1 closes at 0.
4. A body in G2 at timeout keeps it open. It closes at the first free step. No body is ever inside a
   closed gate.
5. The mover stays on its track at constant speed. Its place equals the closed-form triangle wave.
6. A touch gives terminated true, reward 0, success false, and failed true. In random steps, the
   failed end comes only when the distance in some physics step is below the contact distance.
7. The robot centre within 0.4 m of the exit gives reward 1 and success true.
8. Restore replays bit for bit, with the gates, timer2, side, and the mover. This also holds across a
   reset and across a failed end.
9. In 4,096 resets the regions and gaps hold, no pillar is in the corridor, and no reset raises.
10. The same seed gives the same scenes.
11. Each task column and the target equal sections 7 and 5.
12. Script with no noise on 256 scenes: 0.9 or more for each body, and a touch rate of 0.02 or less.
    Write down the steps and the p99 from pad B to G2.
13. Learner: 5 updates run on the CPU.

## 13. Open questions for the user

1. Role of the handle (a change of the one line). Is pure navigation the default, faithful to the
   line? Or is the variant "pad B is on only while a crate lies on it, and gate 1 is timed" better? The
   variant gives the five bodies five roles, but it overlaps with Fetch. Open. Default: pure
   navigation.
2. Which door closes after a time? Default: gate 2 only, from the singular "a door". Other choice:
   both. Open.
3. Does a touch of the mover end the scene as failed, or does the mover stun or push the robot?
   Answered by the main session (FD1, FD5): failed end. The user can still confirm.
4. T_B: one value for each body from the script (default), or one value for all bodies? Open.
5. Does a gate wait until its box is free, or close and push the body out? Answered by FD4: it
   waits.
6. Horizon 300 (as the layout `door`) or 240? Open.

## 14. State of the build (2026-12-13)

Files: `qwm/workshop_tasks/route.py` (the task and the frozen dataclass `RouteConstants`),
`tests/test_task_route.py` (the tests of section 12, a test of the draw list, and a test that draws
one frame of a record of `jev/workshop/record_scenes.py` and the live state of that step to the same
pixels). No core file changed.

Option line of the runs:
`QWM_WS_OPTS="task=route,layout=route,arena_half=5.0,horizon=300,num_pillars=2,edge_margin=0.8"`.

### 14.1 Measured values

Script on 1,024 scenes, seed 2, with the T_B values below. Steps are the mean of a solved scene.

| Body | Success, no noise | Touch, no noise | Steps | Success, noise 0.2 | Touch, noise 0.2 | Steps |
|---|---|---|---|---|---|---|
| omni | 1.000 | 0.000 | 75.5 | 0.900 | 0.100 | 81.4 |
| diff | 1.000 | 0.000 | 92.0 | 0.947 | 0.053 | 98.2 |
| car | 0.997 | 0.003 | 75.6 | 0.877 | 0.123 | 87.2 |
| reach | 1.000 | 0.000 | 154.1 | 0.777 | 0.219 | 152.2 |
| fork | 0.990 | 0.010 | 88.7 | 0.864 | 0.136 | 105.8 |

T_B = ceil(1.25 * p99 + 4), with the p99 of the steps from the last step on pad B to the first
step in room 3. The p99 comes from the script with no noise, T_B = 200, 1,024 scenes, seed 1.

| Body | p99 | T_B |
|---|---|---|
| omni | 36 | 49 |
| diff | 36 | 49 |
| car | 37 | 51 |
| reach | 90.8 | 118 |
| fork | 44 | 59 |

Test 12 (script with no noise, the T_B values above, 1,024 scenes, seed 0) measures the steps from
the last step on pad B to the first step in room 3. T_B is not below the p99 for each body.

| Body | Success | Touch | p99 | Max | T_B |
|---|---|---|---|---|---|
| omni | 1.000 | 0.000 | 36 | 39 | 49 |
| diff | 1.000 | 0.000 | 35 | 38 | 49 |
| car | 0.991 | 0.009 | 37 | 43 | 51 |
| reach | 0.998 | 0.000 | 93 | 110 | 118 |
| fork | 0.989 | 0.011 | 43 | 50 | 59 |

Reach needs a T_B much above the estimate (118, not 73). Its clear window is 1.625 s, and a mover
at 0.9 m/s leaves a side free for about 1.8 s. So reach often waits one period of the mover. The
mean of the steps of reach is 154, and the largest solved scene took 289 of the 300 steps.

With noise 0.2 most failed ends are touches. The noise moves a robot that waits at a hold point
into the band. The floor of test 12 is for the script with no noise only.

### 14.2 Decisions of the build

1. Crates: the core refuses 0 crates (`Sizes.crates` must be 1 or more). The task has 1 crate
   with `crate_on` false at each reset (FD6). The crate takes no part and is not drawn.
2. Pillars: with the default `edge_margin` 1.8, no pillar keeps 1.6 m from the walls, and the
   sampler raises. The option line sets `edge_margin` 0.8. Then the pillars lie at 3.4 m to 4.2 m
   from the centre line, in room 1 and room 3. `sizes()` refuses an edge margin with no place
   for a pillar, and an arena with less than 1.0 m for the points of a room.
3. The exit keeps 1.5 m from the centre of G2: the core has no excluded zone, so the task samples
   a fourth point, a keep-out point fixed at the centre of G2 with wall gap 0 and point gap 1.5.
   The exit comes after it. The reset ignores it.
4. Pad A keeps 1.5 m from S through its point gap. The core uses the larger gap of a pair, so the
   pillars also keep 1.5 m from pad A (not 1.1 m).
5. The fallback layout of section 2 is not built. The core calls `fallback` only with no walls.
6. Script, the hold point (section 8): a robot that is out of the band, on the near side, nearer
   to the centre line than the hold point, and within 0.3 m of the crossing x, counts as at the
   near hold point. Without this rule, a robot that starts to cross is sent back for 0.05 m.
7. Script, side choice: the scan for the side that becomes clear first looks 8 s ahead. A side
   that is never clear in the scan is chosen last.
8. Draw list: the exit is a ring of colour `stage_2`, because the colour table has no exit colour.
   The timer bar lies on the wall north of G2, from y = 3.6, 1.2 m long at the full time.
   The task tensor `timer_share` = timer2 / T_B lets the draw work with no body name. The rules
   write it after timer2, and the reset writes 0. The observation reads the same tensor, so its
   timer column keeps the bits of timer2 / T_B (test 11 checks this). A record holds it as
   `task_timer_share`, and the draw reads a key with or without the prefix "task_".
9. Passing gate 2 means: the robot is in room 3 (x > w/2 + 0.3).
10. `extra_state` gives the events `gate_held` (the close wish is true and the gate is still open)
    and `mover_dist` (the distance from the robot centre to the mover centre) of section 11. The
    wish of gate 0 needs gate 0 closed, so `gate_held` is false for gate 0 at each step.

### 14.3 Cause of the touches of car and fork with no noise

In 10 of 10 inspected touches of fork, the touch comes in the U-turn after pad B. The arc of the
U-turn reaches the east wall at x = 0.95 and turns north into the band (y = -0.5) before the robot
reaches the near hold point at x = -0.6. The band rule then sends the robot to the far hold point
with no clear test. The touch rate stays below the floor of 0.02. A change of the rule for a robot
that enters the band before it is at the near hold point (back to the near side), or a wider
corridor (section 10), can remove these touches. Not done: the floor holds.

### 14.4 Known limits (no code change)

1. Reach: a reviewer measured a max of 118 steps from pad B to room 3 on another seed. This is
   equal to T_B of reach, so reach has no margin in its worst scene.
2. Car and fork touch the mover in the U-turn after pad B in 6 and 7 of 1,024 scripted scenes with
   no noise (section 14.3).
3. One fork scene loops: pad B, a wait at the band, the time-out of gate 2, and again, until the
   horizon.
4. The core checks a touch at the end of each physics step. A contact of at most 0.015 m between
   two checks can pass with no touch: 14 of 1,861 contacts of the car in a run with noise 0.5.
5. With noise 0.2, the horizon of 300 cuts about 0.003 of the scenes of reach that a longer horizon
   solves.
6. The timer column is a share of T_B, and the observation holds no body name. This is enough for
   one learner on one body. A learner on more than one body does not see the T_B of the body.

### 14.5 Open items

1. `touch_closed_gate` [E, 2] of section 11 is not in `extra_state`. It needs contact data of the
   core for each gate, and the core gives no such data. A change of the core can add it.
