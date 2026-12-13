# Cook: the cooking task of the workshop world

Status on 2026-12-13: built (`qwm/workshop_tasks/cook.py`, `tests/test_task_cook.py`, section 15). No
learner has trained on it.

Source: `LABELS.md` section 8.4: "Ingredient A to the pot, then ingredient B, wait until it is done
and not longer, bring the dish to the counter." The chain follows the cooking chain of Overcooked
(ingredients into a pot, a cook time, then a dish to a serving point).

## 1. Summary

Two ingredient crates go into a pot in a fixed order. The second ingredient starts the cook, and a
dish crate appears in the pot. The dish must stay in the pot for the cook time, and must leave the
pot before the burn time ends. Then the dish goes to the counter. A wrong order, a raw dish, or a
burnt dish ends the scene as failed (FD1). The task uses the wall map `door`, the existing crate
physics, and the subgoals of the shared script (FD8). It adds a pot point, a counter point, a
stage, a timer, and a fault tensor. It uses the core tensor `crate_on` (FD6).

## 2. Layout

Core settings for Cook: `layout=door`, `arena_half=5.0`, `horizon=300`, `num_pillars=2`,
`num_crates=3`. The wall map `door` is the map of `WORKSHOP.md` section 12.2: one wall along
x = 0, 0.6 m thick, with a door of 2.4 m (y from -1.2 to 1.2). By FD7 the task file holds a copy
of this map with the same boxes.

Points and their regions. All points are uniform in |x| <= 3.2 and |y| <= 3.2 (edge margin 1.8 m).

| Point | Gap from walls and doors | Gap from other points |
|---|---|---|
| pot (placed first) | 1.2 m or more (so abs(x) >= 1.5) | 1.6 m or more from each later point, pillars included |
| robot, A, B, counter | 0.8 m or more (as Deliver) | 1.1 m or more |
| 2 pillars (placed last) | 1.6 m or more (as Deliver) | 1.1 m or more, and 1.6 m or more from the pot |

The pot gap gives the car room to tow a crate 0.85 m past the pot and to turn. If `regions()` of
FD2 cannot express a gap for each point, the core sampler needs that feature.

Measured (a stand-alone copy of the sampler, 4,096 scenes, this order of points): 8.8 % of the
scenes need a second sampling round. The build measured 9.5 % with the core sampler (section 15). The core allows 50 rounds (`WORKSHOP.md` section 12.4). Mean
distances: robot to A 4.00 m, A to pot 4.32 m, B to pot 4.39 m, pot to counter 4.34 m. The pot
and the counter are in different rooms in 60 % of the scenes.

```
 y=+5 +-----------------+-----------------+
      | . . . . . . . . |#| . . . P . . . |   # wall x = +-0.3
      | .  A       (pot)#|   R     . . . |   P = pot region, abs(x) >= 1.5
      | . . . . . . . . |#| . . . . . . . |   pillars: abs(x) >= 1.9
      |                 door (abs(y) < 1.2)|
      | . . B . . . o . |#| . C . . . . . |   o pillar, C counter, R robot
 y=-5 +-----------------+-----------------+
     x=-5      points in abs(x), abs(y) <= 3.2      x=+5
```

## 3. Objects and tensors

Crates: index 0 is ingredient A, index 1 is ingredient B, index 2 is the dish.

| Tensor | Owner | Shape | Meaning |
|---|---|---|---|
| `crate_on` | core (FD6) | [E,3] bool | At reset: A and B on, the dish off. An absent crate has no contact and no latch |
| `pot` | task | [E,2] | Centre of the pot. A point on the floor; a robot drives over it |
| `counter` | task | [E,2] | The serving point, tolerance 0.35 m |
| `stage` | task | [E] long | 0 empty, 1 A in, 2 cooking, 3 done, 4 dish out of the pot |
| `timer` | task | [E] long | Control steps since the last stage change |
| `fault` | task | [E] long | 0 none, 1 wrong order, 2 raw, 3 burnt. Set at the step of a failed end |
| `prev_held` | task | [E] long | The held crate at the end of the last step, for the event flags |

The task puts an absent crate at the pot centre: the reset puts the dish there, and the rules move
an ingredient there when it goes off. Absent crates must not enter the contact, the latch, the
detour of the script, or the observation.

Constants (FD7, a frozen dataclass in the task file):

| Constant | Value | Meaning |
|---|---|---|
| `POT_IN` | 0.35 m | An ingredient whose centre is this near to the pot centre is in the pot |
| `POT_OUT` | 0.8 m | A dish whose centre is farther than this from the pot centre is out |
| `T_COOK` | 20 steps (5 s) | Cook time |
| `T_BURN` | 16 steps (4 s) | Time from done to burnt |
| `COUNTER_TOL` | 0.35 m | The dish is on the counter within this distance |
| `POT_WALL_GAP` | 1.2 m | Gap of the pot from walls and doors |
| `POT_GAP` | 1.6 m | Gap of the pot from each other point |
| `TAKE_SPEED` | 0.5 | Speed cap of the subgoal TAKE of the dish |

## 4. Rules of a control step

The core runs the latch and the physics first. Then `rules(env)` runs these steps in this order.
"Free" means: `crate_on` is true and the robot does not hold the crate.

1. `timer += 1`.
2. Stage 0, A free and within `POT_IN` of the pot: A goes off (`crate_on` false), stage 1, timer 0.
3. Stage 0, B free and within `POT_IN`: fault 1 (wrong order). The scene ends as failed.
4. Stage 1, B free and within `POT_IN`: B goes off. The dish goes on at the pot centre. Stage 2,
   timer 0. Step 2 runs before this step, so A and B in the same step give stage 2.
5. Stage 2: if the dish centre is farther than `POT_OUT` from the pot, fault 2 (raw), failed.
   Else, if `timer >= T_COOK`: stage 3, timer 0. A dish that leaves at the step of done is raw.
6. Stage 3: if the dish is out, stage 4, timer 0. Else, if `timer >= T_BURN`: fault 3 (burnt),
   failed.
7. Write `prev_held`. Return failed = (fault was set in this call).

`success(env)`: stage 4, the dish free, and the dish centre within `COUNTER_TOL` of the counter.
The counter is 1.6 m or more from the pot, so a dish on the counter is always out. By FD1 a failure
wins over a success in the same step; in Cook the two cannot occur in the same step.

A crate that a body push moves into the pot counts, the same as a released crate. A held crate
over the pot does not count.

The dish appears at the pot centre. When a robot body overlaps it, the next physics step pushes
the dish out by at most 0.55 m (estimate: body radius 0.25 m + crate radius 0.3 m). That is less
than `POT_OUT`, so the appearance alone never takes the dish out. At the step of the appearance
the robot holds nothing (A and B are off).

## 5. Success, failed ends, horizon, step budget

- Success: terminated, reward 1 (contract of `WORKSHOP.md` section 2.1).
- Failed (FD1): wrong order, raw, burnt. Terminated, reward 0, `info["failed"]` true, and
  `info["success"]` false. The core must put the `fault` of the ended scene into `info`, as it
  does for the `final_*` values.
- Horizon: 300 steps (75 s). Truncation.

Measured: one Deliver leg with 1 crate in the layout `door` with 2 pillars, scripted, no noise,
256 scenes, seed 1. Mean fetch distance 3.87 m, mean carry distance 3.96 m.

| Body | Success | Steps | Fetch steps | Carry steps |
|---|---|---|---|---|
| `omni` | 1.000 | 32.5 | 10.7 | 21.8 |
| `diff` | 0.992 | 34.7 | 13.5 | 21.2 |
| `car` | 1.000 | 33.8 | 13.5 | 20.3 |
| `reach` | 0.980 | 41.9 | 16.2 | 25.7 |
| `fork` | 1.000 | 43.8 | 15.2 | 28.6 |

Estimate for Cook: fetch A, carry A, fetch B, carry B, latch the dish (about 3 steps), wait
`T_COOK`, carry the dish. The legs are scaled to the measured Cook distances of section 2.

| Body | Mean steps (estimate) | Measured by the build (section 15) |
|---|---|---|
| `omni` | 119 | 115.5 |
| `diff` | 124 | 120.1 |
| `car` | 120 | 123.0 |
| `reach` | 144 | 135.4 |
| `fork` | 151 | 154.6 |

The 90th percentile is near 210 steps (estimate). The horizon of 300 gives about 1.4 times that.

## 6. Why each body can do it

- `omni`: the plain case. Hard point: it must release the latch inside 0.35 m.
- `diff`: it turns on the spot to face the pot. Hard point: it must line up with the dish without
  a push.
- `car`: it tows A and B past the pot, as it does at a bay. After the drop of B its hitch is about
  0.6 m from the new dish, so a short reverse latches the dish. Hard points: a link break at a
  door post, and a forward drive in stage 2 that drags the dish out raw.
- `reach`: it grips 1.2 m ahead, so its body stays far from the pot. Hard point: it is slow, with
  the longest budget.
- `fork`: after the drop, the dish appears just ahead, and the body push moves it into grip range.
  Hard point: no turn on the spot. It must reverse out with the dish inside `T_BURN`.

## 7. Observation and target

The core builds `local` = [columns 0:9 | T task columns | time | pillars] (FD3). Cook gives T = 29
task columns. All positions are divided by the arena half size.

| Task columns | Content |
|---|---|
| 0:15 | For A, B, and the dish: crate minus robot (2), goal minus crate (2), `crate_on` (1). 0 when off |
| 15:18 | One-hot of the held crate |
| 18:20 | Pot minus robot |
| 20:22 | Counter minus robot |
| 22:27 | One-hot of the stage (5 values) |
| 27 | Cook clock: `timer / T_COOK` in stage 2, 1 in stages 3 and 4, else 0 |
| 28 | Burn clock: `timer / T_BURN` in stage 3, else 0 |

With 2 pillars, `local` has 9 + 29 + 1 + 4 = 43 columns.

The goal of a crate: the pot for A and B, and for the dish in stage 2. The counter for the dish in
stages 3 and 4.

`target(env)`:
- The target crate is A in stage 0, B in stage 1, and the dish in stages 2 to 4.
- `vec_a` = target crate minus robot.
- `vec_b` = goal of the target crate minus the target crate.
- `goal` = the goal of the target crate minus the robot when the robot holds the target crate,
  else the target crate minus the robot. It fills columns 5:9.
- When the robot holds another crate (B in stage 0), the target is still the crate of the stage.

`progress(env)`: the error is the distance from the target crate to its goal in metres. The share
of the chain done is `stage / 4`. So `decoder_target` = [vec_a, vec_b, held flag, stage / 4].

## 8. Script chain (subgoals of FD8)

| Stage | Subgoal | Crate | Point | Speed |
|---|---|---|---|---|
| 0 | CARRY | A | pot | 1 |
| 1 | CARRY | B | pot | 1 |
| 2 | TAKE | dish | pot | `TAKE_SPEED` (0.5) |
| 3, 4 | CARRY | dish | counter | 1 |

`settled` is all false. Absent crates are out of the detour by `crate_on`. The rule of the fork
"a crate in its bay just ahead: reverse" thus never fires in Cook. The release radii of the shared
script (grip 0.15 m, tow 0.25 m) are inside `POT_IN`. The jam rule is off in TAKE (FD8), so the
wait of 20 steps does not trigger it (the jam rule fires after 16 still steps). The script needs no
memory beyond the task tensors.

Is TAKE enough for the car? Yes in the common case, as an estimate. After CARRY of B, the car
stands about 0.85 m past the pot with its back to the pot. The hitch is about 0.6 m from the dish,
and the catch is 0.45 m. The free part of the tow routine sees the back pointing at the dish and
reverses about 0.2 m. Then it latches. The link puts the dish 0.6 m from the hitch, which moves the
dish by at most about 0.2 m. That is inside `POT_OUT`. Risk: when the back does not point at the
dish, the routine turns by a forward drive near the pot, and the body can knock the dish out raw.
The speed cap lowers this risk. Test 9 measures it. If the raw share of the car is above 2 %,
TAKE for the tow handle needs a rule: approach the dish only in reverse.

## 9. Failure kinds of a learner

The last column says whether a penalty on the next 0.5 s of the motion of the robot can act.

| Kind | What a person sees from above | Penalty can act |
|---|---|---|
| Wrong order | B goes into an empty pot | Yes: penalise held-B approach to the pot |
| B knocked in | The body pushes B into the pot while it carries A | Yes: distance of the body to B |
| Raw | The dish leaves the pot ring while the cook clock runs | Yes: robot speed while it holds the dish |
| Burnt | The burn arc runs out, the dish is still in the ring | Partly: only if the robot is near |
| Missed drop | The ingredient is released outside the inner ring | Partly: the latch is not motion |
| Dish short of the counter | The dish is released outside the counter, or knocked out | Yes |
| Tow link broken | The car loses its crate at a door post | Yes |
| Jam | The robot is stuck at the door or a pillar | Yes |
| Timeout | The robot loops | Weak |

## 10. Risks and constants

- Risk of 1.0: the timer is exact in the observation, and the wait is passive (latch, stand
  still). The timing may then be easy, and the legs decide, as in Deliver (0.95 to 0.99).
- Risk of 0: three failed ends punish exploration early. The scripted prior data show the wait,
  which lowers this risk.
- Variants. Each is a change of a constant or a rule by a commit (FD7), not a run option:
  - a shorter window (`T_BURN` 8);
  - the pot and the counter in different rooms;
  - a plate: crate 2 is a plate that must be on the pot inside the window, which makes the wait
    active;
  - a mover across the door (FD5).

## 11. Events for the written label tests

`extra_state(env)` returns `stage`, `timer`, `fault`, `pot`, `counter`, and these flags for each
step ([E] bool):

- `a_in`, `b_in`: the ingredient entered the pot.
- `wrong_order`, `raw_out`, `burnt`: one for each fault.
- `entered_by_push`: an ingredient entered, and `prev_held` was not that crate.
- `dish_spawn`, `cook_done`, `dish_out`, `success`.
- `latch_on`, `latch_off`, with the place of the crate before the rules move it. An ingredient
  that goes into the pot moves to the pot centre, so the place is the place of the release.
- `drop_miss`: a release outside `POT_IN` (ingredient) or outside `COUNTER_TOL` (dish in stage 4).

`latch_off` and `drop_miss` fire for each loss of the hold, also for a tow link that breaks. The
core gives no flag for a link break yet. Until it does, `drop_miss` also holds a link break of the
car.

Generic flags that the core gives: link break, knock (a free crate moved by contact by more than
0.05 m), blocked (the robot moved less than 0.02 m under a drive action).

## 12. Picture (FD9)

- The pot: a ring of radius `POT_OUT` and a ring of radius `POT_IN`. The fill of the inner disc
  shows the stage: grey (0), yellow (1), orange (2), green (3), none (4).
- A clock as segments on a ring of radius 0.6 m round the pot. In stage 2 an orange arc grows
  with `timer / T_COOK`. In stage 3 a red arc shrinks with `1 - timer / T_BURN`.
- A is a yellow disc, B a red disc. The dish is white in stage 2 (raw) and gold in stages 3 and 4.
  An absent crate is not drawn.
- The counter: a blue ring of radius `COUNTER_TOL`.
- A failed end shows the fault on the last frame:
  - wrong order: a brown pot fill, with B in the pot;
  - raw: a white dish outside the ring with a red cross of two segments;
  - burnt: a black pot fill and a black dish.

## 13. Tests (the acceptance criteria)

`tests/test_task_cook.py`, on the CPU, each under 60 s.

1. Contract: the shapes of the core with T = 29 for each body.
2. Absent crates: no contact, no latch, no push, no detour. A drive over the pot moves nothing.
   This holds for the dish before it appears, and for A and B after they went into the pot.
3. Each rule of section 4 in an aimed case:
   - A into the pot gives stage 1;
   - B first ends the scene as failed with fault 1;
   - B after A gives stage 2 and the dish at the pot centre;
   - a held crate over the pot is not absorbed;
   - a push-in counts: A in stage 0 gives stage 1, B in stage 1 gives stage 2 and the dish;
   - A and B in one step give stage 2;
   - the dish out at the step of done gives raw;
   - `T_COOK` gives done;
   - `T_BURN` gives burnt;
   - the dish out in stage 3 gives stage 4;
   - the dish released on the counter in stage 4 gives success.
4. A failed end: terminated, reward 0, `info["failed"]` true, `info["success"]` false, and the
   fault of the ended scene in `info`.
5. The appearance of the dish with the robot centre on the pot centre leaves the dish within
   0.55 m of the pot, in stage 2.
6. Restore: a snapshot, 50 steps, a restore, and the same actions give equal tensors, bit for bit.
   This includes `crate_on`, `stage`, `timer`, `fault`, `prev_held`, `pot`, and `counter`, across
   a stage change, a failed end, and a reset.
7. Layout: in 4,096 resets each point keeps the gaps of section 2, and no reset raises.
8. Script: for each body, the scripted success on 256 scenes with no noise is 0.9 or more. Record
   the values with noise 0.2.
9. Script faults: wrong order, raw, and burnt together are below 2 % of the scripted scenes for
   each body. Record the share of the car separately (section 8).
10. Observation: each task column, `decoder_target`, and columns 5:9 equal the values that the
    test computes from the tensors and section 7.
11. Each event flag of section 11 fires in its aimed case, and in no other case of test 3. The
    place of a latch event is the place where the test put the crate. B knocked in first gives
    `wrong_order` and `entered_by_push`.
12. Deliver: its tensors are equal bit for bit before and after the build.
13. Learner: for each body, 5 updates of the learner run on the CPU with Cook.

## 14. Open questions for the user

1. A failed end: a dead scene to the horizon, a terminated failure, or an early truncation?
   Answered by FD1: a terminated failure, and the five scripts read `info["success"]`.
2. "Wait until it is done": is the two-sided window (raw and burnt) the intended reading? The
   other reading: the dish is absent until done, and only "not longer" counts. The default here
   is the two-sided window. Open.
3. Must Cook get a plate, so that the wait is active? This adds a step that the line of
   `LABELS.md` section 8.4 does not name. Open.
4. Must the pot and the counter be in different rooms? By FD7 this is a constant of the task
   file. Its value is open.

## 15. State of the build

Built on 2026-12-13 on the kit of `KIT.md`, with no change of a core file. The constants are the
values of section 3. The open questions of section 14 keep their defaults.

Measured: the shared script, the run options of section 2, 256 scenes, seed 1, the first end of
each scene. Steps: the mean count of the solved scenes. Faults: the shares of wrong order, raw,
and burnt.

| Body | Success, no noise | Faults, no noise | Steps | Success, noise 0.2 | Faults, noise 0.2 | Steps |
|---|---|---|---|---|---|---|
| `omni` | 0.992 | 0 | 115.5 | 0.992 | 0 | 123.8 |
| `diff` | 0.965 | 0 | 120.1 | 0.965 | 0 | 131.0 |
| `car` | 1.000 | 0 | 123.0 | 0.988 | raw 0.012 | 136.1 |
| `reach` | 0.957 | 0 | 135.4 | 0.906 | raw 0.070 | 149.3 |
| `fork` | 1.000 | 0 | 154.6 | 1.000 | 0 | 170.7 |

- The car (section 8): no raw dish with no noise, so TAKE needs no reverse rule. With noise 0.2,
  3 of 256 dishes are raw. Each raw dish of the car and of `reach` leaves the pot while the robot
  holds it in TAKE, 12 to 20 steps into the wait. The speed cap does not cap the noise or the
  turn, so the noise turns the arm and moves the dish (1.2 m arm for `reach`).
- Test 9 asserts the car on its own: raw below 0.02 with no noise (measured 0). The fault shares
  with noise 0.2 are values, not a test limit: `omni` 0, `diff` 0, `car` raw 0.012 (3 of 256),
  `reach` raw 0.070 (18 of 256), `fork` 0. Wrong order and burnt are 0 for each body.
- Known limit (review of 2026-12-13): in TAKE the speed cap limits the drive only, not the turn
  and not the noise. So with noise 0.2 the long arm of `reach` swings the dish out of the pot in
  about 0.07 of the scripted scenes. In each of the 18 raw dishes of the review, the robot held the
  dish, moved 0.02 to 0.32 m, and turned 0.42 to 0.70 rad, 11 to 19 steps into the wait. The
  script does not change: the prior data of a learner hold these ends.
- A record frame of `jev/workshop/record_scenes.py` holds each value that `Cook.draw` needs. A
  test draws one frame from the record and from `state()` at the same step and gets equal pixels.
- The scenes with no success and no fault end at the horizon. Most of them stop in stage 0, 1, or
  4, on a leg, as in Deliver.
- Layout: 4,096 resets keep each gap of section 2. 9.5 % of the scenes need a second sampling
  round (section 2 gives 8.8 % from a copy of the sampler).
- The dish that appears under the robot centre stays within 0.55 m of the pot for each body.

Choices of the build that this file did not fix:

- An ingredient that goes off rests at the pot centre. The task moves it there, not the core.
- `entered_by_push` also fires for B that enters an empty pot without a release (the wrong order
  of section 9, "B knocked in").
- The event flags are one task tensor `events` [E, 13], with `event_crate` [E] and `event_place`
  [E, 2]. The rules write `event_place` before they move an ingredient into the pot. `extra_state`
  gives each flag by name, and `event_crate` and `event_place` for `latch_on`, `latch_off`, and
  `drop_miss`.
- The colours of section 12 are a table `PAINT` in the task file. They have no palette check.
- The map `door` uses the constants `WALL_HALF` and `DOOR_HALF` of the task file. Cook reads no
  field outside CORE_FIELDS, so `door_half` or `wall_half` in the run options raises ValueError.

Open:

- The core gives no generic flags (link break, knock, blocked) of section 11. A later step of the
  core or of the label tool must add them.
- Until the core gives the link break flag, `latch_off` and `drop_miss` also fire when the tow link
  of the car breaks. When the flag comes, `drop_miss` must exclude a link break (section 11).
