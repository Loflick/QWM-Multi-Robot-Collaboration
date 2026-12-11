# The oracle path of E0b: design before the code

Date: 2026-12-11. State: P1 and P2 are built and tested. Section 5 holds findings that change P2 and P3; they are not decided.

`DESIGN.md` section 4.2 names three points where the object record enters QWM. E0b needs them with the
exact velocity of the simulator. This file fixes the form of each point before any training with it.

## 1. Problem

E0b compares the present forward move of QWM (the roll of the message latent) with a forward move that
uses an exact velocity. The code has no place for a velocity today. Each point below is one switch.
Each switch is off by default, and with every switch off each earlier result and checkpoint stays valid.

## 2. Facts of the present code

| Fact | Source |
|---|---|
| A message is not a stored latent. The receiver encodes the stored observation stack of the sender at the stamped row again, and rolls the result by the age. | `qwm/belief.py`, `estimates` |
| The fusion gets one feature vector for each estimate: the age divided by 8 and the type (4 values). | `qwm/belief.py`, `features`; `qwm/nets.py`, `Fusion` |
| The local observation has 16 columns, then 6 for walls if sensed, then 6 for movers if sensed. | `qwm/env.py`, `_local_obs` |
| The stack holds the newest observation first, then the two before it, then the last action. | `qwm/buffer.py`, `stack` |
| The search uses the age only through the fusion features. No rule changes a search weight with the age. | `qwm/search.py` |
| The offline data always has lag 1. Half of each training batch is offline data. | `scripts/collect_offline.py`, `qwm/rlpd.py` |

## 3. P1: the object record in the local observation

New field `EnvConfig.object_record` (default false). With it the local observation gains 9 columns at the
end, 3 for each object: the payload, then the two nearest seen movers in the order of the mover columns.

| Columns | Content |
|---|---|
| 2 | The relative velocity: the velocity of the object minus the velocity of the robot, divided by `v_max`. Zero if the robot does not see the object. |
| 1 | The spread. With the oracle it is zero. |

- The velocity of a robot is its change of position in the last step divided by `dt`. A push out of a
  wall, a mover, or the payload is part of it. It is zero at the start of an episode.
- The velocity of the payload is its change of position in the last step divided by `dt`.
- The velocity of a mover is `mover_vel`, the velocity of its next step.
- With zero movers the six mover columns of the record are zero.
- `env.record_col` and `env.mover_col` give the first column of each block, or -1.

## 4. P2: the object record in the message

New field `RLPDConfig.message_record` (default false). It needs P1.

For each estimate (receiver i, sender j, age a) the fusion features gain 9 values, 3 for each object:

    seen flag, x, y        (x and y are zero if the sender did not see the object)

`x, y` is the position of the object in the arena divided by `arena_half`, moved forward:

    position at the stamp   = position of the sender + vector to the object     (both from its observation)
    velocity in the arena   = relative velocity + velocity of the sender
    velocity of the sender  = difference of its position in the two newest stack frames, divided by dt
    position now            = position at the stamp + velocity in the arena * a * dt

- The own entry of a robot has the age zero, so it holds the fresh record of the robot.
- The latent of the message is still rolled by the world model. P2 adds to the roll. It does not replace it.
- The forward move does not reflect at the arena limit and does not know a turn of a mover.
- The receiver gets the position in the arena, not relative to itself. Its own position is in its observation.

## 5. P3: the spread as a trust signal

`DESIGN.md`: "The spread after the forward move joins the age as a fusion feature and scales the weight
of the imagined value in the search."

The first version of this section said that E0b cannot test P3, because the spread is zero with the
exact velocity. That was wrong. Section 5.1 holds the reason. Sections 5.1 to 5.4 are findings of
2026-12-11, each with a script in `explore/`. Section 5.5 is a proposal. Munish and Logan decide.

### 5.1 The spread that the receiver needs is not the spread of the velocity

The formula of `DESIGN.md` section 4.2, `sqrt(s_pos^2 + (L * dt * s_vel)^2)`, holds the error of the
estimate only. The receiver needs the error of the moved position. That error also holds the chance
that the object changed its motion in the L steps. With the exact velocity it is not zero
(`explore/forward_move_error.py`, scripted controller, 4 movers, `2d`):

| Object | Lag | Hold, rms | Forward move, rms | Forward move, 90th percentile | Forward move, over 0.1 m |
|---|---|---|---|---|---|
| Fast mover | 4 | 0.472 m | 0.147 m | 0.051 m | 9 % |
| Fast mover | 8 | 0.921 m | 0.412 m | 0.702 m | 19 % |
| Payload, `2d` | 4 | 0.132 m | 0.088 m | 0.153 m | 17 % |
| Payload, `2d` | 8 | 0.248 m | 0.196 m | 0.361 m | 36 % |
| Payload, `2d_momentum` | 4 | 0.187 m | 0.049 m | 0.083 m | 2 % |

- The error of a mover has two parts. Most moved positions are exact. A turn or a reflection makes the
  rest wrong by a large amount. One Gaussian width does not describe this. A distribution in bins does.
- So E0b can test P3. "The exact spread" is the true spread of the moved position, not zero.

### 5.2 Nothing trains the fusion to use a spread

The fused belief has one supervised target: the pose of the payload, the latch flag, and the visible
flag, with a squared error (`qwm/rlpd.py`, `dec_b_loss`). No mover is in the target, and no loss asks
the belief how sure it is. The reward is one unit at the end, and the actor clones a scripted
controller that does not see movers. A spread column then has no gradient that makes it matter.

A toy test with the fusion module of `qwm/nets.py` (`explore/fusion_spread_toy.py`): up to 5 senders
report one position, each with its own spread, and the output is a Gaussian with the log score.

| Fusion feature | Error (rms) | The 90 percent interval covers |
|---|---|---|
| No spread | 0.141 | 90 % |
| The spread | 0.085 | 90 % |
| Exact fusion by 1 / spread^2 | 0.090 | 90 % |

With a log score on the position, the present module uses the spread as well as the exact rule for one
object. With three objects in one message the error is 0.097 (the spread as it is) and 0.121 (its
logarithm), against 0.092 for the exact rule and 0.154 with no spread.

### 5.3 A wrong scale of the spread moves the fused confidence. A spread that is too small does not move the fused position.

The same toy, with the spread 0.3 times too small or 3 times too large at the test:

| Scale of the spread | Error (rms) | The 90 percent interval covers |
|---|---|---|
| 0.3 | 0.090 to 0.092 | 22 to 29 % |
| 1 | 0.085 | 90 % |
| 3 | 0.119 to 0.155 | 100 % |

A spread that is too large does move the position (0.085 to 0.119 or 0.155), because the module then
leans on what it knows without a message. A weight by confidence depends on the ratio of the spreads,
and a common factor leaves the ratio as it is. So the control of J4 (a spread with a wrong scale) has an effect on the team only if a decision
reads the confidence of the fused estimate in metres. In `DESIGN.md` only the search weight does, as
one number for all objects. This is the point of proposal L6 of `LITERATURE.md`.

### 5.4 P2 as built cannot find the same object in two messages

Each sender orders its movers by its own distance. The fusion features of P2 go into the keys and
values of the attention through one linear layer. A toy test (`explore/fusion_match_toy.py`): 5 senders
report their 2 nearest of 4 objects, and the task is the position of the object nearest to the receiver.

| Form | Median error | Error (rms) | Error over 0.2 |
|---|---|---|---|
| The reports as raw features, one token for each sender (P2 as built) | 0.234 | 0.370 | 56 % |
| The reports as raw features, one token for each report | 0.257 | 0.377 | 62 % |
| A small network before the attention, one token for each sender | 0.082 | 0.279 | 25 % |
| A small network before the attention, one token for each report | 0.069 | 0.263 | 22 % |
| A reference that knows which report is which object | 0.037 | 0.087 | 4 % |

The forms with the small network have more parameters, and their rms error is still 3 times that of
the reference. The toy shows that the first form fails. It does not show that the second form is enough.

The missing part is a non-linear step on the record before the attention. The count of tokens matters
less. P2 as built also gives the receiver no velocity of a reported object, so the receiver knows
where the object is now and not where it goes.

Limits of the two toy tests: one seed, a small task, no latent of a real team.

Two more facts. A pusher or a gripper does not see 54 % of the movers that are within 1.5 m of the
payload, so the messages carry this knowledge (`explore/near_mover_sight.py`). No robot sees such a
mover in 3.4 % of the cases, so a memory over time matters little here.

### 5.5 Proposal

Decided on 2026-12-11: Munish accepts this proposal, with one condition: it is tested for more gaps
before the build. Section 5.6 holds the result of that test. The proposal below does not stand as it
is worded. Section 5.7 holds what changes. No build has started.

1. P2, second form. The moved record of a message goes through a small network and is added to the
   latent of that message. It holds the moved position relative to the receiver, the velocity in the
   arena, and (for P3) the spread.
2. P3, the confidence head. A new head reads the fused belief and gives the present position of the
   payload and of the two movers nearest to the receiver as a distribution in bins, with the log score
   against the state of the simulator. The state is used in training only, as for the present decoder.
   The head trains the fusion to use a spread (5.2). It gives the confidence of the fused estimate in
   metres for each object (5.3). It learns the part of the spread that comes from a change of motion
   (5.1), so the input stays the spread of the velocity model.
3. P3, the use. The search rule reads the spread of the head. The critic and the actor read the belief,
   as today.
4. A test before any team result: the error and the coverage of the head at lag 1, 2, 4, and 8, with
   and without the record, and with a spread of a wrong scale. It needs one training for each variant
   and no team evaluation. It is the control of J4 at the level of the estimate.

The noise in the training of the P3 condition (the first version of this section) is still needed for
E1: an agent must see a spread that varies.

Until the decision, E0b runs the base conditions, the lag conditions, and P1. P1 does not depend on
the form of the fusion. The condition "P1 and P2" waits, because item 1 changes it.

### 5.6 The gap test of the proposal (2026-12-11)

Method: two reviewers with the task to refute the proposal, one on the code path and one on the logic
of the experiments. Neither saw the report of the other. Both verdicts: refuted as worded. Then five
checks of this machine (`explore/`). The table merges the 23 gaps of the reviewers.

Gaps in the form of the proposal. Section 5.7 closes them in the design.

| Gap | How it was checked |
|---|---|
| A record network that adds to the latent of a message gives the world model latents that it never trained on, and inside `estimates` it gets no gradient. | Reading of `qwm/belief.py`, `qwm/search.py`, `qwm/rlpd.py` by the reviewer and by this machine |
| A position relative to the receiver is wrong for the other slots of a table, which `fuse_table` treats as own. | Reading of `qwm/belief.py` |
| A head that gives a position in bins is blurred: its 90 percent interval is 0.45 to 0.50 m wide where the true error is below 0.05 m. A head that gives the offset from the moved position is not: 0.005 m, and 0.14 m where the motion changed. Log score -4.71 against -0.57. | `explore/head_form_toy.py`, `explore/head_offset_toy.py` |
| Bins beat a Gaussian on the real error of a forward move: log score -4.71 against -1.59 (offset form). | `explore/head_offset_toy.py` |
| "The two movers nearest to the receiver" is a rank, not an object. The mover in a slot changes when two distances cross. | Reading of `qwm/env.py` |
| The buffer stores a target of 6 columns, and the offline file has no state of a mover. | Reading of `qwm/buffer.py` |
| The cover of the 90 percent interval cannot fail on the training distribution. In the toy tests each form covers 89 to 91 percent, the forms that fail too. | `explore/fusion_spread_toy.log`, `explore/fusion_match_toy.log` |
| The reference sums test the env only. No test held the learner equal with the switches off. | The learner before and after the P2 change gives the same parameters and the same loss after one update (a direct comparison of two checkouts). `tests/test_switches_off.py` now holds these values and the load of an old checkpoint. |
| A training at lag 1 sees few messages of age 2 to 7: 54 percent have age 1, 34 percent have age 8, and each other age has about 2 percent. At lag 4: 51 percent have age 4 and 38 percent have age 8. A closed link (46 percent of the links) keeps an entry of age 8. | A count over 150 steps, 64 envs, 4 fast movers |
| The search rule has no form, and no code gives a weight for each robot. | Reading of `qwm/search.py` |
| "Exact spread" had two meanings in this file. | Section 5.7 fixes one |

Gaps in the logic of the experiments. Each needs a decision of Munish and Logan, because it changes a
condition of `DESIGN.md` section 9 or the meaning of a locked threshold.

| Number | Gap | Evidence |
|---|---|---|
| D1 | A learned fusion removes a constant error of the scale. A module that trained with a spread 0.3 times too small has the same error (0.085) and the same cover (90 percent) as one that trained with the true spread. So the control of J4 (a spread with a wrong scale) has a meaning only if the scale changes between the training and the test. That is the case of a perception model whose confidence drifts under a shift. | `explore/fusion_scale_toy.py` |
| D2 | The head is one more loss with the state of the simulator. A gain can come from this loss with no velocity and no spread. Each compared condition needs the head, or one control has the head alone. | Both reviewers |
| D3 | `DESIGN.md` section 9.2 has no condition with a spread of a wrong scale and no condition "age only". J4 and section 9.1 name both. | Reading of `DESIGN.md` |
| D4 | In E1 a noise level that is one constant for all messages makes the spread a function of the age. The noise level must differ between the messages of one condition. | Second reviewer; `explore/head_noise_toy.py` uses such noise |
| D5 | The primary endpoint is at lag 4. The scripted headroom there is 4.8 points, so the limits of J4 are 0.5 and 1 point, which is the error of one value. At lag 8 the scripted headroom is 20 to 24 points. | `results/payload_risk_2d_moving_fast.json` |
| D6 | The list of variants of E0b is not fixed for the rule of the payload, and its margins were tuned on results. The offline data of that variant needs a scripted controller that waits. | `MOVERS.md` section 4.3 |
| D7 | The comparison with the classical filter is not fair in both directions: the filter has a memory over time, and our fusion trains on the state of the simulator. | Second reviewer; proposal L3 of `LITERATURE.md` is not decided |

Two measurements that bear on J4 itself, with a noisy velocity whose noise level differs between messages
(0.05 to 1.0 m/s):

| Level | Measure | No spread (age only) | Shuffled spread | True spread | True spread, 0.3 times | True spread, 3 times |
|---|---|---|---|---|---|---|
| The estimate (`explore/head_noise_toy.py`) | Log score of the offset head | -1.23 | -1.23 | -1.42 | -0.52 | -0.96 |
| The estimate | Cover of the 90 percent interval for the low, middle, and high third of the spread | 98, 94, 89 % | 98, 94, 89 % | 95, 94, 93 % | 65, 61, 64 % | 99, 98, 95 % |
| The decision, lag 4 (`explore/trust_margin.py`) | Team success, scripted wait rule with a margin of base + k times the spread | 0.913 | 0.899 | 0.899 | 0.910 | 0.804 |
| The decision, lag 8 | The same | 0.854 | 0.843 | 0.851 | 0.859 | 0.741 |

- At the level of the estimate the spread is more than the age, a shuffled spread equals no spread, and a
  wrong scale at the test breaks the cover. This is what J4 hopes for.
- At the level of the decision the true spread gives no gain over one tuned margin, at lag 4 and at lag
  8. A spread that is too small costs nothing. Only a spread that is 3 times too large costs success (9
  to 11 points, by waiting). In the decision test a constant spread with its own tuned factor gives 0.909
  (lag 4) and 0.846 (lag 8).
- Limits of the decision test: a scripted rule, a margin that is linear in the spread, a new noise draw
  at each step, one tuning seed. A trained agent or another rule can differ. But the test gives no
  support to "a calibrated spread raises team success" in this task, and E1 hopes for the reverse
  pattern (a spread that is too small is worse than none).

### 5.7 What changes in the proposal

1. P2, second form. The record features stay in the arena frame, as in the first form. They gain the
   velocity in the arena and the told spread. A small network inside the fusion module turns the
   features into the input of the keys and values. The table of latents does not change, so the world
   model and the search see the latents of today. The module is inside `fuse`, so the target copy and
   the optimizer cover it.
2. P3, the head. It is a head for each report, after the fusion. Its input is the belief of the
   receiver and the features of one report. Its output is the offset of the true position from the
   moved position, in bins that are fine near zero. The target follows the object of the report (the
   buffer stores which mover a record slot holds), not a rank.
3. One definition. The told spread is the spread of the estimate after the forward move, by the formula
   of `DESIGN.md` section 4.2. With the exact velocity it is zero. The spread of the head is the spread
   of the moved position. It is not zero, and it is what a decision reads.
4. The test of the head, before any team result: the log score against the same head with the age only
   and with a shuffled spread; the cover in thirds of the told spread and for each age, with the count
   of training rows for each age; a wrong scale at the test only, and in the training and the test.
5. A test in the repository that holds the learner equal with the switches off, and the load of an old
   checkpoint. Done: `tests/test_switches_off.py`.
6. Not in the form yet: the rule of the search. Its form waits for D1 and for the result of item 4.

The second form did not get a second review. It should get one after the decisions D1 to D7, because
they change it.

## 6. Failure modes

| Failure | What the reader sees | What the system does |
|---|---|---|
| A switch changes a result when it is off | The tests with the reference sums fail | No run starts before the tests pass. |
| A checkpoint without the record is loaded with the record on, or the reverse | `train.py` and `evaluate.py` compare the widths and stop with a message | The config of the checkpoint decides the widths. |
| The env options of an evaluation differ from those of the training | The width check stops, or `run.env` of the run folder shows the difference | `e0b_queue.sh` sets both from one job name. |
| The forward move is wrong (a sign, a scale, a frame) | A test fails: for a mover with a constant velocity the moved position must equal the true position at lag 1, 4, and 8 | Fix before any training. |
| The first frames of an episode repeat, so the velocity of the sender reads zero | No error. The record of the first step has a small error for a moving sender. | Accepted. The age is zero at an episode start. |

## 7. Tests before any training

- With both switches off: the full test suite passes, with the reference sums of `tests/test_movers.py`.
- P1: the record columns equal the true relative velocities in a scene set by hand. An object that the
  robot does not see has zero columns.
- P2: the moved position equals the true position for a mover with a constant velocity at lag 1, 4,
  and 8, and for a sender that moves.
- A smoke run of `e0b_queue.sh` with each new condition.

## 8. Conditions of E0b after this design

| Condition | Training | Evaluation |
|---|---|---|
| hold | base checkpoint (lag 1) | lag 1, 2, 4, 8 without the roll |
| roll | base checkpoint (lag 1) | lag 1, 2, 4, 8 |
| roll, trained at the lag | one training at lag 2, 4, 8 | its own lag |
| P1 | one training, `object_record` on | lag 1, 2, 4, 8 |
| P1 and P2 | waits for the decision of section 5 (the code of the first form exists) | lag 1, 2, 4, 8 |
| P1 and P2 and P3 | waits for the decision of section 5 | |

`DESIGN.md` measures the headroom against the better of the two rolls at lag 4.
