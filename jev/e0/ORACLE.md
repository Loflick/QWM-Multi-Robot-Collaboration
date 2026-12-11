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

With a log score on the position, the present module uses the spread as well as the exact rule.

### 5.3 A wrong scale of the spread does not move the fused position. It moves the fused confidence.

The same toy, with the spread 0.3 times too small or 3 times too large at the test:

| Scale of the spread | Error (rms) | The 90 percent interval covers |
|---|---|---|
| 0.3 | 0.090 to 0.092 | 22 to 29 % |
| 1 | 0.085 | 90 % |
| 3 | 0.119 to 0.155 | 100 % |

A weight by confidence depends on the ratio of the spreads, and a common factor leaves the ratio as it
is. So the control of J4 (a spread with a wrong scale) has an effect on the team only if a decision
reads the confidence of the fused estimate in metres. In `DESIGN.md` only the search weight does, as
one number for all objects. This is the point of proposal L6 of `LITERATURE.md`.

### 5.4 P2 as built cannot find the same object in two messages

Each sender orders its movers by its own distance. The fusion features of P2 go into the keys and
values of the attention through one linear layer. A toy test (`explore/fusion_match_toy.py`): 5 senders
report their 2 nearest of 4 objects, and the task is the position of the object nearest to the receiver.

| Form | Median error | Error over 0.2 |
|---|---|---|
| The reports as raw features, one token for each sender (P2 as built) | 0.234 | 56 % |
| The reports as raw features, one token for each report | 0.257 | 62 % |
| A small network before the attention, one token for each sender | 0.082 | 25 % |
| A small network before the attention, one token for each report | 0.069 | 22 % |
| A reference that knows which report is which object | 0.037 | 4 % |

The missing part is a non-linear step on the record before the attention. The count of tokens matters
less. P2 as built also gives the receiver no velocity of a reported object, so the receiver knows
where the object is now and not where it goes.

Limits of the two toy tests: one seed, a small task, no latent of a real team.

Two more facts. A pusher or a gripper does not see 54 % of the movers that are within 1.5 m of the
payload, so the messages carry this knowledge (`explore/near_mover_sight.py`). No robot sees such a
mover in 3.4 % of the cases, so a memory over time matters little here.

### 5.5 Proposal

Decided on 2026-12-11: Munish accepts this proposal, with one condition: it is tested for more gaps
before the build. Section 5.6 will hold the result of that test. No build starts before it.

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
