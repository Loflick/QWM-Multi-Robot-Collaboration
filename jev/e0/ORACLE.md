# The oracle path of E0b: design before the code

Date: 2026-12-11. State: P1 and P2 are a design to build. P3 has one open point for Munish and Logan.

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

## 5. P3: the spread as a trust signal (one open point)

`DESIGN.md`: "The spread after the forward move joins the age as a fusion feature and scales the weight
of the imagined value in the search."

With the oracle of E0b the spread is zero. Then P3 gives the agent three columns of zeros and a search
weight that does not change. A training of "P1 and P2 and P3 with the exact spread" is equal to "P1 and
P2" up to the noise of a training. So E0b cannot test P3.

E1 adds noise to the velocity at evaluation and gives the planner a spread. An agent that saw only a
zero spread in its training has no learned use for it. So the plan "E1 is evaluation only, on the
checkpoints of E0b" does not hold for the fusion part of P3.

Open point for Munish and Logan. A proposal: train the P3 condition with noise on the oracle velocity,
with a level drawn for each episode from the five levels of E1, and give the exact spread of that
level. Then E1 evaluates in the distribution of the training. The search rule needs a form too, for
example `beta * 1 / (1 + (spread / s0)^2)`, with `s0` fixed before the run. Proposal L6 of
`LITERATURE.md` asks that the rule uses the size of the spread, and this form does.

Until the decision, E0b runs P1 and "P1 and P2". The P3 condition is not built.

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
| P1 and P2 | one training, both switches on | lag 1, 2, 4, 8 |
| P1 and P2 and P3 | waits for the decision of section 5 | |

`DESIGN.md` measures the headroom against the better of the two rolls at lag 4.
