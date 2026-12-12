# E0: the experiments before a perception model exists

`DESIGN.md` section 8 defines E0a, E0b, and E1. This folder holds their code and their results.

| File | Content |
|---|---|
| `train_checkpoints.sh` | Trains the QWM belief checkpoints that E0a reads (the steps of `scripts/run_all.sh`) |
| `e0a_forward_move.py` | E0a: the error of a stale estimate after each kind of forward move |
| `results/e0a_<sim>_s<seed>.json` | The results of E0a, with intervals |
| `MOVERS.md` | The design of the mover option for E0b, with two points to decide |
| `scripted_headroom.py` | A test without training: does the scripted team gain from the knowledge of where a mover is now? |
| `results/scripted_headroom_2d*.json` | Its results on `2d` |

## E0a: result on `2d` and `2d_momentum` (2026-12-11)

State: done for `2d` and `2d_momentum` on the first machine, training seed 0. The `mjlab` part waits
for the second machine (`LOGAN.md` section 6). No selection, no stop rule: this read tells E0b where to
look.

### Setting

- Checkpoints: trained on the first machine with `train_checkpoints.sh` (12,000 steps, seed 0, the
  defaults of the repository). Evaluation success in training: 0.547 (`2d`) and 0.418 at the best
  step (`2d_momentum`). They are not the checkpoints of run1.
- For each lag the team runs with messages of that age: 256 envs, 300 steps, evaluation seed 2000, the
  search at depth 2. The script then takes 16,384 rows and reads each entry that a receiver holds with
  exactly that age.
- "fresh" is the encoding of the sender at the present step. "hold" is the stale encoding. "QWM roll"
  is the forward correction of `qwm/belief.py`. "velocity" adds the lag times 0.1 s times the exact
  relative velocity to the stale position.
- "past step" is the velocity of the step before the message, which two frames can show. "next step"
  is the velocity of the step after the message, which needs the action of the sender.
- The values are mean errors in metres. The JSON files hold a bootstrap interval over envs for each
  value. The intervals are narrow (about 0.002 to 0.008 m on each side for the error of hold).

### The payload relative to the sender, when the sender saw the payload

Read through the decoder of the world model. The error of "fresh" is the floor of the decoder.

`2d`:

| Lag | fresh | hold | QWM roll | velocity, past step | velocity, next step |
|---|---|---|---|---|---|
| 1 | 0.103 | 0.131 | 0.121 | 0.111 | 0.106 |
| 2 | 0.102 | 0.183 | 0.155 | 0.124 | 0.112 |
| 4 | 0.102 | 0.299 | 0.242 | 0.167 | 0.142 |
| 8 | 0.096 | 0.423 | 0.399 | 0.297 | 0.255 |

`2d_momentum`:

| Lag | fresh | hold | QWM roll | velocity, past step | velocity, next step |
|---|---|---|---|---|---|
| 1 | 0.100 | 0.140 | 0.119 | 0.122 | 0.103 |
| 2 | 0.096 | 0.199 | 0.147 | 0.143 | 0.119 |
| 4 | 0.095 | 0.333 | 0.225 | 0.224 | 0.178 |
| 8 | 0.094 | 0.487 | 0.380 | 0.481 | 0.412 |

The part of the staleness error that each forward move removes (the error of hold minus the error of
fresh is 100 percent):

| Simulator | Lag | QWM roll | velocity, past step | velocity, next step |
|---|---|---|---|---|
| `2d` | 2 | 34 % | 73 % | 87 % |
| `2d` | 4 | 29 % | 67 % | 80 % |
| `2d` | 8 | 7 % | 38 % | 51 % |
| `2d_momentum` | 2 | 50 % | 55 % | 77 % |
| `2d_momentum` | 4 | 45 % | 46 % | 65 % |
| `2d_momentum` | 8 | 27 % | 2 % | 19 % |

### The forward move alone (exact stale position as the start)

| Simulator | Object | Move | Lag 1 | Lag 2 | Lag 4 | Lag 8 |
|---|---|---|---|---|---|---|
| `2d` | payload relative to the sender | hold | 0.085 | 0.166 | 0.320 | 0.481 |
| `2d` | payload relative to the sender | velocity, past step | 0.024 | 0.048 | 0.106 | 0.254 |
| `2d` | payload relative to the sender | velocity, next step | 0.000 | 0.024 | 0.075 | 0.211 |
| `2d` | the sender itself | hold | 0.096 | 0.188 | 0.360 | 0.570 |
| `2d` | the sender itself | velocity, past step | 0.025 | 0.050 | 0.112 | 0.275 |
| `2d_momentum` | payload relative to the sender | hold | 0.098 | 0.182 | 0.346 | 0.526 |
| `2d_momentum` | payload relative to the sender | velocity, past step | 0.045 | 0.081 | 0.178 | 0.443 |
| `2d_momentum` | the sender itself | hold | 0.108 | 0.202 | 0.387 | 0.599 |
| `2d_momentum` | the sender itself | velocity, past step | 0.046 | 0.080 | 0.181 | 0.449 |

The value 0.000 at lag 1 with the velocity of the next step is exact by construction. It is the test
that the indices of the script are correct.

### Facts

1. In `2d` an exact velocity gives a much better forward move than the present QWM roll. At lag 4 the
   roll removes 29 percent of the staleness error and the velocity of the past step removes 67 percent.
2. In `2d_momentum` the roll is as good as the velocity of the past step up to lag 4, and better at
   lag 8 (0.380 against 0.481 m).
3. The roll makes the read worse when the sender did not see the payload. In `2d` at lag 4 the error
   is 1.609 m after the roll against 1.261 m for hold. In these entries the read is wrong by about 1 m
   also with a fresh encoding, because the sender does not know where the payload is.
4. A stale position is wrong by 0.3 m or more at lag 4 without a forward move. The success radius of
   the task is 0.3 m and the robot radius is 0.2 m.
5. A linear probe does not read the own position of the sender from its latent: the error is 2.2 to
   2.4 m with a fresh encoding. So the tables give the sender only with the exact start. A receiver
   that needs the position of a teammate cannot get it from the message latent with a linear read.
6. At lag 8, 94 percent of the entries have the age 8, against about 51 percent at the other lags. The
   message table of QWM caps each age at 8, so the entries of lag 8 include links that were down.

### What it means for E0b

- `DESIGN.md` expected "the QWM roll is close to the oracle move for the payload in `2d`", with a gap in
  `2d_momentum`. The result is the opposite: the gap is in `2d`, and in `2d_momentum` the roll and the
  velocity are equal up to lag 4.
- The failure mode "the present QWM roll equals the oracle move" (`DESIGN.md` section 12) does not hold
  for the estimate in `2d`. It holds in `2d_momentum` up to lag 4.
- A better estimate is not a better team. The stored results of run1 show no loss of team success from
  lag 1 to lag 4 in the present task (`MOVERS.md` section 2). E0b must show that the team needs the
  estimate. That is the reason for the movers.
- Fact 3 gives a second thing to test in E0b: a message from a sender that did not see the object. The
  present roll harms it.

### Limits

- One training seed. The checkpoints have a lower success than those of run1, and the policy decides
  which states the team visits.
- The velocity is exact (a difference of the true positions). A perception model has an error.
- The read of the payload goes through the decoder, which has an error of about 0.10 m with a fresh
  encoding. The decoder was trained on fresh encodings, not on rolled ones.
- A mean over all entries hides the direction of the error. The JSON files hold the median and the
  90th percentile.
- The result files name the commit `53d7b53`. The script of this commit differs from it only in how it
  records the paths.

### How to run it

From a run folder that holds `checkpoints/belief_best.pt`:

```
QWM_SIM=2d <python of the QWM environment> <repository>/jev/e0/e0a_forward_move.py \
    --ckpt checkpoints/belief_best.pt --out <repository>/jev/e0/results/e0a_2d_s0.json
```

`--smoke` runs a check of one minute on the CPU. `--policy mean` uses the mean action in place of the
search.

## A test without training: the scripted team and the movers (2026-12-11)

State: done on `2d`. This is not E0b, and it has no rule of the design. It is a cheap look before
many trainings, and it tests the mover design that `MOVERS.md` recommended (cost rule B, sensing R1
and R2).

### Setting

- `2d`, 4 movers, the scripted controller with noise 0.2, 3,072 first episodes for each value (1,024
  envs, 3 seeds). The standard error of one value is 0.004 to 0.008.
- The cost rule: a robot that a mover hits cannot act for 10 steps (`mover_stun=10`).
- One rule is added to the controller: a robot steps aside if it believes that a mover comes within a
  margin in the next steps. The belief is "none" (no rule), "exact" (each mover, true state), "hold"
  (a mover that the robot does not see itself is known from a message of L steps ago), or "forward"
  (the same, moved forward with the exact old velocity).
- The script favours the messages: a message exists if any teammate saw the mover L steps ago, and the
  velocity in it is exact.

### Result

Success without movers: 0.987.

| Movers | No cost rule, no step aside | Cost rule, no step aside |
|---|---|---|
| slow (0.3 to 0.6 m/s) | 0.968 | 0.861 |
| fast (0.9 to 1.5 m/s) | 0.982 | 0.896 |

The step-aside rule, fast movers, cost rule on. The first rule is the one that `MOVERS.md` proposed.

| Rule | exact | R1 (3 m), lag 8: hold / forward | R2 (1 m), lag 4: hold / forward | R2 (1 m), lag 8: hold / forward |
|---|---|---|---|---|
| Each robot, margin 0.65 m, 6 steps ahead | 0.840 | 0.836 / 0.806 | 0.839 / 0.839 | 0.813 / 0.823 |
| A: only a robot that does not work on the payload | 0.904 | 0.904 / 0.901 | 0.894 / 0.908 | 0.883 / 0.910 |
| B: each robot, and it does not let go | 0.852 | 0.855 / 0.831 | 0.860 / 0.858 | 0.825 / 0.848 |
| C: each robot, margin 0.5 m, 3 steps ahead | 0.937 | 0.937 / 0.926 | 0.937 / 0.933 | 0.926 / 0.923 |
| D: A and C together | 0.929 | 0.929 / 0.930 | 0.929 / 0.932 | 0.924 / 0.932 |

The value with no step aside is 0.896 in each row.

Longer lags, because robot teams in the literature name delays of 0.5 to 2 s (fast movers, cost rule
on, short range R2; hold / forward):

| Rule | none | exact | lag 8 (0.8 s) | lag 16 (1.6 s) | lag 32 (3.2 s) |
|---|---|---|---|---|---|
| A | 0.896 | 0.904 | 0.883 / 0.910 | 0.873 / 0.909 | 0.899 / 0.913 |
| C | 0.896 | 0.937 | 0.926 / 0.923 | 0.890 / 0.908 | 0.897 / 0.918 |

### Facts

1. A mover that only blocks costs the scripted team 0.5 to 2 points. With the cost rule it costs 9 to
   13 points. So the cost rule is necessary for the movers to matter.
2. The step-aside rule that `MOVERS.md` proposed makes the team worse than no rule (0.840 against
   0.896), also with exact knowledge. It avoids the hits (0.18 against 2.10 hits in 100 robot steps),
   but the robots leave their work too often.
3. The best of four variants gains 4.1 points with exact knowledge (0.937 against 0.896). This is the
   most that the knowledge of the movers gave this controller. The threshold of J0 is 5 points.
4. With the present ranges (R1) the lag has no effect, as `MOVERS.md` expected.
5. With the short range (R2) the lag has a small effect. "forward" against "hold" is 0 to 1.4 points at
   lag 4 and 0 to 2.7 points at lag 8. The largest value is in variant A.
6. A longer lag does not make the knowledge worth more. "forward" against "hold" is at most 3.6
   points (rule A, lag 16). An old message that is not moved forward becomes useless, not harmful: at
   lag 32 "hold" is equal to no rule.
7. The variants and the longer lags were chosen after the first result, on the same episodes. They are
   a look at the design of the task, not a test.

### What it means

- Cost rule B with a step-aside rule does not give the headroom that J0 needs, at the level of the
  scripted controller. A robot can step aside late, from what it senses itself, so old knowledge about a
  mover far away has little use.
- A trained agent can do better than this hand-made rule. But the actor of QWM clones the scripted
  controller, so a large gain from training alone is not probable.
- The knowledge of where a mover will be matters when the team must commit for seconds. The payload is
  slow (about 0.5 m/s). A rule that puts the payload at risk (option C of `MOVERS.md`) asks for this
  kind of knowledge. It is not tested yet.


## The payload at risk, and the late view: two more tests without training (2026-12-11)

Munish asked for all three options of the first test: a rule that puts the payload at risk (option 1),
E0b as designed (option 2, `e0b_queue.sh`, in progress), and a change of where the delay enters (option 3).
This section holds options 1 and 3. Scripts: `payload_risk.py` and `scripted_headroom.py --late`.

Setup: `2d`, 4 movers, the scripted controller with a rule that waits for a gap, the exact velocity.
Each value is the success of 3,072 first episodes (seeds 1000 to 1002). The margin and the look-ahead
of each belief are selected on another seed (2000). The standard error of a value is 0.003 to 0.009.

### Option 1, as `MOVERS.md` wrote it: any touch of the payload fails the episode

| Movers | No avoidance | Exact knowledge |
|---|---|---|
| Slow | 0.631 | 0.628 |
| Fast | 0.324 | 0.317 |

Knowledge has no use here. The payload rests in about 3 of 4 touches, it is slower than a fast mover,
and a wait does not take it out of a path. Source: `results/payload_risk_2d_any_limits.json`.

### Option 1, repaired: a touch counts only in a step in which the team moves the payload

The env reports the two facts (`payload_hit`, `payload_driven`). The script applies the rule.

| Belief | Fast, 3 m range | Fast, 1 m range | Slow, 3 m range | Slow, 1 m range |
|---|---|---|---|---|
| No avoidance | 0.548 | 0.548 | 0.727 | 0.727 |
| Own sensing only | 0.648 | 0.617 | 0.760 | 0.749 |
| Exact knowledge | 0.973 | 0.973 | 0.954 | 0.954 |
| Message of lag 4, as it is (hold) | 0.893 | 0.883 | 0.926 | 0.921 |
| Message of lag 4, moved forward | 0.941 | 0.921 | 0.937 | 0.930 |
| Message of lag 8, as it is | 0.680 | 0.680 | 0.856 | 0.854 |
| Message of lag 8, moved forward | 0.918 | 0.878 | 0.924 | 0.912 |
| Gain of the forward move, lag 4 | +4.8 | +3.8 | +1.1 | +0.9 |
| Gain of the forward move, lag 8 | +23.8 | +19.8 | +6.8 | +5.8 |

Sources: `results/payload_risk_2d_moving_fast.json`, `results/payload_risk_2d_moving_slow.json`.

### Option 3: the own view of a robot is as old as a message

Each robot knows a mover only as the team saw it L steps ago (`--late`). Fast movers, 3 m range.

| Rule of the task | Lag | As it is | Moved forward | Gain |
|---|---|---|---|---|
| Payload rule | 1 | 0.948 | 0.950 | +0.2 |
| Payload rule | 2 | 0.947 | 0.948 | +0.1 |
| Payload rule | 4 | 0.904 | 0.935 | +3.1 |
| Payload rule | 8 | 0.695 | 0.900 | +20.5 |
| Stun rule (margin 0.5 m, 3 steps) | 4 | 0.908 | 0.922 | +1.4 |
| Stun rule | 8 | 0.883 | 0.893 | +1.0 |

Sources: `results/payload_risk_2d_late_fast.json`, `results/scripted_headroom_2d_late_C.json`.

### Facts

1. With the repaired rule the movers matter (43 points with fast movers), and knowledge decides.
2. Own sensing gives 10 of these 43 points. A pusher or a gripper does not see 54 percent of the movers
   near the payload (`explore/near_mover_sight.log`). The messages carry most of the knowledge.
3. The gain of the forward move grows with speed times lag: 1.1, 4.8, 6.8, and 23.8 points for slow at
   lag 4, fast at lag 4, slow at lag 8, and fast at lag 8.
4. At lag 4 with fast movers the gain is 4.8 points with a standard error of about 0.8. It is at the
   limit of J0 (5 points), not clearly above it.
5. Option 3 gives no more headroom than option 1 (3.1 against 4.8 points at lag 4). With the stun rule
   it gives 1.0 to 1.4 points. So the rule of the task matters, not where the delay enters.

### Limits

- A scripted rule, with a margin that is tuned for each belief. A trained agent can differ.
- The velocity is exact. `ORACLE.md` section 5.6 holds a test with a noisy velocity and a spread.
- A message exists if any robot saw the mover L steps ago. The range and the occlusion of a link are
  not applied.
- Each old message has the age L. In QWM 34 to 38 percent of the entries have the age 8 at each lag,
  because a closed link keeps an entry of that age (`ORACLE.md` section 5.6).
- The repaired rule and the margins came after the first results. If this rule becomes a variant of
  E0b, the list of variants and the margins must be fixed before its first training.

## E0b: the base condition of the four variants, training seed 0 (2026-12-11)

This is the first part of E0b (`DESIGN.md` section 8). It has no velocity yet. It shows what an old
message costs a trained team, and what the present QWM roll gives back.

### Setting

- One training for each variant at lag 1, 12,000 steps, seed 0. The movers block only (no stun rule,
  no payload rule). Slow movers have 0.3 to 0.6 m/s, fast movers 0.9 to 1.5 m/s. Four movers.
- The evaluation uses the best checkpoint, search depth 2, and 2,048 episodes in each cell (the same
  episodes in each cell of a variant). "hold" uses an old message as it is. "roll" is the present QWM
  roll.
- The interval is a paired bootstrap of 95 percent with 4,000 draws.
- The checkpoints of `2d` and `2d_momentum` are those of E0a (commit `5fffa0a`). The checkpoints of the
  movers come from commit `9b8161b`. `tests/test_switches_off.py` shows that the learner of the two
  commits is the same when the new switches are off.

### Result

Team success:

| Variant | Row | lag 1 | lag 2 | lag 4 | lag 8 |
|---|---|---|---|---|---|
| `2d` | hold | 0.828 | 0.804 | 0.690 | 0.615 |
| `2d` | roll | 0.839 | 0.806 | 0.652 | 0.528 |
| `2d_momentum` | hold | 0.542 | 0.512 | 0.395 | 0.337 |
| `2d_momentum` | roll | 0.557 | 0.502 | 0.373 | 0.318 |
| movers slow | hold | 0.814 | 0.801 | 0.708 | 0.588 |
| movers slow | roll | 0.849 | 0.857 | 0.713 | 0.555 |
| movers fast | hold | 0.513 | 0.497 | 0.430 | 0.346 |
| movers fast | roll | 0.518 | 0.556 | 0.451 | 0.343 |

Roll minus hold, in points, with the interval:

| Variant | lag 1 | lag 2 | lag 4 | lag 8 |
|---|---|---|---|---|
| `2d` | +1.1 (-0.6 to +2.8) | +0.2 (-1.8 to +2.2) | -3.9 (-6.0 to -1.7) | -8.6 (-10.7 to -6.6) |
| `2d_momentum` | +1.4 (-1.0 to +3.9) | -0.9 (-3.4 to +1.7) | -2.2 (-4.6 to +0.2) | -1.9 (-4.2 to +0.4) |
| movers slow | +3.5 (+1.7 to +5.2) | +5.6 (+3.8 to +7.5) | +0.5 (-1.6 to +2.5) | -3.3 (-5.7 to -1.0) |
| movers fast | +0.4 (-1.8 to +2.6) | +5.9 (+3.7 to +8.2) | +2.1 (-0.2 to +4.5) | -0.3 (-2.4 to +1.8) |

Source: `results/e0b_s0.json`, written by `e0b_table.py`.

### Facts

1. An old message costs team success in each variant. From lag 1 to lag 4 the roll loses 18.8 points
   in `2d`, 18.4 in `2d_momentum`, 13.6 with slow movers, and 6.7 with fast movers. To lag 8 it loses
   31.1, 23.8, 29.4, and 17.5 points. Hold loses 13.8, 14.8, 10.6, and 8.3 points to lag 4.
2. The loss is not caused by the movers. It is largest without movers.
3. The present roll helps only with movers and only at a short lag: 5.6 and 5.9 points at lag 2. At
   lag 4 no interval lies above zero.
4. In `2d` the present roll is worse than hold at lag 4 (3.9 points) and at lag 8 (8.6 points). With
   slow movers it is worse at lag 8 (3.3 points). This agrees with fact 3 of E0a: the roll harms a
   message from a sender that did not see the object.
5. Withdrawn. The first text said that fast movers cost the trained team 32 points at lag 1 (0.518
   against 0.839 in `2d`). A second training of the same variant reaches 0.833 (next section), so the
   low value belongs to one training, not to the variant.

### What it means

- `MOVERS.md` section 2 states that the present task has no headroom, from the stored `mjlab` result
  (0 to 2 points between lag 1 and lag 4). That statement does not hold for these `2d` teams. They
  lose 14 to 19 points.
- The room is not yet headroom for a velocity. Each team was trained at lag 1 and tested at lag 4, so
  the loss can come from the lag mismatch. `DESIGN.md` section 12 names this failure mode. The rows
  "trained at the lag of the test" decide it; the next section holds them for lag 4.
- J0 compares the velocity conditions with the better of the two QWM rolls at lag 4. No velocity
  condition has run. This table gives no verdict on J0.
- `DESIGN.md` expected no gain in `2d` and the largest gain with fast movers. The room has the
  opposite order: largest in `2d` and `2d_momentum`, smallest with fast movers.

### Limits

- One training seed. Five seeds are the rule for a claim.
- The success of the `2d_momentum` and the fast mover teams is near 0.5 at lag 1. A team that fails for
  other reasons has less to lose to an old message.
- The `mjlab` result and this result differ in the simulator and in the training. The comparison of
  the two does not isolate one cause.

## E0b: teams trained at lag 4, training seed 0 (2026-12-11)

### Setting

- One more training for each variant, at lag 4. The seed, the offline data, the steps, and the commit
  (`9b8161b`) are those of the base condition. The lag is the only difference.
- The evaluation is at lag 4, with the roll and with hold, on the same 2,048 episodes as the base rows.

### Result

Team success with the present roll, and for the lag 4 team also with hold:

| Variant | lag 1 team at lag 1 | lag 1 team at lag 4 | lag 4 team at lag 4 | lag 4 team at lag 4, hold |
|---|---|---|---|---|
| `2d` | 0.839 | 0.652 | 0.845 | 0.763 |
| `2d_momentum` | 0.557 | 0.373 | 0.568 | 0.581 |
| movers slow | 0.849 | 0.713 | 0.771 | 0.781 |
| movers fast | 0.518 | 0.451 | 0.833 | 0.785 |

The lag 4 team minus the lag 1 team, both at lag 4, in points: +19.3 (+16.7 to +21.8) in `2d`, +19.5
(+16.7 to +22.2) in `2d_momentum`, +5.8 (+3.4 to +8.1) with slow movers, +38.3 (+35.9 to +40.7) with
fast movers. The standard error of one cell is about 0.01.

The last training evaluation (no search, at the lag of the training) of the lag 1 team and of the lag 4
team: 0.547 and 0.594 in `2d`, 0.402 and 0.309 in `2d_momentum`, 0.719 and 0.645 with slow movers,
0.562 and 0.699 with fast movers.

Source: `results/e0b_s0.json` (rows "roll" and "roll@lag"). The hold value of the lag 4 team is in the
run folder only (`results/e0b/depth2_lag4_hold.json`).

### Facts

1. In `2d` and `2d_momentum` the lag 4 team has at lag 4 the success of the lag 1 team at lag 1 (0.845
   against 0.839, and 0.568 against 0.557). The training at the lag of the test removes the full loss.
2. With fast movers the lag 4 team reaches 0.833 at lag 4. That is the level of `2d` without movers, and
   31 points above the lag 1 team at lag 1. The two trainings differ only in the lag.
3. With slow movers the lag 4 team has 0.771. That is 7.8 points below the lag 1 team at lag 1. Fact 2
   shows that two trainings of one variant can differ by 31 points, so one seed does not show a loss.
4. For the lag 4 team the present roll gives 8.2 points over hold in `2d` and 4.8 points with fast
   movers. In the other two variants the difference is about one point, the size of the standard error.

### What it means

- `DESIGN.md` section 12 names this failure mode: the training at the test lag removes the loss, so the
  loss came from the lag mismatch and not from missing information. Its action is "Stop, as for J0".
  The failure mode holds at lag 4 in `2d` and `2d_momentum`. With fast movers no loss shows. With slow
  movers the result is open.
- J0 measures a velocity condition against the better of the two QWM rolls. At lag 4 the better roll
  is the lag 4 team in each variant. A velocity condition needs 0.895, 0.618, 0.821, and 0.883 to pass
  with 5 points.
- The condition `p1` of the queue trains at lag 1. At lag 4 it has the lag mismatch, so it is not the
  like condition of the lag 4 team. A `p1` team trained at lag 4 is not in the queue.
- The result agrees with the scripted tests. Movers that only block leave little use for knowledge
  (`MOVERS.md` section 4.2a). The scripted tests found a use only under the payload rule "moving",
  which is not a variant of E0b (`ORACLE.md` section 5.6, decision D6).
- The teams trained at lag 8 show if lag 8 has room. The queue ran them before the velocity
  conditions, so that the endpoint can be fixed before a velocity result exists. The next section
  holds them.

### Limits

- One training seed for each cell. Two trainings of one variant differ by up to 31 points. Each
  comparison between two trainings has this noise, and five seeds are the rule for a claim.
- The training evaluations still rise at 12,000 steps in some runs. A longer training can change the
  order.
- `train.py` takes the best checkpoint by the training evaluation, which runs at the lag of the
  training.

## E0b: teams trained at lag 8, training seed 0 (2026-12-11)

### Setting

- One more training for each variant, at lag 8, from commit `c014745`. The learner code of this commit
  is that of the present branch, and `tests/test_switches_off.py` shows that it equals the learner of
  `9b8161b` when the new switches are off.
- The evaluation is at lag 8, with the roll and with hold, on the same 2,048 episodes.

### Result

Team success of a team that is trained and tested at the same lag, with the present roll:

| Variant | lag 1 | lag 4 | lag 8 | lag 8, hold | Best of lag 1 and lag 4, minus lag 8 |
|---|---|---|---|---|---|
| `2d` | 0.839 | 0.845 | 0.785 | 0.798 | 6.0 points |
| `2d_momentum` | 0.557 | 0.568 | 0.571 | 0.626 | none |
| movers slow | 0.849 | 0.771 | 0.717 | 0.741 | 13.2 points |
| movers fast | 0.518 | 0.833 | 0.758 | 0.596 | 7.5 points |

The lag 8 team minus the lag 1 team, both at lag 8, in points: +25.7 (+23.1 to +28.1) in `2d`, +25.3
(+22.6 to +28.0) in `2d_momentum`, +16.2 (+13.7 to +18.9) with slow movers, +41.6 (+38.9 to +44.1) with
fast movers.

Source: `results/e0b_s0.json`. The hold values of the lag 8 teams are in the run folders only.

### Facts

1. The training at lag 8 removes most of the loss of the lag 1 team at lag 8, but not all of it. A
   loss of 6.0, 13.2, and 7.5 points remains in `2d`, with slow movers, and with fast movers. In
   `2d_momentum` no loss remains.
2. With hold in place of the roll, the lag 8 team is better in three variants: by 1.3 points in `2d`,
   by 5.5 in `2d_momentum`, and by 2.4 with slow movers. With hold the remaining loss is 4.7 points in
   `2d` and 10.8 with slow movers.
3. With fast movers the roll gives the lag 8 team 16.2 points over hold. This is the one cell in which
   the present forward correction has a large use.
4. Success falls with the lag in the two variants with the cleanest rows: `2d` has 0.839, 0.845, 0.785
   and slow movers have 0.849, 0.771, 0.717 at lag 1, 4, 8.

### What it means

- Lag 8 has more room than lag 4: 5 to 13 points in three variants, against 8 points in one variant
  at lag 4. Each number comes from one training seed, and two trainings of one variant differ by up
  to 31 points. So the room at lag 8 is a sign, not a result.
- The room is the most that a velocity can recover. J0 needs 5 points. In `2d` a velocity must
  recover five of the six points, with fast movers two thirds, with slow movers 40 percent.
- The better comparison for a velocity condition at lag 8 is the lag 8 team with hold or with the
  roll, whichever is higher. `DESIGN.md` names only the two rolls.
- The next trainings are a second seed of the base, lag 4, and lag 8 conditions. They measure the
  noise between two trainings, which decides how to read each number above.

### Limits

- The limits of the lag 4 section hold here.
- The message table caps the age at 8, so at lag 8 a late message and a message from a closed link
  have the same age (fact 6 of E0a).

## E0b: the second training seed (2026-12-12)

### Setting

- Seed 1 of the base, lag 8, and lag 4 conditions, from commit `c014745`. The offline data have the
  seed 1 too. The evaluation uses the same 2,048 episodes as for seed 0.
- Done on 2026-12-12: slow movers, fast movers, and `2d` at 00:35, and `2d_momentum` at 05:20. The
  facts below were written before the `2d_momentum` set ended.
- A difference in this section comes from the table values with three decimals.

### Result

Team success with the present roll, seed 0 / seed 1:

| Variant | Team | lag 1 | lag 2 | lag 4 | lag 8 |
|---|---|---|---|---|---|
| `2d` | trained at lag 1 | 0.839 / 0.840 | 0.806 / 0.839 | 0.652 / 0.690 | 0.528 / 0.586 |
| `2d` | trained at the lag of the test | | | 0.845 / 0.874 | 0.785 / 0.668 |
| `2d_momentum` | trained at lag 1 | 0.557 / 0.628 | 0.502 / 0.572 | 0.373 / 0.483 | 0.318 / 0.283 |
| `2d_momentum` | trained at the lag of the test | | | 0.568 / 0.607 | 0.571 / 0.597 |
| movers slow | trained at lag 1 | 0.849 / 0.823 | 0.857 / 0.848 | 0.713 / 0.737 | 0.555 / 0.635 |
| movers slow | trained at the lag of the test | | | 0.771 / 0.777 | 0.717 / 0.765 |
| movers fast | trained at lag 1 | 0.518 / 0.867 | 0.556 / 0.888 | 0.451 / 0.846 | 0.343 / 0.815 |
| movers fast | trained at the lag of the test | | | 0.833 / 0.775 | 0.758 / 0.812 |

Team success with hold for the teams that are trained at the lag of the test, seed 0 / seed 1:

| Variant | lag 4 | lag 8 |
|---|---|---|
| `2d` | 0.763 / 0.837 | 0.798 / 0.739 |
| `2d_momentum` | 0.581 / 0.606 | 0.626 / 0.604 |
| movers slow | 0.781 / 0.714 | 0.741 / 0.757 |
| movers fast | 0.785 / 0.790 | 0.596 / 0.787 |

Loss in points: the lag 1 team at lag 1, minus the better of the two roll teams at the lag. This is
the room that J0 measures a velocity against. Seed 0 / seed 1:

| Variant | lag 4 | lag 8 |
|---|---|---|
| `2d` | -0.6 / -3.4 | 5.4 / 17.2 |
| `2d_momentum` | -1.1 / 2.1 | -1.4 / 3.1 |
| movers slow | 7.8 / 4.6 | 13.2 / 5.8 |
| movers fast | no reference / 2.1 | no reference / 5.2 |

Source: `results/e0b_s0.json`, `results/e0b_s1.json`.

### Facts

1. In `2d` a team that is trained at lag 4 has no loss at lag 4 in the two seeds. At lag 8 the loss is
   5.4 and 17.2 points.
2. With slow movers the loss is 7.8 and 4.6 points at lag 4 (mean 6.2), and 13.2 and 5.8 points at
   lag 8 (mean 9.5).
3. With fast movers the base team of seed 1 has 0.867 at lag 1. The base team of seed 0 (0.518) was a
   failed training. It is the one clear failure in 21 trainings, so seed 0 has no reference at lag 1.
4. The fast mover base team of seed 1 loses 2.1 points at lag 4 and 5.2 points at lag 8 without a
   training at the lag. In this seed the teams trained at lag 4 and at lag 8 are not better than the
   base team (0.775 against 0.846, and 0.812 against 0.815).
5. The lag 8 team of `2d` is better with hold than with the roll in the two seeds (0.798 against
   0.785, and 0.739 against 0.668).
6. Training noise: one condition differs between the two seeds by 0.1 to 11.7 points. The eight pairs
   (the failed training left out) give a standard deviation of 3.9 points for one training. The pair
   with 11.7 points (`2d`, lag 8) gives more than half of that sum. Without it the value is 2.7.
7. The interval of `docs/methodology.md` section 7b resamples the episodes in each seed. It does not
   hold the training noise. Two conditions that train apart differ by training noise alone: at five
   seeds the standard error of their contrast is about 2.4 points.
8. The training evaluation of the slow mover team at lag 8, seed 1, rose from 0.28 to 0.65 in the last
   2,000 steps. The `2d` team at lag 8, seed 1, rose from 0.47 to 0.79 in the last 3,500 steps.
   12,000 steps do not end each training.

### What it means

- At lag 4 the room for a velocity is zero in `2d`, about 2 points with fast movers, and 5 to 8 points
  with slow movers. J0 needs 5 points. Only slow movers can pass J0 at lag 4, and only with a velocity
  that recovers almost all of the room.
- At lag 8 the room is 5 to 17 points in `2d`, 6 to 13 points with slow movers, and about 5 points
  with fast movers.
- The training noise is about as large as the J0 threshold. A gain of 5 points between two conditions
  that train apart is about two standard errors at five seeds.
- The seed 0 rows of the fast mover base team do not describe the variant. Each comparison with them
  in the sections above (the 38 and 42 points of the lag 4 and lag 8 teams) is void.
- A rule for a failed training is not in `DESIGN.md`. The five seeds need one before they are read.

## E0b: the velocity in the own observation (P1), training seed 0 (2026-12-12)

### Setting

- P1 of `ORACLE.md` section 3: `object_record` is on. The local observation of each robot gains the
  exact relative velocity of the payload and of the two nearest seen movers (9 columns).
- One training at lag 1 for each variant, seed 0, commit `c014745`. The evaluation uses lag 1, 2, 4, 8
  with the roll, and the same 2,048 episodes as the other conditions.
- P1 does not move a message forward. The world model still rolls each message. P2 moves the record
  of a message forward, and P2 has not run.

### Result

Team success with the roll, seed 0:

| Variant | Team | lag 1 | lag 2 | lag 4 | lag 8 |
|---|---|---|---|---|---|
| `2d` | base (lag 1) | 0.839 | 0.806 | 0.652 | 0.528 |
| `2d` | trained at the lag of the test | | | 0.845 | 0.785 |
| `2d` | P1 (lag 1) | 0.793 | 0.744 | 0.771 | 0.671 |
| `2d_momentum` | base (lag 1) | 0.557 | 0.502 | 0.373 | 0.318 |
| `2d_momentum` | trained at the lag of the test | | | 0.568 | 0.571 |
| `2d_momentum` | P1 (lag 1) | 0.504 | 0.500 | 0.478 | 0.438 |
| movers slow | base (lag 1) | 0.849 | 0.857 | 0.713 | 0.555 |
| movers slow | trained at the lag of the test | | | 0.771 | 0.717 |
| movers slow | P1 (lag 1) | 0.775 | 0.778 | 0.692 | 0.582 |
| movers fast | base (lag 1), failed training | 0.518 | 0.556 | 0.451 | 0.343 |
| movers fast | trained at the lag of the test | | | 0.833 | 0.758 |
| movers fast | P1 (lag 1) | 0.643 | 0.683 | 0.624 | 0.565 |

P1 minus another team, in points. The interval of a base contrast resamples the episodes only:

| Variant | P1 minus base, lag 1 | lag 4 | lag 8 | P1 minus the better roll, lag 4 | lag 8 |
|---|---|---|---|---|---|
| `2d` | -4.6 (-6.8 to -2.4) | +12.0 (+9.5 to +14.4) | +14.3 (+11.8 to +16.7) | -7.4 | -11.4 |
| `2d_momentum` | -5.2 (-8.0 to -2.5) | +10.5 (+7.8 to +13.1) | +12.0 (+9.3 to +14.6) | -9.0 | -13.3 |
| movers slow | -7.4 (-9.5 to -5.3) | -2.1 (-4.6 to +0.3) | +2.7 (+0.0 to +5.3) | -7.9 | -13.5 |
| movers fast | void | void | void | -20.9 | -19.3 |

"The better roll" is the better of the base team and the team trained at the lag of the test. It is
the comparison of J0. Source: `results/e0b_s0.json`.

### Facts

1. Against the better roll, P1 is below at lag 4 and at lag 8 in each variant: 7.4 to 20.9 points at
   lag 4, and 11.4 to 19.3 points at lag 8.
2. Against the base team, which has the same training lag, P1 is above at lag 4 and lag 8 without
   movers: 12.0 and 14.3 points in `2d`, 10.5 and 12.0 points in `2d_momentum`. With slow movers it is
   not above (-2.1 and +2.7).
3. The P1 team loses little from lag 1 to lag 4 without movers: 2.2 points in `2d` and 2.6 points in
   `2d_momentum`. The base team loses 18.7 and 18.4 points. With slow movers the P1 team loses 8.3
   points and the base team 13.6.
4. At lag 1 the P1 team is below the base team in the three variants with a valid base: 4.6, 5.2, and
   7.4 points. One training has a standard deviation of about 3.9 points, so a contrast of two
   trainings has about 5.5. Three contrasts with one sign are a hint, not a result.
5. In the training evaluation, which has no search, the P1 team is above the base team in `2d` (best
   0.672 against 0.547). With search depth 2 it is below (0.793 against 0.839). The loss of the world
   model at the end of the training is higher with P1 in each variant (0.0018 against 0.0011 in `2d`,
   0.0033 against 0.0019 with slow movers). A possible cause: the record columns make the world model
   less exact, and the search gains less. This is not tested.
6. With fast movers the P1 team has 0.643 at lag 1. The good trainings of that variant have 0.867
   (base, seed 1) and 0.833 (lag 4 team, seed 0).

### What it means

- P1 alone does not pass J0 in any variant for seed 0. It is 7 to 21 points below the comparison of
  J0 at lag 4.
- The stop rule of E0b is not decided by this. Two of the three oracle conditions have not run (P1
  and P2; P1, P2, and P3), and their revised design waits for a decision (`ORACLE.md` section 5.7).
- The comparison is not like for like. The P1 team trains at lag 1, and the better roll trains at the
  lag of the test. A P1 team that trains at the lag of the test is not in the design.
- If the value of the P1 team at lag 1 is its upper limit, then a P1 team without any loss from the
  lag has -5.2 (`2d`), -6.4 (`2d_momentum`), and +0.4 (slow movers) points against the better roll at
  lag 4, and +0.8, -6.7, and +5.8 points at lag 8. So the loss of P1 at lag 1 uses up the room. More
  seeds must show if that loss is real.
- A velocity in the own observation makes a lag 1 team tolerant of a lag that it did not train with,
  in the variants without movers. A plain team that trains at the lag is better still.

### Limits

- One training seed. Each contrast of two teams holds the training noise of fact 4.
- The fast mover row has no valid base for seed 0.

## E0b: a longer training with slow movers (2026-12-12)

### Setting

- Question: is the loss of a team that trains at the lag of the test a loss of information, or a
  training that did not end? Fact 8 of the section on the second seed gave the cause for the question.
- Slow movers, seed 0, 24,000 steps in place of 12,000, commit `c014745`, no other change. Three
  trainings: lag 8, lag 1 (base), lag 4. The run folder is `runs/e0b_24k`.
- The training is deterministic. The training evaluation of each run at step 12,000 is equal to that
  of the 12,000 step run. So a 24,000 step run is the 12,000 step run that continues.
- The best checkpoint is the one with the highest training evaluation (128 episodes, no search).
- This is an exploration. It is not a condition of `DESIGN.md`, and it changes no rule.

### Result

Team success with the roll, search depth 2, 2,048 episodes, each team at the lag of its training:

| Team | 12,000 steps | 24,000 steps, best checkpoint | 24,000 steps, last checkpoint |
|---|---|---|---|
| trained at lag 1, at lag 1 | 0.849 | 0.849 | 0.849 |
| trained at lag 4, at lag 4 | 0.771 | 0.875 | |
| trained at lag 8, at lag 8 | 0.717 | 0.887 | 0.907 |

- With hold, the 24,000 step teams have 0.860 at lag 4 and 0.881 at lag 8.
- The best checkpoint of the lag 1 team is the checkpoint of step 12,000 in the two runs, so its
  values are equal. Its last checkpoint is another team with the same success (528 of the 2,048
  episodes differ).
- The best checkpoint of the lag 4 team is from step 16,000, and that of the lag 8 team from step
  22,500.
- The two values of a last checkpoint come from the CPU. Each other value comes from the GPU.

### Facts

1. With 24,000 steps the team trained at lag 4 gains 10.4 points and the team trained at lag 8 gains
   17.0 points. The lag 1 team does not gain.
2. With 24,000 steps the loss against the lag 1 team is gone at lag 4 and at lag 8. The two teams are
   2.6 and 3.8 points above the lag 1 team. With 12,000 steps the loss was 7.8 and 13.2 points.
3. A team that trains at a longer lag learns more slowly. Its training evaluation reaches 0.6 near
   step 8,000 to 10,000, and it rises again after step 12,000.

### What it means

- For this variant and seed, the loss that stays after a training at the lag was a training that did
  not end. It was not a loss of information. This is the failure row of `DESIGN.md` section 12:
  "Training at the test lag (C10) removes the staleness loss".
- The room for a velocity in the sections above (5 to 8 points at lag 4, 6 to 13 points at lag 8 with
  slow movers) does not hold. Each value of a team trained at lag 4 or lag 8 with 12,000 steps is a
  lower limit.
- The loss of 5.4 and 17.2 points in `2d` at lag 8 can have the same cause. It is not tested.
- A comparison of teams that train at different lags needs 24,000 steps or more.

### Limits

- One variant and one seed.
- The two teams with a lag are above the lag 1 team. No test explains this. One training has a
  standard deviation of about 3.9 points.
- The CPU evaluations ran beside the GPU trainings and made them about two times slower.


## E0b: the teams trained at lag 2, training seed 0 (2026-12-12)

The last queue of E0b trained one team at lag 2 for each variant (12,000 steps, seed 0) and evaluated it
at lag 2 with the roll (2,048 episodes, search depth 2). `results/e0b_s0.json` holds the rows.

| Variant | Team trained at lag 1, at lag 1 | Team trained at lag 1, at lag 2 | Team trained at lag 2, at lag 2 |
|---|---|---|---|
| `2d` | 0.839 | 0.806 | 0.832 |
| `2d_momentum` | 0.557 | 0.502 | 0.543 |
| movers slow | 0.849 | 0.857 | 0.803 |
| movers fast | 0.518 (training failed) | 0.556 | 0.887 |

- In `2d` and `2d_momentum` the team trained at lag 2 is within 1.4 points of the lag 1 team at lag 1.
- With slow movers it is 4.6 points below. One training has a standard deviation of about 3.9 points, and
  the longer training of the section above removes a larger loss at lag 4 and lag 8. So this value does
  not show a loss from the delay.
- With fast movers the lag 1 training failed, so the row has no reference.

This completes seed 0 of E0b for the rows hold, roll, roll at the lag, and P1. On 2026-12-12 Munish
moved the work to the idea of `../LABELS.md`. No further E0b run is planned.
