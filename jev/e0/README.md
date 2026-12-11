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
