# E0: the experiments before a perception model exists

`DESIGN.md` section 8 defines E0a, E0b, and E1. This folder holds their code and their results.

| File | Content |
|---|---|
| `train_checkpoints.sh` | Trains the QWM belief checkpoints that E0a reads (the steps of `scripts/run_all.sh`) |
| `e0a_forward_move.py` | E0a: the error of a stale estimate after each kind of forward move |
| `results/e0a_<sim>_s<seed>.json` | The results of E0a, with intervals |
| `MOVERS.md` | The design of the mover option for E0b, with two points to decide |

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
