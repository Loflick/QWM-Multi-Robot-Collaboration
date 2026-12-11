# jev: a calibrated velocity for each object, for a robot team with stale messages

Design document. Status on 2026-12-10, evening: Munish decided the open points (section 15). The work on
E0 starts. No experiment has run. A later change of a decision or of a threshold belongs to Munish
and Logan. `LOGAN.md` holds the work for the second machine. The literature was read in full on
2026-12-11; section 2 holds the corrected position, and section 16 points to the proposals that follow.

The literature that supports each decision is in `LITERATURE.md`. The novelty checks that led here are
in `lgt/NEXT.md` sections 4.10 to 4.10.2.

## 1. Problem

A robot of a QWM team plans with information that is 1 to 8 steps old. The gain of its search falls
when the information gets older (`README.md`, H2 of run1: +5.8 points between lag 1 and lag 4).

This design tests one idea. An image model gives each robot, in real time, the velocity of each object
relative to the robot, with a calibrated confidence. The robot uses the velocity to move stale
information forward in time. The robot uses the confidence to set how much it trusts the result.

## 2. Position against prior work

Three rounds of checks (`lgt/NEXT.md` section 4.10.2) and the full reads of 2026-12-11 (`LITERATURE.md`)
gave this state:

| Part | State | Role in this design |
|---|---|---|
| Segmentation by a model of the System One class | Published (Jeveration, GUI-Decisions-31B) | Not a claim. We use the form. |
| Velocity of an object in real time | Published in robot and driving perception | Not a claim. It is the baseline family. |
| A model of the class that estimates motion or velocity | Motion: published (one model gives timed boxes, and a benchmark scores the direction of motion). A velocity with a unit: not found. | Claim part (a). The claim does not rest on it. |
| A calibrated confidence on the velocity of each object from a camera | Not found. Published work tests the calibration of a future position and of a box from cameras. | Claim part (b), in the narrow form of `LITERATURE.md` section 7 |
| A robot team that moves stale messages forward with such a model in a planner with a latent world model | Each part is published in another setting (`LITERATURE.md` section 6.1). The join is not found. A classical form exists. | Claim part (c), the main one, in the narrow form of `LITERATURE.md` section 7 |

The classical form of part (c): decentralized data fusion moves a delayed estimate of a teammate
forward with a constant velocity model and weights it by its covariance since 2001, also with cameras
and with a planner. Robot soccer teams do parts of it (`LITERATURE.md` section 6.2). Learned methods
move stale teammate information forward (Decoupled Delay Compensation, SeqWM) or weight a message by a
confidence (Herald, CoDynTrust), without a test of the calibration (`LITERATURE.md` section 6.1). One
work shows the calibration of a teammate message as a cause with a wrong scale, without robots and
without stale messages (Shi and others 2026). So the idea
"move a stale estimate forward and trust it by its uncertainty" is not new. What the checks did not
find is the join: a learned perception with a calibrated spread, a planner with a learned world model,
a decentralized team, and controls that show the calibration as a cause. The classical form is a
baseline in every team experiment.

The candidate message of a paper, in one sentence: a calibrated velocity for each object keeps stale
messages useful for a decentralized team that plans with a learned world model, and the calibration is
a cause of the gain.

Decision of 2026-12-10 (section 15, number 12): the world model stays the subject. The paper asks what
a team planner with a learned world model needs from perception when its messages are stale. The
curves of E1 are the central figure. The velocity model is the means, not the subject.

The label "System One model" is not the claim. The class is three months old and a vendor named it.
A reviewer can read our model as a detector with a velocity head. The claim must hold without the
label, so it rests on parts (b) and (c) and on the controls of section 9.

## 3. Terms

One word has one meaning in this document.

| Term | Meaning |
|---|---|
| object | A rigid thing in the scene: the payload, a teammate, an obstacle. |
| relative velocity | The velocity of an object in the frame of the robot that sees it, in m/s. |
| velocity model | The image model of this design. |
| spread | The width of the velocity distribution that the velocity model gives. |
| calibrated | The stated coverage of an interval equals the measured coverage. |
| lag `L` | The age of a message in steps. One step is 0.1 s. |
| stale estimate | Information about an object that is `L` steps old. |
| forward move | The update of a stale estimate to the present time. |
| oracle velocity | The exact velocity from the simulator. |
| headroom | Team success with the oracle velocity minus team success without a velocity, at the same lag. |
| the class | The System One models (decision models): typed outputs with probabilities, no text. |

## 4. System boundary

### 4.1 Data path

```
frames (2 to 4, 0.1 s apart) and own velocity
  -> velocity model
  -> for each patch: object type, velocity distribution
  -> for each object: visible probability, position, velocity mean, spread     (the object record)
  -> (P1) own observation   (P2) message to teammates   (P3) trust in fusion and search
```

### 4.2 Where it enters QWM

QWM already moves a stale message forward: it rolls the message latent `L` steps with the learned world
model (`docs/design.md` section 6.2). That is the baseline to exceed. The object record enters at three
points. Each point is one switch, and each switch is off by default, so every earlier result stays valid.

| Point | Change | What it tests |
|---|---|---|
| P1 observation | The object record joins the local observation of the robot. | Does an explicit velocity help the robot itself? |
| P2 message | The message carries the object record. The receiver moves the position forward by velocity times age. | Does velocity help the forward move of stale messages? |
| P3 trust | The spread after the forward move joins the age as a fusion feature and scales the weight of the imagined value in the search. | Does the confidence set the right trust? |

The spread of a position after the forward move is `sqrt(s_pos^2 + (L * dt * s_vel)^2)`. It grows with
the age. QWM found that the weight of the imagined value must fall with the age (H3 of run1). P3 tests
if a calibrated spread is a better signal than the age alone.

### 4.3 What a mistake can damage

This is research code. A mistake damages a result, not a person or money. The rules of the repository
hold: new work goes into new files, one GPU job at a time on the first machine, a smoke run before a
full run, no checkpoint in git.

## 5. Hypotheses

| Name | Statement | Kind |
|---|---|---|
| J0 | With the oracle velocity, the forward move with velocity gives more team success than the present QWM roll at lag 2 or more, in one environment variant or more. | Precondition. If it fails in every variant, stop. |
| J1 | The velocity model reaches the velocity error of the best modular baseline, within a set margin, inside a set time for one frame. | Requirement |
| J2 | The spread of the velocity model is calibrated on the training distribution, and under a shift it stays more calibrated than each uncertainty baseline. | Requirement and claim part (b) |
| J3 | With the velocity and the spread of the velocity model, the team recovers a set share of the headroom at lag 4. | Main claim, part (c) |
| J4 | The gain needs the velocity information and the calibration. A shuffled velocity removes the gain. A spread with a wrong scale removes a set part of the gain at equal velocity error. | Cause |

Thresholds. Decision of 2026-12-10: the thresholds of J0, J3, and J4 are locked as the table states.
The thresholds of J1 and J2 get one revision after E1, by a decision of Munish and Logan, because E1
measures how exact and how calibrated the velocity must be. The rule of `lgt/PLAN.md` holds here too:
a threshold changes only by a decision of Munish and Logan, and nothing is selected on the report
seeds.

| Name | Threshold |
|---|---|
| J0 | Headroom of 5 points or more at lag 4. The paired bootstrap 95 percent interval lies above 0. |
| J1 | End-point error at most 1.2 times the error of the best modular baseline. The time for one frame is at most 33 ms on one RTX 5090, backbone included. |
| J2 | The 90 percent interval covers 85 to 95 percent on the training distribution. Under each shift set the calibration error is lower than that of each baseline. |
| J3 | Recovered share of 0.5 or more. The lower end of the interval lies above 0.25. |
| J4 | Shuffled velocity: recovered share not above 0.1. Spread with a wrong scale: the share falls by 0.2 or more. |

## 6. Environment

### 6.1 Base

The QWM transport task (`docs/design.md` section 3): arena 10 m by 10 m, step 0.1 s, robot speed up to
1.5 m/s, sensing range 3.0 m (scout 15 m), message range 6.0 m, lag 0 to 8. Three simulators exist:
`2d`, `2d_momentum`, and `mjlab`.

### 6.2 Why the present task has little headroom

- In `2d` the payload is quasi-static. It moves only while the forces exceed a threshold. Its velocity
  does not persist, so a velocity adds little to a prediction.
- The scene changes only through the actions of the team. The world model already imagines these.
- Staleness costs about 6 points of the search gain between lag 1 and lag 4 (run1). This bounds the
  headroom in the present task.

So the present task alone cannot carry the claim. The design adds motion that the team does not cause.

### 6.3 Moving obstacles (new option, design only)

- `num_movers` obstacles (discs or rectangles) move with a constant velocity. At a random rare time a
  mover turns. A mover blocks the payload, the robots, sight, and messages, as a wall does.
- Two speed sets: slow (0.3 to 0.6 m/s) and fast (0.9 to 1.5 m/s).
- The size of the effect: at 1.5 m/s and lag 4 a stale position is wrong by 0.6 m. The robot radius is
  0.2 m and the success radius is 0.3 m. At lag 8 the error is 1.2 m.
- The default is `num_movers = 0`, so every earlier result stays valid.

Decided on 2026-12-10: no outside push on the payload in `2d_momentum` (motion of the payload that the
team did not cause), unless the movers give no headroom in E0b. It would be a second source of
headroom, and it costs one more variant in every experiment.

### 6.4 Images

Stage A (decided on 2026-12-10): a top-down crop with the robot at the centre, from the renderer of `lgt`
(`lgt/reference/render.py`, 224 by 224 pixels, 37 pixels for one metre). The crop spans 6.05 m, which
is the sensing range of 3.0 m to each side. The scout gets the full arena at a lower scale. The
renderer needs the payload, the teammates, and the movers. An object outside the sensing range or
behind an occluder is not drawn.

Stage B: a first-person camera on each robot in `mjlab`. It is closer to a real robot. The QWM port to
`mjlab` has no camera today, so this is new work. Decided on 2026-12-10: it is not part of the ICML
paper. The paper states the top-down image as a limit.

Frames: 2 to 4 frames, 0.1 s apart. The robot knows its own velocity from its action.

### 6.5 Labels and data sets

The simulator gives exact labels: the type of each patch, the visible flag of each object, and the
relative velocity of each object.

| Set | Content | Use |
|---|---|---|
| train | Scenes from the scripted controller and from the trained policy, both mover speed sets | Training |
| test | New seeds, the same distribution | J1, J2 |
| shift: speed | Mover speeds above the training range (1.5 to 2.5 m/s) | J2 |
| shift: look | New mover shapes, sizes, and colours | J2 |
| shift: sensor | Blur, pixel noise, dropped frames | J2 |
| shift: crowd | More objects and more occlusion than in training | J2 |

## 7. The velocity model (form only)

- Input: the frames of section 6.4 and the own velocity.
- Backbone (proposal): the frozen backbones of `lgt` (DINOv2 for one form, SigLIP for the other), patch
  tokens without pooling. A small trained network mixes the frames. An ablation trains a small
  convolutional backbone from the start.
- Typed heads, in the form of the class:
  - A Choice at each patch: the object type (none, payload, teammate, mover). This is the coarse mask.
  - A Choice at each patch for each velocity axis: one of about 41 velocity bins. The target is a
    smoothed histogram around the exact velocity.
  - A probability for each object: visible or not.
- Object record: pool the patch distributions over the mask of one object. Read the mean and the spread.
- Loss: the log score on every head. It is a proper scoring rule. An optional step fits one
  temperature for each head on held-out data.
- Why bins: the class treats a dense output as a Choice at each position (Jeveration) and reads a
  scalar as bins (MJev-Spatial, GUI-Decisions). Bins give a full distribution, not one number. The
  target follows HL-Gauss ("Stop Regressing"). The ablations of section 9 test this choice against a
  Gaussian head and against plain regression. `LITERATURE.md` section 2 holds the sources.

The base of the model. `LITERATURE.md` section 3.3 holds the recipes.

1. A small model on frozen features (proposal). It fits two RTX 5090 cards, it runs in real time, and
   it reuses the feature path of `lgt`. A reviewer can say that the model is not of the class.
2. A fine-tune of a small open model of the class (0.8B, the recipes of PlayJev or OneJev). Training
   needs about 17 GB by the report of PlayJev, so it fits one card. Its authors report 31 to 43 ms for
   one input on an H200. It is of the class without doubt. It is slower, and its speed on our card is
   not known.
3. A fine-tune of a 4B model (the recipe of Jeveration: about four days on four GPUs, inference code
   only). Too slow for our iteration and for a robot.

Decided on 2026-12-10: option 1 is the main model. Option 2 is one more row in E2, and its work starts
after E0b passes. Then the paper shows the result with and without the label. Section 2 states why the claim does not depend on the label.

## 8. Experiments

The order is by cost. Each experiment states its focus, the expected finding, the hoped finding, and
the stop rule. "Expected" is what we think is most probable. "Hoped" is the result that makes the paper.

### E0a. Offline read of the forward move (no training, no model)

- Focus: how wrong is a stale estimate after each kind of forward move? Use the checkpoints that
  exist. Compare the position error of the payload and of the teammates at lag 1, 2, 4, 8 for: hold,
  the present QWM roll (read through the decoder), and a move with the oracle velocity. Run it on
  `2d`, `2d_momentum`, and `mjlab`.
- Note of 2026-12-10: the first machine holds no QWM team checkpoint and no `mjlab` package. It trains
  the `2d` and `2d_momentum` checkpoints again with the steps of `scripts/run_all.sh`. The `mjlab`
  part runs on the second machine. The QWM decoder reads the payload pose only, so the position of a
  teammate needs a small probe on the latent.
- Expected: the QWM roll is close to the oracle move for the payload in `2d`. A gap appears for the
  teammates and in `2d_momentum`.
- Hoped: a gap that grows with the lag in `mjlab`, the simulator closest to a real robot.
- Stop rule: none. This read sets where E0b looks.
- Cost: hours. No training.

### E0b. Headroom with the oracle velocity (J0)

- Focus: does an exact velocity raise team success? Conditions: lag 1, 2, 4, 8; variants `2d`,
  `2d_momentum`, movers slow, movers fast; forward move by hold, by the present QWM roll, by the
  present QWM roll trained at the lag of the test, by P1, by P1 and P2, by P1 and P2 and P3 with the
  exact spread. The headroom is measured against the better of the two QWM rolls.
- Expected: no gain in `2d`. A gain with movers that grows with the lag and with the mover speed.
- Hoped: 10 points or more at lag 4 with fast movers, and a clear dose response: the gain rises with
  speed times lag.
- Stop rule: headroom below the J0 threshold in every variant. Then no perception model can help.
  Stop the direction and write a short negative note.
- Cost: the mover option, the oracle path, and one QWM training for each variant and each trained
  condition. First pass with seed 0 for every variant, then seeds 1 to 4 for the variants that pass.

### E1. Requirement curves (no model)

- Focus: how exact and how calibrated must the velocity be? Add noise to the oracle velocity at 5
  levels. For each level give the planner (a) the exact spread, (b) a spread 0.3 times too small,
  (c) a spread 3 times too large, (d) a shuffled spread.
- Expected: the gain falls smoothly with the noise. With no noise the spread does not matter. With
  medium noise the exact spread gives more gain than a wrong one.
- Hoped: a range of noise where the calibration decides between a gain and a loss: a noisy velocity
  with a spread that is too small is worse than no velocity. This is the central figure of a paper.
- Stop rule: if the spread never matters, remove "the calibration is a cause" from the message. Then
  decide if velocity alone is enough for a paper.
- Use: the curves set the J1 and J2 thresholds from data, before a model exists.
- Cost: evaluation only, on the checkpoints of E0b.

### E2. The velocity model, offline (J1, J2 on the test set)

- Focus: velocity error, time for one frame, and calibration against the baselines of section 10.
- Expected: the modular baseline is as exact or more exact on easy scenes. The velocity model is
  faster and has a better calibration. Bins beat plain regression on calibration, not on error.
- Hoped: the velocity model is also more exact under occlusion and with two frames only.
- Stop rule: the error is above the level that E1 requires, after the ablations. Then the planner
  gets the modular baseline with a Kalman filter in E4, and part (a) leaves the claim.
- Cost: data generation, then short trainings. To be measured in the smoke run.

### E3. The velocity model under shift (J2)

- Focus: calibration on the four shift sets of section 6.5.
- Expected: the error rises on every shift set. The spread rises with it, but not enough on the speed
  shift, because the bins end at the training range.
- Hoped: the spread tracks the error on every shift set, and the baselines stay too confident.
- Stop rule: none. If the spread fails under shift, add a conformal wrapper and report both.
- Cost: evaluation only.

### E4. The velocity model in the team (J3, J4)

- Focus: team success against the lag, with the conditions of section 9.2.
- Expected: the velocity model recovers a part of the headroom. The share is highest with fast movers
  at lag 4. P3 adds little when the model is exact and more when it is not.
- Hoped: a recovered share of 0.7 or more, a flat staleness curve up to lag 4, and a clear loss with
  the shuffled spread at equal error.
- Stop rule: none. Every outcome is a result. Section 11 states the meaning of each.
- Cost: one QWM training for each trained condition and seed, on the variants that passed E0b.

### E5. One robot that reacts (secondary)

- Focus: the real-time use. One robot must pass a mover or meet a moving target. Vary the time that
  the perception takes for one frame.
- Expected: success falls when the perception takes longer than one step (0.1 s).
- Hoped: the velocity model holds success at a frame time where the modular baseline is too slow.
- Cost: small. It reuses the mover option and the model of E2.

### E6. Side reads (report only, no claim)

- The velocity that two robot forms give for the same object: is one a rotation of the other? This
  links to H1 of `lgt/PLAN.md` and costs one offline read.
- Does the age feature become unnecessary when the spread is a fusion feature?

## 9. Controls

### 9.1 What each control tests

| Control | What it removes or holds equal | Question |
|---|---|---|
| Hold | The forward move | Is any forward move needed? |
| Present QWM roll | The explicit velocity | Does the learned roll already do the work? This is the baseline to exceed. |
| Frame stack only | The velocity model. QWM already stacks 3 observations. | Is an explicit velocity more than the implicit one? |
| Oracle velocity | The perception error | What is the upper limit? |
| Oracle velocity with noise at the error of the model, exact spread | The calibration error | Is the loss against the oracle from error or from calibration? |
| Shuffled velocity | The information. The values keep their distribution. | Does the gain come from the information? |
| Zero velocity with the real spread | The velocity | Does the spread alone give the gain? |
| Shuffled spread, constant spread, scaled spread | The calibration, at equal error | Is the calibration a cause? |
| Age only | The spread | Is the spread more than the age? |
| Noise in the added columns | The content. The count of parameters holds. | Is the gain from capacity? |
| Plain regression head, same backbone | Bins and the log score | What does the form of the class add? |
| Gaussian head, ensemble, dropout, post-hoc scale, conformal | Our way to get a spread | Is our calibration better than the standard ways? |
| Modular pipeline with a Kalman filter and an uncertainty gate | The end-to-end model | Does the classical system of robot soccer do the same? |
| Learned delay compensation | The perception. The method learns from messages alone. | Does a learned compensation do the same? |
| Training at the lag of the test | The lag mismatch. QWM trains at lag 1. | Does the staleness loss come from the mismatch alone? |

### 9.2 Conditions of E4

| Name | Velocity | Spread | Points |
|---|---|---|---|
| C0 | none (present QWM roll) | none | none |
| C1 | none (hold) | none | none |
| C2 | velocity model | not used | P1, P2 |
| C3 | velocity model | velocity model | P1, P2, P3 |
| C4 | oracle | exact | P1, P2, P3 |
| C5 | oracle with noise at the error of the model | exact | P1, P2, P3 |
| C6 | velocity model | shuffled | P1, P2, P3 |
| C7 | shuffled | velocity model | P1, P2, P3 |
| C8 | modular pipeline with a Kalman filter | filter covariance, with an uncertainty gate | P1, P2, P3 |
| C9 | learned delay compensation (a feature with its time derivative) | none | P2 |
| C10 | none (present QWM roll), trained at the lag of the test | none | none |

The main comparison is C3 against C0, as a share of C4 against C0. C3 against C6 tests the cause.
C3 against C5 separates error from calibration. C3 against C8 tests the classical system. C10 shows
how much of the staleness loss a training at the test lag removes without any perception. If C10
removes most of the loss, the headroom of E0b must be measured against C10, not against C0.

## 10. Baselines

`LITERATURE.md` section 5 holds the list with sources, speed, licence, and code.

Decided on 2026-12-10, for the ICML paper:

- Perception: PB1, PB3, and PB5 run. PB1 uses RTMDet-Ins-tiny, because YOLO26 has the AGPL-3.0
  licence. PB2, PB4, and PB6 are named in the related work and are not run.
- Uncertainty: UB1 to UB7 all run. They use one backbone and one data set.
- Team: TB0, TB1, TB2, TB7, and one learned compensation (TB4) run.

The full list:

- Perception (PB1 to PB6): a fast instance segmenter trained on our data with a Kalman filter
  (RTMDet-Ins-tiny or YOLO26n-seg), SAM 2.1 tiny or EdgeTAM with the same filter, optical flow pooled
  over the mask (NeuFlow v2 or SEA-RAFT S), a point tracker pooled over the mask (Online TAPIR), an
  offset head in the style of CenterTrack on our backbone, and ROFT for Stage B.
- Uncertainty (UB1 to UB7): Gaussian head, deep ensemble, evidential regression, dropout,
  recalibration after training, conformalized quantile regression, and the covariance of the Kalman
  filter.
- Team (TB0 to TB7): the present QWM roll, hold, a Kalman filter for each object and teammate with an
  uncertainty gate, one learned compensation, and a training at the lag of the test. CoBEVFlow and
  CDCMA are named in the related work and are not run, because a port to our team is new work.

In Stage A the scale of the image is known, so the perception baselines need no depth model.

## 11. Measures and statistics

- Team: success rate. Paired bootstrap 95 percent intervals over evaluation batches and training
  seeds, by the rules of `docs/methodology.md` section 7b. Five training seeds for every experiment
  (section 15, number 5).
  Selection seeds and report seeds are separate.
- Primary endpoint: the recovered share `R = (S_C3 - S_C0) / (S_C4 - S_C0)` at lag 4 with fast movers.
- Perception: end-point error in m/s for each speed range, direction error, visible AUROC, mask IoU
  on the patch grid, time for one frame with the hardware named, backbone included.
- Calibration: coverage of the 50 and 90 percent intervals, the calibration error of the regression
  (Kuleshov and others 2018), the error against the spread in bins of the spread (Levi and others
  2019), the log score, CRPS, the mean spread, and the risk against coverage with its area (AURC).
  AUSE is reported for comparison with flow papers; it measures the ranking only. The covariance of a
  Kalman filter is checked with NEES.
- A threshold on the spread is set on a separate split with a risk control method, not by a point
  estimate (`LITERATURE.md` section 2).
- External check of the perception part: the MOVi data of Kubric, which gives the velocity of each
  object. Decided on 2026-12-10: it is required.

## 12. Failure modes and the meaning of each result

| Result | Meaning | Next step |
|---|---|---|
| J0 fails in every variant | A velocity cannot help this team. | Stop. Write the negative note. |
| J0 holds only with movers | The claim is about motion that the team does not cause. | State this limit in the paper. |
| The present QWM roll equals the oracle move | The learned roll is enough. | A finding about QWM. No perception paper. |
| The frame stack equals the velocity model at P1 | An explicit velocity adds nothing to the own observation. | Keep P2 and P3 only. |
| The model is exact, the team gain is absent | The integration loses the information. | Compare with C5 and the curves of E1. |
| The spread never matters in E1 | The calibration is not a cause. | Remove it from the message. Decide on velocity alone. |
| The spread fails under shift | The calibration does not hold outside training. | Conformal wrapper. Report both. |
| The modular pipeline (C8) equals C3 | The end-to-end model is not needed. | The paper is about the team and the calibration, with a classical perception. |
| Training at the test lag (C10) removes the staleness loss | The loss came from the lag mismatch, not from missing information. | No headroom for a velocity. Stop, as for J0. |
| A mover option changes a result at `num_movers = 0` | A defect. | Fix it before any run. A test must hold the old numbers. |

Risks outside the experiments:

- The class moves fast. Four papers of the class are from the four weeks before this design. Part (a)
  can be published by another group. Parts (b) and (c) are slower to copy.
- The idea of part (c) has a classical form in robot soccer. A reviewer who knows it asks what is
  new. The answer is the join of section 2 and the test of the cause, and the classical form runs as
  a baseline.
- Stage A uses a top-down image. A reviewer can ask for a real camera. Stage B answers this.
- Most sources of the novelty checks were read in part only. Read each cited work in full before a
  claim enters a paper.

## 13. Expected and hoped findings in one table

| Experiment | Expected | Hoped | Kills the direction |
|---|---|---|---|
| E0a | The QWM roll is good for the payload in `2d`, worse elsewhere | A gap that grows with the lag in `mjlab` | No |
| E0b | Headroom only with movers | 10 points or more at lag 4, dose response | Yes, if below 5 points in every variant |
| E1 | The spread matters at medium noise | A too small spread makes velocity harmful | Removes the calibration claim only |
| E2 | Faster and better calibrated, not more exact | Also more exact under occlusion | Removes part (a) only |
| E3 | Calibration weakens on the speed shift | The spread tracks the error on every shift | No |
| E4 | A part of the headroom returns | Share of 0.7 or more, flat curve to lag 4, loss with shuffled spread | No. Every outcome is a result. |
| E5 | Success falls above 0.1 s for one frame | The model holds where the modular baseline is too slow | No |

## 14. Order of work

1. E0a: offline read on the checkpoints that exist. Hours.
2. The mover option with its tests, then E0b with seed 0. This is the first decision point.
3. E1 on the checkpoints of E0b. This is the second decision point, and it sets the thresholds.
4. Data generation and E2, then E3.
5. E4 with five seeds, then E5 and E6.

Steps 1 to 3 need no perception model. They decide if the direction is worth the rest.

## 15. Decisions

Munish gave these decisions on 2026-12-10. Numbers 1 to 10 are the open points of the first version of
this document. Numbers 11 to 13 came with the ICML target.

| Number | Point | State on 2026-12-10 |
|---|---|---|
| 1 | The thresholds of section 5 | Decided. J0, J3, and J4 are locked. J1 and J2 get one revision after E1, by decision. |
| 2 | Images | Decided. The top-down crop. No first-person camera in the ICML paper. |
| 3 | Model base | Decided. A small model on frozen features is the main model. An open model of the class (0.8B) is one row of E2, and its work starts after E0b passes. |
| 4 | An outside push on the payload | Decided. No, unless the movers give no headroom in E0b. |
| 5 | Training seeds | Decided. Five for every experiment. In E0b, seed 0 runs first for every variant, and seeds 1 to 4 follow for the variants that pass. |
| 6 | The venue and the date | Decided. ICML 2027. Abstract 2027-01-14, paper 2027-01-22. |
| 7 | One paper with `lgt`, or a paper apart | Decided. jev is a paper of its own. `lgt` stays in the repository as a record. |
| 8 | Idea 1 (a decision model in front of the search) | Decided. Not in this paper. |
| 9 | Public data | Decided. Required. MOVi for the perception part. See the note below. |
| 10 | The list of baselines | Decided. Section 10 holds the list. |
| 11 | A date for the decision after E0b, and what the team sends to ICML if J0 fails | Not decided. Munish set this point aside. The stop rule of E0b in section 8 stays as written. |
| 12 | The subject of the paper | Decided. The world model stays the subject (section 2). |
| 13 | The split of the work | Decided. The first machine builds the mover option and runs E0a and E0b. The second machine starts the perception side now. `LOGAN.md` holds its tasks. |

Notes.

- Number 5, cost. Against three seeds, five seeds add about 100 trainings in E0b and E4. This count is
  an estimate from the conditions of sections 8 and 9.2. `docs/next_steps.md` records 27 minutes for
  one training on the 2D simulator, so the estimate is about 2 GPU days. The first run with movers
  measures the real time. If five seeds for E4 do not fit before the abstract date, the numbers go
  back to Munish and Logan.
- Number 9, reading of the answer. The answer was "Require". This document reads it as: MOVi is on the
  necessary path for the perception part. A public benchmark for the team part is not included,
  because the review found none with images and transport (`LITERATURE.md` section 2). Munish corrects
  this reading if it is wrong.

## 16. Proposals from the full reads (not decided)

`LITERATURE.md` section 10 holds nine proposals, L1 to L9. They come from the full reads of 2026-12-11
and from two reviewers with the task to refute the claim. None is decided. The ones that change an
experiment:

- L2: Decoupled Delay Compensation as a team baseline (it is the nearest learned work).
- L3: one more team condition, a classical Kalman filter with covariance weights that gets the
  velocities of our model.
- L4: one more perception baseline, the difference of two calibrated position distributions.
- L5: in E1, a sweep of the scale of the spread over five values in place of two.
- L6: the trust rule of point P3 must use the size of the spread. A rule that normalizes the spread
  cannot react to a wrong scale, and then the control of J4 has no meaning.

`LITERATURE.md` section 9 holds ten open questions that the reads raise. Two must have an answer
before E2: the frame and the unit of the relative velocity, and the split of the calibration data.
