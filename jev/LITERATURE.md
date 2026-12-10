# Literature review for the jev design

Date: 2026-12-10. This file is the synthesis. It ties the literature to the decisions of `DESIGN.md`
and names the baselines. The entries for each work, with URL and read mark, are in three part files:

| Part | File | Entries |
|---|---|---|
| A | `literature/part_A_class_and_calibration.md` | 44: the System One class, open training recipes, robot uses, calibration of a continuous output, selective prediction |
| B | `literature/part_B_perception.md` | 63: pipeline parts, models with a velocity output, dynamic 3D perception, data sets and metrics, uncertainty |
| C | `literature/part_C_teams_and_world_models.md` | 42: delay in teams, multi-agent world models, classical estimation, calibration and decisions, benchmarks, world models with velocity |

The three rounds of novelty checks are in `lgt/NEXT.md` sections 4.10 to 4.10.2.

## 1. How far to trust this review

Review agents wrote the parts on 2026-12-10. They read through a fetch tool that gives summaries and
short excerpts.

| Read mark | A | B | C | Sum |
|---|---|---|---|---|
| primary full | 0 | 0 | 0 | 0 |
| primary partial | 19 | 23 | 2 | 44 |
| abstract only | 18 | 27 | 14 | 59 |
| snippet only | 7 | 13 | 26 | 46 |

No work was read in full. So:

- A statement "not found" means that the search did not find it. It does not prove absence.
- A number is the claim of its authors or of a vendor unless the entry says otherwise.
- Read each work in full before it supports a claim in a paper. Section 9 gives the order.

## 2. What the literature decides for the design

| Decision in `DESIGN.md` | What supports it | Sources (part) |
|---|---|---|
| The claim does not rest on the label of the class (section 2) | The vendor does not disclose the training reward or a calibration number. Third parties find the runtime confidence weak (section 3.2 below). | A1 |
| Calibration of a continuous output is an open part of the class (claim part b) | No open recipe gives a calibrated continuous value for each object. Jeveration trains depth with an L1 loss and no variance. The open RLCD method covers Choice only. | A2 |
| Velocity as bins with a log score (section 7) | The class already reads a scalar as bins: MJev-Spatial (value bins, coarse to fine), GUI-Decisions (256 bins for a coordinate, soft ordinal targets). "Stop Regressing" gives the HL-Gauss target and 21 to 201 bins. | A2, A4 |
| A dense output as a Choice at each patch (section 7) | Jeveration: "segmentation is a Choice over semantic classes at each spatial position". | A2 |
| A small model is possible inside the class (section 7, open decision 3) | PlayJev fine-tunes a 0.8B model on frames with about 17 GB. OneJev gives training code for 0.8B to 27B. Both are Apache-2.0. | A2 |
| Moving obstacles as the source of headroom (section 6) | No public benchmark joins delay, images, robots of different form, and transport. Delay benchmarks (MPE, SMAC with a delay) have no images. | C5 |
| The present QWM roll as the baseline to exceed (section 4.2) | None of nine multi-agent world models treats a communication delay in the text read. So the QWM roll is already more than the field has. | C2 |
| Calibration as a cause, tested with a wrong spread at equal error (J4, E1) | Calibrated model-based RL reports a better planner from a recalibrated dynamics model, and states that calibration alone is not enough. Decision calibration ties calibration to the loss of a decision maker. | C4 |
| A classical pipeline with a Kalman filter as a control (C8) | Robot soccer teams move a stale estimate forward with a Kalman filter and gate teammate data by its uncertainty. This is the classical form of the idea. | C3, C4 |
| The covariance of a Kalman filter needs a consistency check (section 11) | Two 2026 tracking papers measure it with NEES and find it far from the expected value (snippet only). | B5 |
| A threshold on the confidence needs a risk control method (E4, P3) | An audit finds that a threshold set by a point estimate breaks its promise in 147 of 190 evaluations, and that "Learn then Test" holds it. | A5 |
| An external data set for the perception part (open decision 9) | MOVi (Kubric) gives the linear velocity of each object. No real robot data set with direct velocity labels was found. | B4 |

## 3. The System One class

### 3.1 What makes a model a member (part A1)

- Four typed outputs: Choice (one of the named options), Score (a place on an ordered scale), Noul (the
  probability of true), Box (four edges, one box for each question).
- One state, many independent questions, no text output.
- The vendor states a calibration aim and a training method (RLCD). It gives no reward, no size, and
  no calibration number.

### 3.2 What third parties say about its confidence (parts A1, A5)

- The open RLCD document of GS1: a reward with a Brier penalty for Choice, and the statement that the
  reward alone "does not establish that the resulting policy is calibrated".
- An audit of seven open models (arXiv 2611.12521, abstract only): the runtime confidence is "a fixed
  rescaling of the top probability rather than an independent uncertainty estimate".
- CORE (arXiv 2611.30096, abstract only): a merged option "A or B" gets 11.5 points less probability
  than A plus B.
- "Confidence Is Not a Promise" (arXiv 2610.36311, abstract only): see the table of section 2.

Meaning for us: a measured calibration is not a given in the class. A calibration result with a clear
protocol is a contribution, and a reviewer will ask for the protocol.

### 3.3 Recipes that we can run (part A2)

| Recipe | Base | Output handling | Training need | Licence, code |
|---|---|---|---|---|
| PlayJev | Qwen3.5-0.8B | One frame to one move | About 17 GB at batch 64, 2.2M frames | Apache-2.0, training code and data public |
| OneJev | Qwen3.5-0.8B to Qwen3.8-27B | Choice, Noul, Score; loss is cross-entropy plus Brier | A 4B run on four GPUs is shown | Apache-2.0, training code public |
| NanoJev | Qwen3-0.6B | Choice, Boolean, Score as a distribution over levels | Not stated; text input | MIT, training scripts public |
| Tachyone | ModernBERT with LoRA | Choice; temperature for each type after training | One NVIDIA L4 | Apache-2.0, scripts public; text only |
| Jeveration | Qwen3.5-4B frozen, LoRA | Dense Choice for segmentation; depth as a Score with L1 | Four days on four GPUs | Apache-2.0, inference code only |
| MJev-Spatial | Qwen3.5-4B | Scalars as value bins, coarse to fine | 12.3M pairs | Apache-2.0, basic training loop |

Speed: 31 ms (OneJev 0.8B) and 43 ms (PlayJev) for one input on an H200, as their authors report. No
source gives a speed on an RTX 5090.

### 3.4 Uses with robots (part A3)

No use of the class with robots gives a velocity. JevVLA scores and corrects the actions of a frozen
policy. ReSOAR uses Jev for reflexes on one humanoid robot. In `jev-drone`, classical vision builds a
scene from depth and segmentation at 15 Hz, and Jev reads it as JSON at about 2.5 Hz. In arXiv
2610.01834 a coded simulation gives the lookahead and Jev scores the options.

## 4. Perception: objects with velocity

### 4.1 State of the field (parts B1 to B3)

- No part of a modern pipeline gives a velocity. Each gives masks, boxes, 2D tracks, flow, depth, or
  a pose. A velocity comes from a filter after them.
- Models with a velocity for each object exist in driving (CenterPoint from LiDAR, BEVDet4D and
  StreamPETR from cameras) and in manipulation with depth (ROFT, from a Kalman filter).
- The dynamic 3D models of 2025 and 2026 give motion for each point or pixel (Track4World, MoSE3,
  SpatialTrackerV2), not for each object, and state no real-time speed.
- GMOS gives a mask and a moving or static state for each object, at 0.26 to 0.38 s for one frame.
- No model of 2026 was found with a 3D velocity for each object from RGB as its main output.

### 4.2 Uncertainty for motion (part B5)

- Flow papers measure uncertainty with AUSE. AUSE measures the ranking, not the scale of the spread.
- SEA-RAFT predicts the parameters of a mixture and does not evaluate calibration.
- Point trackers give a visible flag, not a calibrated confidence.
- Query2Uncertainty calibrates the class and the box of a 3D detector. Its abstract does not name the
  velocity.
- MOT-CUP puts conformal prediction into a tracker.
- No paper was found that calibrates the velocity of each object from a camera.

### 4.3 Data sets and metrics (part B4)

- MOVi (Kubric): linear and angular velocity for each object, with flow, depth, and segmentation.
- nuScenes: the absolute velocity error in m/s for matched objects (AVE, and mAVE over classes).
- ROFT sequences: rendered objects with a 6D velocity.
- No real robot data set with direct velocity labels was found.

## 5. Baselines to compare against

A name in this section is a proposal. Munish and Logan lock the list (open decision 1 of `DESIGN.md`
covers the thresholds; the list follows the same rule).

### 5.1 Perception baselines

| Name | Parts | Why | Licence note |
|---|---|---|---|
| PB1 | A fast instance segmenter trained on our data (RTMDet-Ins-tiny or YOLO26n-seg), an association step, a Kalman filter with constant velocity | The classical real-time system. The filter gives a covariance. | YOLO26 is AGPL-3.0 |
| PB2 | SAM 2.1 tiny or EdgeTAM with a prompt from the first frame, then the same filter | A strong tracker without training on our data | Apache-2.0 |
| PB3 | Optical flow (NeuFlow v2 or SEA-RAFT S) pooled over the mask | Motion from flow without a filter | NeuFlow v2 is Apache-2.0 |
| PB4 | A point tracker (Online TAPIR) pooled over the mask | Motion from points | Apache-2.0 |
| PB5 | An offset head in the style of CenterTrack on our backbone, plain regression | The same data and backbone without the form of the class | Our code |
| PB6 | ROFT, for Stage B only (it needs depth) | The nearest robot work with a velocity for each object | Public code |
| Oracle | The simulator | The upper limit | None |

In Stage A the scale of the image is known (37 pixels for one metre), so no depth model is needed. In
Stage B a depth source joins PB1 to PB4: the simulator depth, Metric3D v2, or UniDepthV2. The last two
give a confidence.

### 5.2 Uncertainty baselines

| Name | Method | Source |
|---|---|---|
| UB1 | Gaussian head with the log likelihood | Kendall and Gal 2017 |
| UB2 | Deep ensemble of 5 | Lakshminarayanan and others 2017 |
| UB3 | Evidential regression | Amini and others 2020 |
| UB4 | Dropout at test time | Kendall and Gal 2017 |
| UB5 | Recalibration after training: the CDF map of Kuleshov and others 2018, and variance scaling | Kuleshov and others 2018; Levi and others 2019 |
| UB6 | Conformalized quantile regression | Romano and others 2019 |
| UB7 | The covariance of the Kalman filter of PB1 | Checked with NEES |

### 5.3 Team baselines

| Name | What it does with a stale message | Source | Code |
|---|---|---|---|
| TB0 | The present QWM roll with the learned world model | `docs/design.md` section 6.2 | Ours |
| TB1 | Hold | Classical | Ours |
| TB2 | A Kalman filter for each object and teammate, with an uncertainty gate | Robot soccer: Hermans and others 2008; arXiv 2509.08859 | Not seen |
| TB3 | A learned transition with a Kalman filter gives the present belief | Decoupled Delay Compensation, arXiv 2605.26286 | Not seen |
| TB4 | A feature with its time derivative, moved forward | FFNet, arXiv 2303.10552 | Public |
| TB5 | A predicted flow moves the features forward | CoBEVFlow, arXiv 2309.16940 | Public |
| TB6 | A learned predictor of future observations with attention by gain and cost | CDCMA, arXiv 2604.03785 | Not seen |
| TB7 | Training at the lag of the test | Delay-Aware MARL, arXiv 2005.05441 | Public |

Proposal for E4: TB0, TB1, TB2, TB7, and one learned compensation (TB4 as the simplest, TB3 if its
code appears). TB5 and TB6 work on feature maps of vehicles or on benchmark observations. A port to
our team is new work, so name them in the related work and do not run them, unless a reviewer asks.

TB7 matters. QWM trains at lag 1 and tests at lag 0 to 8. A policy trained at the test lag can remove
a part of the staleness loss with no perception model. `DESIGN.md` holds it as a control.

## 6. Teams with stale information

### 6.1 Learned methods for delay (part C1)

- Delay-Aware MARL treats action and observation delay, not message delay.
- DACOM learns how long to wait for a message. Its delay stays below one step.
- CDCMA has the clearest setup: each message is 1 to 5 steps late. It compares against CoDe, DACOM,
  TGCNet, T2MAC, SMS, G2ANet, and ATOC.
- Decoupled Delay Compensation and Herald add a layer at test time to a trained system.
- FFNet and CoBEVFlow move stale features forward with an explicit rate. Neither gives a confidence.
  CoBEVFlow trains its flow with a squared error.
- No method of this part weights a stale message by a calibrated confidence.

### 6.2 Classical estimation (parts C3, C4)

- The interacting multiple model filter, the update for an out-of-sequence measurement, and
  covariance intersection are the standard tools.
- Robot soccer teams share ball estimates and name the delay as a main problem. One team sends the
  uncertainty of the sender with each packet and uses teammate data only when its own estimate is less
  certain (Hermans and others 2008, snippet only).

### 6.3 Multi-agent world models (part C2)

MAMBA, MAZero, MARIE, CoDreamer, DIMA, CLWPO, SeqWM, DWM-RO, and SEER: none treats a communication
delay in the text read. CLWPO works on images and keeps a queue of teammate models. SeqWM masks
messages at random in training, by one snippet.

### 6.4 World models with velocity (part C6)

AHEAD gives its world model a velocity and an acceleration for each patch from optical flow, and it
stops a rollout when its uncertainty is too high. The abstracts of C-JEPA, SOLD, Slot-MPC, and Dyn-O do
not say if a slot holds a velocity.

## 7. The nearest prior work for each part of the claim

| Part | Nearest works | What they lack |
|---|---|---|
| (a) A model of the class that estimates velocity | Jeveration (dense Choice, depth as a Score), MJev-Spatial (scalar bins), Objev (scores tracks of a different model), d3 (a track with a visible probability), GMOS (not of the class; moving or static) | A velocity output |
| (b) A calibrated confidence on the velocity of each object from a camera | Query2Uncertainty (boxes), MOT-CUP (conformal in a tracker), SEA-RAFT (a mixture, not evaluated), flow uncertainty with AUSE, Kalman covariance with NEES | Calibration of a velocity for each object |
| (c) A team that moves stale messages forward with it in a planner with a latent world model | Classical: robot soccer filters with an uncertainty gate. Learned: Decoupled Delay Compensation, CDCMA, FFNet, CoBEVFlow. World models: AHEAD, calibrated model-based RL | The join: a learned perception with a calibrated spread, a learned world model planner, a decentralized team, and a test of the cause |

Part (c) is not empty. The idea "move a stale estimate forward and trust it by its uncertainty" is
classical. What we did not find is its test in a team that plans with a learned world model, with a
learned and calibrated perception, and with controls that show the calibration as a cause. A paper
must say this plainly and must run the classical form as a baseline (TB2).

## 8. Conflicts and points that are not verified

- GUI-Decisions and a mask as "a centre and 24 ray lengths": one agent read it in a blog post. A
  second agent did not find it, and the model card refused the fetch. Not verified.
- OmniJev with robot camera views and a gripper direction output: one agent reported it. A second
  agent did not find it in the repositories of that organisation. Not verified.
- The limits of Objev ("does not generate, refine or propagate masks and tracks", a token that
  "carries no motion"): the words came through a summary. Check them in the paper.
- The launch date of Jev: the post says 15 September 2026 and its metadata says 4 December 2026.
- Some facts in part A sections A4 and A5 come from the memory of the agent, not from a read: the
  metric ENCE, the loss forms of the Gaussian head and of the ensemble, the source of AURC.
- NEES values for tracking (CANMOT, ModTrack) are from snippets.

## 9. Reading list before a claim enters a paper

Read in full, in this order:

1. Decoupled Delay Compensation (arXiv 2605.26286) and CDCMA (arXiv 2604.03785): the nearest learned
   work for part (c).
2. Hermans and others 2008 and arXiv 2509.08859: the classical form of part (c).
3. CoBEVFlow (arXiv 2309.16940) and FFNet (arXiv 2303.10552).
4. Calibrated model-based RL (arXiv 1906.08312) and decision calibration (arXiv 2107.05719).
5. Kuleshov and others 2018 (arXiv 1807.00263), Levi and others 2019 (arXiv 1905.11659), and "Stop
   Regressing" (arXiv 2403.03950).
6. Jeveration (arXiv 2611.24738), MJev-Spatial (arXiv 2610.22276), Objev (arXiv 2612.04416), and the
   survey of the class (arXiv 2610.33775).
7. GMOS (arXiv 2605.30352), ROFT (arXiv 2111.03821), Query2Uncertainty (arXiv 2605.05328).
8. AHEAD (arXiv 2606.02486) and CLWPO (AAAI 2025).
9. The three audits of the class: arXiv 2611.12521, arXiv 2611.30096, arXiv 2610.36311.

Not covered by any part: video segmentation models after EdgeTAM (for example SAM 3), a speed on an
RTX 5090 for any baseline, the event camera work of 2025 and 2026, probabilistic ensembles in
model-based RL, uncertainty-aware communication beyond two works, and seven entries of the open list
of the class. Each part file ends with its own list.
