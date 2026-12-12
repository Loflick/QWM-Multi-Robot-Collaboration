# Literature review for the jev design

Date: 2026-12-11. This file is the synthesis. It ties the literature to the decisions of `DESIGN.md`
and names the baselines. It replaces the version of 2026-12-10, which rested on abstracts and snippets.

| Where | Content |
|---|---|
| `literature/part_A_class_and_calibration.md` | The System One class, open training recipes, robot uses, calibration of a continuous output, selective prediction |
| `literature/part_B_perception.md` | Pipeline parts, models with a velocity output, dynamic 3D perception, data sets and metrics, uncertainty |
| `literature/part_C_teams_and_world_models.md` | Delay in teams, multi-agent world models, classical estimation, calibration and decisions, benchmarks, world models with velocity |
| `literature/full/` | The notes of the full reads: one file for each group of entries, with quotes and section numbers. `full/README.md` holds the method. |

The three rounds of novelty checks before this pass are in `lgt/NEXT.md` sections 4.10 to 4.10.2.

## 1. How far to trust this review

### 1.1 What was done on 2026-12-10 and 2026-12-11

- First pass: 23 readers, one for each group of entries, read the works of the three part files. Each
  reader took the PDF from arXiv or from an open copy of the authors, changed it to text, and read the
  text. Each wrote a notes file with a check of every statement of the old entry.
- Second pass: 8 readers read the works that the sources of the first pass cite and that looked nearer
  to the claim, and four gap topics of the old review.
- Two reviewers got the task to refute claim parts (b) and (c). Each had a different lens and did not
  see the result of the other (`full/R1-refute-c.md`, `full/R2-refute-b.md`).
- Three editors moved the corrections into the part files.

| Pass | Read in full | Read in part | Not read in full |
|---|---|---|---|
| First pass, 150 entries | 132 | 10 | 8 (4 of them are notes that point to works of another group) |
| Second pass, 45 works | 39 | 3 | 3 |
| Second pass, entries of the open list of the class | 0 | 18 (README, model card, or abstract) | 0 |

### 1.2 Limits

- The readers are agents. No person has checked the notes against the papers. A quote in a notes file
  has a section number so that a person can check it fast.
- "In full" means the main text and the appendix parts that hold a method detail, a limit, or a number
  that the design uses. It does not mean each proof and each table of an appendix.
- The text came from `pdftotext`. A number in a figure or a garbled table can be wrong. The notes mark
  two such places (PDC-Net figure 8, U2Flow tables 2 and 7).
- One reader of the first pass gave the survey of the class to a helper agent. It states that it
  checked the main quotes itself.
- A statement "no work does X" means that the passes and the two reviewers did not find one. The
  reviewers used 36 search queries. This is strong evidence, not a proof.

### 1.3 Works that a person must get

An agent could not read these. No mirror was used.

| Work | Reason | What was read |
|---|---|---|
| Blom and Bar-Shalom, interacting multiple model, IEEE TAC 33, 1988 (doi 10.1109/9.1299) | Closed access | Abstract; the same algorithm in Genovese 2001 and in Zhang, Bar-Shalom, Watson 2011 |
| Bar-Shalom, out-of-sequence measurement with one-step lag, IEEE TAES 38(3), 2002 | Closed access | Abstract; algorithm Bl1 in Zhang, Bar-Shalom, Watson 2011 |
| Julier and Uhlmann, covariance intersection, ACC 1997 (doi 10.1109/acc.1997.609105) | Closed access | Abstract; a later open text of Julier |
| Karol and Williams, RoboCup 2005, LNCS 4020, pages 504 to 511 | Login | Nothing |
| CLWPO, AAAI 2025 (https://ojs.aaai.org/index.php/AAAI/article/view/35502) | Bot check on the AAAI site | Abstract. Its "queue of teammate models" can hold old teammate state. |
| MATCH, Ding and others, AAAI 2026 | Bot check on the AAAI site | Abstract |
| DMAWM, Xue and others, ICML 2026 (https://openreview.net/forum?id=nYyfpPubnW) | Check page of OpenReview | Abstract, poster, README |
| Intention Sharing, ICLR 2021 (openreview.net/pdf?id=qpsl2dR9twy) and MACI (openreview.net/pdf?id=boZj4g3Jocj) | Check page of OpenReview | Abstracts |
| MARO (Artificial Intelligence 348, 2025) and Shi and others (Science China Information Sciences 69, 2026) | Journal versions behind a login | The preprints arXiv 2210.06274 and arXiv 2411.19639 in full |
| Nettleton and Durrant-Whyte 2001, Grocholsky 2006, Capitán and others IJRR 2013 | Found by a reviewer, outside its budget of full reads | Abstracts |
| Hanek and others 2001 (Agilo RoboCuppers) | Named by Roth and others 2003 as the Kalman filter form | Nothing |

## 2. What the literature decides for the design

"Holds" means that the full reads support the decision. "Changed" means that the old reason was wrong
or weaker than stated. A proposal for a change of the design is in section 10. It is not a decision.

| Decision in `DESIGN.md` | State | What the full reads say | Notes |
|---|---|---|---|
| The claim does not rest on the label of the class (section 2) | Holds, stronger | The vendor confidence is a statistic of how concentrated the probabilities are, not an uncertainty estimate. No vendor page gives a calibration number. A small network with typed outputs gave a velocity for each object in 2019 (EV-IMO, event camera). | A1, B23-2 |
| Claim part (a): no model of the class estimates motion | Changed | A model of the class (d3) answers a track question with timed boxes. A benchmark (S1Arena-MM) scores models of the class on "which direction does the object move", and d3 has 96.6 percent. No model of the class gives a velocity with a unit. | P2-A1, P2-A3 |
| Claim part (b): no calibrated confidence on the velocity of an object from a camera | Holds, in a narrower form | No work tests the calibration of a velocity of an object. Published work tests the calibration of a future position from cameras (Kängsepp and Kull) and of the centre, size, and yaw of a box (Query2Uncertainty). | B5a, B5b, P2-B1, R2 |
| Velocity as bins with a log score (section 7) | Holds | MJev-Spatial reads a length in two stages of bins. GUI-Decisions uses 256 bins for one coordinate. "Stop Regressing" recommends a ratio of sigma to bin width of 0.75 and finds that the best ratio does not depend on the count of bins (21 to 201). No histogram paper tests if the histogram is calibrated. | A2b, A2a, A4b |
| A dense output as a Choice at each patch (section 7) | Holds | Jeveration: 432 queries, one for each cell of 32 by 32 pixels; about 78 ms for a dense call on one H200; no video and no motion. | A2a |
| A small model is the main model (section 15, number 3) | Holds, stronger | The models of the class with dense or spatial outputs take 78 to 161 ms for one call on an H200 or a B200. The threshold J1 is 33 ms. PlayJev states that one still frame carries no velocity. | A2a, A2b |
| Moving obstacles as the source of headroom (section 6) | Holds | No benchmark joins a delay, images, robots of different form, and transport. One 2026 work carries a payload with robots of different form and no messages at all. A reviewer can ask why our robots need messages. | C5 |
| The present QWM roll is "more than the field has" | Changed | Wrong. Several works move stale teammate information forward with a learned model: Decoupled Delay Compensation, SeqWM, Rainbow Delay Compensation, RMIO, CoDynTrust. | C1a, C2b, P2-C1, P2-C3 |
| Calibration as a cause, tested with a wrong spread at equal error (J4, E1) | Holds, with precedent | Calibrated model-based RL says only "correlated". Shi and others 2026 change the scale of the confidence of a teammate message at a fixed belief; the gain goes away and a recalibration restores it. CCTR rescales only the variance in a planner of one vehicle. Neither has a robot team with stale messages. | C4, P2-C3 |
| A classical pipeline with a Kalman filter as a control (C8) | Holds; the source was wrong | Section 6.2 gives the correct sources. The control is more necessary than before: in AHEAD a tracker with a fit of constant acceleration has 82 to 91 percent against 93.5 percent of the learned method. | C3, C4, C6, P2-C2, R1 |
| The covariance of a Kalman filter needs a consistency check (section 11) | Holds, stronger | CANMOT: a filter tuned for accuracy has an ANEES of 1,900 to 7,500 against an expected 9. ModTrack: a mean NEES of 0.38 to 0.46 against an expected 2. Neither tests the velocity part of the state. | B5b |
| A threshold on the confidence with a risk control method (E4, P3) | Changed | The guarantee holds only for independent data from the same distribution. Under typos, a language shift, and drift it breaks, and the authors name "consecutive video frames" as a case with no guarantee. | A3A5, P2-A2, P2-B2 |
| An external data set for the perception part (section 15, number 9) | Holds | MOVi: section 4.3. The best real source for a computed velocity is EVIMO2 (object poses at 200 Hz). No real data set has a direct velocity label for an object. | B4a, B4b |

## 3. The System One class

### 3.1 What makes a model a member (A1)

- Typed outputs (Choice, Score, Noul, Box), one state, many independent questions, no text output.
- Jev was released on 15 September 2026. The date 4 December 2026 is the last publication of the site.
- The vendor documents hold a pattern "What changed": send the frame before or a short history of
  frames and ask about "motion, arrivals, or differences". The answer is yes or no or a choice. There
  is no velocity output and no evaluation.
- The open list of the class has 518 entries. 26 concern video, tracking, a robot, or a real-time use.
  None names a velocity. `full/A1.md` holds the list.

### 3.2 What is known about the confidence of the class (A1, A3A5, P2-A2)

- The runtime confidence of the vendor is a statistic of the concentration of the probabilities. The
  vendor documents and one audit of open models say so. The Jev API rounds a probability to two
  decimals.
- CORE: a merged option gets 11.5 points less probability than its parts for the 0.85B model, and 5.4
  to 9.3 points less for the other sizes.
- Deußer and others find Jev 1.13 well calibrated on 37 text data sets. They do not test the Score
  output with ordered levels.
- "Confidence Is Not a Promise": a threshold from one split breaks its promise under a shift and under
  drift, also with "Learn then Test" (section 2). A certificate needs at least
  `ceil(log(delta) / log(1 - alpha))` calibration items, for example 45 at alpha 0.05.
- Messoudi and Mansar: the naive rule fails in 42 percent of the cases, the empirical rule in 51.7
  percent, and "Learn then Test" in 7.8 percent.
- Geuter and others measure the calibration of an output with ordered levels with the ranked
  probability score. This fits a choice among 41 bins.
- Objev tests the calibration of "the object exists": an error of 0.7 to 1.5 points over 15 bins.
- No work tests a model of the class on the calibration of a motion or of a continuous value from
  images.

### 3.3 Models of the class with images, video, or tracking (A2a, A2b, P2-A1, P2-A3)

| Model | Input | Output | Motion or velocity |
|---|---|---|---|
| Jeveration | One image | Dense choices, depth as one value | None |
| MJev-Spatial | Images | Length, angle, count, point as classes; 216 leaf cells for a length | None |
| GUI-Decisions | Screenshot | 256 bins for one coordinate; a mask as a centre and 24 ray lengths | None |
| Objev | 8 video frames | A choice among masks, boxes, or tracks of another model | None. "The token itself carries no motion." |
| VLX-Decide | Video | A choice among given intervals, boxes, or trajectories | None |
| VideoJev, PixelJev, YesTrack | Video or image | Typed answers | None. YesTrack "intentionally avoids sophisticated motion models". |
| d3 | Images and video | Box; track as a list of time, box, confidence, visible at 1 or 2 updates in one second | Timed boxes only. No velocity field. No calibration test. |
| Second OmniJev (not the organisation of OneJev) | Robot camera views | A direction class for the gripper of the robot; the next cell of a ball in a game | The own action of the robot. Not a measured motion of an object. |
| GS1 | Text items and images in one state | Typed answers | None. Its results are on text only. |

### 3.4 Recipes that we can run (A2a, A2b)

| Recipe | Base | Training need | Speed | Licence, code |
|---|---|---|---|---|
| PlayJev | Qwen3.5-0.8B | 12 h and 7 h on one H200 for the final run | 43 ms for one input on an H200 (authors) | Apache-2.0, training code and data public |
| OneJev | Qwen3.5-0.8B to Qwen3.8-27B | A 4B run on four GPUs is shown | 31 ms for 0.8B on an H200 (authors) | Apache-2.0, training code public. Held-out ECE about 0.02 for typed answers. |
| NanoJev | Qwen3-0.6B | One A100 80GB | Not stated | MIT, training scripts public; text only |
| Tachyone | ModernBERT with LoRA | One L4 or one RTX 3060 12GB (two documents) | Not stated | Apache-2.0; text only |
| GS1 | Qwen3.5 with its vision tower | No public trainer | Not stated | The repository gives no trainer |
| Jeveration | Qwen3.5-4B frozen, LoRA | About 4 days on 4 RTX PRO 6000 | About 78 ms for a dense call on an H200 | Apache-2.0, inference code only |
| MJev-Spatial | Qwen3.5-4B | 8 GPUs, about 242 GB peak for each | 160.6 ms for one query on a B200 | Apache-2.0, basic training loop |
| Objev | 0.8B to 9B | In the paper | In the paper | Code Apache-2.0; weights CC BY-NC-SA 4.0 |
| VLX-Decide | 2B and 27B | Not stated | Not stated | Inference code only; weights with a licence that has a revenue limit |

No source gives a speed on an RTX 5090.

### 3.5 Uses with robots (A3A5)

- JevVLA does not use a model of the class. It takes the idea of the interface.
- ReSOAR uses Jev 1.14 with images for reflexes on one robot. One call takes about 0.6 s.
- In `embodied-jev`, Jev gets text only.
- In `jev-drone`, classical code gives the target velocity. A judgment older than 1.5 s is dropped, not
  moved forward. The confidence of the choice is logged and not used.
- `system1-agents` uses a text game, not a robot.
- "Code Owns the Simulation" finds that Jev fails when one call must predict and judge.
- No robot work has more than one robot, a learned world model, or a motion estimate from the class.
- Update of 2026-12-12 (an agent pass; summaries and abstracts only): `literature/part_A_class_and_calibration.md`
  section A7 adds 13 works. The class is now used as a judge of success, as a process reward, as a
  high-level policy, and with a world action model that trains apart (JEV-WAM). So "a learned world
  model" above no longer holds. No work has more than one robot, and none measures the calibration in
  closed loop.

## 4. Perception: objects with velocity

### 4.1 State of the field (B1a, B1b, B23-1, B23-2, B23-3, P2-B1, P2-B2)

- A velocity of an object comes from a regression head (CenterPoint, BEVDet4D, StreamPETR, PF-Track) or
  from a filter after the detector (ROFT, MaskUKF, Kinematic3D, Chiu and others).
- CenterTrack gives an offset in pixels between two frames, not a velocity. The text and the code of
  the paper differ in the sign. Its loss is a plain L1 with no variance.
- ROFT tracks one object, needs depth, a mesh, and a first pose, and runs at 96.2 frames in one second
  on a laptop RTX 2080S. Its velocity error on Fast-YCB is 11.4 cm/s.
- EV-IMO gives a 3D velocity for each object from an event camera at more than 100 frames in one
  second. The velocity is up to a scale, and each test uses the exact scale.
- The dynamic 3D models give motion for each point in a relative scale (MoSE3: "one unit is the mean
  scene scale"). MonST3R has a feed-forward mode at about 40 frames in one second on an RTX 4090, and
  St4RTrack runs at 30. Most have licences for research only.
- MotionForesight predicts one future motion of an object and names "calibrated uncertainty" as future
  work.
- SAM 3 has one size (about 850M parameters, about 36 frames in one second for one object on an H100)
  and no motion output. It is not a faster baseline than SAM 2.1 tiny (91.2 on an A100) or EdgeTAM
  (150.9 on an A100).
- The robot works DynamicVLA and EARL give no explicit velocity of the object in the policy.
  DynamicVLA handles a delay of about 0.226 s by dropping stale actions.
- GMOS gives a moving or static state at 0.26 to 0.38 s for one frame, and its code is public.

### 4.2 Uncertainty for motion (B5a, B5b, B1a, B1b, P2-B1, P2-B2, R2)

- Flow uncertainty is for each pixel and is tested by ranking only (AUSE, Spearman). AUSE depends only
  on the order of the pixels, so it cannot show calibration (Ilg and others, section 5.2). No work pools
  the uncertainty of the pixels into one uncertainty for one object.
- The point trackers have a confidence head: the probability that the error is within 6 pixels (TAPIR,
  BootsTAPIR) or 12 pixels (CoTracker3). TAPNext gives a distribution over the position. None is tested
  for calibration.
- The depth models give a confidence that is tested by ranking only (UniDepthV2: nAUSE 0.54 to 0.65).
- Query2Uncertainty: an uncertainty for each object from cameras for the centre, the size, and the
  yaw, tested by coverage, also under shift. It predicts a velocity and gives it no variance.
- Kinematic3D: one camera and a Kalman filter with a speed along the heading. Each covariance is an
  identity matrix times a learned confidence. The only test is a correlation with the 3D IoU.
- Taming Perception Jitter (LiDAR) predicts velocity variances and drops them for "poor calibration".
- Future positions from cameras are tested for calibration: Kängsepp and Kull (arXiv 2211.04340) test
  FIERY on nuScenes with calibration plots before and after a recalibration, 2 s ahead. LaserFlow does
  it from LiDAR. arXiv 2608.30899 tests 95 and 99 percent coverage under a shift for tracks from a
  static camera, with a Kalman filter baseline.
- Calibration of a full distribution: the conformal calibrator of Vovk gives an exact marginal
  guarantee for independent data. Song and others give no guarantee for finite samples. Conformalized
  quantile regression gives a marginal coverage for exchangeable data.
- Event cameras, 2025 and 2026: no work reports a velocity error with a tested uncertainty.

### 4.3 Data sets and metrics (B4a, B4b)

- MOVi (Kubric), which the design requires:
  - The velocity of an object comes from the physics engine at each frame. The README and the paper do
    not state the unit or the frame. The reader infers scene units in one second in the world frame.
    Check this with a difference of positions before a training.
  - The camera does not move in A to D. In E and F it moves on a line and looks at the origin. The pose
    of the camera is a label for each frame. A velocity relative to the camera needs the camera
    velocity (a difference of positions times 12) and a rotation into the camera axes.
  - F is rendered at 512 by 512. The README has two errors: the field of view is in radians, and the
    stated direction of the camera X axis does not fit the stated frame.
  - No licence of the data was found. The generator is Apache 2.0.
- nuScenes: the velocity is a centred difference of boxes that are labelled at 2 Hz. AVE uses its 2D
  part in m/s.
- Fast-YCB (synthetic) is the only robot data set with an exact velocity label.
- EVIMO2: object poses relative to the camera at 200 Hz, a camera that moves, and objects that move.
- DTTD: the objects do not move. Our old entry was wrong.
- RoPT is a pose tracker, not a benchmark. Its robot data have no link and no licence.

## 5. Baselines to compare against

`DESIGN.md` section 10 holds the decided list. This section gives the facts that each baseline needs.
Section 10 of this file holds the proposals for a change.

### 5.1 Perception baselines

| Name | Decided | Facts from the full reads |
|---|---|---|
| PB1: RTMDet-Ins-tiny, association, Kalman filter | Runs | mmdetection is Apache 2.0. mmdet 3.3.0 needs mmcv from 2.0.0rc4 to below 2.2.0 and mmengine from 0.7.1 to below 1.0.0. The documents name only lower limits for Python and PyTorch. The recipe has 300 epochs on COCO with polygon masks. |
| PB2: SAM 2.1 tiny or EdgeTAM with the filter | Named only | Both keep an IoU head and a head for "the object is present". |
| PB3: NeuFlow v2 pooled over the mask | Runs | Apache 2.0, weights public. 0.015 s on an RTX 2080 at 1024 by 436 in half precision. The script fixes the batch and the image size at the start. The repository names Python 3.8 and PyTorch 2.0.1. |
| PB4: a point tracker pooled over the mask | Named only | CoTracker3 has a licence for non-commercial use. |
| PB5: an offset head in the style of CenterTrack | Runs | Build it from the code, not from the text of the paper. The offset is in pixels with no time unit. |
| PB6: ROFT | Named only | One object, depth, a mesh. Stage B is not in the ICML paper. |

### 5.2 Uncertainty baselines

| Name | Method | Facts from the full reads |
|---|---|---|
| UB1 | Gaussian head | Kendall and Gal derive it (equations 7 and 8) and train with a Laplace likelihood in their experiments. |
| UB2 | Deep ensemble of 5 | Loss in equation 1, mixture rule in section 2.4 of the paper. Five forward passes. |
| UB3 | Evidential regression | One pass. No formal guarantee. Calibration shown on depth only. The weight of the regularizer needs tuning. |
| UB4 | Dropout at test time | 50 passes in Kendall and Gal, about 50 times slower. |
| UB5 | Recalibration after training | Kuleshov: equation 9 and algorithm 1. Levi: "STD scaling" with one scalar (equation 11); equation 12 as printed does not fit a Gaussian log likelihood. Levi shows that the test of Kuleshov can pass a confidence with no relation to the error. |
| UB6 | Conformalized quantile regression | One network for both quantiles. The coverage is marginal and needs exchangeable samples. |
| UB7 | Covariance of the Kalman filter of PB1 | Report the NEES of the velocity block alone (expected value 2 for a 2D velocity). A filter tuned for accuracy is not consistent. |

Do not build the two-hot baseline from equation 3.2 of "Stop Regressing" (arXiv version 1): it swaps
the two weights. Equation 12 of DreamerV3 is correct.

### 5.3 Team baselines

| Name | What it does with a stale message | Facts from the full reads |
|---|---|---|
| TB0 | The present QWM roll | Ours |
| TB1 | Hold | Ours |
| TB2 | A Kalman filter for each object and teammate, with an uncertainty gate | `full/C3.md` section 0 gives the steps for our case. The open sources test the out-of-sequence update for a lag of one step only. The expected NEES for a state of 4 values is 4. |
| TB3 | Decoupled Delay Compensation, arXiv 2605.26286 | The nearest learned work. A GRU transition model inside a Kalman loop with a covariance. Delays of 0 to 12 steps. Its baselines are a first-order Kalman filter and Rainbow Delay Compensation. |
| TB4 | FFNet (the NeurIPS 2023 paper is arXiv 2311.01682) | Moves a feature map with a learned time derivative, 100 to 500 ms. The repository has no licence file of its own. |
| TB5 | CoBEVFlow | Moves the features of each box. No confidence. |
| TB6 | CDCMA | Predicts the future observations of the sender. Delay of 1 to 5 steps. No code. |
| TB7 | Training at the lag of the test | Delay-Aware MARL models the action delay; CoDe trains with no delay and uses the age of a message. |
| New | MARO, arXiv 2210.06274 | Predicts a mean and a variance for a missing observation and uses only the mean. This is the form of our condition C2 (the confidence is not used). |
| New | DA-Dreamer (Karamzade and others 2025) | One agent, images. Rule in the world model: posterior if the observation came, prior if not. MIT. A method to put a late message into a world model. |

## 6. Teams with stale information

### 6.1 Learned methods (C1a, C1b, P2-C1, P2-C3, R1)

| Work | Moves stale teammate information forward | Uncertainty used | Calibration tested | Learned world model and planner | Images | Robots |
|---|---|---|---|---|---|---|
| Decoupled Delay Compensation (2026) | Yes: GRU model in a Kalman loop, 0 to 12 steps | A covariance in the filter; the policy does not see it | No | A learned transition model; no planner | No | Simulation |
| SeqWM (ICLR 2026) | Yes: a cache gives the earlier prediction of the teammate for this step | No | No | Yes: MPPI on a learned world model for each robot | No | Two real quadrupeds |
| Herald (2026) | No: it rebuilds lost messages | Yes: a confidence lowers the weight of a rebuilt message | No. Without the confidence term: 50.5 against 52.5 percent. | Yes (the world model team of Egorov and Shpilman) | No | No |
| CoDynTrust (2025) | Yes: delayed LiDAR regions, linear velocity | Yes: a trust value times a decay with the delay | No | No planner | No (LiDAR) | Vehicles, perception only |
| Rainbow Delay Compensation (NeurIPS 2025) | Yes: rebuilds the delayed parts of the observation | No | No | No | No | No |
| RMIO (Shi and others, preprint) | Fills a lost observation with a world model and teammate observations | No | No | World model; no planner at test time | No | No |
| CDCMA (2026) | Predicts future observations of the sender | A learned score of gain and cost | No | No | No | No |
| FFNet, CoBEVFlow | Yes: features, by a learned rate or a box motion | No | No | No | LiDAR and camera features | Vehicles, perception only |
| Gao and others 2021 (arXiv 2111.03751) | Yes: a learned graph network for a delay of 0.1 to 0.7 s | Yes: a fusion gain from a learned covariance of a deep ensemble | No | A learned forward predictor; no planner | RGB-D object locations | 4 simulated vehicles, 2 real robots |
| APLaW-V2X (arXiv 2611.35487) | Yes: delayed roadside evidence enters at its capture time and learned latent transitions carry it to the present | No | No | Yes: a learned latent world model and a flow planner | Images; no explicit velocity | One vehicle and one roadside unit |
| Agentic LinkDreamer (arXiv 2610.39258) | Yes: a stale feature with motion compensation | Yes: a predicted variance gates the imagination, and a confidence map scales the features. One ablation removes the uncertainty input. | No | A learned latent world model; the controller chooses a communication mode, not a motion | No (LiDAR) | 2 vehicles, perception only |
| Shi and others 2026 (arXiv 2610.19215) | No | The confidence of a teammate message | Yes, and a wrong scale removes the gain | No | No | No |

The rows of Gao, APLaW-V2X, and Agentic LinkDreamer come from the reviewer for part (c), who read each
in full. `full/R1-refute-c.md` holds the quotes. No reader of the passes has checked these three.

Other facts:

- Delay-Aware MARL models the action delay and treats the observation delay as the same problem.
- DACOM: 10 to 90 percent is the mean ratio of the delay. A buffer keeps older messages.
- CoDe: delays of 3 or 5 steps, fixed or from a normal distribution, tested in SMAC only.
- Temporal message control holds a message until it is 4 to 6 steps old and then drops it.
- ADMAC gives each message a learned weight. The age has no role, and the weight is not tested.
- SEER lowers the weight of an old observation by its age and does not move it forward.
- No learned work gives the delay in seconds, except two car papers (0.2 to 0.8 s).

### 6.2 The classical form (C3, C4, P2-C2, R1)

The old review said that robot soccer teams move a stale estimate forward with a Kalman filter and gate
teammate data by its uncertainty, and it cited one 2008 paper. The full reads give this:

| Source | Moves a stale estimate forward | Trust by uncertainty |
|---|---|---|
| Work and others, AAMAS 2008 (cited before as Hermans) | No. A used estimate enters the filter "as if it were locally generated". | In part: a robot uses a teammate only if it has not seen the ball for 3 frames and the teammate "is confident". No threshold. |
| Roth, Vail, Veloso, IROS 2003 | No velocity. The uncertainty grows by a constant in each step. The authors say that a Kalman filter is not possible because the clocks differ. Latency 0.5 s on average, up to 5 s. | Yes: the teammate estimate with the lowest standard deviation that passes an age check. |
| B-Human 2022 | Yes: a robot sends the speed of the ball, and a friction model gives where it stops. Messages are 1.91 s late on average. | No rule is described. |
| B-Human 2026 and Suriani 2025 (as C3 reads them) | Yes, with a Kalman filter | Yes, a weight by confidence |
| Decentralized data fusion: Nettleton and Durrant-Whyte 2001 (abstract only); Capitán and others 2011 (read in full by the reviewer) | Yes: a constant velocity model for delayed estimates of a teammate | Yes: weights by covariance. Capitán uses cameras that measure the velocity of the target in the image, and a second paper gives the fused belief to a POMDP planner for a team of aircraft. |
| ETSI Collective Perception Message (TR 103 562) | A standard: each shared object has a speed, a confidence, and an age. | A standard field |

So the classical form is real, and it is older and wider than robot soccer. No single robot soccer
source that was read in full has both halves. The decentralized data fusion works have both, with
cameras and a planner, and with a model that is not learned.

### 6.3 Multi-agent world models (C2a, C2b)

- No work of this part handles a delay, an age, or a loss of a message, except SeqWM (section 6.1) and
  SEER (a weight by age).
- Only MAZero plans at test time, and its search is central. Without the search the agents keep 90.1
  percent of the win rate.
- MARIE is in TMLR, not ICLR. Its world model is used in training only.
- DWM-RO has a learned stochastic gate with the reconstruction error as one input, not a threshold.
- CALL widens its communication range when its own prediction error is high. It does not handle a late
  message.
- MAMBA and CoDreamer keep decentralized world models up to date with fresh messages in each step.

### 6.4 World models with velocity, and calibration in planning (C6, C4, P2-C3)

- AHEAD gives its world model a 2D flow velocity for each patch. Its rollout stops when the variance
  over 5 samples exceeds the 90th percentile of the training set. The only evidence for the
  uncertainty is a correlation of 0.78 with the error. No control separates the calibration.
- Calibrated model-based RL: the same agent with and without a recalibration. A bandit with a correct
  model gives no gain. The authors say "correlated".
- Decision calibration shows a "slight" gain in the decision loss.
- PETS tests if an uncertainty is present, never its scale. PlanCP reports no coverage on test data,
  and its planner does not use the interval.
- CCTR: a recalibration of the variance alone lowers the error of a planner (8.63 to 6.73). The
  calibration error moves only from 0.1567 to 0.1540, so the gain can come from the scale.
- The paper on adaptive conformal regions for a planner does not show a safer plan.
- Casado-Pérez and others 2026 (arXiv 2611.21783) test the calibration of an uncertainty map in closed
  loop for 4 simulated surface vehicles. Their planners are "invariant to the scale of the uncertainty",
  so such a planner cannot react to a wrong scale. Their communication has no delay.
- Lee and Shim 2026 (arXiv 2607.05957): two camera drones with a delay tag. A wrong model of the
  covariance gives 2.8 times the error. The model changes, not the scale.

## 7. The nearest prior work for each part of the claim

| Part | Verdict of the passes | Nearest works | What stays open |
|---|---|---|---|
| (a) A model of the class that estimates the motion or the velocity of an object | "Motion": published. "Velocity with a unit": not found. | d3 (timed boxes), S1Arena-MM (direction of motion as a choice), the vendor pattern "What changed"; outside the class: EV-IMO, PF-Track, CenterPoint | A velocity with a unit as a typed output with a tested distribution. This is a small step, and the claim must not rest on it. |
| (b) A calibrated confidence on the velocity of each object from a camera | Weakened, not refuted (R2) | Query2Uncertainty (box, not velocity), Kängsepp and Kull (future position from cameras), Kinematic3D (covariance, not tested), ModTrack and CANMOT (position only), Taming Perception Jitter (velocity variances, dropped) | A test of the calibration of a distribution over the velocity of each object, from a few camera frames, relative to a camera that moves, in distribution and under shift, against the baselines |
| (c) A team that moves stale messages forward with it, in a planner with a learned world model, with the calibration shown as a cause | Weakened, not refuted (R1) | The table of section 6.1 and the decentralized data fusion works of section 6.2 | In a decentralized robot team that plans with a learned world model: a change of only the scale of a velocity confidence from images changes the team success, and the calibrated form beats a classical Kalman filter with covariance weights that gets the same image velocities |

What a reviewer will write, from the two refutation files:

- For (b): "The claim is one head away from published work. Add a variance head for the velocity to a
  camera detector, recalibrate it, and you have it." The answer must be the comparison itself: that
  baseline, and the difference of two calibrated position distributions, in the tables.
- For (c): "Decentralized data fusion has moved delayed teammate estimates forward and weighted them by
  covariance since 2001, with cameras and with a planner. Inverse variance weighting predicts your
  causal result." The answer must be the control that only the scale changes, the growth of the effect
  with the delay, no effect at zero delay, and a win against the classical filter with the same
  velocities.

The idea is not new in any single part. The paper can claim the join and the test of the cause. It
must say this in plain words and run the classical form as a baseline.

## 8. Points of the old review that are now settled

| Point | Result |
|---|---|
| GUI-Decisions and a mask as "a centre and 24 ray lengths" | True. The repository, the card of the merged model, and the blog state it. |
| OmniJev with robot camera views and a gripper direction | A different project with the same name. It gives the own action of the robot. |
| The limits of Objev | Both quotes are in the paper (section 3.1 and the limitations paragraph). |
| The launch date of Jev | 15 September 2026 |
| ENCE, the losses of the Gaussian head and of the ensemble, the source of AURC | Checked with equation numbers in `full/A4a.md` and `full/A3A5.md`. AURC and E-AURC are in Geifman, Uziel, El-Yaniv 2019, section 3. |
| NEES values of CANMOT and ModTrack | Section 2 of this file; tables I and II of CANMOT and table 8 of the ModTrack supplement |

## 9. Open questions that the full reads raise

The readers must not decide these. Each notes file ends with its list. The main ones:

1. The frame and the unit of "velocity relative to the robot", and if a turn of the camera adds a term.
   Stage A has no rotation, so this matters for MOVi first.
2. Calibration for each axis or for the vector (the energy score of Gneiting and Raftery, equation 22).
3. The main calibration metric to fix before a run. Levi shows a weakness of the test of Kuleshov. The
   ranked probability score fits bins. AUSE measures ranking only.
4. Marginal or conditional calibration, and how to split the calibration data. Frames of one episode
   are not independent. A split by episode is the least that the sources support.
5. Is the calibration also measured after the forward move of a stale message?
6. A fixed sigma of the target makes the predicted histogram wider (a derivation of one reader, not
   from a source). Does the design correct for it or recalibrate?
7. Is the Kalman filter baseline tuned for accuracy or for consistency? The two aims conflict.
8. Does a teammate send a raw detection (then the out-of-sequence update applies) or its own estimate
   (then a forward prediction and covariance intersection apply)?
9. The delay in seconds. The classical sources name 0.5 to 2 s. Our lag of 1 to 8 steps is 0.1 to 0.8 s.
10. Why do the robots need messages at all (the question that HA-DiPO raises)?

## 10. Proposals for the design (not decided)

A change of a decision belongs to Munish and Logan.

| Number | Proposal | Reason |
|---|---|---|
| L1 | State the claim in the narrow forms of section 7. Remove "motion" from part (a), or remove part (a) as a claim. Write "a calibrated distribution, tested", not "a confidence". | Both reviewers; P2-A1; P2-A3 |
| L2 | Add Decoupled Delay Compensation (TB3) as a team baseline. Decide if it replaces FFNet (TB4) or stands beside it. | It is the nearest learned work, and its authors compare with a Kalman filter. FFNet has no licence of its own. No code of TB3 was found, so it needs our own implementation. |
| L3 | Add one team condition: the classical Kalman filter with covariance weights that gets the velocities of our model. | The demand of the reviewer for part (c). Condition C8 uses the modular perception, so it mixes two changes. |
| L4 | Add two perception baselines for part (b): the difference of two calibrated position distributions, and a recalibrated variance head (UB1 with UB5 covers the second). | The demand of the reviewer for part (b) |
| L5 | In E1, sweep the scale of the spread over 0.25, 0.5, 1, 2, and 4, with the shuffled spread, at each lag and at lag 0. | One wrong scale cannot show that the gain has its peak at the true scale. The design has 0.3 and 3 today. |
| L6 | State as a requirement of point P3 that the trust rule uses the size of the spread and does not normalize it. | A rule that normalizes cannot react to a wrong scale, and then the control of J4 has no meaning. |
| L7 | Do not rely on a risk control threshold as safe under shift. Report its failure rate on the shift sets, with a split by episode. | Section 2 of this file |
| L8 | For the Kalman filter baseline, report the NEES of the velocity block, and report the filter tuned for accuracy and tuned for consistency. | B5b |
| L9 | Cite as the nearest prior work: Decoupled Delay Compensation, SeqWM, Herald, CoDynTrust, Shi and others 2026, CCTR, the decentralized data fusion works, Query2Uncertainty, Kängsepp and Kull, Kinematic3D, EV-IMO, d3, and S1Arena-MM. | Section 7 |
