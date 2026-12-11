# B5b: uncertainty for tracking and for the velocity of an object (second half)

Reader: one agent. Date: 2026-12-11. Entries: `part_B_perception.md`, lines 186 to 209.
Downloads: arXiv PDFs, converted with `pdftotext` (and `pdftotext -layout` for the tables of CANMOT and
of the planning paper). Licences come from the GitHub API (`repos/<owner>/<repo>`).

| Entry | Read | Our entry | Threat to a claim part |
|---|---|---|---|
| MOT-CUP (2023) | FULL | CONFIRMED, with additions | low, (b) and (c) |
| Taming Perception Jitter (2026) | FULL | CONFIRMED, with additions | low, (b) |
| PAC multi-object detection and tracking (2022) | FULL | CONFIRMED | low, (b) |
| Two-step conformal bounding boxes (2024) | FULL (main text, App. A, App. B; App. C extra plots skimmed) | CONFIRMED | low, (b) |
| Adaptive conformal prediction for motion planning (2023) | FULL (arXiv copy) | CONFIRMED | low, (c) |
| CUQDS (2025, AAAI) | FULL | CONFIRMED, with additions | low, (b) |
| CANMOT (2026) | FULL | CORRECTED | low, (b) |
| ModTrack (2026) | FULL (main text, Supp. A, B.1, B.2, C, G, H, L) | CONFIRMED, with values | low, (b) |

## Answer to extra check 1: is there a calibrated velocity confidence from a camera?

| Work | Sensor | Uncertainty is on | Form | Test, values, table | Velocity has its own tested uncertainty? |
|---|---|---|---|---|---|
| MOT-CUP | LiDAR (V2X-Sim, CARLA) | box variables of a detection, then the track box | Gaussian std per variable, scaled by a conformal quantile (interval per variable) | NLL and CRPS at IoU 0.5 and 0.7, Table III; no coverage, no calibration error | No |
| Taming Perception Jitter | LiDAR (CenterPoint) | x, y, vx, vy, yaw of a detection | Gaussian variance per variable | positional ECE 0.056 (nuScenes) and 0.138 (own data), Table I; reliability plot Fig. 3 | No. The detector predicts velocity variances, but the authors drop them for "poor calibration"; no number |
| PAC MOT | camera (COCO, MOT17) | box set of a detection, edge set between frames | prediction set with (epsilon, delta) PAC guarantee | FNR vs target: detection 0.097 vs 0.2 (Fig. 1); edge FNR 0.004 vs 0.005 (Table 1); composed FNR 0.136, 0.051, 0.023 vs 0.21, 0.205, 0.201 (Table 2) | No |
| Two-step CP boxes | camera (COCO, Cityscapes, BDD100k) | 2D box coordinates, class label | interval per coordinate, class-conditional coverage | empirical coverage vs 0.9; Box-Std Cov 0.88 to 0.89 (Table 2, COCO); Fig. 3, Fig. 4 | No |
| ACP planning | simulated noisy position of a frisbee (no camera) | multistep future position | norm ball (region on prediction error), adaptive | one-step miscoverage 2.36, 0.94, 1.57, 1.73 percent at delta 0.1 (Example 1, double pendulum); no coverage reported for the frisbee case | No |
| CUQDS | trajectory data of Argoverse 1 (input is past tracks, not images) | future trajectory | interval, mean plus or minus q times sigma | coverage rate (CR) 0.716 to 0.832 vs target 0.9 (Table 2, 3); NLL | No |
| CANMOT | LiDAR (CenterPoint on nuScenes) | KF track state, 9D measurement space (x, y, z, w, l, h, vx, vy, yaw) | covariance | ANEES vs 9, and chi-square violation rate pv vs 5 percent (Table I, II) | No. vx, vy are inside the 9D NEES; no separate velocity NEES |
| ModTrack | camera (WildTrack 7 cameras, MultiviewX 6 cameras), also radar | 2D BEV position of a matched track | covariance (state is 4D with velocity) | mean NEES 0.46 and 0.38 vs 2.0, 1-sigma and 2-sigma coverage (Supp. Table 8) | No. Only the 2x2 position block is tested |

Result: none of the eight works gives a tested, calibrated uncertainty on the velocity of each object.
The one work that predicts a velocity variance (Taming Perception Jitter, LiDAR) reports that it is
badly calibrated and does not use it. Claim part (b) holds against this group.

Quotes for this point:
- Taming, Sec. III-C: "including them into the motion classifier has a detrimental effect to its performance due to poor calibration of their variance estimates."
- ModTrack, Supp. G: "e = zgt − zpred and P is the predicted 2 × 2 position covariance."

## Answer to extra check 2: the NEES values of CANMOT and ModTrack (Kalman filter baseline)

CANMOT (LiDAR, nuScenes val, CenterPoint detections, constant-velocity KF, state dimension 10,
NEES in the 9D measurement space, expected ANEES = nz = 9). Table I (mANEES column, mean over classes):

| Variant | Frame | mANEES |
|---|---|---|
| CANMOT-SC (Q optimized per class for AMOTA, R = class sample covariance) | local | 20.4 |
| CANMOT-Opt (Q and R optimized per class for AMOTA) | local | 2092.3 |
| Shared-Opt (one Q, R for all classes, optimized) | local | 1902.5 |
| SC-T, SC-V, SC-TV (sample covariances from train, val, trainval) | local | 52.3, 43.3, 49.4 |
| Shared-Opt | global | 7545.1 |
| SC-T, SC-V, SC-TV | global | 51.8, 42.3, 48.7 |
| Poly-MOT (reproduced) | global | 6 x 10^14 (P lost positive semidefiniteness) |

Table II gives the violation rate pv of the 95 percent NEES bound (expected 5 percent). CANMOT-SC: 24.6
percent over all classes, class values 20.4 (car) to 45.1 (bus) percent in the table. The text of Sec.
V-C says "between 24.6 % and 45.1 %"; 24.6 is the all-class value, so the text and the table disagree on
the low end. CANMOT-Opt: 93.8 percent. Shared-Opt
(local): 96.1 percent. Shared-Opt (global): 98.0 percent.
Conclusion of the authors (Sec. V-C): no evaluated filter is consistent; no violation distribution
passes the chi-square test at 1 percent; the standard KF MOT baselines are "severely overconfident".
They call the test "explorative" because the samples are not independent.

ModTrack (camera, BEV, GM-PHD with Kalman update, state m = [x, y, xdot, ydot], P is 4x4; NEES on the
2x2 position block, expected 2). Supp. Table 8, matched track and ground-truth pairs only (1.0 m gate):

| Dataset | N | Mean NEES | 95% CI for mean | 1-sigma cov. (nominal 39.3%) | 2-sigma cov. (nominal 86.5%) |
|---|---|---|---|---|---|
| WildTrack | 879 | 0.46 | 1.87-2.13 | 88.4% | 98.6% |
| MultiviewX | 1317 | 0.38 | 1.89-2.11 | 91.9% | 99.6% |

Conclusion of the authors: the covariances are "conservative, i.e., slightly over-dispersed", with "no
evidence of overconfidence". My note: a mean NEES of 0.46 against 2.0 is a factor of about 4 in
variance, so "slightly" understates it. Both test sets are short (40 frames at 2 fps per dataset).

Consequence for the design: the two references disagree in sign. A LiDAR KF tuned for accuracy is
overconfident by a factor of 2 to 800 (CANMOT). A camera filter with hand-set covariances is
underconfident by a factor of about 4 (ModTrack). Neither tests the velocity block. Our KF baseline must
report NEES for the velocity block on its own (2D, expected 2), not only for the position or the full
state.

## Answer to extra check 3: conformal guarantees, conditions, and time correlation

| Method | Guarantee | Conditions | Time-correlated data |
|---|---|---|---|
| MOT-CUP | 1 − alpha <= P(Y in C) <= 1 − alpha + 1/(N+1) per variable (Lemma 3.1, Prop. 1) | i.i.d. calibration and test points | Not handled. Scores pool all detections of all frames of 10 validation scenes; scenes split 80/10/10 |
| PAC MOT | (epsilon, delta)-correct sets; composition adds epsilons and deltas (Theorems 2 to 5) | i.i.d. calibration set from D | Not handled. For MOT17, the first half of each sequence calibrates and the second half tests |
| Two-step CP | class-conditional coverage >= (1 − alpha_L)(1 − alpha_B) for all box coordinates jointly (Eq. 5), max-rank correction for multiple coordinates | exchangeable calibration and test samples, fixed P_XY; only true positives are covered | Not handled. All objects of one image go to one split; images split at random |
| ACP planning | long-run average coverage of the one-step error, bounds 1 − delta − p1 and 1 − delta + p2, p1, p2 to 0 as T grows (Theorem 3); planner safety in the same average sense (Theorem 7) | no exchangeability; needs recursive feasibility of the MPC; the multistep regions assume R(t+1) and R(t+tau) i.i.d., which the authors say is not true | Handled by design: online update of delta from the error stream (Gibbs and Candes), sliding window of 30 measurements in the case study |
| CUQDS | goal of long-run average coverage, sum of err over T to alpha; I found no theorem or proof in the paper | train and validation from one distribution, test shifts in time | Handled by an online P-control update of the quantile. Measured coverage misses the target: CR 0.716 to 0.832 at target 0.9 (Table 2) |

The z-test of Taming Perception Jitter is not conformal, but it names the same problem: "Successive
detections of the same object are serially correlated" (Sec. III-B). It sets the effective sample size of
each window to one and still tunes the threshold by hand.

## Answer to extra check 4: how the planner uses the region

The MPC (Eq. 7) imposes c(x(t+tau), yhat(t,tau)) >= L * C(t+1,tau) for each step tau of the horizon. L is
the Lipschitz constant of the constraint. So the region radius enlarges the safety margin around each
predicted obstacle position. Theorem 7 gives average safety >= 1 − delta − p1 if the MPC stays feasible.

Evidence that the right coverage gives a better or safer plan: weak. Table 1 (frisbee with drag, 1000
Monte Carlo runs per delta) compares three uncertainty methods with the same MPC: the proposed ACP, the
bootstrap method of Wei et al. (2022), and an EKF Gaussian. At delta 0.025: success 99.2 / 100 / 100
percent, feasibility 83.8 / 87.4 / 97.1 percent, mean d_min 2.91 / 14.2 / 5.27. At delta 0.05: success
100 / 100 / 100, feasibility 80.9 / 90.3 / 97.6, d_min 2.74 / 4.97 / 4.25. ACP gives a less conservative
plan (smaller d_min) with lower feasibility and no gain in safety. The paper reports no coverage for the
frisbee case, so it does not link a measured coverage to the plan. No control varies the calibration
while it keeps the predictor fixed.

## Answer to extra check 5: speed, code, licence

| Work | Speed and hardware | Code | Licence |
|---|---|---|---|
| MOT-CUP | tracker 877 to 1457 FPS (Table I), 13.2 percent lower FPS than the base tracker; Intel Core i9-10900X, four Quadro RTX 6000 | https://github.com/susanbao/mot_cup (via the project page) | not stated (GitHub API: none) |
| Taming Perception Jitter | not stated | https://github.com/TUMFTM/autoware_motion_classifier | Apache-2.0 (GitHub API) |
| PAC MOT | not stated | Google Drive file (App. F) | not stated |
| Two-step CP | not stated in the sections read | https://github.com/alextimans/conformal-od | AGPL-3.0 (GitHub API) |
| ACP planning | MPC at 20 Hz, horizon 10 (simulation); no compute time | not stated | not stated |
| CUQDS | not stated; Intel Core i9-10900X, four Quadro RTX 6000 | not stated | not stated |
| CANMOT | not stated | https://github.com/rst-tu-dortmund/CANMOT | BSD-3-Clause (GitHub API) |
| ModTrack | 443.9 ms perception plus 103.2 ms tracking per frame, 7 cameras, RTX 3090 (Supp. Table 5) | https://github.com/JackRobs25/ModTrack | not stated (GitHub API: none) |

## Entries

### MOT-CUP (2023)

- Source read: https://arxiv.org/pdf/2303.14346 (v2, 31 Jan 2024). All sections I to V, Tables I to IV. 7468 words.
- What it does: collaborative 3D object detection on LiDAR point clouds of 2 to 5 connected vehicles
  (V2X-Sim, CARLA). A direct-modeling head predicts a Gaussian std for each box variable; split conformal
  prediction scales each std by a quantile. The scaled std becomes the measurement noise of the Kalman
  filter (SDKF), and a negative log likelihood score re-associates unmatched detections (NLLAI). It
  plugs into SORT and ByteTrack with three detectors (Lower-bound, DiscoNet, Upper-bound).
- Results that matter to us: HOTA gain up to 0.85, MOTA up to 1.13 (Table I). High occlusion: HOTA +4.01
  percent (Table II). NLL up to 41x lower than baselines, CRPS up to 37 percent lower (Table III).
- Confidence: yes, per box variable. Calibrated by split conformal prediction. Tested with NLL and CRPS
  only. No empirical coverage is reported, though the method claims a coverage guarantee.
- Code, weights, licence: project page https://coperception.github.io/MOT-CUP/, repo susanbao/mot_cup; licence not stated.
- Check of our entry:
  - "Conformal prediction on collaborative detections, propagated into the Kalman prediction and association, on V2X-Sim": CONFIRMED.
  - "2 percent accuracy gain and 2.67x reduction in uncertainty": CONFIRMED (abstract; "uncertainty" is NLL).
  - "The abstract names no calibration metric": CONFIRMED. The body uses NLL and CRPS, not a coverage or calibration error. Add: the sensor is LiDAR.
- Relation to the claim: (a) no, no decision model of motion. (b) no, LiDAR, box variables, no velocity. (c) partly in spirit, agents share detections, but there is no stale message, no planner, and no world model.
- Use for the design: the conformal scaling of a learned std (sigma times q) is a simple recalibration step we can test for the velocity head.
- Quotes:
  - Sec. II-c: "Current KF-based algorithms typically use a fixed measured uncertainty for all detections without considering rigorously estimated uncertainty".
  - Sec. III-D: "we adjust the standard deviation by σ̂i = σ̂i q̂i to achieve rigorously estimated uncertainty."

### Taming Perception Jitter (2026)

- Source read: https://arxiv.org/pdf/2606.09350 (v1, 8 Jun 2026). All sections I to V. 6020 words.
- What it does: CenterPoint gets variance heads for x, y, vx, vy, yaw, trained with a Gaussian NLL. A
  two-sample z-test on the positions in two halves of a short window, normalized by the predicted
  variances, labels a track static or dynamic. Static tracks get zero velocity and a smoothed position
  in Autoware. Training: nuScenes, then fine-tuning on 1,357 own samples.
- Results that matter to us: AP static vs dynamic, z-score 0.94 / 0.98 vs velocity threshold 0.95 / 0.98
  for vehicles / pedestrians (Table II). Fewer false dynamic tracks in road tests, shown qualitatively
  (Fig. 4, 5, 6), no count. Speed not stated.
- Confidence: positional variance only is used. Positional ECE 0.056 on nuScenes and 0.138 on own data
  (Table I). Velocity and yaw variances are dropped after training for poor calibration; no number.
- Code, weights, licence: https://github.com/TUMFTM/autoware_motion_classifier, Apache-2.0 (GitHub API).
- Check of our entry:
  - "LiDAR detector with aleatoric uncertainty and a two-sample z-test over short windows decides moving or static": CONFIRMED.
  - "parity with velocity thresholding on nuScenes and fewer false dynamic predictions": CONFIRMED.
  - "no calibration metric and no speed": CONFIRMED for the abstract. The body gives positional ECE (Table I). Speed is not stated in the body either.
- Relation to the claim: (a) no. (b) no, and it is evidence for (b): the learned velocity variance of a LiDAR detector is not usable. (c) no.
- Use for the design: a negative result to cite for (b); a static vs dynamic AP metric; the warning that a window test needs an effective sample size.
- Quotes:
  - Sec. III-C: "including them into the motion classifier has a detrimental effect to its performance due to poor calibration of their variance estimates."
  - Sec. III-B: "Successive detections of the same object are serially correlated".

### PAC multi-object detection and tracking (2022)

- Source read: https://arxiv.org/pdf/2204.07482 (v1, 15 Apr 2022). All sections 1 to 7, App. A to F (proofs skimmed). 8050 words.
- What it does: builds PAC prediction sets for each stage of Faster R-CNN (proposal, presence, location)
  and composes them into a detection set. For tracking (Tracktor), it builds an edge set of IoU links
  between frames. Data: COCO (person, car) and MOT17 ground-truth sequences.
- Results that matter to us: detection set error 0.097 vs target 0.2 (Fig. 1). Edge FNR 0.004 vs 0.005, AFP
  0.445, better than top-2 to top-5 sets (Table 1). Composed FNR below target in all three cases (Table 2).
- Confidence: yes, sets with a PAC guarantee, tested by empirical error vs target. No velocity.
- Code, weights, licence: Google Drive link in App. F; licence not stated.
- Check of our entry: "Prediction sets for detections and frame-to-frame associations with a PAC coverage guarantee": CONFIRMED. Add: camera images.
- Relation to the claim: (a) no. (b) no, sets on boxes and links, not velocity. (c) no.
- Use for the design: nothing direct. The composition rule (errors add) is a reference if we chain detection and velocity guarantees.
- Quotes:
  - Abstract: "the edge prediction set contains its true transition across frames with high probability."
  - Sec. 7: "our prediction sets may be conservative."

### Two-step conformal bounding boxes (2024)

- Source read: https://arxiv.org/pdf/2403.07263 (v2, 30 Jul 2024). Sections 1 to 7, App. A, App. B.1 to B.5; App. C plots not read in detail. 14458 words.
- What it does: conformal intervals on the four 2D box coordinates of a pre-trained detector (detectron2
  Faster R-CNN, COCO), class-conditional. A first conformal step builds a label set (alpha_L 0.01); the box
  quantile is the max over the label set. Three scores: residual (Box-Std), ensemble-normalized (Box-Ens),
  quantile regression (Box-CQR). Max-rank correction across coordinates.
- Results that matter to us: target coverage 0.9 met per class on COCO, Cityscapes, BDD100k (Fig. 3, 4).
  Box-Std Cov 0.88 to 0.89, MPIW 77 to 103 px (Table 2). DeepEns and GaussianYOLO undercover badly (Cov 0.21, 0.08).
- Confidence: yes, intervals with class-conditional coverage; tested by empirical coverage and width.
- Code, weights, licence: https://github.com/alextimans/conformal-od, AGPL-3.0 (GitHub API). ECCV 2024 per the repo description.
- Check of our entry: "Box intervals with coverage guarantees, plus a conformal step over class labels": CONFIRMED.
- Relation to the claim: (a) no. (b) no, image-plane boxes, single frames. (c) no.
- Use for the design: the Box-Ens score (residual over a heuristic sigma) is the same shape we need for a
  velocity interval. Table 2 shows that a raw Gaussian head undercovers; a useful baseline row.
- Quotes:
  - Sec. 2.3: "the provided guarantees only hold for true objects that are actually detected (true positives)".
  - Sec. 6.2: "Results confirm the unreliability of produced uncertainties due to their lack of guarantees".

### Adaptive conformal prediction for motion planning (2023)

- Source read: open copy https://arxiv.org/pdf/2212.00278 (v1, 1 Dec 2022), same title as PMLR 211 (L4DC 2023, https://proceedings.mlr.press/v211/dixit23a.html, not fetched). All sections 1 to 6 and App. A. 7869 words.
- What it does: a linear predictor from delay embeddings (Page matrix, SVD, EKF) predicts an agent's
  position H steps ahead. Adaptive conformal prediction on time-lagged errors gives a radius per horizon
  step. An MPC adds L times the radius to the collision constraint. Case: a drone avoids a thrown frisbee
  in simulation.
- Results that matter to us: see check 4. Double pendulum: one-step miscoverage 0.94 to 2.36 percent at delta 0.1.
- Confidence: yes, adaptive regions with long-run average coverage of one-step errors.
- Code, weights, licence: not stated.
- Check of our entry: "Multistep prediction regions for dynamic agents from streaming data, used in a model predictive controller": CONFIRMED.
- Relation to the claim: (a) no. (b) no, positions from simulated observations, no velocity uncertainty. (c) partly, one robot uses calibrated regions to set its margin; no team, no stale messages, no learned world model, no causal test of calibration.
- Use for the design: the margin rule (constraint >= L times region) is a simple way to turn our confidence into a planner input. The time-lagged score handles the fact that the truth arrives late, which matches stale messages.
- Quotes:
  - Sec. 3: "Naturally, in our setting Rt+1 and Rt+τ are not independent and identically distributed".
  - Sec. 5: "the feasibility of the MPC optimization is worse for our method compared to Wei et al. (2022) and the EKF predictor."

### CUQDS (2025, AAAI)

- Source read: https://arxiv.org/pdf/2406.12100 (v4, 4 Feb 2025; AAAI 2025 copyright line). All sections. 7118 words.
- What it does: a Gaussian process surrogate with PCA inducing variables gives a variance for the
  output of a trajectory predictor (HiVT, LaneGCN, LBA, LBF, Trajectron++). A conformal P-control loop
  updates the quantile after each test prediction. Data: Argoverse 1, 10 Hz; the official val set is the test set.
- Results that matter to us: minADE/minFDE improve on all five bases (Table 1). Coverage at target 0.9:
  0.832, 0.746, 0.721, 0.716 (Table 2). Split CP on LaneGCN: 0.402 (ablation). Without the update: 0.497 to 0.603 (Table 3).
- Confidence: yes, an interval per output; tested by coverage rate and NLL. The coverage misses the target.
- Code, weights, licence: not stated.
- Check of our entry: "Trajectory prediction that updates the conformal quantile during inference to handle distribution shift": CONFIRMED. Add: the measured coverage stays below the 0.9 target.
- Relation to the claim: (a) no. (b) no, future trajectory from track input, no velocity. (c) no.
- Use for the design: a warning. An online quantile update on correlated time steps can still undercover by 7 to 18 points.
- Quotes:
  - Sec. Uncertainty Quantification: "we aim to achieve a long-run average coverage rate in time".
  - Ablation: "The average coverage rates of the uncertainty intervals estimated by our P control module and the split conformal prediction are 0.746 and 0.402".

### CANMOT (2026)

- Source read: https://arxiv.org/pdf/2606.03590 (v2, 3 Oct 2026). All sections I to VI, Tables I and II. 5762 words.
- What it does: a constant-velocity KF tracker on CenterPoint LiDAR detections (Poly-MOT pipeline). It
  sets diagonal Q and R per class, optionally in the object frame, either from sample covariances or by
  Bayesian optimization of AMOTA. It then tests the consistency of the filter covariance with ANEES and
  a chi-square violation test.
- Results that matter to us: AMOTA 73.8 (CANMOT-Opt), 73.5 (CANMOT-SC), Table I. Velocity error ev 0.26 to
  0.28 m/s for CANMOT, 1.25 for Poly-MOT (Table I). NEES values: see check 2.
- Confidence: yes, the KF covariance. Not calibrated: best ANEES 20.4 vs 9, pv 24.6 percent vs 5.
- Code, weights, licence: https://github.com/rst-tu-dortmund/CANMOT, BSD-3-Clause (GitHub API). Speed not stated.
- Check of our entry:
  - "It measures ANEES for MOT": CONFIRMED.
  - "Sample covariance variants give ANEES of about 40 to 50": CONFIRMED (42.3 to 52.3, Table I).
  - "tuned noise gives 20.4": WRONG as stated. 20.4 is CANMOT-SC: Q tuned per class, R kept at the sample covariance. Tuning both Q and R gives 2092.3 (per class) and 1902.5 (shared). Source: Table I and Sec. V-C.
  - "against an expected value of 9": CONFIRMED (nz = 9, the measurement space).
- Relation to the claim: (a) no. (b) no, LiDAR, and the velocity is only inside a joint 9D test. (c) no.
- Use for the design: the KF baseline protocol (ANEES plus the pv violation test) and its key lesson: tuning the noise for tracking accuracy destroys consistency.
- Quotes:
  - Sec. V-C: "none of the evaluated KF-based MOT methods provides consistent uncertainty estimates, and no violation distribution passes the χ 2 -test."
  - Sec. VI: "widely used KF-based MOT baselines are severely overconfident."
  - Sec. V-A: "we evaluate ANEES in the nine-dimensional measurement space."

### ModTrack (2026)

- Source read: https://arxiv.org/pdf/2603.15812 (v3, 22 Aug 2026). Main text 1 to 5 and Supp. A, A.1, B.1, B.2, C, G, H, L. 9586 words.
- What it does: per-camera YOLOv11x boxes; depth from a footpoint and a box-height prior, checked by a
  Lift network; the depth variance goes through a Jacobian to a BEV position covariance plus a pose term.
  Chi-square graph clustering and precision-weighted fusion join views. An identity-informed GM-PHD filter
  with three motion modes tracks [x, y, xdot, ydot]. Also runs on radar (RadarScenes).
- Results that matter to us: WildTrack IDF1 95.5, MOTA 91.4 (Table 1). Fixed covariance R = 0.16 I drops
  IDF1 to 95.0 and MOTA to 90.7 (Table 9): the propagated covariance adds little to accuracy. NEES: see check 2.
- Confidence: yes, position covariance; tested by NEES and coverage. Conservative by a factor of about 4. Velocity not tested.
- Code, weights, licence: https://github.com/JackRobs25/ModTrack (Supp. L); licence not stated, GitHub API shows none.
- Check of our entry:
  - "computes NEES on matched track pairs; E[NEES] = 2 for a 2D position covariance": CONFIRMED (Supp. G).
  - "checks the 1σ and 2σ empirical coverage": CONFIRMED. Values: 88.4 and 98.6 percent (WildTrack), 91.9 and 99.6 percent (MultiviewX), nominal 39.3 and 86.5 percent (Supp. Table 8).
- Relation to the claim: (a) no. (b) partly the nearest: a camera tracker with a tested position covariance; the velocity block is not tested. (c) no, fixed multi-camera rig, no robots, no stale messages.
- Use for the design: a camera KF reference and its NEES protocol (mean NEES with chi-square CI, kσ coverage). We must extend it to the velocity block.
- Quotes:
  - Supp. G: "Under correct calibration, E[NEES] = 2 and NEES follows a χ2 (2) distribution."
  - Supp. G: "ModTrack's propagated covariances are conservative, i.e., slightly over-dispersed relative to empirical localization error."

## Nearer works that the sources cite

- Lindemann, Cleaveland, Shim, Pappas, "Safe planning in dynamic environments using conformal prediction", arXiv:2210.10254 (2022). Cited by the ACP planning paper; it gives probabilistic safety guarantees for an MPC with offline conformal regions on learned trajectory predictors. Near (c).
- Chiu et al., "Probabilistic 3D multi-object cooperative tracking for autonomous driving via differentiable multi-sensor Kalman filter", ICRA 2024 (CANMOT ref [7]). Learns measurement covariances for cooperative tracking across vehicles. Near (b) and (c).
- Chen et al., "Weak in the NEES?: Auto-tuning Kalman filters with Bayesian optimization", FUSION 2018 (CANMOT ref [6]). The consistency test that CANMOT uses; a method to tune a KF for NEES, not for accuracy. Useful for our baseline.
- Ivanovic et al., "Propagating state uncertainty through trajectory forecasting", ICRA 2022 (MOT-CUP ref [3]). Feeds tracker state uncertainty into a forecaster. Near (b) and (c).
- Fridovich-Keil et al., "Confidence-aware motion prediction for real-time collision avoidance", IJRR 2020 (cited by the ACP planning paper). The planner adapts trust in a human motion model online. Near (c).

## Open questions for the authors

1. Our KF baseline: do we tune Q and R for velocity NEES consistency (CANMOT-SC style, or the Chen et al. method), or for tracking accuracy? CANMOT shows the two goals conflict.
2. Which consistency test do we report for velocity: ANEES of the 2D velocity block with a chi-square CI (ModTrack style), the pv violation rate (CANMOT style), or interval coverage? The design should name one primary metric.
3. Successive frames are correlated. The conformal methods here either ignore it (MOT-CUP, PAC, two-step) or use an online update that still undercovers (CUQDS). Do we calibrate on whole held-out episodes, use an adaptive scheme (ACP), or thin the frames?
4. ACP planning shows calibrated regions make the plan less conservative but not safer, and lower the MPC feasibility. What outcome must our controls show for (c): fewer collisions, less conservatism, or both?
5. ModTrack's 2 fps test sets are 40 frames each. Is a NEES value on so few frames a valid reference for our baseline, or do we only cite its protocol?
