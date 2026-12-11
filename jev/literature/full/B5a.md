# B5a. Uncertainty for optical flow and for motion (first half)

Reader: one agent, 2026-12-11. Source entries: `part_B_perception.md`, lines 160 to 185.
Downloads: the scratchpad folder of this group. All facts below come from the sources read in this pass.

| Entry | Read | Our entry | Threat to a claim part |
|---|---|---|---|
| SEA-RAFT mixture of Laplace (2024) | FULL | CORRECTED | low (b) |
| ProbFlow (2017) | FULL | CONFIRMED | low (b) |
| Ilg and others, flow uncertainty and multi-hypotheses (2018) | FULL | CONFIRMED | low (b) |
| PDC-Net (2021) | FULL | CONFIRMED | low (b) |
| U2Flow (2026) | FULL | CONFIRMED | low (b) |
| Point tracker confidence (note) | NOT READ IN FULL (outside B5a by the brief) | groups B1a and B1b check this note | not rated by B5a |
| Depth confidence (note) | NOT READ IN FULL (outside B5a by the brief) | groups B1a and B1b check this note | not rated by B5a |
| Query2Uncertainty (2026) | FULL | CORRECTED | low (b), with a design risk (see its section) |

## Summary for claim part (b)

| Work | Uncertainty is on | Form | Training loss | Test metric | Pools pixels into one object? |
|---|---|---|---|---|---|
| SEA-RAFT | flow vector of a pixel | mixture of two Laplace, weight α, scales e^0 and e^β2 | MoL negative log-likelihood (Eq. 2) | none for the uncertainty | no |
| ProbFlow | flow vector of a pixel | Gaussian marginal, diagonal covariance; reported as entropy log det Σ | no network; variational inference (KL) on an energy | sparsification AUC, Spearman CC | no |
| Ilg et al. | flow vector of a pixel | Laplace scale b (variance 2b²); ensembles; M hypotheses merged into mean and variance | Laplace NLL (Eq. 8); WTA loss (Eq. 14) | sparsification plot, AUSE | no |
| PDC-Net | match (dense flow vector) of a pixel | constrained mixture of 2 Laplace; confidence P_R | mixture NLL (Eq. 5) | sparsification error, AUSE | no |
| U2Flow | flow vector of a pixel | Laplace, log-variance α | Laplace NLL against an augmentation-consistency target (Eq. 9) | AUSE, Spearman CC | no |
| Query2Uncertainty | 3D box of an object: centre, size, yaw, class score | Gaussian variance per box parameter, von Mises concentration for yaw, class probability | KL to a Dirac (Eq. 7 to 9); post-hoc calibrators fit by NLL or MCA | D-ECE, LaECE, MCA (coverage), also LaACE, KS, Uncertainty Realism | the object query gives one uncertainty per object, but not for velocity |

No work of this group gives a calibrated confidence on the velocity of an object. Query2Uncertainty predicts a
velocity (v̂x, v̂y) for each box but gives it no variance and does not calibrate it. No flow work pools the pixel
uncertainty into one uncertainty for one object.

### Check 3: the definition of the sparsification error and of AUSE

The source that defines both terms is Ilg and others (arXiv 1802.07095), Section 5.2:

> "we introduce a measure, which we call Sparsification Error. It is defined as the difference between the sparsification and its oracle."

> "To quantify the sparsification error with a single number, we use the Area Under the Sparsification Error curve (AUSE)."

The sparsification curve: "the average endpoint error (AEPE) for each fraction of pixels having the highest
uncertainties removed" (Fig. 3 caption). The oracle removes pixels "ranked by the ground-truth endpoint error". The
supplementary Section 3 states that "the errors are normalized to 1", by default for each image.

Verdict on the earlier claim "AUSE measures the ranking only, not the magnitude of the variance": CONFIRMED in
substance. The curve depends only on the order of the pixels by uncertainty, and each curve is normalized. So a
monotone rescaling of all variances gives the same AUSE. No source of this group states it in these words. ProbFlow
(Sec. 7.2) states a near limit, after Márquez-Valle and others: "sparsification plots do not allow to estimate how
strongly an uncertainty estimate is related to the underlying pixel errors". Consequence for the design: AUSE cannot
show calibration. A coverage metric such as MCA (Query2Uncertainty, Eq. 3 to 6) or an NLL can.

### Check 4: forward passes, speed, code, licence

| Work | Forward passes at test time | Speed and hardware | Code | Licence |
|---|---|---|---|---|
| SEA-RAFT | 1 pass; 4 recurrent iterations (S, M) or 12 (L) | (M) 70.96 ms, (L) 108.0 ms at 540×960, RTX3090, batch 1 (Table 3); (S) 21 fps at 1080p, RTX3090 (Sec. 1) | github.com/princeton-vl/SEA-RAFT | BSD 3-Clause (LICENSE file) |
| ProbFlow | no network; iterative mean-field inference, 5 warping steps with 5 block updates each (Supp. C.2) | 38.1 s for ProbFlowFields vs 19.9 s for FlowFields, Intel Core i7-3930K, 3.2 GHz, 6 cores (Sec. 7.3) | MATLAB release (README "ProbFlow, v1.00", repository visinf/probflow) | no LICENSE file at the repository root (HTTP 404); README states none |
| Ilg et al. | FlowNetC-Pred: 1 pass, 38 ms; ensembles: M = 8 passes, 304 to 332 ms; FlowNetH-Pred-Merged: 1 pass plus a merging network, 60 ms; -S 86 ms, -SS 99 ms | GTX 1080Ti (Sec. 5.1); resolution not stated | lmb-freiburg/netdef_models (deployment code only, TensorFlow 1.4) | GPL v3.0 (stated in the README) |
| PDC-Net | 1 pass (D); 2 passes for multi-stage (H); more for multi-scale (MS) | pose pipeline 0.74 s per pair (PDC-Net), 2.55 s (MS) (Table 3); hardware not found in the source; +14.3% inference time over GLU-Net-GOCor* (App. D) | github.com/PruneTruong/PDCNet | GNU LGPL 2.1 (LICENSE file) |
| U2Flow | 1 pass, K = 12 iterations; the +FF variant also needs the backward flow to the previous frame | 0.0663 s (about 15 fps) at 376×1242, RTX 3090 (App. B.2); 18 ms at K = 2 to 97 ms at K = 16 (Table 7) | github.com/sunzunyi/U2FLOW | no LICENSE file (HTTP 404); README states none |
| Query2Uncertainty | 1 detector pass plus the density estimator; baselines MCD and DE use 6 passes | density estimator only: NF 8.99 ms, GMM 0.58 ms, NVIDIA A100, batch 300 (Table 7); detector latency not found | github.com/TillBeemelmanns/query2uncertainty: "Code coming soon" | no LICENSE file (HTTP 404) |

---

### SEA-RAFT mixture of Laplace (2024)

- Source read: https://arxiv.org/pdf/2405.14793 (v1, 7867 words). All main text, Tables 1 to 5. The arXiv file has no
  appendix. Also the repository README and LICENSE.
- What it does: a RAFT variant for optical flow from two RGB frames. It outputs a dense flow field and, at each pixel,
  the parameters α and β2 of a mixture of two Laplace distributions. It regresses an initial flow directly, uses
  ConvNeXt blocks in the RNN, and pre-trains on TartanAir rigid flow. Training data: TartanAir, FlyingChairs,
  FlyingThings3D, then Sintel, KITTI, HD1K, Spring.
- Uncertainty form and loss: MixLap(x; α, β1, β2, µ) = α·e^(−|x−µ|/e^β1)/(2e^β1) + (1−α)·e^(−|x−µ|/e^β2)/(2e^β2), with
  β1 = 0 fixed. L_MoL = −(1/2HW) Σ_u Σ_v Σ_{d∈{x,y}} log MixLap(µ_gt(u,v)_d; α, 0, β2, µ_d) (Eq. 2). The sequence loss
  is L_all = Σ γ^(N−i) L^i_MoL (Eq. 3). β2 is bounded to [0, 10]. The x and y components are independent per pixel.
- Results that matter to us: Spring test, SEA-RAFT(M): 1px 3.686, EPE 0.363 (Table 1). KITTI(train) zero-shot,
  SEA-RAFT(L): Fl-epe 3.62, Fl-all 12.9 (Table 2). Loss ablation on Spring subval (Table 4): MoL rows EPE 0.179 to
  0.187; L1 0.206; naive single Laplace 0.217; naive MoL 0.248; mixture of Gaussian 0.210. Speed: see check 4.
- Confidence: the paper shows an "Uncertainty (Ours)" map (Fig. 3) and states that more iterations give "lower
  variance in the Mixture of Laplace" (Fig. 6). It does not define which scalar the map shows. It does not test the
  uncertainty with any metric: no AUSE, no calibration, no coverage. Not calibrated.
- Code, weights, licence: code at github.com/princeton-vl/SEA-RAFT. Weights on Google Drive and HuggingFace. BSD
  3-Clause. The README says `custom.py` gives "visualizations of the optical flow and the uncertainty".
- Check of our entry:
  - "The training loss mixes two Laplace components with a weight α." CONFIRMED (Sec. 3.2).
  - "The first scale is fixed so that it matches L1." CONFIRMED (β1 = 0, Sec. 3.2).
  - "The network predicts α and the second scale β2 at each iteration." CONFIRMED ("We also re-predict α and β every
    update iteration"). The initial direct regression also predicts a MoL (Sec. 3.3).
  - "The paper does not evaluate calibration." CONFIRMED.
  - "and does not call α an uncertainty." WRONG in part. The paper calls its output an uncertainty (Fig. 3 label,
    Fig. 6 caption) and the README calls it "the uncertainty". It says a higher α means a more "ordinary" pixel. It
    does not name which quantity the map shows.
- Relation to the claim: (a) no, it is a flow network, not an object motion model with typed outputs. (b) no, the
  uncertainty is per pixel and untested. (c) no.
- Use for the design: a candidate flow backbone with a per-pixel uncertainty. A conversion of α and β2 to a variance
  needs a choice (a Laplace with scale b has variance 2b²; Ilg Sec. 3.2). That choice is open.
- Quotes:
  - "we fix β1 = 0, such that the network is encouraged to optimize for the L1 loss when possible" (Sec. 3.2)
  - "More iterations produce lower variance in the Mixture of Laplace, indicating that the model becomes more confident after each iteration." (Fig. 6)

### ProbFlow (2017)

- Source read: https://arxiv.org/pdf/1708.06509 (v1, 11889 words). All main text. Supplement C (implementation),
  D (additional measures), E (Middlebury). Supplement A and B (derivations of the update equations) skimmed for
  headings only. Repository README.
- What it does: a probabilistic form of energy-based optical flow. It writes the energy as a Gibbs posterior and
  approximates it with a mean-field variational distribution. Each flow vector has a Gaussian marginal with a diagonal
  covariance. Two instances: ProbClassicA (Horn-Schunck style) and ProbFlowFields (EpicFlow energy, FlowFields
  initialization). The parameters come from Bayesian optimization of an F1 score of AEPE and AUC (Eq. 20).
- Results that matter to us: Middlebury (Table 2): AUC 0.466 vs 0.496 for the learned measure of Mac Aodha; CC 0.374;
  oracle AUC 0.255. Sintel validation (Table 4): AUC 0.398 vs 0.474 learned; CC 0.563; oracle AUC 0.182. Sintel test
  AEPE 5.696 (Table 3). Runtime 38.1 s on a CPU (Sec. 7.3).
- Confidence: yes, per pixel. Ψ = H(y_ij) = log det(Σ_ij) + const (Eq. 14). Tested with sparsification plots: "the
  pixels of a flow field are sorted according to the estimated uncertainties", pixels are removed, and the AEPE of the
  rest is computed. The paper normalizes the curves and takes the area under the curve (AUC). It adds Spearman's rank
  correlation (CC) between uncertainty and EPE. Both are ranking metrics. No calibration metric. No training loss:
  the uncertainty comes from inference, not from learning.
- Code, weights, licence: MATLAB code release (README "ProbFlow, v1.00"). No licence file found at the repository root.
- Check of our entry:
  - "Joint flow and uncertainty estimation." CONFIRMED (title, Sec. 4).
  - "It evaluates uncertainty with sparsification plots, not a calibration metric." CONFIRMED. Add: it also reports
    the normalized sparsification AUC and Spearman's CC.
- Relation to the claim: (a) no. (b) no, per pixel and ranking only. (c) no.
- Use for the design: a classical baseline only. Its motion segmentation use (Sec. 7.4) stops a point trajectory at
  a pixel with high uncertainty. It does not pool the uncertainty into one object.
- Quotes:
  - "we propose to use the marginal entropy at every pixel as a model-inherent uncertainty estimate of the flow prediction" (Sec. 4)
  - "sparsification plots do not allow to estimate how strongly an uncertainty estimate is related to the underlying pixel errors" (Sec. 7.2)

### Ilg and others, flow uncertainty and multi-hypotheses (2018)

- Source read: https://arxiv.org/pdf/1802.07095 (v4, 9706 words). All main text. Supplement Sections 1 to 6 (video,
  color coding and entropy, sparsification variants, SGDR pre-cycles, KITTI and ProbFlow details, stacked training).
  The netdef_models README.
- What it does: a study of uncertainty for FlowNetC: MC dropout, bootstrapped ensembles, SGDR snapshot ensembles,
  each "empirical" (EPE loss) or "predictive" (Laplace NLL). It adds FlowNetH: one network with M = 8 hypotheses
  trained by a Winner-Takes-All loss, plus a merging network that outputs one mean and one variance. Training data:
  FlyingChairs, then FlyingThings3D; a KITTI fine-tune for one variant.
- Uncertainty form and loss: Laplace per flow component, Eq. 8: |u−a_u|/b_u + log b_u + |v−a_v|/b_v + log b_v. The
  uncertainty is the variance σ² = 2b². Ensembles use the law of total variance (Eq. 12, 13). WTA loss: L_hyp =
  Σ_ij [l(y_best_idx(i,j), y_gt(i,j)) + Δ(i,j)] (Eq. 14), best index by EPE (Eq. 15).
- Results that matter to us: Sintel train clean, M = 8 (Table 2): FlowNetC-Pred AUSE 0.133, EPE 3.62, 38 ms;
  Bootstrapped-Pred-Merged AUSE 0.102, EPE 3.20, 332 ms; FlowNetH-Pred-Merged AUSE 0.095, EPE 3.36, 60 ms; dropout
  predictive AUSE 0.158. Table 3: FlowNetH-Pred-Merged-SS AUSE 0.089 (Sintel clean), 0.096 (final), 0.091 (KITTI),
  99 ms; ProbFlow AUSE 0.162, 0.173, 0.466, 38.1 s. All on a GTX 1080Ti.
- Confidence: yes, per pixel. Tested only with sparsification plots and AUSE. No calibration metric. The paper calls
  the estimates "reliable", but it shows ranking quality, not calibration.
- Code, weights, licence: the paper says "We will make the source code and the final models publicly available."
  The netdef_models README lists this paper, gives deployment code only ("We do not publish any training code"), and
  states GPL v3.0.
- Check of our entry:
  - "It defines the sparsification error: the gap between the curve from removing pixels by predicted uncertainty
    and the oracle curve." CONFIRMED (Sec. 5.2).
  - "AUSE is the area under it." CONFIRMED (Sec. 5.2).
  - "AUSE measures ranking, not the magnitude of the variance." CONFIRMED by the definition; see check 3. The paper
    does not state it in these words.
- Relation to the claim: (a) no. (b) no, per pixel and ranking only. (c) no.
- Use for the design: the AUSE definition, the Laplace NLL, and the evidence that one predictive network is nearly as
  good as an 8-member ensemble (AUSE 0.133 vs 0.127). That supports a single-pass uncertainty head for real time.
- Quotes:
  - "It is defined as the difference between the sparsification and its oracle." (Sec. 5.2)
  - "As an uncertainty estimate we use the variance of the predictive distribution, which is σ² = 2b² in this case." (Sec. 3.2)
  - "Only FlowNetC and FlowNetH-Pred-Merged allow a deployment at interactive frame rates." (Sec. 5.3)

### PDC-Net (2021)

- Source read: https://arxiv.org/pdf/2101.01710 (v2, 17634 words). All main text. Appendix A (confidence P_R), B
  (loss, data), C (architecture, inference), D (metrics, setup), E.1 and E.2 (uncertainty, synthetic-only results).
  Appendix F (detailed ablation) skimmed. The repository README (grep) and LICENSE.
- What it does: dense correspondence between two images (geometric matching and optical flow), with a pixel-wise
  confidence map. Base network GLU-Net-GOCor. The predictive density is a constrained mixture of M = 2 Laplace
  components with a common mean; σ1² = 1 fixed, 2 ≤ σ2² ≤ (training image size)². An uncertainty decoder processes
  each correlation slice and the mean flow. Training: self-supervised warps with COCO moving objects and local flow
  perturbations, then MegaDepth sparse ground truth.
- Uncertainty form and loss: p(y|ϕ) = Σ_m α_m L(y|µ, σ_m²) (Eq. 2), with the constraint of Eq. 3. Loss: the negative
  log-likelihood −Σ_ij log p(y_ij|ϕ_ij) (Eq. 5). Confidence: P_R = P(‖y−µ‖∞ < R) = Σ_m α_m (1 − exp(−√2 R/σ_m))²
  (App. A, Eq. 10). For pose, matches with P_{R=1} > 0.1 are kept.
- Results that matter to us: MegaDepth PCK-1 70.75 (71.81 MS); KITTI-2015 AEPE 5.22, F1 15.13 (Table 1, 2). YFCC100M
  pose mAP@5° 63.90 at 0.74 s per pair (Table 3). AUSE on MegaDepth (Fig. 8): PDC-Net is lowest for AEPE and PCK-5.
  The text extraction of Fig. 8 shows two values per label (PDC-Net 0.2413 or 0.2544 for AEPE; DGC-Net 0.3205;
  RANSAC-Flow 0.3839 or 0.4718), so check the figure before a citation. Ablation (Table 4, as I read the garbled
  table): KITTI-2015 AUSE single Laplace 0.220, unconstrained mixture 0.670, constrained mixture 0.205.
- Confidence: yes, per pixel. Tested only with sparsification error and AUSE (App. D.1: per image pair, curves
  normalized to [0, 1]) and by downstream pose accuracy. No calibration metric; P_R is not checked against an empirical
  frequency.
- Code, weights, licence: github.com/PruneTruong/PDCNet. Pre-trained models are listed in the README. GNU LGPL 2.1.
- Check of our entry:
  - "Dense flow with a pixel-wise confidence map from a constrained mixture model." CONFIRMED (abstract, Sec. 3.2).
  - "A snippet says that it reports AUSE on MegaDepth." CONFIRMED (Sec. 4.3, Fig. 8). Add: also RobotCar (App. E.1)
    and KITTI-2015 (Table 4).
- Relation to the claim: (a) no. (b) no, per match and ranking only. (c) no.
- Use for the design: P_R is an interpretable confidence ("probability that the true flow is within R pixels"). It is
  a candidate form for a per-pixel confidence. Its calibration is untested.
- Quotes:
  - "we compute the probability PR of the true flow being within a radius R of the estimated mean flow µ" (Sec. 3.5)
  - "we observe that the variance can be sensitive to outliers" (Sec. 3.5)

### U2Flow (2026)

- Source read: https://arxiv.org/pdf/2604.10056 (v1, 10166 words). All main text. Appendix A (method details) and B
  (implementation, efficiency, ablations B.3 to B.6). The repository README.
- What it does: unsupervised optical flow from two frames with a per-pixel uncertainty. RAFT-style recurrent network
  with an uncertainty head that predicts the log-variance α = log σ² at each iteration. The uncertainty scales the flow
  features, selects reliable pixels for a homography smoothness loss (KITTI only), and drives a forward-backward flow
  fusion (+FF). Training on KITTI raw and Sintel raw, without ground truth.
- Uncertainty form and loss: the target is the inconsistency D̂ = ‖F̂′ − F̂‖₁ between the flow on augmented images and
  the augmented flow. Laplace NLL: ℓ̃_unc(p) = √2 exp(−α/2) D̂ + α/2, averaged over non-occluded pixels (Eq. 9). D̂ is
  detached from the flow branch ("decoupled").
- Results that matter to us: Table 2 (Sintel and KITTI training sets): U2Flow AUSE 0.11 and 0.12, CC 0.66 and 0.64;
  PDC-Net+ AUSE 0.18 and 0.16; forward-backward check 0.19 and 0.21. KITTI-2015 test Fl-all 6.13% (6.00% with +FF).
  Speed: see check 4. Table 7 gives KITTI-2015 AUSE 0.22 at K = 12, but Table 2 gives 0.12 on "KITTI (2012, 2015)".
  The paper does not explain the gap.
- Confidence: yes, per pixel, a variance. Tested with AUSE and Spearman's CC, both ranking metrics. No calibration
  metric. The limit section says the uncertainty "relies on the model's predictive variance under a predefined set of
  augmentations". So it measures augmentation sensitivity, not the error against ground truth.
- Code, weights, licence: github.com/sunzunyi/U2FLOW. The README says pre-trained checkpoints exist and names CVPR
  2026. No licence file found.
- Check of our entry:
  - "Unsupervised flow with a Laplace likelihood uncertainty." CONFIRMED (Sec. 3.3).
  - "It reports AUSE and rank correlation on Sintel and KITTI." CONFIRMED (Table 2).
- Relation to the claim: (a) no. (b) no, per pixel and ranking only. (c) no. It uses the uncertainty to select pixels
  in each object region for a homography, but it outputs no uncertainty for an object.
- Use for the design: a method to train a per-pixel uncertainty without labels, if the design needs it on unlabelled
  robot video. A label-free target does not give calibration; this needs a held-out test against ground truth.
- Quotes:
  - "the uncertainty head predicts the logarithm of the flow variance" (Sec. 3.2)
  - "high uncertainty often correlates with dynamic objects where the homography assumption is fragile" (Sec. 4.5)

### Point tracker confidence (note) and Depth confidence (note)

Not read by B5a, by the brief of this group. Groups B1a and B1b read these papers in full and check these two notes.

### Query2Uncertainty (2026, CVPR 2026)

- Source read: https://arxiv.org/pdf/2605.05328 (v1, 11986 words). All main text with Tables 1 to 7. Appendix A.1
  (evaluation framework and interface), A.2 (parameter count), A.3 (sample-based baselines), A.4 (train-time
  baselines), A.5 (gain γ ablation), A.6 (per-corruption results, headings), A.7 (qualitative). The project page
  and the repository README.
- What it does: post-hoc calibration of the uncertainties of a DETR-style 3D object detector. A probabilistic head
  predicts, for each object query, the box b = (x̂, ŷ, ẑ, ℓ̂, ŵ, ĥ, θ̂, v̂x, v̂y, σx², σy², σz², σℓ², σw², σh², κθ) and
  class scores. A RealNVP normalizing flow per class (or a GMM) estimates the density of the final query (D = 256).
  The density scales temperature scaling, Platt scaling, or isotonic regression for each query. Detectors: PETR on six
  camera images, and SECOND on LiDAR. Data: nuScenes; shift tests on MultiCorrupt (10 corruptions, 3 levels) and on
  Boston to Singapore.
- Sensor: multi-view camera (PETR) and LiDAR (SECOND), tested separately.
- What gets an uncertainty: the class score, the box centre (x, y, z), the size (ℓ, w, h), and the yaw. One
  uncertainty for each object, from its query.
- Velocity: the box holds v̂x and v̂y, but the paper gives no variance for them. The listing of `NuScenesBoxUQ` marks
  `center_cov`, `size_cov`, and `orientation_kappa` as "Added"; `velocity` has no covariance. No metric covers
  velocity. So it does not give a calibrated uncertainty on the velocity or the motion of an object.
- Loss: L_xyz = ½ Σ_{i∈{x,y,z}} [(x̂_i − x0,i)² e^(−u_i) + u_i] (Eq. 7); the size loss uses exponentiated values (Eq. 8);
  yaw uses a von Mises loss L_θ = log I0(e^(−uθ)) + e^(−uθ)(1 − cos(θ̂ − θ0)) (Eq. 9). Regression calibration
  (DA-TS): σ̂² = sσ² + b, then σ′²(z) = σ̂² ϕγ(sσ z_dens(z)), with ϕγ(x) = 1 + γ tanh(x); coefficients fit by
  minimizing MCA on a calibration split (40% of nuScenes val).
- Calibration metrics: D-ECE = Σ_b w_b |s_b − π_b| (Eq. 1), with TP by the nuScenes 2 m centre distance; LaECE (Eq.
  2); MCA = ∫₀¹ |π̂(p) − p| dp (Eq. 6), where π̂(p) is the fraction of standardized residuals r_i = (y_i − µ_i)/σ_i
  inside ±Φ⁻¹(0.5 + p/2) (Eq. 3 to 5). MCA is a coverage metric. It tests the magnitude of the variance, not only
  the ranking. Appendix: LaACE, a KS statistic, and a Mahalanobis "Uncertainty Realism" test.
- Values (MCA in %, class-wise "Cls.", mean over score thresholds 0.05 to 0.60):
  - In distribution, Table 2. PETR (camera): uncalibrated KL head MCAxyz 4.384, MCAlwh 4.620, MCAϕ 11.39; TS 1.692,
    2.139, 8.102; DA-TS 1.538, 2.141, 8.099. SECOND (LiDAR): KL 4.692, 4.627, 14.631; DA-TS 1.518, 1.758, 6.037.
  - Distribution shift, Table 4. PETR: KL 5.101, 6.233, 12.500; TS 3.780, 4.226, 10.291; DA-TS 3.546, 4.217, 9.533.
    SECOND: KL 6.363, 6.332, 16.328; DA-TS 4.037, 3.941, 8.105.
  - Classification, Table 1 (in distribution): PETR uncalibrated D-ECE 8.556, LaECE 27.211; DA-IR 2.955, 22.550.
    Table 3 (shift): PETR uncalibrated 13.040, 29.059; DA-IR 7.211, 22.212.
  - Boston to Singapore (Table 6, PETR): MCAxyz uncalibrated 10.105, TS 8.584, DA-TS 8.442.
  - MC dropout and deep ensembles (6 passes) are far worse: PETR MCAxyz 35.878 and 28.871 (Table 2).
- Speed: the density estimator adds 8.99 ms (NF, 2.1M parameters) or 0.58 ms (GMM, 0.7M) on an NVIDIA A100 with a
  batch of 300 queries (Table 7). The detector latency is not found in the source. One detector pass.
- Code, weights, licence: the repository README says "Code coming soon". No licence file. Weights not stated.
- Check of our entry:
  - "It recalibrates class confidence and box regression uncertainty from the object queries of DETR-style 3D
    detectors (camera and LiDAR), with a density estimator and post-hoc calibrators." CONFIRMED (Sec. 3).
  - "It claims gains in and out of distribution." CONFIRMED (Tables 1 to 6). The gains of DA-TS over TS are small:
    PETR MCAxyz 1.692 to 1.538 in distribution, 3.780 to 3.546 under shift.
  - "The abstract does not name the calibration metric." CONFIRMED for the abstract. The paper uses D-ECE, LaECE, and
    MCA (Sec. 3.2). Add: the velocity is predicted but has no uncertainty.
- Relation to the claim: (a) no, it is a 3D detector, and it gives no motion uncertainty. (b) partly. It gives a
  calibrated, coverage-tested uncertainty for each object from cameras, but for the box centre, size, and yaw, not for
  the velocity. (c) no. The introduction names "V2X setups" and "miscalibrated confidences and variances sent to other
  agents" as motivation, with no experiment.
- Design risk: a reviewer can say that a variance head on (v̂x, v̂y), trained with the loss of Eq. 7 and tested with
  MCA, is a direct extension of this work. Claim part (b) must therefore rest on more than "nobody calibrated a
  velocity": for example on the image-only input of a robot, on the pooling from flow, or on the use in part (c).
- Use for the design: the metric. MCA on standardized residuals (Eq. 3 to 6) applies directly to a Gaussian velocity
  per object. The finding that post-hoc calibration collapses under shift (Table 4) predicts a failure mode of the
  design. The density-aware calibrator is a cheap method choice.
- Quotes:
  - "miscalibrated confidences and variances sent to other agents, or propagated to the tracking and planning stack, might lead to brittle behavior" (Sec. 1)
  - "the area between nominal and empirical coverage for centered prediction intervals, as a pure measure of calibration quality" (Sec. 3.2)
  - "The calibration quality for the post-hoc methods drops under corruptions and is close to that of the uncalibrated model." (Sec. 4.3)

---

## Nearer works that the sources cite

- Feng, Rosenbaum, Glaeser, Timm, Dietmayer. "Can we trust you? On calibration of a probabilistic object detector for
  autonomous driving." IROS 2019 (Query2Uncertainty ref. 6). Temperature scaling of 3D box regression variances; near
  (b) for position.
- Zhong, Zhu, Peng. "Uncertainty-Aware Voxel based 3D Object Detection and Tracking with von-Mises Loss."
  arXiv:2011.02553, 2020 (Query2Uncertainty ref. 56). Box uncertainty used in tracking; it can hold a velocity
  uncertainty. Not read.
- Lu and others. "Robust collaborative 3D object detection in presence of pose errors." ICRA 2023 (Query2Uncertainty
  ref. 33). Collaborative detection with uncertainty; near (c).
- Kuleshov, Fenner, Ermon. "Accurate uncertainties for deep learning using calibrated regression." ICML 2018
  (Query2Uncertainty ref. 23). Source of the MCA coverage metric and of recalibration for regression.
- Truong and others. "PDC-Net+: Enhanced Probabilistic Dense Correspondence Network." TPAMI 2023 (named in the PDCNet
  README and in U2Flow ref. 51). The successor of PDC-Net and the uncertainty baseline in U2Flow.

## Open questions for the authors

1. Pooling. How does the model turn per-pixel flow uncertainty into one velocity uncertainty for one object? No
   source of this group does it. The pixel errors of one object are correlated, so a sum of independent variances can
   give a variance that is too small.
2. Form. Laplace or mixture (SEA-RAFT, PDC-Net, U2Flow, Ilg) or Gaussian (Query2Uncertainty, a Kalman-style forward
   move of a stale message)? A conversion from a mixture to one variance loses the heavy tail.
3. Metric. AUSE tests ranking only. Does the design report a coverage metric (MCA), an NLL, or both, for velocity?
4. Recalibration. Does the design fit a post-hoc calibrator on a held-out split, as Query2Uncertainty does? Under
   which shift does it test it, given that post-hoc calibration collapses under shift (Query2Uncertainty, Table 4)?
5. Labels. U2Flow trains its uncertainty without ground truth. Does the design have ground-truth velocity to test
   calibration, or only a label-free target?
6. Scope of claim (b). Does (b) still hold if a reader counts the one-step extension of Query2Uncertainty to a
   velocity variance? The design must state what makes (b) new.
