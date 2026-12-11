# R1: hostile review of claim part (c), lens: robotics, control, estimation, multi-agent systems

Reader: refutation agent R1, 2026-12-11. Downloads: a scratch folder outside the repository.
Works that the team already knows (Decoupled Delay Compensation, Herald, SeqWM, CoDynTrust, Shi et al. 2026, CCTR,
CoBEVFlow, FFNet, B-Human, Malik et al. 2019, AHEAD, RDC, MARO) appear only in the argument, not as new finds.

## 1. Verdict

WEAKENED. The claim holds only in this form: in a decentralized robot team that plans with a learned world model, a
change of the scale alone of an image-derived per-object velocity confidence, with the velocity and its error held
fixed, changes team task success, and the calibrated version beats a classical covariance-weighted filter that gets the
same image velocities.

## 2. The strongest attack (as a reviewer writes it)

Each part of this contribution is standard. Decentralized data fusion has moved delayed teammate estimates forward
with a constant-velocity model and weighted them by their covariance since about 2000 (Nettleton and Durrant-Whyte
2001). Capitán et al. (RAS 2011) do this with cameras that measure the image-plane velocity of the target. The same
group feeds the fused belief to a POMDP planner for a UAS team. The ETSI Collective Perception Message gives each
shared object a speed with a confidence and an age, for this receiver-side compensation. Gao et al. (2021) replace the
hand-made motion model with a learned forward predictor whose learned covariance down-weights delayed teammates.
Learned latent world models already plan on delayed cooperative evidence (APLaW-V2X, 2026). They also gate
motion-compensated stale features by a learned uncertainty, with an ablation (Agentic LinkDreamer, 2026). Textbook DDF
states that an overconfident covariance makes the filter diverge. Wrong-scale controls exist for teammate messages
(Shi et al. 2026) and for planner inputs (CCTR). Inverse-variance weighting theory predicts the "causal" result. The
authors must show what their stack adds over a calibrated Kalman baseline that uses the same image velocities.

## 3. Candidates

Legend for the claim elements: T team, S stale message moved forward, V velocity from images, C confidence used to
set trust, K calibration tested, W learned world model, P planner, X causal control (same error, wrong confidence
scale). Y yes, P partly, N no, ? not found in what I read.

| Work | T | S | V | C | K | W | P | X | Read | Quote (section) |
|---|---|---|---|---|---|---|---|---|---|---|
| Capitán, Merino, Caballero, Ollero, DDSIF, RAS 2011 (preprint at robotics.upo.es) | Y (sensor nodes, robots, UAVs; real test: 2 static cameras and a WSN) | Y (delayed-state information filter, constant-velocity model) | P (image-plane velocity from segmentation, not learned, no per-object confidence) | Y (information matrix; covariance intersection) | P (3σ consistency against a centralized filter; no causal test) | N | N | N | FULL | "each camera provides a measurement composed by the position (u, v) and velocity (u̇, v̇) of the target referenced to its image plane" (Sec. 4.2) |
| same paper, on consistency | | | | | | | | | FULL | "In the case of inconsistent estimations, the filter may end up diverging." (Sec. 2) |
| Capitán, Merino, Ollero, coordination of multiple UAS, REDUAS 2011 | Y (4 UAS, simulated) | P (cites delayed states; the test has no delay) | N (bearing-only detect or not; random-walk target) | Y (fused belief) | N | N (hand-made POMDP) | Y (SARSOP policies) | N (shared belief vs no sharing only) | FULL | "the coordination is achieved during the execution phase by sharing a fused belief state bcen(s) that considers information from all the robots" (Sec. 4) |
| Nettleton and Durrant-Whyte, delayed and asequent data in decentralized sensing networks, SPIE 2001 | Y | Y (exact delayed-data solution, information form) | ? | Y | N | N | ? | N | ABSTRACT (search result text; no open full text found) | "by accounting for the correlation between the late data and the filter over the delayed period, an exact solution is possible" (abstract) |
| Grocholsky, Keller, Kumar, Pappas, cooperative air and ground surveillance, 2006 | Y (air and ground) | ? | N (point features) | Y (decentralized information filter) | N | N | Y (mutual information control) | N | ABSTRACT (search result text) | "Mutual information gain is used as a control objective." (abstract) |
| ETSI TR 103 562 V2.1.1, Collective Perception Service (2019) | Y (V2X stations) | P (the receiver computes the object age; the prediction method is not specified) | P (object speed from any sensor) | P (speed and distance carry confidence fields) | N | N | N | N | PART (clauses 6.4 to 6.6 and Annex B fields, by search in the text) | "The received encoded Time of Measurements then needs to be added to the age of the CPM to compute the age of the encoded object." (Clause 6.6) |
| Gao, Reily, Guo, Lu, Zhu, Zhang, asynchronous collaborative localization, arXiv 2111.03751 (2021) | Y (4 simulated vehicles; 2 real robots) | Y (a learned graph network compensates delay ΔT of 0.1 to 0.7 s) | P (RGB-D object locations; motion is implicit in an LSTM) | Y (inverse-covariance fusion gain from a learned deep-ensemble covariance) | N (no calibration metric) | P (learned forward predictor, not used for planning) | N | P (learned vs fixed process uncertainty, "Ours-D"; not a scale control) | FULL | "If a robot's state estimation has large uncertainty (e.g., existing large communication delay), then its contribution will be heavily weakened during the fusion." (Sec. III-D) |
| APLaW-V2X, arXiv 2611.35487 (2026) | P (one ego planner, one roadside unit) | Y (Source-Time Replay through learned latent transitions) | N (images in, no explicit velocity) | N | N | Y | Y (flow planner) | P (arrival-time and age-aware fusion controls; no confidence) | FULL (main text; the PDF has no appendix text) | "Source-Time Replay to assimilate delayed roadside evidence at its original capture time, propagating historical corrections to the current planning state" (Abstract) |
| Agentic LinkDreamer, arXiv 2610.39258 (2026) | P (2 vehicles; perception only) | Y (motion-compensated stale feature; relative-motion-conditioned world model) | N (LiDAR; relative velocity from pose metadata) | Y (predictive variance gates imagination; confidence map scales features) | P (a "reflection calibration statistic"; no calibration metric) | Y (recurrent latent world model) | N (controller picks a communication mode, not motion) | P (removal of the uncertainty input; not a wrong-scale control) | FULL | "Removing the uncertainty input decreases AP@0.5 to 89.25 and recovery to 74.2%." (Sec. 5.5) |
| V2X-WAM, arXiv 2609.37098 (2026) | P (vehicle and infrastructure) | N (stale messages are attenuated by age, not moved forward, in what I read) | P (predicted dynamic flow with a motion-confidence map) | Y (temporal confidence exp(-\|Δt\|/τc) times a learned spatial reliability) | ? | Y (world action model) | Y | ? | PART (Sec. 3.2.2 and grep of 11180 words) | "temporal misalignment reduces the overall contribution of the infrastructure message through κt" (Sec. 3.2.2) |
| Lee and Shim, delay-aware active triangulation, arXiv 2607.05957 (2026) | Y (2 camera drones, simulated) | P (AoI tag and GRU; no explicit forward model) | P (target from triangulated detections; teammate state from messages) | P (analytical covariance in the reward, not as trust) | P (covariance-model fidelity ablation) | N (model-free MAPPO) | Y (learned policy) | P (angular-only covariance gives 2.8 times the RMSE; model, not scale, changes) | FULL | "restricting to angular noise alone causes 2.8-fold RMSE degradation" (Abstract) |
| Casado-Pérez et al., Better Calibrated, Better Planned, arXiv 2611.21783 (2026) | Y (4 ASVs, simulated) | N ("communication between agents is instantaneous and lossless", Sec. III-B) | N | Y (uncertainty map drives 5 planners) | Y (UCE and calibration curves in closed loop) | N (reconstruction model of a static field) | Y | P (guidance vs reconstruction swap; ε-Greedy as control; error and calibration change together) | FULL | "The planners are therefore invariant to the scale of the uncertainty and respond only to where it is high" (Sec. IV-C) |
| DUCCT-MPPI, collision risk calibration, arXiv 2605.28330 (2026) | N | N | N | Y | Y (proper scoring rules; over- and underconfident regimes) | N | Y (MPPI) | P (four miscalibration combinations, from the abstract and a search summary) | ABSTRACT | "overconfidence leads to systematic safety violations, while underconfidence triggers overly conservative freezing or probability dilution" (Abstract) |
| Rethinking Gaussian Trajectory Predictors, arXiv 2603.10407 (2026) | N | N | N | Y | Y | N | Y (MPC) | ? | ABSTRACT | "achieving improved planning performance through calibrated confidence levels" (Abstract) |
| MUACP, arXiv 2411.00413 (2024) | Y (cooperative vehicles) | ? | ? | Y (regularizers from confidence levels and outage probabilities) | N | N | Y (MPC) | N | ABSTRACT | "constructed according to the confidence levels, weather conditions, and outage probabilities, respectively" (Abstract) |
| CooperDrive, arXiv 2604.14454 (2026) | Y (real vehicles) | ? | Y (detections) | ? | N | N | Y | N | ABSTRACT | "maintaining an average end-to-end latency of 89 ms" (Abstract) |

Notes on the reads:

- DDSIF: the real test fuses two fixed cameras and a sensor network. No robot moves in the real test, and no
  planner uses the estimate. The camera velocity comes from "visual segmentation algorithms" (Sec. 4.2). The noise
  includes camera pose uncertainty, set by hand. The paper checks that the error stays inside 3σ (Fig. 11). It does
  not test calibration as a cause.
- REDUAS 2011: no delay in the test. The comparison is 976.91 vs 540.14 reward, shared belief vs no sharing
  (Table 1). The future work names the CATEC testbed with up to 10 quadrotors.
- Gao et al.: the outcome is localization error (DE), not task success. Ours-U (no delay handling) gives DE 1.3688,
  Ours-D (fixed process uncertainty) 1.4397, Ours 1.3533 on CAD (Table I). The gain from the learned uncertainty is
  small, and the paper does not test calibration.
- APLaW-V2X: Source-Time Replay beats arrival-time fusion by 0.50 and age-aware fusion by 0.29 PDMS with matched
  training (Sec. 4.3, Table 2). It has no confidence and no velocity. It is the nearest learned planner on delayed
  messages that I found.
- Agentic LinkDreamer: the uncertainty is a learned variance plus MC dropout plus a reflection term (Eq. 34). The
  controller selects data sources for a detector. No calibration error is reported.
- Lee and Shim: the conclusion lists "uncertainty models that account for measurement staleness" as future work
  (Sec. VI). This supports the gap.
- Casado-Pérez et al.: this is the strongest multi-robot evidence that calibration conditions planning. It also
  shows a trap for our design. A planner that normalizes the confidence ignores its scale, so a wrong-scale control
  cannot change the outcome. Their future work is "planners that ... use the calibrated magnitude of the uncertainty"
  (Sec. VI).

Arguments from memory, not checked in this pass: covariance intersection (Julier and Uhlmann 1997) exists because
double counting makes a fused covariance overconfident; RoboCup and Kalman-based team ball models predate the
learned forms (the team notes in C3 and P2-C2 cover these).

## 4. The narrowest claim that survives, and the experiment a reviewer demands

The narrowest claim: no published work, in a decentralized robot team that plans with a learned world model, changes
only the scale of an image-derived per-object velocity confidence (velocity and error fixed), and shows a change in
team task success. The confidence sets the trust in stale teammate messages that the velocity moves forward.

What I found closest, in order:

1. Gao et al. 2021 have the team, the delay, the learned forward motion, and the learned covariance weighting. They
   lack the planner, the world model, and a calibration control.
2. APLaW-V2X has the learned world model, the delay, and the planner. It lacks the confidence and the velocity.
3. Agentic LinkDreamer has the world model, the motion compensation, and the uncertainty gate. It lacks the planner
   and a calibration control.
4. Shi et al. 2026 (known to the team) and Casado-Pérez et al. 2026 show calibration as a cause of value. They lack
   stale robot messages.

The experiment that a reviewer demands: a confidence-scale sweep with the velocity mean fixed. Use the scale s in
{0.25, 0.5, 1, 2, 4} on σ. Add a rank-shuffled confidence (same marginal, no link to error). Run each at several
message delays, including zero. Report team success with confidence intervals over seeds. Include one classical
baseline. It moves the stale message forward with a constant-velocity Kalman prediction from the same image
velocities, and it fuses by inverse covariance or covariance intersection. The claim holds if three things hold:

- Success peaks near s = 1.
- The effect of s grows with the delay and goes away at zero delay.
- The learned-world-model team beats the calibrated classical baseline.

Do this before the sweep: make sure that the trust rule uses the magnitude of σ (for example a Kalman gain or an
inverse-variance weight). A rule that only ranks or normalizes σ makes the scale control useless, as Casado-Pérez et
al. show (Sec. IV-C).

## 5. Queries used (15 of 25)

1. decentralized data fusion delayed out-of-sequence data multi-UAV cooperative tracking information filter coordinated control
2. Grocholsky decentralized information filter coordinated control multiple vehicles active sensing target tracking pdf
3. Nettleton Durrant-Whyte "delayed and asynchronous data" decentralised sensing networks
4. V2X cooperative perception communication latency compensation uncertainty-aware motion planning safety margin end-to-end 2024 2025
5. multi-robot world model delayed communication stale teammate observation uncertainty-weighted fusion planning calibration 2026 arXiv
6. miscalibrated perception uncertainty effect on downstream planning safety ablation overconfident underconfident covariance scaling closed-loop
7. connected vehicles shared object lists latency Kalman prediction delayed V2V detections covariance fusion trajectory planning uncertainty margin evaluation
8. ETSI Collective Perception Message perceived object velocity confidence timeOfMeasurement receiver prediction
9. Capitán Merino Ollero decentralized delayed-state information filter cooperative tracking cameras robots UAV planning POMDP
10. multi-agent latent world model planning delayed messages extrapolate teammate state confidence-weighted trust calibration ablation MPPI robots images
11. multi-UAV cooperative target tracking vision communication delay predict delayed teammate measurement forward Kalman covariance-weighted fusion model predictive control experiments
12. learned uncertainty neural network object velocity camera shared teammates latency robot soccer team ball fusion covariance consistency evaluation
13. V2X cooperative perception uncertainty calibration latency downstream planning conformal prediction collision rate 2025 2026 arXiv
14. overconfident covariance teammate estimate inflation factor ablation multi-robot pursuit or interception delayed communication success rate
15. decentralized multi-robot MPC learned dynamics model stale neighbor messages predicted forward with estimated velocity uncertainty-aware weighting age of information drones experiment 2025

Direct fetches that were not searches: arXiv API abstracts for 2611.35487, 2610.39258, 2411.00413, 2610.26852,
2607.05957, 2111.03751, 2611.21783, 2605.28330, 2603.10407, 2610.14733, 2604.14454, 2609.37098. Full PDFs from
arXiv and robotics.upo.es. The ETSI TR 103 562 PDF from etsi.org. The page docs.ros.org refused the fetch (bot
protection), so I used the ETSI PDF.

Not read: the Nettleton and Durrant-Whyte SPIE paper (no open full text found), the Grocholsky 2006 paper (open PDF
exists, not read within the budget of 6 full reads), Capitán et al. IJRR 2013 on auctioned POMDPs (not read), and
the full text of V2X-WAM, DUCCT-MPPI, the Gaussian predictor paper, MUACP, and CooperDrive.
