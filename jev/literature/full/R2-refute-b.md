# R2: hostile review of claim part (b)

Reviewer lens: computer vision, perception for driving and robots, uncertainty estimation. Date: 2026-12-11.
Downloads: a scratch folder outside the repository (arXiv PDFs, `pdftotext`).

## 1. Verdict

WEAKENED. The claim holds only in this form: no published work tests the calibration of a per-object
velocity distribution (not a box, not a future position) that a model reads from a few camera frames,
relative to a moving camera, in distribution and under shift, against the named uncertainty baselines.

## 2. The strongest attack (as a reviewer writes it)

"The novelty is one head away from published work. Kängsepp and Kull (arXiv 2211.04340) take FIERY on
the surround cameras of nuScenes, give each pedestrian a distribution over its location 2 s ahead, and
test it with regression calibration plots before and after Kuleshov recalibration. A position at t plus
dt minus the position at t is a velocity times dt. LaserFlow (arXiv 2003.05982) does the same from LiDAR
for every 0.5 s up to 3 s. Query2Uncertainty already outputs v̂x and v̂y from PETR cameras and calibrates
the centre with a coverage metric (MCA) on nuScenes and under MultiCorrupt and city shift. Adding a
variance to v̂ and running the same MCA is obvious. Taming Perception Jitter already predicts velocity
variances and reports them as badly calibrated, so the problem is known. A 41-bin softmax is regression
as classification, which is standard. Coverage of Gaussian forecasts from camera-derived tracks under a
train-test shift, with a Kalman filter baseline, is in arXiv 2608.30899. The authors must show that
velocity calibration is not implied by calibrated positions, and must beat the obvious Query2Uncertainty
extension on a public benchmark."

## 3. Candidates

| Work | Sensor | What has an uncertainty | How it is tested | How I read it | Quote (at most 25 words), section |
|---|---|---|---|---|---|
| Kängsepp and Kull, Calibrating Perception Uncertainty for Autonomous Driving (arXiv 2211.04340 v2, 2026 journal version) | surround cameras (FIERY on nuScenes), pedestrians only | per-object 2D Gaussian location at t and at t + 2 s (f = 4); presence probability. No velocity output | regression calibration plots (Kuleshov) for distance and direction, Fig. 4 and Fig. 8; ECE for presence (0.185, 0.109, 0.016). No number for location calibration. In distribution only | full (main text, App. A to C) | "the calibration performance for future time steps (f = 4) is consistent with that for the current time step (f = 0)." Sec. 5.5 |
| LaserFlow (arXiv 2003.05982) | LiDAR (ATG4D, nuScenes) | per-object Laplace scale of box corners, along-track and cross-track, at 0 to 3 s | calibration plots, expected vs observed CDF, ATG4D only (Fig. 3). No number, no shift, no baseline | full (main text) | "we compare the expected cumulative distribution function (CDF) to the observed CDF." Sec. IV-C |
| Uncertainty-Aware Trajectory Forecasting from Imperfect Tracking (arXiv 2608.30899) | static surveillance camera, detector and tracker (OTC, VIRAT), ground plane by homography | Gaussian future position of each pedestrian; input is a track, not frames | NLL, empirical coverage at 95 and 99 percent, ellipse area (Table 1); shift from clean to tracker histories; Kalman filter baseline. Example: VISTA block, 95 percent coverage 25.6 (GT) to 86.2 (Distill.) | full main text to Table 1; supplement not read | "Its empirical reliability is evaluated using coverage and area metrics." Sec. 3.3 |
| Bhattacharyya, Fritz, Schiele, Long-Term On-Board Prediction of People (arXiv 1711.09026) | on-board camera (Cityscapes); boxes from a detector and tracker | future pedestrian box in pixels, aleatoric plus MC dropout epistemic | NLL, and a plot of uncertainty vs squared error (ranking and an empirical bound). No coverage | full (main text, App. A); App. B tables skimmed | "We see that the epistemic and aleatoric uncertainties are correlates well with the squared error." Sec. 4 |
| QTrack, Quality Matters (arXiv 2208.10976) | six cameras (BEVDepth, nuScenes) | a scalar velocity "quality" per object, NGQ = exp(-error/3), trained with BCE; used as a gate | not tested for calibration; only tracking gains (AMOTA) | part (method Sec. 3, experiments Sec. 4.1 to 4.3; grep for calibration found none) | "we attach a 3 × 3 convolution layer for offset and velocity branch to predict location quality NGQloc ∈ R1 and velocity quality NGQvel" Sec. 3.3 |
| 1000 Rallies (arXiv 2606.25620) | event cameras, table tennis ball | CNN predicts image-plane velocity with no variance (MSE loss); EKF state covariance | covariance called "consistent" but no NEES or coverage test | part (Sec. III-B to V-A) | "This propagates the uncertainty through the nonlinear dynamics and leads to a consistent covariance matrix." Sec. IV-B |
| Query2Uncertainty (arXiv 2605.05328) | PETR cameras and LiDAR, nuScenes | centre, size, yaw; v̂x, v̂y without variance | MCA (coverage), D-ECE; MultiCorrupt and Boston to Singapore shift | team notes B5a only; not re-read | team note: "`velocity` has no covariance. No metric covers velocity." B5a |
| Taming Perception Jitter (arXiv 2606.09350) | LiDAR | position, velocity, yaw variances | positional ECE only; velocity variances dropped | team notes B5b only; not re-read | team quote: "poor calibration of their variance estimates." Sec. III-C (per B5b) |
| Mono-SF (arXiv 1908.06316) | monocular camera, KITTI | depth distributions, recalibrated; rigid 6D motion per body | depth calibration only, per abstract | abstract | "a novel recalibration technique for regression problems is proposed to ensure well-calibrated distributions." Abstract |
| Propagating State Uncertainty Through Trajectory Forecasting (arXiv 2110.03267) | tracks on nuScenes | forecast that carries perception state covariance | claims "more calibrated predictions" | abstract | "producing more calibrated predictions." Abstract |
| SHIFT, Rule-Regularized Heteroscedastic Deep Classification (arXiv 2504.13111) | tracks and map, nuScenes | trajectory as a classification over options; GP uncertainty | uncertainty calibration under low-data and cross-location shift (abstract) | abstract | "SHIFT reformulates trajectory prediction as a classification task" Abstract |
| CaRLi-V (arXiv 2511.01383); Estimating Velocity and Spin from Rolling Shutter (arXiv 2606.31760); Kampelmühler et al. dashcam velocity (arXiv 1802.07094) | radar, LiDAR and camera; one camera; dashcam | velocity point estimates | error only, no uncertainty found | abstract or search snippet | none |

## 4. Narrowest surviving claim and the demanded experiment

Surviving claim: "We give the first test of the calibration of a per-object velocity distribution read
from two to four camera frames, relative to a moving camera, with coverage, a calibration error, and
error against spread, in distribution and under shift, against Gaussian, ensemble, evidential, dropout,
recalibration, conformal, and Kalman filter baselines." The nearest works calibrate a future position
(Kängsepp and Kull, LiDAR LaserFlow, 2608.30899) or a box without velocity (Query2Uncertainty). A
future-position distribution at 2 s mixes current-position error and intent with velocity error. None
of them reports the velocity marginal.

Demanded experiment: on a public camera benchmark with velocity labels (nuScenes), add a Gaussian
variance head on v̂x, v̂y to a Query2Uncertainty-style camera detector, recalibrate it post hoc, and
compare its velocity MCA and ECE with the binned head, in distribution and under MultiCorrupt and city
shift. Also report a "difference of two calibrated position distributions" baseline, to show that
calibrated positions do not give a calibrated velocity.

Risks to the wording: "confidence on the velocity" is loose. QTrack already gives a per-object velocity
confidence from cameras, untested. Write "calibrated distribution" and "tested", not "confidence".

## 5. Queries used (21 web searches, plus 2 arXiv API ID lookups)

1. camera 3D object detection velocity uncertainty calibration nuScenes velocity variance calibrated
2. monocular vehicle speed estimation uncertainty confidence interval coverage calibrated
3. optical flow uncertainty calibration reliability diagram expected calibration error conformal prediction optical flow
4. QTrack "quality" velocity uncertainty camera-based 3D multi-object tracking nuScenes arXiv
5. UA-Track uncertainty-aware end-to-end 3D multi-object tracking camera velocity uncertainty
6. joint perception and prediction from camera images trajectory forecasting calibration negative log likelihood coverage nuScenes end-to-end uncertainty
7. radar camera fusion object velocity uncertainty estimation calibrated NLL coverage deep learning
8. scene flow uncertainty estimation calibration rigid object motion uncertainty evaluated calibration curve
9. "Uncertainty-Aware Trajectory Forecasting from Imperfect Tracking"
10. conformal prediction optical flow per-pixel prediction intervals coverage 2025
11. ball trajectory velocity estimation from camera uncertainty calibration robot catching table tennis learned covariance
12. "Calibrating Perception Uncertainty for Autonomous Driving" object velocity
13. monocular video object velocity regression heteroscedastic uncertainty aleatoric evaluated calibration pedestrian vehicle dashcam
14. probabilistic object detection and motion forecasting calibration of predicted uncertainty reliability diagram LaserFlow camera
15. event camera object velocity estimation uncertainty calibrated covariance learned
16. learned observation covariance Kalman filter monocular 3D multi-object tracking velocity NEES consistency camera
17. BEV camera future instance prediction probabilistic calibration uncertainty motion FIERY calibration evaluation velocity distribution bins classification
18. 2026 arXiv calibrated uncertainty object velocity estimation camera interval coverage velocity estimation uncertainty quantification perception
19. long-term on-board prediction of people in traffic scenes under uncertainty calibration camera bounding box future
20. Mono-SF ProbDepthNet calibrated depth uncertainty monocular scene flow rigid body motion uncertainty evaluation
21. conformal prediction 3D object detection camera nuScenes velocity prediction intervals coverage

ID lookups (arXiv API, abstracts only): 2606.31760, 2511.01383, 2603.10407; 2608.30899, 1908.06316,
2504.13111, 2110.03267. One abstract page fetch: 2606.25620.

Not read: the patents "Object velocity from images" (US10832418, US11776135) and "Method of determining an
uncertainty estimate of an estimated velocity" (US11435375, US11994531). Search snippets only; a
reviewer may cite them, so the paper should check them. The supplement of 2608.30899 (80 and 90 percent
coverage) is not read.
