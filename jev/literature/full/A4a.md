# A4a. Calibration of a continuous output, first half: full reads

Reader: group A4a. Date of the read: 2026-12-10. Entries: `part_A_class_and_calibration.md`, lines 96 to 109.

| Entry | Read | Our entry | Threat to a claim part |
|---|---|---|---|
| Gneiting and Raftery, Strictly Proper Scoring Rules (2007) | FULL | CORRECTED (wrong URL; quantile statement too strong) | none |
| Kuleshov, Fenner and Ermon, Calibrated Regression (2018) | FULL | CONFIRMED | low, (b) and (c) |
| Levi, Gispan, Giladi and Fetaya, ENCE (2019) | FULL | CORRECTED (the method is "STD Scaling") | low, (b) |
| Kendall and Gal, aleatoric and epistemic (2017) | FULL | CORRECTED (the experiments use a Laplacian loss) | low, (b) |
| Lakshminarayanan, Pritzel and Blundell, Deep Ensembles (2017) | FULL | CONFIRMED (title is longer) | none |

Summary of the verified formulas (the "extra checks" of this group):

| Method | Definition (equation) | Training needs | Test time |
|---|---|---|---|
| Log score (GR) | LogS(p, x) = log p(x), Eq. 19 | none (a score) | none |
| CRPS (GR) | CRPS(F, x) = -∫(F(y) - 1{y >= x})² dy, Eq. 20; = ½E\|X-X'\| - E\|X-x\|, Eq. 21; closed form for a Gaussian below Eq. 21 | none | none |
| Strictly proper (GR) | S(Q,Q) >= S(P,Q) for all P, Q (Eq. 1, proper); strictly proper if equality holds only when P = Q | none | none |
| Kuleshov recalibration | Algorithm 1: data set {(F_t(y_t), P̂(F_t(y_t)))}, P̂(p) = \|{y_t : F_t(y_t) <= p}\|/T (Eq. 5, 6); fit R, isotonic regression recommended; new forecast R∘F_t | a trained base model, a calibration set, one fit of R | the passes of the base model (1 for a mean-variance head, T for MC dropout) plus R |
| Kuleshov calibration error | cal = Σ_j w_j (p_j - p̂_j)², p̂_j = \|{y_t : F_t(y_t) <= p_j}\|/T (Eq. 8, 9); w_j = 1 in the experiments | none | none |
| Levi ENCE | ENCE = (1/N) Σ_j \|RMV(j) - RMSE(j)\| / RMV(j) (Eq. 8); RMV(j) = sqrt(mean σ_t² in bin j) (Eq. 6); RMSE(j) = sqrt(mean (y_t - ŷ_t)² in bin j) (Eq. 7); N equal-count bins sorted by σ | none | none |
| Levi STD Scaling | N(µ, σ²) becomes N(µ, (sσ)²); s minimizes the NLL on a re-calibration set (Eq. 11, 12) | a mean-std head, a re-calibration set, one scalar fit | 1 pass, then multiply σ by s |
| Kendall and Gal head | L = (1/D) Σ_i ½ exp(-s_i) \|\|y_i - ŷ_i\|\|² + ½ s_i, s_i = log σ̂_i² (Eq. 8; Eq. 7 with σ̂); combined variance Eq. 9 | one network with a split head; dropout for the epistemic part | aleatoric only: 1 pass; with epistemic: T = 50 MC dropout passes |
| Deep ensemble | member loss: -log p = log σ²/2 + (y - µ)²/(2σ²) + const (Eq. 1); µ* = (1/M) Σ µ_m; σ*² = (1/M) Σ (σ_m² + µ_m²) - µ*² (Sec. 2.4, no number) | M = 5 networks trained independently; optional adversarial training | M forward passes, one for each member |

### Gneiting and Raftery, "Strictly Proper Scoring Rules, Prediction, and Estimation" (2007)

- Source read: https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf, an open copy of the published JASA article on the site of the second author. I read Sections 1 to 10 and the Appendix (about 19,000 words in the text file), all but the reference list. The URL in our entry (`Gneiting2007jrssb.pdf`) gives a different paper (see "Check of our entry").
- What it does: a review and theory article on proper scoring rules for probabilistic forecasts. It characterizes proper scores by convex functions (Theorem 1), gives the Savage and Schervish forms for categorical and binary forecasts, and defines scores for densities (quadratic, spherical, logarithmic), for distribution functions (CRPS), and for vectors (energy score, Eq. 22). It gives kernel scores (Theorem 4), proper scores for quantiles (Theorem 6, Eq. 41) and the interval score (Eq. 43). It relates the log score to Bayes factors, proposes random-fold cross-validation, and has a weather case study.
- Results that matter to us: Section 8 fits a Gaussian forecast with standard deviation r times the ensemble spread. The proper scores choose r > 1 (LogS 2.41, QS 2.18, SphS 1.84, CRPS 1.62; Table 3). The improper linear and probability scores choose r = 0.05 and 0.02 (Table 3). The ratio RMSE / spread is r0 = 1.55 (Sec. 8.1). The interval score is best at r = 1.56 (50% interval) and r = 1.72 (90% interval) (Sec. 8.3). This is a one-parameter variance scaling fit by a proper score, the same idea as STD Scaling of Levi and others.
- Confidence: the article is about the evaluation of uncertainty. Definitions: proper means S(Q,Q) >= S(P,Q) for all P, Q (Eq. 1); strictly proper means equality only if P = Q (Sec. 2.1). Scores are positively oriented (higher is better). LogS (Eq. 19) is strictly proper relative to L1. CRPS (Eq. 20) is proper relative to all Borel measures and strictly proper relative to the measures with a finite first moment (Sec. 4.2). Closed form for a Gaussian: CRPS(N(µ,σ²), x) = σ[1/√π - 2φ((x-µ)/σ) - ((x-µ)/σ)(2Φ((x-µ)/σ) - 1)] (below Eq. 21). The energy score (Eq. 22) is strictly proper for β in (0, 2) and applies to vectors in R^m. The Dawid-Sebastiani score (Eq. 25) uses only the mean and covariance and is proper, and strictly proper for Gaussian measures. The score in Eq. 26 (squared error plus variance) is improper.
- Code, weights, licence: not stated.
- Check of our entry:
  - "JASA 102(477):359-378": CONFIRMED (first page footer).
  - "tech report https://sites.stat.washington.edu/.../Gneiting2007jrssb.pdf": WRONG. That URL gives Gneiting, Balabdaoui and Raftery, "Probabilistic forecasts, calibration and sharpness", J. R. Statist. Soc. B 69(2):243-268, 2007. The JASA article is at the same folder, file `Gneiting2007jasa.pdf`.
  - "Snippet only": now FULL.
  - "canonical reference for proper scoring rules, including the CRPS and the log score": CONFIRMED (Sec. 4.1, 4.2).
  - "covers proper scores for quantile and interval forecasts": CONFIRMED (Sec. 6).
  - "the pinball (quantile) loss is the proper score for one quantile": WRONG in part. Eq. 41, S(r; x) = (x - r)(1{x <= r} - α), is one proper score. Theorem 6 (Eq. 40) gives a larger class, and the authors "do not know" if it is the general form (Sec. 6.1). The paper calls Eq. 41 in negative orientation the "tick or check loss"; the word "pinball" is not in the paper.
  - "the paper treats higher as better": CONFIRMED (Sec. 1, Sec. 2.1). The paper notes that CRPS "is typically used in negative orientation" (Sec. 4.2).
- Relation to the claim: (a) no, it is statistical theory with no model of motion. (b) no, it gives the scores but no camera or velocity. (c) no.
- Use for the design: metrics. CRPS and LogS for one component of velocity. The energy score (Eq. 22) or the Dawid-Sebastiani score (Eq. 25) for the velocity vector. The interval score (Eq. 43) for a reported interval. CRPS for circular variables (Eq. 30) for the heading. Section 8 is a precedent for one scale factor fit by a proper score.
- Quotes:
  - "It is strictly proper relative to P if (1) holds with equality if and only if P = Q" (Sec. 2.1).
  - "The continuous ranked probability score, which lately has attracted much attention, enjoys appealing properties and might serve as a standard score" (Sec. 1).
  - "In our experience, the CRPS is less sensitive to extreme cases or outliers and provides an attractive alternative." (Sec. 8.2).

### Kuleshov, Fenner and Ermon, "Accurate Uncertainties for Deep Learning Using Calibrated Regression" (2018)

- Source read: https://arxiv.org/pdf/1807.00263 (v1, ICML 2018 version), all of Sections 1 to 7 (about 6,500 words). The paper has no appendix.
- What it does: it defines calibration for regression as a match of predicted and empirical CDF levels (Eq. 3, 4). It recalibrates any trained forecaster with an auxiliary model R: [0,1] to [0,1] fit on the pairs (F_t(y_t), P̂(F_t(y_t))) (Algorithm 1, Eq. 5, 6), and it recommends isotonic regression for R. It tests on Bayesian linear regression and on MC dropout networks (feedforward, GRU, DenseNet) for 8 UCI data sets, Make3D depth, grocery sales, and a model-based RL inventory task.
- Results that matter to us: Make3D per-pixel depth calibration error goes from 5.50E-02 to 2.41E-02 with the same accuracy (Sec. 4.3, Fig. 5). Sales forecast MAPE is 17.3 to 21.8% (Sec. 4.4). In model-based RL the reward is $61,690 with the recalibrated model against $60,082 (concrete dropout) and $60,894 (deep ensemble) (Table 2). Table 1 gives MAPE and calibration error on UCI; the text extraction does not let me assign each cell to its column with certainty. No speed numbers.
- Confidence: yes. Calibration error Eq. 9 is cal = Σ_{j=1..m} w_j (p_j - p̂_j)² with p̂_j = \|{y_t : F_t(y_t) <= p_j}\|/T (Eq. 8). They use w_j = 1 (Sec. 3.5). The plots use ten levels (Fig. 3). Sharpness is the mean predictive variance (Eq. 10). In the experiments they fit R "on the same training set" and say they saw no significant overfit (Sec. 4.1). Training: a base model, then one fit of R. Test: the base model passes (MC dropout needs many) and one evaluation of R.
- Code, weights, licence: not stated.
- Check of our entry:
  - "A post-hoc procedure, 'inspired by Platt scaling', that recalibrates any regression model's predictive CDF": CONFIRMED (abstract, Sec. 3.2).
  - "It targets quantile calibration: a 90% interval contains the outcome 90% of the time": CONFIRMED (abstract, Eq. 3, 4).
  - "The metric is the calibration error between expected and observed CDF levels": CONFIRMED, Eq. 9 (weighted sum of squared differences).
  - "the isotonic-regression detail is from prior knowledge, not re-read": now CONFIRMED (Sec. 3.2, Algorithm 1 step 2).
- Relation to the claim: (a) no, it does not estimate motion. (b) partly, it calibrates per-pixel depth from a camera image, but not a velocity. (c) partly, it shows that a calibrated learned transition model gives a higher planning reward, but with one agent, no camera, and no stale messages; the comparison is against two other methods, not against the same model without recalibration.
- Use for the design: a metric (Eq. 9) and a baseline recalibration method. Table 2 is a precedent for "calibration helps a planner", and a weak one.
- Quotes:
  - "We recommend using isotonic regression (Niculescu-Mizil and Caruana, 2005) as the regression model on this dataset." (Sec. 3.2).
  - "We used wj ≡ 1 in our experiments" (Sec. 3.5).
  - "A calibrated state transition model allows the agent to better plan its actions and obtain a higher reward." (Sec. 4.5).

### Levi, Gispan, Giladi and Fetaya, "Evaluating and Calibrating Uncertainty Prediction in Regression Tasks" (2019)

- Source read: https://arxiv.org/pdf/1905.11659 (v3, 3 Feb 2020), all of Sections 1 to 5 and Appendix A.1, A.2 (about 6,500 words). I checked Eq. 12 again with a layout extraction.
- What it does: it shows that the calibration of Kuleshov and others can be met by an uncertainty that is independent of the error (a Cauchy example in Sec. 2, and random STDs in Sec. 4.1). It defines calibration as E[(µ(x) - y)² \| σ(x)² = σ²] = σ² for all σ (Eq. 5). It evaluates it with equal-count bins sorted by predicted σ and compares RMV and RMSE in each bin. It recalibrates with one scalar s on the STD, fit by NLL on a separate set. The tests are a synthetic problem and R-FCN (ResNet-101) bounding-box regression trained on COCO and calibrated on KITTI.
- Results that matter to us: KITTI ENCE before / after STD Scaling / after Kuleshov: tx 16.5% / 8.3% / 6.0%, ty 25.4% / 4.7% / 3.9%, tw 24.4% / 8.4% / 12.6%, th 12.6% / 5.7% / 11.2%; cv stays 0.40, 0.33, 0.38, 0.26 (Table 1). The learned s is between 1.1 and 1.2, so the model was overconfident (Sec. 4.2). With random STDs, Kuleshov calibration gives a near-perfect interval plot but ENCE = 49.00% (Fig. 1). No speed numbers.
- Confidence: yes. ENCE = (1/N) Σ_j \|RMV(j) - RMSE(j)\| / RMV(j) (Eq. 8), with RMV (Eq. 6) and RMSE (Eq. 7) as in the table above. The count of bins N is not found in the source. The coefficient of variation cv of the predicted STDs (Eq. 9) measures how much the STDs vary; ENCE is primary and cv is secondary. STD Scaling: N(µ, σ²) becomes N(µ, (sσ)²), so the variance scales by s². The objective is the NLL on the re-calibration set (Eq. 11). Eq. 12 as printed reads arg min_s [(T/2) log(s) - Σ_t (y_t - µ_t)² / (2 s² σ_t²)]. That sign and factor do not match a Gaussian NLL, which is T log(s) + Σ_t (y_t - µ_t)² / (2 s² σ_t²) plus a constant (my derivation, not in the paper). In the experiment they fit s with 1K SGD iterations (Sec. 4.2). Training: a mean head, then an STD head (log variance, App. A.2) trained by NLL with the rest frozen, then s. Test: 1 forward pass.
- Code, weights, licence: not stated.
- Check of our entry:
  - "shows that the Kuleshov definition fails to separate informative from uninformative uncertainty": CONFIRMED (Sec. 2, Sec. 4.1, Fig. 3).
  - "a histogram method that bins examples by predicted uncertainty and compares predicted and observed error": CONFIRMED (Sec. 3, Eq. 6, 7).
  - "The metric name ENCE": CONFIRMED (Eq. 8).
  - "the variance-scaling recalibration": CONFIRMED in substance. The paper names it "STD Scaling": one scalar s on the STD, fit by NLL (Eq. 11, 12).
  - Author list: Dan Levi, Liran Gispan, Niv Giladi, Ethan Fetaya (General Motors Israel, Technion, Bar-Ilan). Venue: not stated in the source.
- Relation to the claim: (a) no. (b) partly, it calibrates per-object position and size from a camera (KITTI), not velocity; it names the Kalman filter as a user of the variance (Sec. 1). (c) no.
- Use for the design: the primary metric (ENCE plus cv, and the RMV against RMSE diagram) and the simplest recalibration (STD Scaling, 1 pass, keeps µ and the Gaussian form). The random-uncertainty test (Sec. 4.1, App. A.2) is a ready control: it shows that a metric can pass an uninformative confidence.
- Quotes:
  - "one can calibrate using this evaluation metric practically any output distribution, even one which is entirely uncorrelated with the empirical uncertainty." (Sec. 1).
  - "We propose using the ENCE as the primary calibration measure and the cv as a secondary diagnostic tool." (Sec. 3).
  - "a single multiplicative parameter is tuned to fix over or under-confidence of the model, and it does not modify the model's final prediction" (Sec. 3.1).

### Kendall and Gal, "What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?" (2017)

- Source read: https://arxiv.org/pdf/1703.04977 (v2, NIPS 2017), all of Sections 1 to 6 (about 6,700 words). The arXiv file has no appendix, although Sec. 4 refers to "12 in the appendix".
- What it does: it combines heteroscedastic aleatoric uncertainty (a learned variance head) with epistemic uncertainty (MC dropout) in one model (Sec. 3.1). For classification it puts Gaussian noise on the logits and samples it (Eq. 10 to 12). It tests a DenseNet (Tiramisu) on CamVid and NYUv2 segmentation and on Make3D and NYUv2 depth.
- Results that matter to us: speed: 150 ms for a 640×480 image on an NVIDIA Titan X; the aleatoric head adds "negligible compute"; MC dropout with 50 samples gives about a 50× slow-down for DenseNet (Sec. 5.3). Accuracy gain over non-Bayesian baselines is 1 to 3% (Sec. 1). CamVid IoU rises to 67.5 (Table 1a). Aleatoric uncertainty stays about constant as training data shrinks; epistemic uncertainty rises and rises more on an unrelated test set (Table 3).
- Confidence: yes. The Gaussian head loss is Eq. 7, L = (1/D) Σ_i ½ σ̂_i^(-2) \|\|y_i - ŷ_i\|\|² + ½ log σ̂_i², and in practice Eq. 8 with s_i = log σ̂_i². The combined predictive variance is Eq. 9: Var(y) ≈ (1/T) Σ ŷ_t² - ((1/T) Σ ŷ_t)² + (1/T) Σ σ̂_t². The experiments use a Laplacian likelihood (L1 residual), not the Gaussian (Sec. 4). They test calibration with calibration plots: for regression, "the frequency of residuals lying within varying thresholds of the predicted distribution" (Sec. 5.1, Fig. 3), with a calibration MSE for each model. Fig. 3 lists the values 0.031, 0.00364, 0.00214 and 0.00501, 0.00272, 0.007, 0.00214; the text extraction does not let me assign each value to a panel with certainty. Training: one network with a split head and dropout. Test: 1 pass (aleatoric) or T = 50 passes (with epistemic).
- Code, weights, licence: not stated.
- Check of our entry:
  - "models 'input-dependent aleatoric uncertainty' (heteroscedastic) together with epistemic uncertainty for vision regression and segmentation": CONFIRMED (abstract, Sec. 3.1).
  - "The network outputs a mean and a variance and trains with the Gaussian negative log likelihood": CONFIRMED for the derivation (Eq. 7, 8; the head outputs the log variance). WRONG for the experiments: these use a Laplacian prior, which gives an L1 residual (Sec. 4).
- Relation to the claim: (a) no. (b) partly, it gives a calibration plot for per-pixel depth uncertainty from a camera, not for velocity. (c) no.
- Use for the design: a method choice. The aleatoric head is 1 pass, which suits real time; MC dropout costs about 50×. The finding that aleatoric uncertainty does not rise out of distribution (Sec. 5.2) is a limit that the design must state.
- Quotes:
  - "we derive the loss function using a Laplacian prior, as opposed to the Gaussian prior used for the derivations in §3." (Sec. 4).
  - "Aleatoric uncertainty does not increase for out-of-data examples (situations different from training set), whereas epistemic uncertainty does." (Sec. 5.2).
  - "often results in a 50× slow-down for 50 Monte Carlo samples." (Sec. 5.3).

### Lakshminarayanan, Pritzel and Blundell, "Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles" (2017)

- Source read: https://arxiv.org/pdf/1612.01474 (v3, NIPS 2017), all of Sections 1 to 4 and the supplementary parts A.1, A.2, B.1, B.2 (about 9,300 words with references).
- What it does: each of M networks outputs a predictive distribution and trains with a proper score (NLL; for regression a Gaussian mean and variance, Eq. 1). Optional adversarial training with the fast gradient sign method smooths the predictions (Sec. 2.3). The members train independently from random initialization on all the data, with no bagging (Sec. 2.4). The ensemble is a uniform mixture. Tests: a 1-D toy, 10 UCI regression sets, MNIST, SVHN, ImageNet, and out-of-distribution tests (NotMNIST, CIFAR-10, ImageNet non-dogs).
- Results that matter to us: UCI NLL of the ensemble beats or matches PBP and MC dropout on most sets, for example Energy 1.38 against 1.99 (MC dropout), Naval -5.63 against -3.80 (Table 1). RMSE is sometimes worse, for example Boston 3.28 against 2.97 (Table 1). On Year Prediction MSD, the learned variance gives a calibrated interval curve; the empirical variance of 5 MSE networks gives an 80% interval that "contains only 20% of the test observations" (App. A.2, Fig. 7). No speed numbers.
- Confidence: yes. Member loss Eq. 1: -log p_θ(y\|x) = log σ²_θ(x)/2 + (y - µ_θ(x))² / (2σ²_θ(x)) + constant. The variance passes through softplus with a minimum of 1e-6 (footnote 2). Mixture rule (Sec. 2.4, no equation number): the prediction is p(y\|x) = (1/M) Σ_m p_θm(y\|x), approximated by a Gaussian with µ*(x) = (1/M) Σ_m µ_θm(x) and σ*²(x) = (1/M) Σ_m (σ²_θm(x) + µ²_θm(x)) - µ*²(x). Metrics: NLL and RMSE for regression; accuracy, NLL and Brier score for classification; predictive entropy and accuracy against confidence for out-of-distribution data. Training: M networks (default M = 5), and adversarial training adds one input gradient and one more loss term for each step (Algorithm 1). Test: M forward passes.
- Code, weights, licence: not stated.
- Check of our entry:
  - Title "Deep Ensembles": the full title is "Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles", NIPS 2017.
  - "An ensemble of independently trained networks as a simple, parallel alternative to Bayesian networks": CONFIRMED (abstract, Sec. 2.4).
  - "Each member trains with a proper scoring rule": CONFIRMED (Sec. 2.2, Algorithm 1).
  - "the regression members output a Gaussian mean and variance": CONFIRMED (Sec. 2.2.1, Eq. 1).
  - "Metrics: NLL and RMSE": CONFIRMED for regression (Sec. 3.1). Our entry omits the optional adversarial training.
- Relation to the claim: (a) no. (b) no, it has no regression from images; the vision tests are classification. (c) no.
- Use for the design: a baseline for the confidence (M = 5 heads, M passes) and the mixture rule to merge the heads into one Gaussian. App. A.2 shows that the spread of MSE-trained models is not a calibrated variance; a control can reuse this.
- Quotes:
  - "Recommended default values are M = 5" (Algorithm 1).
  - "we further approximate the ensemble prediction as a Gaussian whose mean and variance are respectively the mean and variance of the mixture." (Sec. 2.4).
  - "the 80% prediction interval contains only 20% of the test observations" (App. A.2).

## Nearer works that the sources cite

- Phan, Salay, Czarnecki and others, "Calibrating uncertainties in object localization task", arXiv 1811.11210, 2018 (cited by Levi). It calibrates object localization uncertainty, which is near part (b).
- Song, Diethe, Kull and Flach, "Distribution calibration for regression", 2019 (cited by Levi). It recalibrates the full distribution locally, not uniformly over the data set.
- Gneiting, Balabdaoui and Raftery, "Probabilistic forecasts, calibration and sharpness", JRSSB 69(2):243-268, 2007 (cited by Kuleshov). It defines probabilistic and marginal calibration and the goal "sharpness subject to calibration".
- Grimit, Gneiting, Berrocal and Johnson, 2006 (cited by Gneiting and Raftery, Eq. 30). It gives a CRPS for circular variables, which fits a heading of velocity.
- Nix and Weigend, "Estimating the mean and variance of the target probability distribution", ICNN 1994 (cited by Levi, Kendall and Gal, and Lakshminarayanan). It is the origin of the mean and variance head.

## Open questions for the authors

1. Velocity is a vector. Does the design calibrate each component alone (Kuleshov Eq. 9, ENCE Eq. 8 are scalar) or the vector (energy score Eq. 22, Dawid-Sebastiani Eq. 25)? Is the covariance diagonal or full?
2. Which metric is primary? Levi shows that the interval calibration of Kuleshov passes an uninformative confidence; ENCE with cv does not. Is ENCE primary, with NLL or CRPS as the proper score?
3. Which recalibration? STD Scaling keeps µ and the Gaussian form that a forward step needs. Isotonic recalibration of the CDF is more flexible but breaks the Gaussian form, and the variance then needs numeric integration (Levi Eq. 13).
4. Where is calibration measured: at the image time only, or also after the stale message is moved forward by k steps? None of these papers tests calibration after propagation in time.
5. What is the compute budget per frame: 1 pass (variance head plus scaling), M = 5 passes (ensemble), or 50 passes (MC dropout)?
6. Which data set is the calibration set, and how does the design handle a shift from simulation to real images? Kendall and Gal show that the aleatoric head does not rise out of distribution.
