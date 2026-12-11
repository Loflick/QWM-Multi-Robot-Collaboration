# A4b. Calibration of a continuous output, second half: other uncertainty methods and regression as classification

Reader: agent A4b. Date of the reads: 2026-12-10. Source entries: `jev/literature/part_A_class_and_calibration.md`, lines 111 to 125.

| Entry | Read | Our entry | Threat to a claim part |
|---|---|---|---|
| Amini et al., Deep Evidential Regression (2020) | FULL | CONFIRMED | low, (b): calibrated single-pass uncertainty from a camera, but for depth, not velocity |
| Romano, Patterson and Candès, CQR (2019) | FULL | CONFIRMED | none: a generic interval method, no vision, no velocity |
| Farebrother et al., "Stop Regressing" (2024) | FULL | CONFIRMED, with one note on Eq. 3.2 | none |
| Imani and White, Distributional Losses (2018) | FULL | CONFIRMED (link added) | none |
| Hafner et al., DreamerV3 (2023, v2 2024) | FULL for the scope of the task | CORRECTED | none for (a) and (b); low for (c): one agent, no stale messages |

Test-time cost of each method (from the sources):

| Method | Forward passes at test time | Source of the count |
|---|---|---|
| Deep Evidential Regression | 1 | §4.1: "evidence only requires a single forward pass and network" |
| CQR with one network that outputs both quantiles | 1, plus the addition of one constant that the calibration set gives offline | §4 "Practical considerations", item 2; §6.1 "CQR Neural Net" |
| CQR with two separate quantile networks | 2 | §4 item 2 (the option the authors replace) |
| HL-Gauss or two-hot head (Stop Regressing, Imani and White, DreamerV3) | 1; the mean is a weighted sum of the bin centres | Stop Regressing Listing 1; DreamerV3 Eq. 10 |
| Baselines in the evidential paper: dropout, ensembles | N (N = 5 in Table 1; 2 to 50 in Table S1) | Amini Table 1, Table S1 |

---

### Amini, Schwarting, Soleimany and Rus, "Deep Evidential Regression" (2020)

- Source read: https://arxiv.org/pdf/1910.02600 (v2, 24 Nov 2020, NeurIPS 2020 version). I read all of the main text (§1 to §6, Broader Impact), S2.1 (toy set-up, effect of λ, disentanglement), S2.2 (benchmark set-up), S3.1 to S3.4 (depth details, Table S1, calibration runs) and the rebuttal text that the arXiv file appends. I skipped the derivations of S1 (algebra only). The file has 10,664 words.
- What it does: one deterministic network outputs four numbers per target, m = (γ, υ, α, β), the parameters of a Normal Inverse-Gamma (NIG) prior over the mean and variance of a Gaussian likelihood. The prediction is E[μ] = γ, the aleatoric uncertainty is E[σ²] = β/(α−1), and the epistemic uncertainty is Var[μ] = β/(υ(α−1)) (Eq. 5). The loss has two terms (Eq. 10): L = L_NLL + λ·L_R. L_NLL is the negative log of the marginal likelihood, a Student-t with location γ, scale β(1+υ)/(υα) and 2α degrees of freedom (Eq. 7, Eq. 8 with Ω = 2β(1+υ)). L_R = |y − γ|·(2υ + α) is the evidence regularizer (Eq. 9); it penalizes total evidence in proportion to the error. Softplus activations enforce υ, α, β > 0, with +1 on α so that α > 1; γ has a linear output. Data: a cubic toy set, nine UCI regression sets, and NYU Depth v2 (27k RGB-to-depth pairs, U-Net, 160 × 128) with ApolloScape as the out-of-distribution set.
- Procedure in steps: (1) add 4 output channels per target; (2) apply the activations above; (3) train with L_NLL + λ·|y − γ|(2υ + α); (4) at test time read γ, β/(α−1) and β/(υ(α−1)) from one pass. λ = 0.01 for the toy set (S2.1.1) and λ = 0.1 for depth (S3.1).
- Results that matter to us: UCI (Table 1): best NLL on all nine sets; RMSE competitive; inference 0.84 to 1.18 ms against 2.93 to 3.45 ms (dropout, n = 5) and 3.32 to 3.80 ms (ensembles, n = 5). Depth (Fig. 4C): calibration error 0.033 (evidential), 0.048 (ensembles), 0.126 (dropout). Table S1: 0.003 s per image (evidential) against 0.028 to 0.107 s (dropout, N = 2 to 50) and 0.005 to 0.112 s (ensembles, N = 2 to 50). The paper does not name the hardware for these times; the acknowledgments name a donated Volta V100 GPU. OOD detection AUC on ApolloScape: 0.99 (evidential), 1.0 (ensembles), 0.99 (dropout) (Fig. 5A).
- Confidence: yes, aleatoric and epistemic, from one pass. The paper states no formal guarantee. It tests calibration empirically with the regression calibration curve of Kuleshov et al. [27] (expected against observed confidence level), on depth only (Fig. 4C, Fig. S5). It also tests error against confidence cut-off (Fig. 4B) and entropy under OOD and FGSM noise (Fig. 5, Fig. 6). The authors state that λ needs tuning: λ = 0 gives over-confidence, a large λ inflates the uncertainty (§3.3, S2.1.3).
- Code, weights, licence: code at https://github.com/aamini/evidential-deep-learning (first page). The GitHub licence field for that repository reads "Apache License 2.0". Weights: not stated.
- Check of our entry:
  - "One deterministic network outputs the hyperparameters of an evidential prior over a Gaussian likelihood": CONFIRMED (§3.1, §3.3).
  - "which gives aleatoric and epistemic uncertainty in one pass": CONFIRMED (§3.2, §4.1).
  - "A regularizer reduces evidence on wrong predictions": CONFIRMED (Eq. 9). Add: the regularizer scales with |y − γ|, so it acts on errors, not on lack of data.
  - "Abstract only": now read in full.
- Relation to the claim: (a) no, it is not a typed decision model of motion; it regresses depth. (b) partly: it gives a calibrated per-pixel confidence from a camera, but on depth and not on the velocity of an object. (c) no: no team, no messages, no planner.
- Use for the design: a single-pass uncertainty baseline against the histogram head, with the same calibration curve as metric. It needs one λ sweep.
- Quotes:
  - "evidence only requires a single forward pass and network" (§4.1)
  - "Ensembling exhibits better calibration error (0.048) but is still outperformed by the proposed evidential method (0.033)." (§4.2)
  - "its primary limitations are in tuning the regularization coefficient and in effectively removing non-misleading evidence when calibrating the uncertainty" (§6)

### Romano, Patterson and Candès, "Conformalized Quantile Regression" (2019)

- Source read: https://arxiv.org/pdf/1905.03222 (v1, 8 May 2019). I read all of the main text (§1 to §7), Appendix A (Lemmas 1 and 2 with proofs) and Appendix B (synthetic set-up). The file has 8,651 words.
- What it does: it wraps any quantile regressor and gives a prediction interval with a finite-sample coverage guarantee. Input: n pairs (X_i, Y_i) with Y real. Output: an interval C(x). Method in steps (Algorithm 1):
  1. Split the indices at random into a proper training set I1 and a calibration set I2.
  2. Fit the lower and upper quantile functions q_lo and q_hi on I1 with the pinball loss (Eq. 6), at α_lo = α/2 and α_hi = 1 − α/2.
  3. For each i in I2, compute the score E_i = max{q_lo(X_i) − Y_i, Y_i − q_hi(X_i)} (Eq. 9). The score is negative inside the interval.
  4. Compute Q = the (1 − α)(1 + 1/|I2|)-th empirical quantile of {E_i} (Eq. 11).
  5. Output C(x) = [q_lo(x) − Q, q_hi(x) + Q] (Eq. 10).
  Data: eleven regression sets (MEPS 19, 20, 21, blog, bio, bike, community, STAR, concrete, facebook 1 and 2), 20 splits, 80/20 train/test, I1 and I2 of equal size, α = 0.1.
- Guarantee and conditions: Theorem 1. If the n + 1 samples are exchangeable, P{Y_{n+1} ∈ C(X_{n+1})} ≥ 1 − α. If the scores are almost surely distinct, also ≤ 1 − α + 1/(|I2| + 1). The probability is marginal, over all samples; the proof holds conditionally on the proper training set. It is not coverage conditional on X. The guarantee holds whatever the quantile model and its accuracy. Theorem 2 gives a variant with separate control of each tail; it gives longer intervals (CQR net: 1.40 to 1.58). With ties in the scores, the upper bound does not apply; CQR forests over-cover on the two facebook sets for this reason (§6.3).
- Results that matter to us: Table 1, mean over 11 sets: CQR neural net length 1.40, coverage 90.05%; CQR random forests 1.41, 90.33%; split conformal neural net 2.16, 89.92%; locally adaptive neural net 1.81, 89.95%; quantile neural net without conformal step 1.49, 88.51% (under-coverage); quantile forests without conformal step 2.23, 92.62%. CQR gives the shortest interval on 10 of 11 sets. A crossing fix lowers the CQR net length from 1.40 to 1.35. No speed or hardware is given.
- Confidence: yes, an interval with a stated coverage level. The test is empirical coverage and mean interval length.
- Code, weights, licence: code at https://github.com/yromano/cqr (footnote 1). The GitHub licence field reads "Other"; I did not read the licence text. Weights: not applicable.
- Check of our entry:
  - "CQR combines quantile regression with conformal calibration": CONFIRMED (§1, Algorithm 1).
  - "gives finite-sample marginal coverage": CONFIRMED (Theorem 1, Eq. 1). Condition: exchangeability.
  - "'fully adaptive to heteroscedasticity'": CONFIRMED, exact phrase in the abstract.
  - "Metrics: empirical coverage and mean interval length": CONFIRMED (§6, Table 1).
- Relation to the claim: (a) no. (b) partly as a tool: it can turn any velocity head into an interval with marginal coverage, but the paper has no vision and no velocity. (c) no.
- Use for the design: a calibration step on top of the velocity head, and the coverage/length metric pair. The condition of exchangeability is a risk for robot data that is correlated in time and shifts between robots; see the open questions.
- Quotes:
  - "The probability in this statement is marginal, being taken over all the samples" (§1)
  - "the conformalized prediction interval is guaranteed to satisfy the coverage requirement (1) regardless of the choice or accuracy of the quantile regression estimator" (§1)
  - "The CQR random forests are overly conservative on the two Facebook datasets." (§6.3)

### Farebrother et al., "Stop Regressing: Training Value Functions via Classification for Scalable Deep RL" (2024)

- Source read: https://arxiv.org/pdf/2403.03950 (v1, 6 Mar 2024). I read all of the main text (§1 to §7), Appendix A (reference code in Jax and PyTorch) and Appendix B (hyperparameters for Atari, chess, robotics, synthetic task). I looked at the captions of Appendix D and skipped the per-game tables of Appendix C. The file has 13,740 words.
- What it does: it replaces the mean squared TD loss of value-based RL with a cross-entropy loss on a categorical value head. It compares three targets: two-hot, HL-Gauss and C51. The value is the expectation of the softmax over fixed bin locations. Domains: Atari (online DQN, offline CQL, SoftMoE, multi-task IMPALA with ResNets, multi-game offline), Wordle (125M transformer), chess distillation (9M to 270M transformers), and simulated vision-based manipulation (60M Q-Transformer).
- Exact HL-Gauss construction (§3.1, Eq. 3.3, Listing 1):
  1. Fix the range [v_min, v_max] and the count of bins m. The bin width is ς = (v_max − v_min)/m.
  2. The code builds m + 1 edges with `linspace(min_value, max_value, num_bins + 1)`. The centres are the mid-points of the edges.
  3. For a target y, put Y ~ N(y, σ²). The mass of bin i is F(z_i + ς/2) − F(z_i − ς/2), with F the Gaussian CDF. The code evaluates `erf((edges − y)/(sqrt(2)·sigma))` and takes differences.
  4. The code divides each mass by the mass inside [v_min, v_max] (`z = cdf_evals[-1] - cdf_evals[0]`), so the target is a truncated Gaussian on the range.
  5. The loss is the cross-entropy between this target and the softmax of the logits.
  6. The prediction is the sum of probability times bin centre.
- Bins and smoothing width: the authors recommend to tune σ/ς, not σ. σ/ς = K/6 puts most mass on about ⌈K⌉ + 1 bins. The default is σ/ς = 0.75, about 6 bins (§3.1, Table B.3). Bin counts used: 51 on [−10, 10] for Atari (Table B.2); 128 on [0, 1] for chess (B.2); 101 on [−40, 40] for the synthetic task (B.4). The count for the robotics task is not found in the source. Ablation (§5.1.2, Fig. 13): 13 Atari games, bins {21, 51, 101, 201}, σ/ς {0.25, 0.5, 0.75, 1.0, 2.0}. A wide range of σ beats two-hot, and the best σ/ς does not depend on the count of bins.
- Comparison with two-hot: two-hot puts mass on the two bins around the target only (Eq. 3.2). In online Atari, HL-Gauss beats two-hot and MSE, and two-hot is below MSE (Fig. 4, §6). In offline Atari, two-hot is more stable than MSE but below the other cross-entropy losses (§4.1). The authors say two-hot "does not effectively distribute probability to neighboring classes" (§6). Note on Eq. 3.2 as printed in v1: it gives the lower bin the weight (y − z_i)/(z_{i+1} − z_i). That weight belongs to the upper bin; as printed, the mean of the target is not y. DreamerV3 Eq. 12 has the correct form.
- Reason for the gain (§5): (1) the cross-entropy loss itself: a softmax head with MSE gives no gain (Fig. 11, 12); (2) less over-fitting to noisy targets: HL-Gauss degrades more slowly with reward noise (Fig. 14); (3) better representations by linear probe (Fig. 16); (4) better handling of non-stationary targets: the gain over MSE mostly vanishes with offline SARSA (Fig. 18), and the synthetic CIFAR-10 task shows more plasticity (Fig. 17). On spread of mass: the authors infer both less over-fitting and use of the ordinal structure, because the best σ is independent of bin count (§5.1.2). Inconsistency: the caption of Fig. 15 says HL-Gauss "only outperforms MSE under deterministic dynamics"; the text says it outperforms MSE with stochastic dynamics and is comparable under deterministic dynamics.
- Results that matter to us: robotics: "67% higher peak performance" than MSE (§4.3.3). SoftMoE Atari: about 30% IQM gain at all expert counts (§4.2.1). Multi-game offline: about 45% over the best prior result with ResNet-101 (§4.2.2). Chess: HL-Gauss nearly matches AlphaZero with MCTS (Fig. 9). No speed numbers; the abstract says "at little-to-no cost".
- Confidence: no. The paper uses the categorical distribution only to read the mean. It does not test the calibration of the predicted distribution.
- Code, weights, licence: reference code in Appendix A (Listings 1 and 2). No repository, weights or licence is stated.
- Check of our entry:
  - "Compares two-hot, HL-Gauss and C51 targets with a cross-entropy loss": CONFIRMED (§3, §4.1).
  - "HL-Gauss puts on bin i the mass of N(target, σ²) inside the bin": CONFIRMED (Eq. 3.3). Add: the reference code renormalizes by the mass inside [v_min, v_max].
  - "the default is σ/ς = 0.75 for bin width ς": CONFIRMED (§3.1, Table B.3).
  - "The scalar is the expectation over bin centres": CONFIRMED (Listing 1, `transform_from_probs`).
  - "Ablations use 21 to 201 bins": CONFIRMED (§5.1.2, 13 games).
  - "about 67% higher peak performance on robotic manipulation": CONFIRMED (§4.3.3, simulated, 60M Q-Transformer, offline).
  - "Primary partial": now read in full.
- Relation to the claim: (a) no: RL value functions, not motion from images. (b) no: no confidence is tested. (c) no.
- Use for the design: the method choice for the velocity head (HL-Gauss target, cross-entropy loss, mean over centres), the parametrization σ/ς, and the reference code. A ratio of 0.75 with about 41 bins is inside the swept range (21 to 201 bins). The reasons (2) and (4) come from RL; reason (4) does not apply to a supervised velocity head with fixed labels (our inference).
- Quotes:
  - "Unless specified otherwise, we set σ/ς = 0.75 for our experiments, which distributes mass to approximately 6 locations." (§3.1)
  - "the optimal value of σ seems to be independent of number of bins" (§5.1.2)
  - "HL-Gauss results in 67% higher peak performance over the regression baseline, while being much more sample-efficient" (§4.3.3)

### Imani and White, "Improving Regression Performance with Distributional Losses" (ICML 2018)

- Source read: our entry has no link. Open copy from the proceedings: https://proceedings.mlr.press/v80/imani18a/imani18a.pdf (8 pages, 7,410 words) and the supplementary file https://proceedings.mlr.press/v80/imani18a/imani18a-supp.pdf (the full paper with Appendices A, B, C; 8,319 words). I read all of the main text and Appendices A to C.
- What it does: it proposes the Histogram Loss (HL) for supervised regression. The target is turned into a fixed target distribution p on [a, b]. The prediction is a histogram density with k bins of width w_i, coefficients f_i(x) from a softmax. The loss is the cross-entropy HL = −Σ_i p_i log f_i(x), with p_i = F(l_i + w_i) − F(l_i), where l_i is the left edge of bin i (Eq. 2). The prediction is the mean of the histogram. Data: CT Position (385 features, target range [0, 100]), Song Year, Bike Sharing; MLPs with 4 hidden layers.
- Exact histogram construction (§2.3, "HL-Gaussian"): p is a Gaussian truncated to [a, b], with mean equal to the data point y_j and fixed variance σ². Then p_i = (1/(2Z))·(erf((l_i + w_i − μ)/(√2σ)) − erf((l_i − μ)/(√2σ))), with Z = ½(erf((b − μ)/(√2σ)) − erf((a − μ)/(√2σ))). This is the same construction as HL-Gauss in Stop Regressing, including the truncation.
- Bins and smoothing width: "all networks using HL have 100 bins" (§4). "The variance σ² is set to the radius of the bins" (§4). Read literally, σ² equals half the bin width. The paper gives no ratio σ/w. Example by our calculation, not in the source: if the CT range [0, 100] is the HL range with 100 bins, then w = 1, σ² = 0.5, and σ/w ≈ 0.71. The paper does not state that the HL range equals the target range. Fig. 1 sweeps the count of bins and σ on CT Position; a wide range of both beats ℓ2 regression. The numeric sweep values are in the figure only and the text extraction does not give them.
- Comparison with one-bin and other targets: HL-OneBin (all mass in the target bin, a Dirac target) and HL-Uniform (label smoothing with weight ε on the uniform) can do worse than ℓ2 (Table 1). There is no two-hot variant in this paper.
- Reason for the gain: the authors reject over-fitting and representation as the main cause. Evidence: HL-Gaussian also wins with a fixed random representation, and its representation does not help ℓ2 (Table 2). A softmax with ℓ2 (ℓ2+Softmax) gains less than HL-Gaussian (Table 1). Their reason is optimization: the gradient norm is bounded by a term in Σ|p_i − f_i(x)| (Proposition 1), and HL-Gaussian has gradients with less variance and converges faster (Fig. 2).
- Results that matter to us: CT Position test MAE ×10²: HL-Gaussian 8.992, ℓ2 19.110, ℓ2+Softmax 12.720, MDN 17.950, HL-OneBin 28.001 (Table 1). Song Year: small or no gain (Tables 4, 5). Bike Sharing: test MAE 2495.21 against 2899.84 for ℓ2 (Table 6); a wider ℓ2 network gets 2402.67. No speed is given.
- Confidence: no. The paper uses the distribution only for the mean: "even if that distribution will subsequently not be used, other than for computing a mean prediction" (§2.1). It does not test calibration.
- Code, weights, licence: not stated (the paper names scikit-learn and Keras as tools).
- Check of our entry:
  - "ICML 2018": CONFIRMED (PMLR 80, 2018).
  - "The original histogram loss (HL) that HL-Gauss builds on": CONFIRMED (§2.2, §2.3). The paper names the loss "HL-Gaussian".
  - "Snippet only": now read in full. Add the link above.
- Relation to the claim: (a) no. (b) no: no confidence is tested. (c) no.
- Use for the design: the supervised origin of the target, with the result that the gain comes from optimization and not from representation. Our velocity head is supervised, so this result is nearer to our case than the RL reasons of Stop Regressing. A second setting for σ (σ² = bin radius) exists next to σ/ς = 0.75.
- Quotes:
  - "HL-Gaussian is the HL, with a truncated Gaussian distribution as the target distribution. The variance σ² is set to the radius of the bins." (§4)
  - "Unless specified otherwise, all networks using HL have 100 bins." (§4)
  - "this loss is easier to optimize, with better behaved gradients, resulting in improved generalization." (Abstract)

### Hafner, Pasukonis, Ba and Lillicrap, DreamerV3, "Mastering Diverse Domains through World Models" (2023)

- Source read: https://arxiv.org/pdf/2301.04104 (v2, 17 Apr 2024). I read all of the main text (Introduction, Learning algorithm with World model, Critic, Actor, Robust predictions, Results, Previous work, Conclusion). In the Methods I read "Optimizer", "Distributions" (Eq. 12, the two-hot definition), "Networks", and Table 4 (hyperparameters). I did not read the rest of the Methods or the supplementary material, as the task scope says. The file has 14,125 words.
- What it does: a model-based RL agent with fixed hyperparameters on more than 150 tasks in 8 domains. An RSSM world model encodes inputs into discrete latents, predicts the next latent, reward and continue flag, and reconstructs the input. Actor and critic learn from imagined trajectories (horizon 16). Each agent trains on one Nvidia A100 GPU.
- Symlog (Eq. 8, 9): symlog(x) = sign(x)·ln(|x| + 1); symexp(x) = sign(x)·(exp(|x|) − 1). The "symlog squared error" trains f(x, θ) toward symlog(y) with loss ½(f − symlog(y))², and the read-out is symexp(f). Use: encoder inputs and decoder targets for vector observations (§Robust predictions, "Networks").
- Two-hot (Eq. 10, 11, 12): the reward head and the critic output logits over exponentially spaced bins B = symexp(−20 … +20). The prediction is softmax(f)ᵀB. The target is twohot(y) on the raw value: with k = Σ_j δ(b_j < y), bin k gets |b_{k+1} − y|/|b_{k+1} − b_k| and bin k+1 gets |b_k − y|/|b_{k+1} − b_k|. The loss is −twohot(y)ᵀ log softmax(f). The count of bins is not found in the source: neither Eq. 10 nor Table 4 gives it. Output weights of two-hot heads start at zero. Sum positive and negative bins apart, from small to large, for the expectation.
- Results that matter to us: Fig. 6a ablation on 14 tasks: removal of symexp two-hot (Huber loss instead) lowers performance; the KL objective and return normalization matter more. Dreamer collects diamonds in Minecraft from scratch (Fig. 5). Model sizes 12M to 400M scale monotonically (Fig. 6c).
- Confidence: no. The critic distribution serves only for its expectation; no calibration test.
- Code, weights, licence: the paper says a public implementation is on the project website. The GitHub licence field for the repository danijar/dreamerv3 reads "MIT License". Weights: not stated.
- Check of our entry:
  - "A widely used source of two-hot targets": CONFIRMED (Eq. 11, 12; Stop Regressing §6 cites it).
  - "with a symlog transform for value and reward heads": CORRECTED. The value and reward heads use two-hot over symexp-spaced bins ("symexp twohot loss", Eq. 10). The symlog squared error is for vector inputs and decoder targets. One internal inconsistency: the World model section says the reward predictor uses the symlog squared loss; the Robust predictions section and the Methods say it uses symexp two-hot.
  - "The two-hot definition above comes from Stop Regressing": CORRECTED in part. DreamerV3 gives its own definition (Eq. 12), and it is the correct one; Stop Regressing Eq. 3.2 in v1 swaps the two weights.
  - "the symlog detail is from prior knowledge": now from the source (Eq. 9).
  - Year: first arXiv version 2023; I read v2 of April 2024.
- Relation to the claim: (a) no. (b) no. (c) partly as a component only: it plans with a learned world model, but with one agent, no messages and no velocity confidence.
- Use for the design: a choice of bin spacing (symexp spacing against the linear spacing of Stop Regressing), the zero initialization of the output weights, and the two-hot baseline.
- Quotes:
  - "B = symexp( −20 ... +20 )" (Eq. 10)
  - "Note that the loss only depends on the probabilities assigned to the bins but not on the continuous values associated with the bin locations" (Robust predictions)
  - "The output weights of twohot distributions are initialized to zero to ensure that the agent does not hallucinate rewards and values at initialization." (Methods, Distributions)

---

## Nearer works that the sources cite

- Kuleshov, Fenner and Ermon, "Accurate uncertainties for deep learning using calibrated regression", arXiv 1807.00263, 2018 (Amini [27]). It recalibrates any regression uncertainty and defines the calibration curve that Amini uses; nearer to (b).
- Kendall et al., "End-to-end learning of geometry and context for deep stereo regression", ICCV 2017 (cited in Stop Regressing §6). Vision regression over disparity classes from a camera pair; nearer to (a) in form.
- Rothe, Timofte and Van Gool, "Deep expectation of real and apparent age from a single image without facial landmarks", IJCV 2018 (Stop Regressing; Imani). Image regression as classification with an expectation read-out.
- Pintea et al., "A step towards understanding why classification helps regression", ICCV 2023 (Stop Regressing §1). A vision study of the same question as our velocity head.
- Vovk, Petej, Toccaceli and Gammerman, "Conformal calibrators", arXiv 1902.06579, 2019 (CQR [17]). Conformal calibration of a full predictive distribution, not only an interval; nearer to a histogram head.

## Open questions for the authors

1. None of the three histogram sources tests the calibration of the predicted histogram. They use it only for the mean. The design uses the histogram as the confidence. Do we test the raw histogram, or add a recalibration step (CQR on its quantiles, or a Kuleshov-type recalibration)?
2. Our inference, not in a source: the cross-entropy optimum is the expected target, so an HL-Gauss head trained with a fixed σ predicts the true conditional spread widened by the smoothing kernel. Do we correct for σ, keep σ small, or calibrate after training?
3. Which σ/ς for about 41 velocity bins: 0.75 (Stop Regressing, RL), or σ² equal to the bin radius (Imani and White, supervised)? Neither source tunes it for a velocity or for calibration.
4. Linear bins (Stop Regressing) or symexp-spaced bins (DreamerV3) for velocity? What range [v_min, v_max], and what happens to a velocity outside it (the reference code truncates and renormalizes)?
5. CQR needs exchangeable calibration and test samples. Robot frames are correlated in time and shift between robots and scenes. Which calibration set do we use, and do we accept a marginal guarantee when the planner needs a confidence per object?
6. Do we include Deep Evidential Regression as a single-pass baseline? It needs a λ sweep, and its calibration was shown on depth only.
