# Literature review, part A: the System One model class and calibration of continuous outputs

Read marks: "primary full", "primary partial", "abstract only", "snippet only". Most "primary partial" reads went through a page summarizer or a grep of the source text. No entry is "primary full". "Vendor claim" and "self-reported" mark numbers that no third party checked. Search date: 2026-12-10.

## A1. Definition of the class

**Jev launch page (TypeSafe), 2026.** https://typesafe.ai. Primary partial. Vendor claims.
The page calls System One models a model class "built to be used by machines". It says Jev "produces typed decisions" and that "Every decision includes an estimate of how confident the model is". It names RLCD, "Reinforcement Learning for Calibrated Decisions", with no method detail. It gives no model size, no licence, and no calibration metric. Its speed and cost ratios (193.6x faster, 444.6x cheaper) are vendor claims.

**Launch post "Introducing System One Models & Jev", 2026.** https://typesafe.ai/blog/introducing-system-one-models-and-jev. Primary partial. Vendor claims.
The post defines Jev as "unstructured state in, typed probabilistic decisions out". It says RLCD targets "epistemically honest probabilities" but does not disclose the reward. It reports 70 to 500 ms latency and gives no ECE or other calibration number. The architecture and size are not disclosed.

**Docs, "System One" concept page.** https://docs.typesafe.ai/concepts/system-one. Primary partial.
The page lists four primitives: Choice (named option), Score (position on an ordered scale, example `score: 1.4`), Noul (probability of true), and Box (four edges as fractions of the image). The models "do not write replies, produce code, or generate explanations". The user builds one state and asks several independent questions on it. The page says calibration "is measured across groups of predictions; it does not guarantee that an individual answer is correct".

**Docs, "Confidence".** https://docs.typesafe.ai/confidence. Primary partial.
For Choice, confidence is (p_max − 1/n)/(1 − 1/n), so it is not the probability that the answer is correct. Score returns a probability for each ordered level and a `score` that "can be between two levels". The page recommends risk-scaled thresholds, for example review below 0.67 and auto-act above 0.93. Noul has no confidence field.

**Docs, Box primitive and image input.** https://docs.typesafe.ai/primitives/box.md and https://docs.typesafe.ai/images. Primary partial.
A Box answer is one box with a `confidence` in [0, 1]; the page does not say how confidence is computed. There is no "not found" answer; the docs tell the user to pair Box with a Noul. Box is "Dreamer-ready", not production-ready, and needs an opt-in header. Images must be 280 to 1568 pixels per side, still PNG or JPEG.

**Survey "The Hitchhiker's Guide to System 1 Models" (Roitman), 2026.** https://arxiv.org/abs/2610.33775. Abstract only.
The survey defines the class as models that "map an input directly to a typed, structured decision in a single forward pass". It gives a five-family taxonomy: encoder classifiers, reward models, non-autoregressive decision engines, contrastive models, extraction models. It covers proper scoring rules, RLCD, IIA violations, ordinal-scale bias and recalibration under shift. It reports over 70 open reproductions.

**awesome-system-one list.** https://github.com/andyrewlee/awesome-system-one. Primary partial (grep of the full README, 625 lines).
The list defines a decision model as one that takes "a state and a set of typed questions" and returns a choice, score or yes/no probability, with no text. Jev is "Hosted API; weights unpublished". The list has no entries for Tachyone, OpenJev-RLCD, Objev, JevVLA, ReSOAR or GUI-Decisions-31B under those names. Third-party entries note that the d3 family adds `box` and `track` outputs.

**GS1 RLCD document (BIGAI), 2026.** https://github.com/bigai-nlco/GS1/blob/main/docs/RLCD.md. Primary partial.
RLCD samples G ≥ 2 candidates from a frozen snapshot and rewards each with correctness minus a binary Brier penalty on the sampled candidate's probability. The update is a clipped PPO/GRPO-style surrogate with a group-mean baseline and an optional KL term. The document states "A probability-aware reward alone does not establish that the resulting policy is calibrated". It covers categorical Choice only and does not address Score or continuous outputs.

**Audit of seven open decision models (Delaunay), 2026.** https://arxiv.org/abs/2611.12521. Abstract only.
The runtime confidence is "a fixed rescaling of the top probability rather than an independent uncertainty estimate". Several questions in one request can change answers on some models. Binary questions need stated boundaries to be well calibrated.

**CORE, coherent probabilities for vision decision models (Noh et al.), 2026.** https://arxiv.org/abs/2611.30096. Abstract only.
Vision decision models give a merged option "A or B" 11.5 points less probability than A plus B, at sizes from 0.85B to 26B. Training on regrouped options cuts the total variation gap from 14.8 to 5.8 points on the 0.85B model with no accuracy loss.

## A2. Open training recipes

**NanoJev, 2026.** https://github.com/TianyuCodings/NanoJev. Primary partial.
Backbone Qwen3-0.6B. Heads: Choice over 2 to 255 candidates by set attention and softmax, Boolean by sigmoid, Score as a distribution over 2 to 10 levels with its expectation as output. Loss: "complete-question cross entropy". Data: 10,898 training questions from game tasks (ViZDoom and others). MIT licence; training configs and scripts are in the repo; RLCD is a roadmap item. Compute and image input are not stated.

**GS1 (BIGAI), 2026.** https://github.com/bigai-nlco/GS1. Primary partial.
Sizes 0.8B, 2B, 4B, 9B on Qwen3.5 with segmented bidirectional attention and a "native cross-attention decision head" over candidates. Score returns the expected zero-based level. RL uses a Brier reward (see A1). Apache-2.0 for code and weights. Data scale, training compute and training code release are not stated; input is text only.

**OpenJev-RLCD / PRDO, 2026.** https://github.com/ZimmyGao/openjev-rlcd; paper https://arxiv.org/abs/2609.38850. Primary partial (README) and abstract.
The method samples M = 4 rationales and minimizes a strictly proper score (Brier or log) of the answer distribution after each, plus a KL anchor (λ = 0.01). Models: Qwen3-0.6B, Qwen3-1.7B, SmolLM3-3B, Phi-4-mini, text only. Against GRPO with temperature scaling, Brier score is 0.068 to 0.080 lower on MMLU-Pro and AURC improves. Code and run data are public; licence not checked.

**Tachyone (tachyone-multi), 2026.** https://huggingface.co/munod/tachyone-multi. Primary partial. Self-reported.
Encoders ModernBERT-large and mmBERT-base with LoRA r = 64 and a low-rank choice head. Loss: an "RLCD proper-scoring objective", then per-type temperature scaling on 15,000 held-out predictions. Data: 52,200 records, 8 epochs, trained on an NVIDIA L4. Apache-2.0, training scripts public. Self-reported ECE 0.003 to 0.032 and p50 latency about 54 ms; text only.

**Jeveration (Liu et al.), 2026.** https://arxiv.org/abs/2611.24738; code https://github.com/Carol-lyh/Jeveration. Primary partial (paper HTML grep, README).
Frozen Qwen3.5-4B with LoRA rank 256. The paper states "segmentation is a Choice over semantic classes at each spatial position, and depth and surface normals are real-valued Scores at every position". Dense heads decode spatial queries aligned to visual tokens; losses are cross-entropy for segmentation, ℓ1 for depth and 1 − cos for normals, so depth has no uncertainty output. Training: NYUv2 for dense tasks, about four days on four RTX PRO 6000 GPUs. Results: 67.7 mIoU and 0.267 m depth error on NYUv2, 78 ms on one H200. Apache-2.0; only inference code is public.

**GUI-Decisions, 2026.** https://github.com/infinitylogesh/GUI-Decisions. Primary partial.
Gemma 4 31B (LoRA, "GUI-Decisions-31B-LoRA") and a 2B variant. Coordinates use 256 bins per edge, read from next-token probabilities; bin k maps to (k + 0.5)/256. Loss: "cross-entropy against soft ordinal targets". Training ran on "one RTX PRO 6000, 96 GB"; training scripts are public. The README lists masks and SAM 2 only in an appendix; I could not verify the "centre and 24 ray lengths" encoding (model card returned HTTP 401). Licence not found.

**Objev (Ying and Ding), 2026.** https://arxiv.org/abs/2612.04416. Abstract only.
Objev scores candidate masks, boxes or tracks from an external generator and outputs one probability per candidate in one pass. Each candidate is a "hybrid instance": a pooled visual token plus its box as text. Sizes 0.8B, 4B, 9B. Objev-4B reports 77.8 gIoU on gRefCOCO val. Accuracy is bounded by candidate recall. No code link; loss, data and compute not in the abstract.

**VLX-Decide (Zhao et al.), 2026.** https://arxiv.org/abs/2612.11416. Abstract only.
2B and 27B models output a distribution over supplied candidates, including "feasible robot trajectories". A Mixture of Readouts gates answer-code prediction against candidate representations. The 2B scores 80.4 on the 4,400-item MADI image and video benchmark. The list marks the licence as a custom OmAI licence; no code link in the abstract.

**MJev-Spatial (Qin et al.), 2026.** https://arxiv.org/abs/2610.22276; card https://huggingface.co/mindlab-research/MJev-Spatial-4B. Abstract and primary partial (card).
Qwen3.5-4B with no new head: candidates are scored by the backbone's own query and key projections. Scalars (distances) are "value bins ... refined through coarse-to-fine classification"; points use a 3×3 grid over three stages. Training: 12.3M question-answer pairs. Apache-2.0, basic training loop public. Bin counts and compute are not in the sources I read.

**OneJev (OmniJev), 2026.** https://github.com/OmniJev/OneJev. Primary partial.
Fine-tunes Qwen3.5-0.8B, 4B, 9B and Qwen3.8-27B for one epoch with the vision tower frozen. Loss: "cross-entropy plus Brier loss over answer probabilities". The README shows a 4B run on four GPUs. Latency on one H200: 31 ms for one question on the 0.8B. Apache-2.0, training code public.

**PlayJev (OmniJev), 2026.** https://github.com/OmniJev/PlayJev. Primary partial.
Qwen3.5-0.8B-Base reads one game frame and outputs one move, 43 ms on an H200. Training on 2.2M frames needs about 17 GB at batch 64, so it fits one consumer GPU. Apache-2.0, training code and data public.

**Small text recipes from the list.** Snippet only. Open Jev (https://github.com/intikhab49/open-jev-typed-decision-engine) is a 150M ModernBERT trainable "on a Colab T4 in ~30 minutes". bekko-system-one (https://github.com/hotchpotch/bekko-system-one) gives 17M to 400M models with ONNX inference. ms-swift (https://github.com/modelscope/ms-swift) has a `decision` task with proper-scoring-rule losses and temperature calibration.

## A3. Uses with robots

**JevVLA (Wang et al.), 2026.** https://arxiv.org/abs/2610.35010. Abstract only.
Reads observations, task context and an action. Outputs a scalar energy: its values rank discrete candidates and its action gradients correct continuous actions. The base VLA stays frozen; the adapter has about 80,000 parameters. Gains of 1.28 to 2.31 points on MetaWorld MT50, VIMA, LanguageTable, LIBERO Plus and CLIPort (simulation). Rate not stated; code to be released.

**ReSOAR (Stiefel et al.), 2026.** https://arxiv.org/abs/2612.02952. Abstract only.
A planner builds a task graph; "background reflexes driven by a fast decision model" halt, resume or redirect the robot in code. Robot: Unitree G1 humanoid with the Razmo sensor head (color, depth, thermal, audio). The abstract gives no rate and does not name the decision model's outputs.

**"Code Owns the Simulation, Jev Owns the Evaluation" (Yang et al.), 2026.** https://arxiv.org/abs/2610.01834. Abstract only.
Jev reads text options and returns a probability for each. It fails when the right option needs prediction of something not in the input. When code supplies a physics simulation, Jev "becomes an expert controller" in robot control. Robot platform and rate are not in the abstract.

**embodied-jev.** https://github.com/FBddcz/embodied-jev. Primary partial.
MuJoCo with a Franka Panda. A model (MiniCPM5-2B locally or a Jev-class API) picks the next action from candidates. Input is structured state by default, or raw RGB from enabled cameras. The README warns that candidate probabilities are not success rates. MIT licence.

**jev-drone.** https://github.com/RomanSlack/jev-drone. Primary partial.
Skydio X2 quadrotor in MuJoCo with only an onboard camera. Classical CV turns depth and segmentation into a symbolic scene at 15 Hz; Jev reads JSON, not pixels, at about 2.5 Hz, "advisory only". A 50 Hz reflex keeps the veto, and a 500 Hz controller flies. Reported: 80 calls in 65 s, 0.11 s median latency.

**system1-agents.** https://github.com/ThinkFlowLab/system1-agents. Snippet only.
Prebuilt agents with Jev, Laya or Cua-S1 for browser, computer use, robotics and games, with timings per scenario.

## A4. Calibration of a continuous output

**Gneiting and Raftery, "Strictly Proper Scoring Rules, Prediction, and Estimation", 2007.** JASA 102(477):359-378; tech report https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jrssb.pdf. Snippet only.
The canonical reference for proper scoring rules, including the CRPS and the log score. It also covers proper scores for quantile and interval forecasts; the pinball (quantile) loss is the proper score for one quantile. Sign conventions differ: the paper treats higher as better.

**Kuleshov, Fenner and Ermon, "Accurate Uncertainties for Deep Learning Using Calibrated Regression", 2018.** https://arxiv.org/abs/1807.00263. Abstract only.
A post-hoc procedure, "inspired by Platt scaling", that recalibrates any regression model's predictive CDF. It targets quantile calibration: a 90% interval contains the outcome 90% of the time. The metric is the calibration error between expected and observed CDF levels; the isotonic-regression detail is from prior knowledge, not re-read.

**Levi et al., "Evaluating and Calibrating Uncertainty Prediction in Regression Tasks", 2019.** https://arxiv.org/abs/1905.11659. Abstract only.
The paper shows that the Kuleshov definition fails to separate informative from uninformative uncertainty. It proposes a histogram method that bins examples by predicted uncertainty and compares predicted and observed error. The metric name ENCE and the variance-scaling recalibration come from prior knowledge, not the abstract part I read.

**Kendall and Gal, "What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?", 2017.** https://arxiv.org/abs/1703.04977. Abstract only.
The paper models "input-dependent aleatoric uncertainty" (heteroscedastic) together with epistemic uncertainty for vision regression and segmentation. The network outputs a mean and a variance and trains with the Gaussian negative log likelihood (loss form from prior knowledge).

**Lakshminarayanan et al., "Deep Ensembles", 2017.** https://arxiv.org/abs/1612.01474. Abstract only.
An ensemble of independently trained networks as a simple, parallel alternative to Bayesian networks. Each member trains with a proper scoring rule; the regression members output a Gaussian mean and variance (from prior knowledge). Metrics: NLL and RMSE.

**Amini et al., "Deep Evidential Regression", 2020.** https://arxiv.org/abs/1910.02600. Abstract only.
One deterministic network outputs the hyperparameters of an evidential prior over a Gaussian likelihood, which gives aleatoric and epistemic uncertainty in one pass. A regularizer reduces evidence on wrong predictions.

**Romano, Patterson and Candès, "Conformalized Quantile Regression", 2019.** https://arxiv.org/abs/1905.03222. Abstract only.
CQR combines quantile regression with conformal calibration and gives finite-sample marginal coverage, "fully adaptive to heteroscedasticity". Metrics: empirical coverage and mean interval length.

**Farebrother et al., "Stop Regressing", 2024.** https://arxiv.org/abs/2403.03950. Primary partial.
Compares two-hot, HL-Gauss and C51 targets with a cross-entropy loss. HL-Gauss puts on bin i the mass of N(target, σ²) inside the bin; the default is σ/ς = 0.75 for bin width ς. The scalar is the expectation over bin centres. Ablations use 21 to 201 bins. Reported gains include about 67% higher peak performance on robotic manipulation.

**Imani and White, "Improving Regression Performance with Distributional Losses", ICML 2018.** Snippet only (via the Stop Regressing citation).
The original histogram loss (HL) that HL-Gauss builds on.

**Hafner et al., DreamerV3, 2023.** https://arxiv.org/abs/2301.04104. Abstract only.
A widely used source of two-hot targets with a symlog transform for value and reward heads. The two-hot definition above comes from Stop Regressing; the symlog detail is from prior knowledge.

## A5. Selective prediction metrics

**Geifman and El-Yaniv, "Selective Classification for Deep Neural Networks", 2017.** https://arxiv.org/abs/1705.08500. Abstract only.
Builds a selective classifier from a trained network with a user-set target risk; it rejects inputs to "grant the desired risk (with high probability)". The trade-off is reported as risk against coverage.

**Geifman, Uziel and El-Yaniv, "Bias-Reduced Uncertainty Estimation for Deep Neural Classifiers", 2019.** https://arxiv.org/abs/1805.08206. Abstract only.
Shows that SGD training biases confidence estimates for high-confidence inputs. This paper is the usual source cited for AURC, the area under the risk-coverage curve (attribution from prior knowledge; not in the abstract part I read).

**"Confidence Is Not a Promise" (Brom and Weigang), 2026.** https://arxiv.org/abs/2610.36311. Abstract only.
Audits "act only above a confidence" for Laya and Jev 1.13. A threshold chosen by point estimate breaks the promised accuracy in 147 of 190 evaluations; Learn then Test keeps it in all. Confidence separates right from wrong with AUROC 0.80 to 0.96. Code and frozen answers are public.

**Reporting practice in the class.** PRDO (A2) reports AURC and risk at fixed coverage, with risk-controlled thresholds on a separate calibration split. TypeSafe docs (A1) give three-band gating (act, confirm, escalate). The list also has jev-benchmarks (https://github.com/AbdelStark/jev-benchmarks, snippet only), which measures selective risk.

## Not covered

- OmniJev with robot camera views and gripper direction output: I did not find it. The OmniJev organisation (OneJev, PlayJev, Flide) READMEs have no robot or gripper text.
- GUI-Decisions mask as a centre and 24 ray lengths: not verified; the model card refused the fetch.
- Full texts of the survey, Objev, VLX-Decide and MJev-Spatial: loss, data and compute details are open.
- No open recipe found that outputs a calibrated continuous value per object (for example a velocity with an interval). Jeveration trains depth with ℓ1 and no variance; MJev-Spatial bins scalars as choices.
- Not read: Koenker and Bassett (pinball loss), El-Yaniv and Wiener (2010), Laves et al. (σ scaling), Learn then Test (Angelopoulos et al.), Kuleshov 2022 distribution calibration.
- Licence checks for OpenJev-RLCD, GUI-Decisions and Objev.
