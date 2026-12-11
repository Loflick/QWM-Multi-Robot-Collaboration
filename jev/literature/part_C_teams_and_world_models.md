# Literature review, part C: stale information, multi-agent world models, calibrated uncertainty

Updated on 2026-12-11 from the full reads in `full/`. Each entry states how it was read.

Read marks: "Read in full", "Read in part", and "Not read in full", each with the date and what was read.
All result numbers are self-reported by the authors unless the entry says otherwise. Date of the first
search: 2026-12-10.

## C1. Communication delay in multi-agent RL and multi-robot control

**Delay-Aware MARL (Chen, Xu, Liu, Li, Zhao), 2020.** https://arxiv.org/abs/2005.05441. Read in full,
2026-12-11.
The paper defines a Delay-Aware Markov Game that adds to the state the buffer of actions that each agent
chose but did not yet execute. It models action delay only and states that observation delay is the
same problem; the traffic test counts communication delay in one total delay. DAMA-DDPG trains with
centralized critics and decentralized actors on three MPE tasks and a four-car intersection on
highway-env, against DDPG, MA-DDPG, and DA-DDPG. Delays: 0 to 10 steps and 0.2 to 0.6 s in MPE, 0.4 s
and 0.8 s in traffic; at 0.8 s the delay-unaware MA-DDPG has less than 40% success. It has no
confidence and no world model. Code: https://github.com/baimingc/delay-aware-MARL (licence not stated).
Claim: none; it has no perception model, no confidence, and no forward model of stale messages.

**Delay-aware MARL for cooperative adaptive cruise control (Liu, Wang, Hang, Sun), 2024.**
https://arxiv.org/abs/2404.15696. Read in full, 2026-12-11.
The paper extends the Delay-Aware Markov Game to a Multi-Agent Delay-Aware MDP for vehicle platoons and
folds observation delay into action delay. Each car has an attention policy and a centralized critic.
A velocity action filter computes a safe acceleration from an analytic velocity model and keeps the
action with the higher reward. Tests: Catchup and Slowdown with 5, 8, and 10 cars, at one delay of 0.5 s
with a 0.1 s step (5 steps); baselines MADDPG, ConseNet, NeurComm. The paper has no confidence and no
code link.
Claim: none; it does not move stale data forward with a model.

**DACOM (Yuan, Chung, Yuan, Fu), AAAI 2023.** https://arxiv.org/abs/2212.01619. Read in part, 2026-12-11:
all of the main text; the appendix that the text cites is not in the arXiv PDF.
Each agent has an encoder, a TimeNet that sets how long the agent waits for messages, an attention
aggregator, and an actor; a central critic gives delay-aware values. A wireless model gives the delay,
with a mean of 10% to 90% of one step interval. The 10% to 90% is a mean, not a bound: a buffer keeps
the latest messages, and an agent can use them in a later step. Tests: particle games, traffic control,
StarCraft II. Above a 70% mean delay, DACOM is close to MADDPG without communication, and the authors
report that high-latency communication can be worse than no communication. No confidence; no code link.
Claim: none; it sets how long to wait and does not move old messages forward.

**CoDe (Song and others), AAAI 2025.** https://arxiv.org/abs/2501.05207. Read in part, 2026-12-11: all of
the main text; the appendix that the text cites is not in the arXiv PDF.
Each agent samples a Gaussian intent from its history, and a decoder predicts its own next actions
from the intent. The receiver weights messages by attention between intents times a decay to the power
of the message age, on a QMIX backbone. Training uses zero delay. Tests use fixed delays of 3 and 5
steps and Gaussian delays N(3,2) and N(5,2), in units of the decision interval. The paper names SMAC,
GRF, and Hallway; the delayed tests run in SMAC only. The Gaussian intent is not a confidence, and the
full text has no code link.
Claim: low for (c); it sends a forecast of intent so that a late message stays useful, but it has no
velocity, no confidence, and no world model.

**CDCMA (Gao, Liang, Hao, Ke), 2026.** https://arxiv.org/abs/2604.03785. Read in full, 2026-12-11: main
text and Appendix B, D.3, D.4, E.1 to E.7; the proofs by their statements only.
The method requests a message only when a predicted Communication Gain and Delay Cost (CGDC) is
positive. On the sender side, OTG predicts teammate actions and a one-step observation residual and
rolls it out H steps; the receiver weights messages by attention times the CGDC score. The delay is an
integer from 1 to 5 steps for each agent pair and send step, from a truncated discrete normal with mean
1, 2, 3, or 4; the agents do not observe the delay or the message age. Tests: Cooperative Navigation and
Predator Prey without teammate vision (MPE), SMAC 1o_2r_vs_4r, 1o_10b_vs_1r, and MMM2, against CoDe,
DACOM without TimeNet, TGCNet, T2MAC, SMS, G2ANet, ATOC. The horizon is best at H = d_max = 5, and CGDC
is a learned utility score, not a probability. The paper cites RDC (Fu and others, NeurIPS 2025); no
code link.
Claim: low for (c); it moves information forward with a learned model, but on the sender side, with no
velocity, uncertainty, planner, or images.

**Decoupled Delay Compensation (Mednikov, Gal), 2026.** https://arxiv.org/abs/2605.26286. Read in full,
2026-12-11.
An execution-time layer keeps a state estimate and a covariance for each teammate and plugs into a
pre-trained policy without retraining. A GRU residual transition model, trained on delay-free rollouts,
is the predict step of a Kalman filter; a timestamped packet updates the filter at its time, and the
layer rolls forward to the current step. Tests: MPE Spread and Tag, VMAS Buzz-wire and Balance,
MaMuJoCo Reacher and Walker2d, with delays of 0 to 12 steps, packet loss, and 0%, 10%, 20% observation
noise. Baselines: no compensation, Naive Kalman (damped first-order kinematic), a standalone GRU, and
RDC in MPE; in MPE Spread the layer is below RDC above about 5 steps (reader's reading of Fig. 6). The
policy sees only the estimate; the covariance is not calibrated or tested. Code is not stated.
Claim: high for (c); it moves stale teammate state forward with a learned model and a covariance
against a Kalman baseline, but it lacks images, a calibration test, a planner, and causal controls.

**Herald (Hu and others), 2026.** https://arxiv.org/abs/2611.41454. Read in full, 2026-12-11.
A receiver-side module retrofits a frozen communicative MARL team with no parameter change. A Mamba-3
tracker keeps a team state, a predictor rebuilds lost messages, and a verifier filters manipulated
messages. The base team is the world-model MARL system of Egorov and Shpilman (MAMBA, DreamerV2 RSSM);
a message is a latent state and an action. The predictor outputs a confidence c in (0, 1], trained to
match exp(-reconstruction loss), and log(max(c, eps)) biases the attention of the frozen team; there is
no calibration test. Tests on SMAC use packet loss, not delay: 90% by default, up to 97.5%, and bursty
Gilbert-Elliott loss; on corridor at 90% loss, Herald has 52.5 against 57.9 ideal and 16.5 for a
zero-order hold (Table 1). No code link.
Claim: high for (c); a team with a learned world model fills lost messages with a learned model and a
confidence, but it has no velocity, no message age, and no causal control of calibration.

**Safe distributed control with delays (Ballotta, Talak), 2024, IEEE T-VT 2025.**
https://arxiv.org/abs/2402.09382. Read in full, 2026-12-11.
The paper defines a distributed control barrier function and learns it and a corrective controller with
a graph neural network. Each robot sends its state, its last action, and a time stamp; an LSTM
predictor maps the received history and its age of information to the current relative state. The
delay in steps is Poisson with a rate of c_del times the neighbor count, and messages older than 5 or
10 steps are dropped. The baseline is a learned controller that ignores delay; with the predictor, the
safety rate is about 0.93 to 0.99 against 0.38 to 0.60 without it (single integrator, read from Fig.
6a). There is no uncertainty; Section VII names prediction uncertainty as future work. Code:
https://github.com/lucaballotta/macbf-gnn (no licence file).
Claim: low for (c); it moves stale teammate states forward with a learned model and the age of
information, but with no confidence, camera, or world model.

**SyncNet (Lei, Ren, Hu, Zhang, Chen), ECCV 2022.** https://arxiv.org/abs/2207.08560. Read in full,
2026-12-11.
From the 3 latest received feature maps of a teammate, a dual-branch pyramid ConvLSTM estimates the
current LiDAR feature map and the collaboration attention map. A time modulation step computes a
per-cell confidence matrix from the estimate, the stale feature, and the latency, and blends the two;
the matrix has no supervision and no calibration test. Dataset: V2X-Sim (5 Hz), with a latency of 1 to
10 frames; a late-fusion Kalman filter is a baseline. The authors aim at detection, not at a correct
state estimate. Code: https://github.com/MediaBrain-SJTU/SyncNet (MIT); the old link hhjj233/SyncNet
does not exist.
Claim: low for (b) and (c); the confidence is per cell and not on velocity, and the use is detection
only.

**V2X-ViT (Xu and others), ECCV 2022.** https://arxiv.org/abs/2203.10638. Read in full, 2026-12-11.
A transformer fuses LiDAR features of vehicles and infrastructure and handles asynchronous sharing,
pose error, and agent heterogeneity. A spatial warp corrects the ego motion, and a delay-aware
positional encoding conditions the features on the time delay; no object moves by its own motion.
Dataset: V2XSet, simulated in CARLA with OpenCDA; the delay is 100 ms in the Noisy setting and 0 to 400
ms in a sweep. At 400 ms delay the encoding raises AP@0.7 from 0.458 to 0.478 (Table 3), and AP@0.7
falls from 0.693 for objects below 20 km/h to 0.488 above 40 km/h. Code:
https://github.com/DerrickXuNu/v2x-vit (MIT, with weights).
Claim: none; it estimates no velocity and no uncertainty.

**FFNet (Yu and others), NeurIPS 2023.** https://arxiv.org/abs/2303.10552. Read in full, 2026-12-11.
The NeurIPS 2023 paper is https://arxiv.org/abs/2311.01682; 2303.10552 is an earlier preprint with
another title. The infrastructure sends a feature flow: its BEV feature map and a learned first-order
time derivative from two point clouds. The vehicle predicts the feature at its own time by linear
extrapolation, F(t_v) = F(t_i) + (t_v - t_i) F'. The derivative trains self-supervised with a cosine
loss and is a point estimate. Dataset: DAIR-V2X with latency simulated as k x 100 ms; at 200 ms FFNet
has 63.20 BEV mAP@0.5 against 57.93 without prediction. Code: https://github.com/haibao-yu/FFNet-VIC3D
(weights linked; no licence file).
Claim: low for (a) and (c); it learns a dense feature velocity from LiDAR with no confidence, for
detection only.

**CoBEVFlow (Wei and others), NeurIPS 2023.** https://arxiv.org/abs/2309.16940. Read in full, 2026-12-11.
Each agent sends sparse BEV features and its detected boxes; the receiver builds tracklets, and an
attention model predicts the position and yaw of each box at the ego time. The box motions give a BEV
flow (a motion vector for each grid cell, from its box) that moves the received features to the current
time, with irregular, continuous time stamps. Datasets: IRV2V (new, synthetic; 100 ms ideal interval,
shift U(-50, 50) ms, jitter U(-10, 10) ms; benchmarks with an expected interval of 0 to 500 ms),
DAIR-V2X, and V2XSet. Baselines: single agent, Late Fusion, V2VNet, V2X-ViT, DiscoNet, Where2comm,
Where2comm+SyncNet; moving features beats moving boxes (Table 2). The flow is a point estimate trained
with MSE, with no confidence output. Code: https://github.com/MediaBrain-SJTU/CoBEVFlow (MIT); IRV2V is
"Coming Soon!".
Claim: low for (a) and (c); it moves each object by its own motion, but with no confidence and no
planner, for detection only.

## C2. World models in multi-agent RL and decentralized planning

**MAMBA (Egorov, Shpilman), AAMAS 2022.** https://arxiv.org/abs/2205.15023. Read in full, 2026-12-11.
Each agent has a DreamerV2 world model, and a Transformer communication block feeds the previous
stochastic states and actions of all agents into the GRU of each agent. Training is centralized and
uses PPO on imagined rollouts of 15 steps. During execution each agent keeps its own world model
through messages: the previous stochastic state (160 bits) and the previous action. Messages are
assumed fresh: the full text does not treat delay, and there is no planner at test time and no
confidence. Tests: SMAC and Flatland. Code: https://github.com/jbr-ai-labs/mamba (MIT).
Claim: low for (c); world models stay in sync through one-step messages, but with no delay, planner,
or confidence.

**MAZero (Liu and others), ICLR 2024.** https://arxiv.org/abs/2405.11778. Read in full, 2026-12-11.
MuZero for cooperative tasks: shared representation, individual dynamics, and policy networks, with an
attention block that mixes the latent states and actions of all agents and a global reward and value.
It searches with sampled MCTS over the joint action, so the planning is centralized; the policy network
allows distributed execution with shared parameters. Without MCTS, agents keep 90.1% of the win rate on
average (Table 8). Tests: SMAC, plus one Google Research Football scenario and single-agent LunarLander
and Walker2D. The model is deterministic, with no confidence and no delay treatment. Code:
https://github.com/liuqh16/MAZero (GPL-3.0).
Claim: low for (c); it plans with a learned model at test time, but centrally, with no delay and no
confidence.

**MARIE (Zhang and others), TMLR 2025.** https://arxiv.org/abs/2406.15836. Read in full, 2026-12-11.
The venue is TMLR (04/2025), not ICLR 2025. A Transformer world model gives decentralized dynamics for
each agent, and a Perceiver aggregates the tokens and actions of all agents. Policies train only in
imagination; at execution the world model is not used, and there are no messages and no planner. Tests:
SMAC in a low-data regime, SMACv2, and MAMujoco. No delay treatment and no confidence. Code:
https://github.com/breez3young/MARIE (MIT).
Claim: none; the world model serves training only.

**CoDreamer (Toledo, Prorok), RLC 2024 workshop.** https://arxiv.org/abs/2406.13600. Read in full,
2026-12-11.
CoDreamer extends DreamerV3 to multiple agents with GATv2 GNN communication at two levels: inside the
world models and inside the policies. Agents within a range exchange messages at each execution step,
so execution is decentralized. The baseline IDreamer gives each agent a world model with no
communication, with parameters shared across agents. Tests: Sequential Estimate Game, VMAS, and Melting
Pot (pixels). The paper has no delay treatment, no confidence, and no planner. No code is stated, and
no official repository was found.
Claim: low for (c); decentralized world models exchange messages on images, but with no delay, forward
motion of old data, planner, or confidence.

**DIMA (Zhang and others), NeurIPS 2025.** https://arxiv.org/abs/2505.20922. Read in full, 2026-12-11.
A centralized diffusion world model predicts the next global state, and each denoising step adds the
action of one agent, so agents enter in sequence. Actors use local observations at execution; the model
serves training only, with MAPPO in imagination. Tests: MAMuJoCo and Bi-DexHands. No delay treatment
and no confidence output. Code: https://github.com/breez3young/DIMA (no licence file).
Claim: none; the model is centralized and serves training only.

**CLWPO (Yang, Shi and others), AAAI 2025, "Acting Beyond Learning".**
https://ojs.aaai.org/index.php/AAAI/article/view/35502. Not read in full: the AAAI page answers with a
bot check and no open copy was found; the abstract was read through index pages.
A latent world model trained with a contrastive variational bound, for visual (image) multi-agent
cooperation. Planning uses an adaptive rollout length for each agent and a queue of teammate models.
Tests: PettingZoo. Delay treatment, confidence, and code are unknown because the full text was not read.
Claim: unknown; the "queue of teammate models" may hold old teammate models, so the full text is needed.

**SeqWM (Zhao and others), 2025, ICLR 2026.** https://arxiv.org/abs/2509.13095. Read in full, 2026-12-11.
Each agent has an independent autoregressive latent world model and an MPPI planner (horizon 3) at each
step. Each agent plans on the predicted latents and planned actions of its predecessors ("explicit
intention sharing"). Training uses random order and random skips of communication. When a message
fails, a communication cache gives the predecessor's earlier prediction for the current step, so a
stale message is replaced by a forward prediction; the paper gives no result against message age. The
planner uses point predictions, with no confidence. Tests: Bi-DexHands, Multi-Quad, and two physical
Unitree Go2-W with motion capture; inputs are state vectors. Code:
https://github.com/zhaozijie2022/seqwm (no licence file).
Claim: high for (c); a robot team with a learned world model and a test-time planner moves a failed
message forward, but it lacks images, a confidence, a calibration test, and age-dependent trust.

**CALL, communicative world models for driving, 2025.** https://arxiv.org/abs/2506.08149. Read in full,
2026-12-11: main text and appendices A, D to I; the proofs in B and C not in full.
Each vehicle learns a DreamerV3 world model on a 128 x 128 BEV semantic image built from CARLA
privileged data, not from a camera. Agents share the latent state, the recurrent state, and a waypoint
intention. The communication rule widens the range by 5 m when the agent's own K-step prediction error
exceeds a threshold; it does not select content by its effect on prediction. The exchange is
synchronous, so delay is not treated, and the error rule is not a calibrated uncertainty. Tests: CARLA
Town04 with simulated cars. Code "will be open sourced"; no link was found.
Claim: low for (c); agents share world-model latents and intentions, but no message is stale and there
is no confidence.

**Disentangled multi-agent world model for decentralized control (DMAWM; Xue, Jiang, Zhang, Guo, Yuan,
Zhang, Yu), ICML 2026.** https://icml.cc/virtual/2026/poster/61713 (paper:
https://openreview.net/forum?id=nYyfpPubnW). Not read in full: OpenReview refused the fetch and no open
copy was found; the abstract, the poster, and the code README were read.
Agent modules form a factorized latent from local information, and a shared environment module
predicts joint latents in imagination during training only (DreamerV3 base). At execution each agent
acts on its own latent with no communication, so delay does not apply. Tests: SMAC, SMACv2, and Melting
Pot (vision-based). No confidence was seen. Code: https://github.com/DiXue98/DMAWM (MIT).
Claim: low for (c); it models teammates in imagination without messages, with no planner and no robots.

**DWM-RO (Liu and others), 2025.** https://arxiv.org/abs/2511.05972. Read in full, 2026-12-11 (v3, June
2026).
Each agent has an RSSM world model and learns in imagination. A learned stochastic gate, with total
interference and world-model reconstruction error as inputs, decides each slot whether to offload the
latent to an edge server; it is not a threshold on reconstruction error. The paper calls these inputs
"uncertainty indicators" but does not calibrate or test them. Domain: satellite-terrestrial wireless
networks, not robots. There is no teammate model and no delay model: the round trip of 0.2 ms fits in a
1 ms slot. Code is not stated.
Claim: none; no robots, no stale messages, no planner, and no calibrated uncertainty.

**SEER (Hao and others), NeurIPS 2026.** https://arxiv.org/abs/2611.30310. Read in full, 2026-12-11.
Robots pool timestamped egocentric RGB observations into a shared memory and retrieve context by a
temporal and visual similarity, so old views get a lower weight by a fixed decay of their age. A V-JEPA
style latent world model predicts one next latent for each of FORWARD, LEFT, and RIGHT, as hints to a
navigation policy for each robot. Old views are not moved forward in time; there is no delay model, no
confidence, and no planner. In the real test on an AgileX LiMO Pro and a Unitree Go2, one server runs
all computation. No code link.
Claim: low for (c); it trusts an old teammate view less by its age, with no calibrated confidence and
no forward motion.

## C3. Classical estimation under delay (classical baselines)

**Interacting multiple model (Blom, Bar-Shalom), IEEE TAC 33(8):780-783, 1988.**
https://doi.org/10.1109/9.1299. Not read in full: the paper is paywalled with no open copy; the abstract
and the algorithm in two open later sources (Genovese 2001; Zhang, Bar-Shalom, Watson 2011) were read.
The canonical IMM filter for linear systems with Markovian switching coefficients ("motion models" is
our wording), at a relatively low computational load. Several Kalman filters run in parallel, one per
mode; each cycle mixes the estimates, updates each filter and the mode probabilities, and combines the
outputs. The IMM outputs a covariance and mode probabilities; a NEES test in Zhang, Bar-Shalom, Watson
2011 finds it not fully consistent during mode transitions.
Claim: none; it is a classical single tracker with no team and no stale messages.

**Out-of-sequence measurement, one-step lag (Bar-Shalom), IEEE TAES 38(3):769-777, 2002.** "Update with
out-of-sequence measurements in tracking: exact solution." https://doi.org/10.1109/TAES.2002.1039398. Not
read in full: the paper is paywalled with no open copy; the abstract, a later open paper by the same
author (Zhang, Bar-Shalom, Watson, JAIF 2011), and the MathWorks page were read.
Exact Kalman update for a measurement that arrives within the last sampling interval. The last page is
777 in OpenAlex and 778 in JAIF. A 2004 follow-up by Bar-Shalom, Chen, Mallick in IEEE TAES 40(1):27-37
gives a one-step solution for multistep lag, within 1% of the optimum. The MathWorks page
(https://it.mathworks.com/help/fusion/ug/introduciton-to-out-of-sequence-measurement-handling.html)
does not cite the 2002 paper; it cites the 2004 paper and an IMM version of 2005. The sources read test
only a 1-step lag. It is the right baseline only if a teammate sends raw measurements.
Claim: low for (c); it is the exact classical treatment of a late measurement, for one centralized
tracker.

**Covariance intersection (Julier, Uhlmann), ACC 1997, pp. 2369-2373.**
https://doi.org/10.1109/acc.1997.609105. Not read in full: the paper is paywalled with no open copy; the
abstract and a later open paper by Julier (UCL Discovery eprint 15814) were read.
Fuses two estimates with unknown cross-correlation and stays consistent for any correlation. It targets
decentralized estimation where a standard Kalman filter is inconsistent. In the later Julier paper, the
mean covariance of CI "can be 60% greater" than that of the optimal solution, and NEES tests check
consistency. It does not move an estimate forward in time.
Claim: low for (c); it fuses a teammate estimate by its uncertainty without double counting, with no
forward motion and no planner.

**RoboCup shared ball estimation.** Read in part, 2026-12-11: four of the five sources in full; Karol and
Williams not readable (academia.edu returns HTTP 403, Springer needs a login).
- Kuijpers, Neves, van de Molengraft, RoboCup Symposium 2016,
  https://www.ais.uni-bonn.de/robocup.de/2016/papers/RoboCup_Symposium_2016_Kuijpers.pdf: names
  communication delay as one of three main challenges in sharing ball observations. A buffer stores
  data by time step; the team triangulates at the last common time, filters with a Kalman filter, and
  predicts to the current time with a ball model.
- Karol, Williams, "Distributed Sensor Fusion for Object Tracking", RoboCup 2005, LNCS 4020, pp. 504-511,
  https://www.academia.edu/11999380/Distributed_Sensor_Fusion_for_Object_Tracking: an extended Kalman
  filter fuses ball observations from several robots (snippet only; not checked).
- Niemczyk and others (Kassel), https://cse.buffalo.edu/faculty/kdantu/rsn14/papers/neimcyzk.pdf:
  separates a local and a shared world model; delay slows consensus. Ball hypotheses fuse by
  Dempster-Shafer theory with an age discount, and are not moved forward.
- B-Human 2026, https://arxiv.org/abs/2610.14733: several ball hypotheses (stationary, rolling), each
  with its own Kalman filter; the most probable one is used, and a friction model predicts the path.
- Suriani and others, 2025, https://arxiv.org/abs/2509.08859: one model for each teammate, with Kalman
  prediction forward when no update arrives, and a confidence-weighted average of local and global
  positions.

No source tests calibration (no NEES, no NIS), and no source uses a learned world model or a learned
velocity estimate. Code: B-Human at https://github.com/bhuman/MachineLearning (licence not stated).
Claim: low for (c); this is the classical form of (c): Kalman forward prediction and trust by
confidence, with no learned world model and no calibration test.

## C4. Uncertainty to weight stale information; calibration and decisions

**Decision calibration (Zhao, Kim, Sahoo, Ma, Ermon), NeurIPS 2021.** https://arxiv.org/abs/2107.05719.
Read in full, 2026-12-11: main text, Appendix A and B, and the start of Appendix C.
A predictor is decision calibrated if a given set of decision makers cannot distinguish the predicted
and true distributions. Full distribution calibration needs too much data in the multi-class case;
decision calibration for decision makers with a bounded number of actions is feasible, and a
recalibration algorithm achieves it. Tests: skin lesion (HAM10000) and ImageNet classification. The
recalibration clearly lowers the loss gap but improves the decision loss only slightly, and the paper
does not isolate calibration from the accuracy gain. The arXiv PDF states no venue. Code: the `torchuq`
package, https://github.com/ShengjiaZhao/torchuq (licence not stated).
Claim: low for (b); it gives a decision-tied calibration notion for classification only, not for
velocity.

**Calibrated model-based deep RL (Malik, Kuleshov, Song, Nemer, Seymour, Ermon), ICML 2019.**
https://arxiv.org/abs/1906.08312. Read in full, 2026-12-11: main text, Appendix A, and the start of
Appendix B.
The paper recalibrates the quantiles of a dynamics model on a held-out set (after Kuleshov and others
2018) and adds this to any model-based agent. Tests: contextual bandits, inventory planning with MPC,
and MuJoCo with the PE-DS ensemble. It reports better planning, sample efficiency, and exploration; the
"50% fewer samples" on HalfCheetah is in the abstract only, and the body shows a figure with "around
180k timesteps". The control removes the recalibrator, but the calibrated model is also more accurate,
so the authors call calibration "correlated" with the gain. The paper states that calibration alone is
not sufficient for a good model. Code: https://github.com/ermongroup/CalibratedModelBasedRL (licence not
stated).
Claim: low for (c); it is a single-agent precedent of "calibration improves planning", with no team, no
messages, and no images.

**ADMAC (Yu, Qiu, Yao, Shen, Zhang, Wang), AAAI 2024.**
https://ojs.aaai.org/index.php/AAAI/article/view/29708. Read in full, 2026-12-11, from the authors' arXiv
copy https://arxiv.org/abs/2312.11545 (the AAAI page answers with a bot check).
"Robust Communicative Multi-Agent Reinforcement Learning with Active Defense." A reliability estimator
gives each received message a weight in [0, 1] that scales its term in the action logits. The weight is
a classifier probability of "reliable", tested by recall and precision only, not by calibration. The
threat model is adversarial messages and Gaussian noise, not delay; age plays no role. Code is not
stated.
Claim: low for (c); it weights each teammate message by a learned score, but for corrupted, not stale,
messages, with no world model.

**Temporal message control (Zhang, Lin, Zhang), NeurIPS 2020.** https://arxiv.org/abs/2010.14391. Read in
full, 2026-12-11: main text; the supplement is not in the arXiv PDF.
The receiver keeps the latest message of each teammate in a buffer and uses it unchanged until it is
w_s steps old (6 on SMAC, 4 on Predator-Prey and Cooperative Navigation), then drops it. The paper
reports that buffered (stale) messages in Q-value computation can give wrong actions, and trains agents
to be robust to small temporal variation with a Q-margin regularizer. Staleness comes from packet loss
and skipped sends; no latency is modelled, and there is no uncertainty on a message. Code:
https://github.com/saizhang0218/TMC (licence not stated).
Claim: low for (c); it is a zero-order hold with an age cut-off, with no forward motion, world model,
or confidence.

**RoboCup SPL uncertainty gate (Work, Chown, Hermans, Butterfield), AAMAS 2008.**
https://www.ias.tu-darmstadt.de/uploads/Team/TuckerHermans/work-aamas2008.pdf. Read in full, 2026-12-11.
"Robust Team-Play in Highly Uncertain Environments", a short paper in the AAMAS 2008 proceedings, pp.
1199-1202, not a workshop paper. Each packet carries the EKF ball uncertainty of the sender. A robot
uses teammate ball data only if it has not seen the ball within three frames and the teammate "is
confident"; the paper does not compare the two uncertainties. A used teammate estimate is fed in "as if
it were locally generated", with no forward prediction, though packet delays reach seconds. The
statement on multi-model motion trackers is not in this paper; it cites other teams with two
particle-filter ball models.
Claim: low for (c); it gates teammate data by teammate uncertainty, but it does not move the estimate
forward, and the uncertainty is not calibrated.

**Uncertainty in related C1, C2, C6 entries.** CoBEVFlow has no confidence output; the only score is
the class confidence of each box (C1). DWM-RO samples coordination from a learned gate whose inputs are
total interference and world-model reconstruction error; the gate is not a threshold (C2). AHEAD stops
the
rollout when the sample variance of its latent prediction crosses a threshold; the only calibration
evidence is a correlation r = 0.78 with realized error (C6). CDCMA weights delayed messages by a learned
gain-cost score,
not a calibrated probability (C1). Herald weights rebuilt messages by a learned confidence with no
calibration test (C1). The works of C4 give three more gate forms: an age cut-off (Temporal message
control), a learned reliability weight (ADMAC), and a recency plus teammate-uncertainty gate (Work and
others 2008).

## C5. Benchmarks

**VMAS (Bettini and others), 2022.** https://arxiv.org/abs/2207.03530. Read in full, 2026-12-11: the
paper, the README, and the licence file.
A vectorized 2D physics simulator in PyTorch with 12 multi-robot scenarios, including Transport, and
agents of different shapes, masses, and dynamic models. It supports communication actions and sensors
such as LIDAR. Observations are vectors; `env.render(mode="rgb_array")` returns an image of one
environment, which is a render, not an observation of an agent. The paper and the README have no delay
parameter; a delay of 1 to 8 steps needs a message buffer in the scenario (reader's inference). On an
RTX 2080 Ti, 30,000 parallel environments run 100 steps in under 10 s. Code:
https://github.com/proroklab/VectorizedMultiAgentSimulator (GPL-3.0).
Claim: none for (a) and (b); it has no stale messages, but Transport is a candidate base task.

**BenchMARL, 2023, JMLR 2024.** https://github.com/facebookresearch/BenchMARL. Read in full, 2026-12-11:
the README and the paper https://arxiv.org/abs/2312.01472.
A MARL training library on TorchRL that integrates VMAS, SMACv2, MPE, SISL, MeltingPot, and MAgent2,
with 9 algorithms and MLP, GRU, LSTM, GNN, CNN, and Deep Sets models. No delay option was found in the
README or the paper; a TorchRL transform could delay the message part of an observation (reader's
inference). Licence: MIT.
Claim: none; it is a training harness with no planner and no world model.

**JaxRobotarium, CoRL 2025.** https://arxiv.org/abs/2505.06771. Read in full, 2026-12-11.
A Jax multi-robot benchmark with 8 coordination scenarios, linked to the Robotarium hardware testbed.
The robots are the same GRITSBot hardware, so heterogeneity is "artificially injected". Observations
are state vectors with no images or LiDAR scans, and no delay setting was found. "Material Transport"
moves material between zones; there is no payload push. Code:
https://github.com/GT-STAR-Lab/JaxRobotarium
(MIT).
Claim: none; no delay, no images, and no world model.

**CH-MARL, 2022.** https://arxiv.org/abs/2208.13626. Read in full, 2026-12-11.
Two robots of different form, a simulated humanoid and a drone, work in a multi-room VirtualHome home
with vision and language input and simple message passing. It has image observations (RGB frames) or
scene graphs; visual input is much harder than scene graphs. The task is pick and place by the humanoid
alone, not cooperative transport. A message is a binary room vector, with no delay. No code link was
found.
Claim: none; it has no delay and no motion of objects.

**HA-DiPO, 2026.** https://arxiv.org/abs/2610.33584. Read in full, 2026-12-11.
A method paper, not a benchmark: hierarchical MARL for cooperative transport of an unfixed rod by a
Unitree B2 quadruped and a B2W wheeled-legged robot, trained in Isaac Lab and transferred to MuJoCo. The
robots send no messages; each actor uses only its own robot and payload state. On hardware, a
constant-velocity Kalman filter on LiDAR gives the rod state, and its covariance is not passed to the
policy or tested. The Isaac Lab task is not public. Code: https://github.com/ha-dipo/ha-dipo-sim2sim
(MuJoCo inference and weights only; no project-wide licence).
Claim: none; there are no messages, so there are no stale messages.

**Delay settings in learning papers.** CDCMA draws an integer delay of 1 to 5 steps per pair and send
step from a truncated normal on MPE and SMAC (C1). Delay-Aware MARL adds action delays of 0 to 10 steps
to MPE and of 0.4 s and 0.8 s to a traffic task (code public). DACOM uses a mean delay of 10% to 90% of
one step on particle games, traffic, and StarCraft II; the mean is not a bound. Decoupled Delay
Compensation uses 0 to 12 steps on MPE, VMAS, and MaMuJoCo (C1).

**Collaborative perception datasets with latency.** V2X-Sim, V2XSet (CARLA with OpenCDA), IRV2V
(synthetic, irregular asynchrony), and DAIR-V2X (real). V2X-Sim has no latency setting on its pages;
SyncNet adds the latency (C1). V2XSet sets the delay in post-processing, and the DAIR-V2X README does not
define its "VIC-Async-2" setting. IRV2V is not released ("Coming Soon!"). These carry camera or LiDAR
data (C1 entries); they are perception datasets, not control environments.

## C6. World models with velocity or object state from perception

**AHEAD (Syed, Jakobsson, Hao, Ichnowski), CoRL 2026.** https://arxiv.org/abs/2606.02486. Read in full,
2026-12-11.
A wrapper with 4.9M trained parameters in all (the flow dynamics part has 1.1M) predicts future patch
tokens of a frozen OpenVLA. Input: patch tokens plus per-token velocity and acceleration from RAFT
optical flow in the image plane. Velocity is explicit, but per patch, not per object. The rollout stops
when the sample variance over 5 flow-matching samples crosses the 90th percentile of the training set,
or at 10 steps; the only calibration evidence is a correlation r = 0.78 with realized error, and the
only control is one fixed horizon. Self-reported: 79-97% success in simulation against 31-58% for the
six learned baselines, but a classical Track-and-Intercept baseline reaches 82.0 to 91.2% on
constant-velocity scenes; latency is 158 ms per action step on an H100. No code link.
Claim: low for (a) and (c); it moves its own stale observation forward with a velocity on one robot,
with no messages and no calibrated confidence.

**C-JEPA (Nam, Le Lidec, Maes, LeCun, Balestriero), ICML 2026.** https://arxiv.org/abs/2602.11389. Read
in full, 2026-12-11: main text and Appendix C, D, E, G, L; the proofs not in full.
Masks the trajectories of object-level latents in training and infers each masked object state from
context. A slot is a 128-D VideoSAUR or SAVi vector. Velocity is not explicit; the model relies on a
history window because "velocity cannot be inferred from a single observation". Planning on Push-T uses
CEM MPC in slot space; the predictor is deterministic, with no confidence. Code:
https://github.com/galilai-group/cjepa (checkpoints on HuggingFace; no licence file).
Claim: none; it has no velocity output, no confidence, and one agent.

**SOLD (Mosbach, Ewertz, Villar-Corrales, Behnke), 2024, ICML 2025.** https://arxiv.org/abs/2410.08822.
Read in full, 2026-12-11: main text and Appendix A, D, E, F.
Model-based RL with slot-attention object-centric dynamics learned from pixels; slots are 128-D SAVi
vectors, with no explicit velocity. A Dreamer-style actor-critic trains on imagined rollouts of 15
steps. Baselines: DreamerV3, TD-MPC2, and a non-object-centric variant. The authors state that the
model is deterministic. Videos: slot-latent-dynamics.github.io. Code:
https://github.com/maltemosbach/sold (checkpoints; no licence file).
Claim: none; one simulated arm, no messages, and no uncertainty.

**Slot-MPC (Spieler, Villar-Corrales, Behnke), 2026.** https://arxiv.org/abs/2605.14937. Read in full,
2026-12-11.
SAVi gives 4 slots of 128-D from 64 x 64 images, and an action-conditioned slot dynamics model allows
gradient-based MPC toward the slots of a goal image. Slots hold no explicit velocity. Baselines: DINO-WM
(CEM), Dreamer-v3, and GC-BC; non-object-centric representations and MPPI are ablations. Planning takes
about 0.4 s per step on an RTX A6000; there is no confidence. The project page https://slot-mpc.github.io
states that the code is "coming soon".
Claim: none; one simulated arm, no messages, and no uncertainty.

**Dyn-O (Wang, Wang, Zhao, Stone, Bian), 2025.** https://arxiv.org/abs/2507.03298. Read in full,
2026-12-11.
Object-centric world model from pixels that splits each object feature into static (dynamics-agnostic)
and dynamic (dynamics-aware) parts. Tests: 7 Procgen games. Baselines: DreamerV3 and a version without
object-centric slots. A probe of the dynamic part covers position, not velocity. There is no planner
and no policy, only rollout quality, and no confidence. Code is not stated.
Claim: none; it has no team and no control evaluation.

**Cross-references.** FFNet sends a feature and its first time derivative and extrapolates linearly
(C1). CoBEVFlow predicts the position and yaw of each box at the ego time, and the features inside each
box move with it (C1). Neither has a confidence term. SyncNet blends an estimated and a stale feature
with an uncalibrated per-cell confidence (C1).

## C7. Works added by the second pass (2026-12-11)

**Rainbow Delay Compensation, RDC (Fu and others), NeurIPS 2025.** https://arxiv.org/abs/2505.03586. Read
in full, 2026-12-11: main text and App. B, C, E; the plots of App. D skipped.
RDC (NeurIPS 2025) trains a Transformer or GRU compensator that rebuilds the delay-free observation of
each agent when the parts that describe other entities arrive with random, per-entity delays. It joins
the compensator with a delay-free critic, an actor curriculum and teacher distillation in QMIX and VDN,
on MPE and SMAC vectors. The estimate has no uncertainty, and there is no world model, no planner, no
image input and no robot. Delays: fixed 0 to 12 steps (MPE) and 0 to 9 (SMAC), and unfixed ranges 3-9
and 6-12. Code: https://github.com/linkjoker1006/RDC-pymarl (no licence file).
Claim: low for (c); a team moves stale entity information forward with a learned point compensator,
with no confidence, world model planner, or calibration controls.

**DA-Dreamer (Karamzade and others), 2025, L4DC 2026.** https://arxiv.org/abs/2509.20869. Read in full,
2026-12-11: main text and App. A, B.1 to B.5; the curves of App. C skipped.
DA-Dreamer (L4DC 2026) handles random, out-of-sequence delays of a single agent's own observations with
a belief filter inside a Dreamer-v3 world model. It uses the posterior for steps whose observation has
arrived and the prior for the rest, on MuJoCo vectors and Meta-World 64 x 64 images. There is one agent,
no explicit confidence gate, no calibration test and no search at test time. Delays: U{0, 10},
U{0, 20}, U{10, 20}, and N+(20, 1). Code: https://github.com/indylab/DA-Dreamer (MIT).
Claim: low for (c); it is the single-agent form of moving stale information forward with a learned
world model, with no team, messages, or velocity model.

**MARO (Santos and others), Artificial Intelligence 2025.** https://arxiv.org/abs/2210.06274. Read in
part, 2026-12-11: the arXiv v2 of 2023 in full and the model code; the 2025 journal text refused the
fetch.
MARO (Artificial Intelligence 348, 2025; arXiv 2210.06274) lets a team act under random loss of shared
observations by imputing each missing teammate observation with a centrally trained LSTM that predicts
Gaussian observation deltas. Execution uses only the mean; the variance is a training device, and
nothing weights the imputed value by it or tests its calibration. Vector particle and foraging worlds,
no world model planner, no images, no robots. The setting is loss only, with no delay. Code:
https://github.com/PPSantos/hybrid-marl (Apache-2.0).
Claim: low for (c); a team moves missing teammate information forward with a learned predictor whose
variance is discarded.

**Robust model-based MARL via masked cross-agent completion under observation loss (Shi, Liu, Sun, Zheng,
Dong), 2026.** https://doi.org/10.1007/s11432-025-4808-x (preprint RMIO:
https://arxiv.org/abs/2411.19639). Read in part, 2026-12-11: the arXiv preprint RMIO in full; the journal
text needs a login.
Shi et al. (Sci. China Inf. Sci. 2026; preprint RMIO, arXiv 2411.19639) fill the whole lost observation
of some agents with the prior of a multi-agent world model, then correct it with an attention block
over the observations of teammates that still see. Tested on SMAC and MaMuJoCo vectors with losses of
10 steps; the estimate has no uncertainty, and no Kalman baseline runs. The preprint has one author
different from the journal version. Code is not stated.
Claim: low for (c); a team with a learned world model fills missing information, with no velocity, no
confidence, and no planner.

**MATCH (Ding, Lyu, Bi, Wang, Feng, Yu), AAAI 2026.**
https://ojs.aaai.org/index.php/AAAI/article/view/39219/43180. Not read in full: the AAAI PDF answers with
a bot check and no open copy was found; the abstract was read.
MATCH (AAAI 2026) adds a central information hub to CTDE. The hub rebuilds the global state from
incomplete, asynchronous agent observations with a Transformer spatiotemporal interpolator and serves
it to agents on demand through position-aware attention. Read from the abstract only; the loss and
delay settings, any uncertainty and the benchmarks are not confirmed.
Claim: low for (c) from the abstract; it restores missing information through a central hub, not by a
decentralized roll-forward.

**VLASH (Tang and others), 2025.** https://arxiv.org/abs/2512.01031. Read in full, 2026-12-11.
VLASH (arXiv 2512.01031) makes asynchronous VLA control work by rolling the robot's own state forward
over the inference delay with the already issued actions. It fine-tunes the VLA on images paired with
offset states, on real arms (ping-pong, whack-a-mole). It moves only the robot's own state forward,
without a learned model of other objects, an uncertainty or a team. Max reaction latency on an RTX 5090
is 58.8 ms against 558.8 ms for synchronous inference. Code: https://github.com/mit-han-lab/vlash
(Apache-2.0).
Claim: none for (a) and (b), low for (c); it rolls only the robot's own state forward, with known
actions.

**Intention Sharing (Kim, Park, Sung), ICLR 2021.** https://openreview.net/pdf?id=qpsl2dR9twy. Not read
in full: OpenReview returns a browser verification challenge and no other open copy exists; the abstract
(OpenAlex) and a survey description were read.
Intention Sharing (ICLR 2021) is a MARL communication scheme. Each agent rolls out an imagined future
trajectory with a learned model of the dynamics and of other agents, and an attention mechanism
compresses that trajectory into the message. The abstract states no latency, no uncertainty on the
message, no robots and no images.
Claim: low for (c); a message carries a model prediction of the future, but the abstract does not treat
stale messages or calibration.

**MACI (Pretorius, Cameron, Smit, van Biljon, Francis, Azeez, Laterre, Beguir), 2021.**
https://openreview.net/pdf?id=boZj4g3Jocj. Not read in full: OpenReview returns a browser verification
challenge and the work is not on arXiv; the abstract (OpenAlex) was read.
MACI (Pretorius et al., OpenReview submission, about 2021) gives each agent a learned world model,
encodes the rollouts of that model into messages, and learns the protocol by differentiable message
passing. The abstract states no latency, no uncertainty on messages, no robots and no images. OpenAlex
marks it as not published.
Claim: low for (c); the message is a world-model prediction, but nothing in the abstract treats a stale
message or a calibrated trust.

**A Real-time World Model for Multi-Robot Teams with High-Latency Communication (Roth, Vail, Veloso),
IROS 2003.** https://www.ri.cmu.edu/pub_files/pub4/roth_maayan_2003_1/roth_maayan_2003_1.pdf. Read in
full, 2026-12-11.
Roth, Vail and Veloso (IROS 2003) give each AIBO of a RoboCup team an individual and a shared world
model of 2-D Gaussians with timestamps under 0.5 s to 5 s message latency. A robot uses a teammate ball
estimate only after its own vision fails, and then picks the teammate estimate with the lowest standard
deviation that passes an age and a "saw it" check. The model is position-only: it grows the uncertainty
by a constant per step and uses no velocity and no Kalman filter for shared data. The authors state that
a Kalman filter for shared data is impossible because the timestamps of the robots cannot be matched.
With sharing, the team spends 1.84% of cycles searching for the ball against 19.47% without it (Table
V).
Claim: low for (c); it is the classical "trust a teammate by its uncertainty under latency" rule, with
no forward model, velocity, learned world model, or planner.

**B-Human 2022: More Team Play with Less Communication (Röfer and others), RoboCup 2022.**
https://b-human.de/downloads/publications/2023/Winner2022.pdf. Read in full, 2026-12-11.
B-Human 2022 (RoboCup 2022, LNAI 13561) plays SPL soccer under a 1200 message budget per game. Each
robot shares the ball position with its speed and its own walking speed and target, so that teammates
predict ball end position (friction model) and robot position. A robot sends a new message only when
this prediction fails. Messages are 1.91 s late on average. The paper describes no uncertainty-based
trust and no learned model.
Claim: low for (c); a real robot team moves stale shared data forward with a velocity, but with no
calibrated trust, learned world model, or control that isolates calibration.

**V2VNet (Wang and others), ECCV 2020.** https://arxiv.org/abs/2008.07519. Read in full, 2026-12-11: main
text; the supplement is not in the arXiv copy.
V2VNet (ECCV 2020) shares compressed LiDAR BEV features between self-driving cars and fuses them with a
GNN that warps each message by relative pose and by a learned CNN that takes the time delay as an input.
It forecasts object positions for 3 s. Delay is only tested up to 0.1 s, and the work has no calibrated
confidence and no camera. Its Output Fusion baseline compensates delay with a finite-difference
velocity and degrades at high delay. Code is not stated.
Claim: low for (c); a learned net compensates a late message, but only up to one sweep, with no
confidence and no planner.

**Where2comm (Hu and others), NeurIPS 2022.** https://arxiv.org/abs/2209.12836. Read in full, 2026-12-11:
main text and appendix 7.4, 7.5, 7.9.
Where2comm (NeurIPS 2022) lets agents share only the BEV feature cells that a per-cell detection
confidence map marks as important, plus a request map. The receiver fuses them with attention that uses
the confidence as a prior, on camera and LiDAR data sets. The confidence is a detection score, not a
motion confidence. It is not tested for calibration, and the method does not handle latency. Code:
https://github.com/MediaBrain-SJTU/where2comm (licence not stated in the paper).
Claim: low for (b) and (c); a confidence from images gates what a robot sends, but not on velocity, not
calibrated, and with no stale messages.

**PlanCP (Sun, Jiang, Nobel, Qiu, Kochenderfer, Schwager), NeurIPS 2023.**
https://msl.stanford.edu/papers/sun_conformal_2023.pdf. Read in full, 2026-12-11: the lab copy and the
NeurIPS supplement.
PlanCP (Sun, Jiang, Nobel, Qiu, Kochenderfer, Schwager, NeurIPS 2023) trains a Diffuser planner with a
soft conformal-quantile loss on trajectory error and then puts a split conformal interval on the
episode reward. It reports small reward gains on Maze2D and D4RL, but no empirical coverage, and the
planner does not use the interval to act. No code link.
Claim: none; one agent, no message, and the uncertainty does not drive the plan.

**PETS (Chua, Calandra, McAllister, Levine), NeurIPS 2018.** https://arxiv.org/abs/1805.12114. Read in
full, 2026-12-11.
PETS (Chua, Calandra, McAllister, Levine, NeurIPS 2018) plans with MPC through an ensemble of
probabilistic neural dynamics models and particle propagation. Its ablation shows that modelling both
aleatoric and epistemic uncertainty helps a learned-model planner, but it never tests calibration and
never separates calibration from accuracy. The variance head can collapse or explode out of
distribution, so the authors bound the log variance to the training range. Code:
https://github.com/kchua/handful-of-trials (MIT).
Claim: low for (c); it uses uncertainty in a learned-model planner, with no calibration test and no
team.

**Beyond Static Obstacles: Integrating Kalman Filter with Reinforcement Learning for Drone Navigation
(Marino, Guglieri), Aerospace 2024.** https://iris.polito.it/retrieve/handle/11583/2988780/713667. Read
in full, 2026-12-11.
Marino and Guglieri (Aerospace 2024) feed the IMM Kalman prediction of a moving gate's position at
crossing time into the observation of a PPO drone policy in a custom simulator. Only the mean
prediction reaches the policy, and the work has no ablation without the filter and no calibration test.
Code is not stated; the article is CC BY 4.0.
Claim: none; one drone, no message, and no uncertainty in the decision.

**Narrowing the Collaboration Gap, Probably (Shi, Hussing, Globus-Harris, Collina, Roth, Goel), 2026.**
https://arxiv.org/abs/2610.19215. Read in full, 2026-12-11: sections 1 to 5 and Appendix A, B, D, E, F;
the proofs of Appendix C skimmed.
Shi, Hussing, Globus-Harris, Collina, Roth, Goel (arXiv 2610.19215, 2026) show in theory and in maze
experiments that two agents aggregate private information better with calibrated probability messages
than with action messages. A controlled distortion of the confidence scale and of anchoring removes the
gain, and post-hoc conversation calibration restores it, so calibration is a tested cause of the value
of a message. Calibration is tested with a binned conversation calibration loss. There are no robots, no
delay, and no camera images; code is not stated.
Claim: low for (c); it shows calibration as a cause of the value of a teammate message, so a claim that
this is new in multi-agent messaging does not hold, but it has no robots, stale messages, or world model.

**CCTR (Cao, Chen, Wang, Song, Tan, Li), AAAI 2024.**
https://repository.tudelft.nl/record/uuid:5948fcda-e5af-4898-8b88-9c1b3e10b28a. Read in full, 2026-12-11,
from the TU Delft repository copy (the AAAI page answers with a bot check).
CCTR (Cao, Chen, Wang, Song, Tan, Li, AAAI 2024) recalibrates the Gaussian variance of trajectory
predictors with a calibration regularizer and a learned per-prediction temperature, and feeds the
one-sigma region to RRT* and NMP planners on Argoverse. Variance-only baselines (global temperature,
isotonic, ensemble temperature) keep the mean fixed and still reduce the planning error, which is a
published calibration-only control in a single-vehicle planner. Calibration is tested with ECE, MCE,
and NCE; for temperature scaling, ECE moves only from 0.1567 to 0.1540 while the RRT* error falls by
22%. Code is not stated.
Claim: low for (b) and (c); it calibrates per-object position variance from tracks and shows a
mean-fixed gain in a planner, with one vehicle and no message.

**CoDynTrust (Xu and others), ICRA 2025.** https://arxiv.org/abs/2502.08169. Read in full, 2026-12-11:
main text; there is no appendix.
CoDynTrust (Xu et al., ICRA 2025, arXiv 2502.08169) handles delayed collaborative LiDAR detection. It
moves each teammate's regions forward with a linear velocity estimate and scales their features with a
trust weight learned from per-region uncertainty and a fixed delay decay. It improves AP under 0 to 500
ms delay but never tests the uncertainty for calibration and has no planner. In the ablation,
uncertainty as an input alone gives +0.0001 AP@0.7; the gain comes with the learned trust network.
Code: https://github.com/CrazyShout/CoDynTrust (MIT).
Claim: low for (c); it moves delayed teammate data forward with a velocity and weights it by
uncertainty, but with no calibration test, calibration control, or planner.

## Baseline candidates for a team with stale messages

| Method | What it does with a stale message | Learned or classical | Public code |
|---|---|---|---|
| Zero-order hold (buffer last message) | Uses it unchanged | Classical | n/a |
| Kalman prediction (constant velocity) | Predicts it forward to the current time | Classical | n/a |
| IMM filter | Predicts forward with a mix of motion models | Classical | n/a |
| OOSM update (Bar-Shalom 2002) | Fuses a late measurement into the current estimate | Classical | n/a |
| Covariance intersection | Fuses with unknown correlation, consistent | Classical | n/a |
| Uncertainty gate (RoboCup SPL) | Uses teammate data only if own last sighting is older than three frames and the teammate is confident; no forward prediction | Classical | no (not seen) |
| Delay-Aware MARL | Adds delay to the game; policy trained under delay | Learned | yes |
| DACOM | Learns how long to wait for messages | Learned | not seen |
| CoDe | Fuses by long-term intent and timeliness | Learned | not seen |
| CDCMA | Predicts future observation; attention by gain-cost score | Learned | not seen |
| Decoupled Delay Compensation | Learned transition plus Kalman filter gives current belief | Learned and classical | not seen |
| Herald | State-space model predicts latent dynamics, rebuilds lost packets | Learned | not seen |
| AoI predictor (Ballotta, Talak) | Predicts neighbor state from data and its age | Learned | yes |
| SyncNet | Estimates current feature and attention from history | Learned | yes |
| V2X-ViT | Delay-aware positional encoding in attention | Learned | yes |
| FFNet | Extrapolates feature with its time derivative | Learned | yes |
| CoBEVFlow | Moves features along a predicted BEV flow | Learned | yes |
| CoDreamer / IDreamer | Communicates inside world models; no delay handling | Learned | not seen |
| MAZero | Centralized model with MCTS; no delay handling | Learned | yes |

## Not covered

- Dead reckoning: no canonical reference was fetched; B-Human 2022 (C7) dead-reckons shared data with a
  speed. The robot soccer works of C3, C4, and C7 were read in full, except Karol and Williams; no
  RoboCup paper with a formal IMM was found.
- The full texts of DACOM, CoDe, MARIE, CoDreamer, DIMA, SeqWM, and the delay-aware MARL papers were
  read. The full text of CLWPO was not read, and the appendices of DACOM and CoDe are not in their arXiv
  PDFs, so the delay distribution of DACOM stays partly unverified.
- The baselines of the C1 papers are confirmed from the full texts.
- The slot content of C-JEPA, SOLD, Slot-MPC, and Dyn-O is known: SAVi, VideoSAUR, or Slot Attention
  vectors with no explicit velocity (C6).
- No benchmark was found that combines a communication delay option, image observations, heterogeneous
  robots, and cooperative transport with moving obstacles.
- Melting Pot, SMACv2, and JaxMARL delay options were not checked. BenchMARL has no delay option (C5).
- Uncertainty-aware communication beyond ADMAC and the SPL gate was searched only in a bounded way in
  the second pass (C7: CoDynTrust, Where2comm, Narrowing the Collaboration Gap). Evidential or Bayesian
  message weighting was not searched.
- A RLJ 2025 paper on bandwidth-limited decentralized world models appeared in a search result; its
  title and authors were not confirmed.
- PETS, PlanCP, and CCTR were read in the second pass (C7). Other calibration results in model-based RL
  were not searched.
- Not read in full for access reasons:
  - CLWPO (AAAI 2025): the AAAI page answers with a bot check, and no open copy was found.
  - DMAWM (ICML 2026): OpenReview refused the fetch, and no open copy was found.
  - IMM (Blom, Bar-Shalom 1988), OOSM (Bar-Shalom 2002), and covariance intersection (Julier, Uhlmann
    1997): paywalled, with no open copy; later open sources were read.
  - Karol and Williams (RoboCup 2005): academia.edu returns HTTP 403, and Springer needs a login.
  - DACOM and CoDe: the appendices are not in the arXiv PDFs.
  - MARO (Artificial Intelligence 2025): the publisher page refused the fetch; arXiv v2 was read.
  - Shi and others (Sci. China Inf. Sci. 2026): the journal page needs a login; the RMIO preprint was
    read.
  - MATCH (AAAI 2026): the AAAI PDF answers with a bot check; only the abstract was read.
  - Intention Sharing (ICLR 2021) and MACI (2021): OpenReview returns a browser verification
    challenge; only the abstracts were read.
