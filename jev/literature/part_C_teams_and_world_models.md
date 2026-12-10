# Literature review, part C: stale information, multi-agent world models, calibrated uncertainty

Read marks: "primary full", "primary partial", "abstract only", "snippet only". "Snippet only" means a search engine summary of the source. All result numbers are self-reported by the authors unless the entry says otherwise. Date of search: 2026-12-10.

## C1. Communication delay in multi-agent RL and multi-robot control

**Delay-Aware MARL (Chen, Xu, Liu, Li, Zhao), 2020.** https://arxiv.org/abs/2005.05441. Abstract only.
The paper defines a Delay-Aware Markov Game that includes the delays of all agents, and trains with centralized training and decentralized execution. It models action delay and observation delay, not communication delay. The tests use multi-agent particle environments and autonomous vehicle traffic scenarios. Code: https://github.com/baimingc/delay-aware-MARL. The abstract does not name the baselines.

**Delay-aware MARL for cooperative adaptive cruise control (Liu, Wang, Hang, Sun), 2024.** https://arxiv.org/abs/2404.15696. Snippet only.
The paper extends the Delay-Aware Markov Game to a Multi-Agent Delay-Aware MDP for vehicle platoons. It adds an attention policy and a velocity action filter. No code link was seen.

**DACOM (Yuan, Chung, Yuan, Fu), AAAI 2023.** https://arxiv.org/abs/2212.01619. Snippet only.
Each agent has an actor, a TimeNet that sets how long the agent waits for messages, and an attention aggregator; a central critic gives delay-aware values. Delays are 10% to 90% of one step interval, so a message never arrives more than one step late. Tests: particle games, traffic control, StarCraft II. The authors report that high-latency communication can be worse than no communication.

**CoDe (Song and others), AAAI 2025.** https://arxiv.org/abs/2501.05207. Abstract only.
CoDe learns an intent representation from future action inference and fuses asynchronous messages by intent and timeliness. It defines fixed and time-varying delay settings. The abstract mentions three benchmarks and does not name them. No code link on the abstract page.

**CDCMA (Gao, Liang, Hao, Ke), 2026.** https://arxiv.org/abs/2604.03785. Primary partial (first 100k characters of the HTML).
The method requests a message only when a predicted Communication Gain and Delay Cost is positive, predicts future observations, and fuses delayed messages with attention. The delay is an integer from 1 to 5 steps for each agent pair and send step, drawn from a PMF with four difficulty levels. Tests: Cooperative Navigation and Predator Prey without teammate vision (MPE), SMAC maps 1o_2r_vs_4r and 1o_10b_vs_1r. Baselines: CoDe, DACOM without TimeNet, TGCNet, T2MAC, SMS, G2ANet, ATOC. The paper also cites RDC (Fu and others, 2025), a delay compensation method for stochastic individual delays. No code link seen.

**Decoupled Delay Compensation (Mednikov, Gal), 2026.** https://arxiv.org/abs/2605.26286. Abstract only.
An execution-time layer combines a learned gated transition model with a recursive Kalman filter. It replaces delayed observations with a current belief estimate and plugs into a pre-trained policy without retraining. It targets stochastic delays and packet loss. The abstract does not name environments, baselines, or code.

**Herald (Hu and others), 2026.** https://arxiv.org/abs/2611.41454. Abstract only.
A module at each agent uses a Mamba-3 state-space model to predict latent dynamics, rebuild lost packets, and filter manipulated packets. It retrofits a pre-trained system with no parameter change. Tests on SMAC with packet loss up to 90%. No uncertainty estimate is mentioned; no code link.

**Safe distributed control with delays (Ballotta, Talak), 2024.** https://arxiv.org/abs/2402.09382. Abstract only.
The paper defines a distributed control barrier function and learns a safe controller with a graph neural network. A predictor estimates the current state of nearby robots from received data and its age of information. Tests: simulated multi-robot collision avoidance. The baseline is a learned controller that ignores delay. No code link.

**SyncNet (Lei, Ren, Hu, Zhang, Chen), ECCV 2022.** https://arxiv.org/abs/2207.08560. Snippet only.
SyncNet aligns asynchronous features from several agents to a common time with joint estimation of features and attention weights plus time modulation. It uses the history of received messages. Dataset: V2X-Sim (named in v1). Code: https://github.com/hhjj233/SyncNet.

**V2X-ViT (Xu and others), ECCV 2022.** https://arxiv.org/abs/2203.10638. Snippet only.
A transformer handles asynchronous sharing, pose error, and agent heterogeneity. A delay-aware positional encoding conditions the features on the time delay. Dataset: V2XSet, simulated in CARLA with OpenCDA. At 400 ms delay the encoding raises AP@0.7 from 0.458 to 0.478 (self-reported). Code: https://github.com/DerrickXuNu/v2x-vit.

**FFNet (Yu and others), NeurIPS 2023.** https://arxiv.org/abs/2303.10552. Snippet only.
The infrastructure sends a feature flow: the feature and its first-order time derivative. The vehicle uses the flow to predict aligned features at its own time. Dataset: DAIR-V2X, asynchrony above 200 ms. Code: https://github.com/haibao-yu/FFNet-VIC3D.

**CoBEVFlow (Wei and others), NeurIPS 2023.** https://arxiv.org/abs/2309.16940. Primary partial (HTML).
A BEV flow (a motion vector for each region of interest) moves the received features to the current time. It handles irregular, continuous time stamps. Datasets: IRV2V (new, synthetic) and DAIR-V2X. Delay in IRV2V: 100 ms ideal interval, agent shift U(-50, 50) ms, jitter U(-10, 10) ms; in benchmarks a binomial interval up to 500 ms. Baselines: single agent, Late Fusion, V2VNet, V2X-ViT, DiscoNet, Where2comm, Where2comm+SyncNet. The flow is a point estimate trained with MSE, with no confidence output. Code: https://github.com/MediaBrain-SJTU/CoBEVFlow.

## C2. World models in multi-agent RL and decentralized planning

**MAMBA (Egorov, Shpilman), AAMAS 2022.** https://arxiv.org/abs/2205.15023. Snippet only.
Centralized training; each agent keeps a world model during execution through communication. Training uses imagined rollouts. Tests: SMAC and Flatland. Delay is not treated in the snippet. Code: https://github.com/jbr-ai-labs/mamba.

**MAZero (Liu and others), ICLR 2024.** https://arxiv.org/abs/2405.11778. Abstract only.
A centralized model with MCTS, plus a network for distributed execution and parameter sharing. Tests: SMAC. The abstract does not treat delay. Code: https://github.com/liuqh16/MAZero.

**MARIE (Zhang and others), ICLR 2025.** https://arxiv.org/abs/2406.15836. Snippet only.
A transformer world model with decentralized dynamics for each agent and a centralized aggregation of representations. Tests: SMAC in a low-data regime. No delay treatment seen. Code: https://github.com/breez3young/MARIE.

**CoDreamer (Toledo, Prorok), RLC 2024 workshop.** https://arxiv.org/abs/2406.13600. Snippet only.
Extends DreamerV3 to multiple agents with GNN communication at two levels: inside the world models and inside the policies. Decentralized. The baseline IDreamer gives each agent an independent world model with no communication. No delay treatment seen.

**DIMA (Zhang and others), NeurIPS 2025.** https://arxiv.org/abs/2505.20922. Snippet only.
A centralized diffusion world model in which each denoising step adds the action of one agent, so agents enter in sequence. Tests: MAMuJoCo and Bi-DexHands. No delay treatment seen. Code: https://github.com/breez3young/DIMA.

**CLWPO (Yang, Shi and others), AAAI 2025, "Acting Beyond Learning".** https://ojs.aaai.org/index.php/AAAI/article/view/35502. Snippet only.
A latent world model trained with a contrastive variational bound, for visual (image) multi-agent cooperation. Planning uses an adaptive rollout length for each agent and a queue of teammate models. Tests: PettingZoo. No delay treatment seen.

**SeqWM (Zhao and others), 2025.** https://arxiv.org/abs/2509.13095. Abstract only.
Independent autoregressive world models for each agent; each agent plans on the predicted trajectories of its predecessors ("explicit intention sharing"). Tests: Bi-DexHands, Multi-Quadruped, and physical quadrupeds. The abstract does not treat delay. A search snippet states that random masking during training simulates communication interruption. Code: https://github.com/zhaozijie2022/seqwm.

**CALL, communicative world models for driving, 2025.** https://arxiv.org/abs/2506.08149. Snippet only.
Each agent learns a latent world model and shares compact latent states and intentions, and sends only the information that most improves prediction. Delay treatment not seen.

**Disentangled multi-agent world model for decentralized control, ICML 2026.** https://icml.cc/virtual/2026/poster/61713. Snippet only.
Agent modules process local information; a shared environment module supports decentralized control in latent space. No delay treatment in the snippet.

**DWM-RO (Liu and others), 2025.** https://arxiv.org/abs/2511.05972. Abstract only.
Each agent has a world model and learns in imagination; an uncertainty gate (interference and reconstruction error) triggers edge coordination. Domain: satellite-terrestrial wireless networks, not robots. Teammate model and delay are not described.

**SEER (Hao and others), NeurIPS 2026.** https://arxiv.org/abs/2611.30310. Abstract only.
Robots pool egocentric observations into a shared memory, retrieve context by spatio-temporal similarity, and encode it with a predictive latent world model for decentralized navigation. The abstract does not treat delay or teammate policy. No code link.

## C3. Classical estimation under delay (classical baselines)

**Interacting multiple model (Blom, Bar-Shalom), IEEE TAC 33(8):780-783, 1988.** https://doi.org/10.1109/9.1299. Snippet only.
The canonical IMM filter for linear systems with Markov switching between motion models, at low computational load.

**Out-of-sequence measurement, one-step lag (Bar-Shalom), IEEE TAES 38:769-777, 2002.** "Update with out-of-sequence measurements in tracking: exact solution." Snippet only (via https://it.mathworks.com/help/fusion/ug/introduciton-to-out-of-sequence-measurement-handling.html).
Exact Kalman update for a measurement that arrives within the last sampling interval. A 2004 follow-up in IEEE TAES 40(1):27-37 gives a one-step solution for multistep lag.

**Covariance intersection (Julier, Uhlmann), ACC 1997, pp. 2369-2373.** https://doi.org/10.1109/acc.1997.609105. Snippet only.
Fuses two estimates with unknown cross-correlation and stays consistent. It targets decentralized estimation where a standard Kalman filter is inconsistent.

**RoboCup shared ball estimation.** Snippet only, several sources:
- Kuijpers and others, RoboCup Symposium 2016, https://www.ais.uni-bonn.de/robocup.de/2016/papers/RoboCup_Symposium_2016_Kuijpers.pdf: names communication delay as a main problem in sharing ball observations.
- Distributed sensor fusion for object tracking, https://www.academia.edu/11999380/Distributed_Sensor_Fusion_for_Object_Tracking: an extended Kalman filter fuses ball observations from several robots.
- Middle-Size League paper, https://cse.buffalo.edu/faculty/kdantu/rsn14/papers/neimcyzk.pdf: separates a local and a shared world model; delay slows consensus.
- B-Human 2026, https://arxiv.org/abs/2610.14733: several ball hypotheses (stationary, rolling), each with its own Kalman filter.
- Multi-robot coordination with limited communication, 2025, https://arxiv.org/abs/2509.08859: one model for each teammate, with Kalman prediction forward when no update arrives.

## C4. Uncertainty to weight stale information; calibration and decisions

**Decision calibration (Zhao, Kim, Sahoo, Ma, Ermon), NeurIPS 2021.** https://arxiv.org/abs/2107.05719. Snippet only.
A predictor is decision calibrated if a given set of decision makers cannot distinguish the predicted and true distributions. Full distribution calibration needs too much data in the multi-class case; decision calibration for decision makers with a bounded number of actions is feasible, and a recalibration algorithm achieves it. Tests: skin lesion and ImageNet classification.

**Calibrated model-based deep RL (Malik, Kuleshov, Song, Nemer, Seymour, Ermon), ICML 2019.** https://arxiv.org/abs/1906.08312. Snippet only.
The paper recalibrates the uncertainty of a dynamics model (after Kuleshov and others 2018) and adds it to any model-based agent. It reports better planning, sample efficiency, and exploration, and 50% fewer samples on HalfCheetah (self-reported). The paper states that calibration alone is not sufficient for a good model.

**ADMAC, AAAI.** https://ojs.aaai.org/index.php/AAAI/article/view/29708. Snippet only.
Estimates the reliability of each received message and scales its effect on the decision. The threat model is adversarial messages, not delay.

**Temporal message control (Zhang and others), 2020.** https://arxiv.org/abs/2010.14391. Snippet only.
Reports that buffered (stale) messages in Q-value computation can give wrong actions, and trains agents to be robust to small temporal variation.

**RoboCup SPL uncertainty gate (Hermans and others), AAMAS 2008 workshop.** https://www.ias.tu-darmstadt.de/uploads/Team/TuckerHermans/work-aamas2008.pdf. Snippet only.
Each packet carries the ball uncertainty of the sender; a robot uses teammate data only when its own estimate is less certain. A snippet also attributes multi-model motion trackers to SPL world modelling.

**Uncertainty in related C1, C2, C6 entries.** CoBEVFlow has no confidence output (C1). DWM-RO gates coordination on reconstruction error (C2). AHEAD stops the rollout when prediction uncertainty crosses a threshold (C6). CDCMA weights delayed messages by a learned gain-cost score, not a calibrated probability (C1).

## C5. Benchmarks

**VMAS (Bettini and others), 2022.** https://arxiv.org/abs/2207.03530. Snippet only.
A vectorized 2D physics simulator in PyTorch with multi-robot scenarios, including Transport. It supports communication and sensors such as LIDAR. Observations are vectors; no image observation was found. No delay parameter was found. Code: https://github.com/proroklab/VectorizedMultiAgentSimulator.

**BenchMARL.** https://github.com/facebookresearch/BenchMARL. Snippet only.
A MARL training library on TorchRL that integrates VMAS. No delay option was found in the search.

**JaxRobotarium, 2025.** https://arxiv.org/abs/2505.06771. Snippet only.
A multi-robot benchmark with 8 coordination scenarios, linked to the Robotarium hardware testbed.

**CH-MARL, 2022.** https://arxiv.org/abs/2208.13626. Snippet only.
Heterogeneous robots in a multi-room home with vision and language input and simple message passing. Has image observations.

**HA-DiPO, 2026.** https://arxiv.org/abs/2610.33584. Snippet only.
Heterogeneous cooperative transport of an unfixed payload by a quadruped and a wheeled-legged robot, trained in Isaac Lab and transferred to MuJoCo.

**Delay settings in learning papers.** CDCMA adds a 1 to 5 step delay PMF to MPE and SMAC (C1). Delay-Aware MARL adds delays to MPE (code public). DACOM uses sub-step delays on particle games, traffic, and StarCraft II.

**Collaborative perception datasets with latency.** V2X-Sim, V2XSet (CARLA), IRV2V (synthetic, irregular asynchrony), and DAIR-V2X (real). These carry camera or LiDAR data (C1 entries); they are perception datasets, not control environments.

## C6. World models with velocity or object state from perception

**AHEAD (Syed, Jakobsson, Hao, Ichnowski), CoRL 2026.** https://arxiv.org/abs/2606.02486. Abstract only.
A 4.9M-parameter world model predicts future patch tokens of a frozen OpenVLA. Input: patch tokens plus per-token velocity and acceleration from optical flow. Velocity is explicit, but per patch, not per object. Rollout stops when prediction uncertainty crosses a threshold. Self-reported: 79-97% success in simulation against 31-58% for the strongest baseline. No code link.

**C-JEPA (Nam, Le Lidec, Maes, LeCun, Balestriero), ICML 2026.** https://arxiv.org/abs/2602.11389. Abstract only.
Masks object-level latents and infers each masked object state from context. The abstract does not say what a slot holds or whether velocity is explicit. Code: https://github.com/galilai-group/cjepa.

**SOLD (Mosbach, Ewertz, Villar-Corrales, Behnke), 2024.** https://arxiv.org/abs/2410.08822. Abstract only.
Model-based RL with slot-attention object-centric dynamics learned from pixels. Baselines: DreamerV3, TD-MPC2. Slot content and velocity are not stated in the abstract. Videos: slot-latent-dynamics.github.io.

**Slot-MPC (Spieler, Villar-Corrales, Behnke), 2026.** https://arxiv.org/abs/2605.14937. Abstract only.
One slot for each object; an action-conditioned slot dynamics model allows gradient-based MPC. Baselines: non-object-centric world models and sampling-based MPC. Slot content and velocity are not stated. Code: https://slot-mpc.github.io.

**Dyn-O (Wang, Wang, Zhao, Stone, Bian), 2025.** https://arxiv.org/abs/2507.03298. Abstract only.
Object-centric world model from pixels that splits each object feature into dynamics-agnostic and dynamics-aware parts. Tests: Procgen. Baseline: DreamerV3. Velocity is not stated.

**Cross-references.** FFNet sends a feature and its first time derivative (C1). CoBEVFlow sends a motion vector for each region of interest (C1). Both move stale features forward with an explicit rate, without a confidence term.

## Baseline candidates for a team with stale messages

| Method | What it does with a stale message | Learned or classical | Public code |
|---|---|---|---|
| Zero-order hold (buffer last message) | Uses it unchanged | Classical | n/a |
| Kalman prediction (constant velocity) | Predicts it forward to the current time | Classical | n/a |
| IMM filter | Predicts forward with a mix of motion models | Classical | n/a |
| OOSM update (Bar-Shalom 2002) | Fuses a late measurement into the current estimate | Classical | n/a |
| Covariance intersection | Fuses with unknown correlation, consistent | Classical | n/a |
| Uncertainty gate (RoboCup SPL) | Uses teammate data only if own estimate is less certain | Classical | no (not seen) |
| Delay-Aware MARL | Adds delay to the game; policy trained under delay | Learned | yes |
| DACOM | Learns how long to wait for messages | Learned | not seen |
| CoDe | Fuses by long-term intent and timeliness | Learned | not seen |
| CDCMA | Predicts future observation; attention by gain-cost score | Learned | not seen |
| Decoupled Delay Compensation | Learned transition plus Kalman filter gives current belief | Learned and classical | not seen |
| Herald | State-space model predicts latent dynamics, rebuilds lost packets | Learned | not seen |
| AoI predictor (Ballotta, Talak) | Predicts neighbor state from data and its age | Learned | not seen |
| SyncNet | Estimates current feature and attention from history | Learned | yes |
| V2X-ViT | Delay-aware positional encoding in attention | Learned | yes |
| FFNet | Extrapolates feature with its time derivative | Learned | yes |
| CoBEVFlow | Moves features along a predicted BEV flow | Learned | yes |
| CoDreamer / IDreamer | Communicates inside world models; no delay handling | Learned | not seen |
| MAZero | Centralized model with MCTS; no delay handling | Learned | yes |

## Not covered

- Dead reckoning: no canonical reference was fetched. Robot soccer entries were seen only through snippets; no RoboCup paper with a formal IMM was found.
- The full texts of DACOM, CoDe, MARIE, CoDreamer, DIMA, CLWPO, SeqWM, and the delay-aware MARL papers were not read. Their baselines and delay models stay partly unverified.
- The baselines of CDCMA are confirmed; baselines of the other C1 papers are not.
- The slot content and velocity handling of C-JEPA, SOLD, Slot-MPC, and Dyn-O need the full papers.
- No benchmark was found that combines a communication delay option, image observations, heterogeneous robots, and cooperative transport with moving obstacles.
- BenchMARL task list, Melting Pot, SMACv2, and JaxMARL delay options were not checked.
- Uncertainty-aware communication beyond ADMAC and the SPL gate was not searched in depth (for example, evidential or Bayesian message weighting).
- A RLJ 2025 paper on bandwidth-limited decentralized world models appeared in a search result; its title and authors were not confirmed.
- Probabilistic ensemble models (for example PETS) and other calibration results in model-based RL were not searched.
