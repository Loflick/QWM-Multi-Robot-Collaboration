# C2b: world models in multi-agent RL and decentralized planning (second half)

Reader: one agent, 2026-12-11. Entries: part file `part_C_teams_and_world_models.md`, lines 63 to 77.

| Entry | Read | Our entry | Threat to a claim part |
|---|---|---|---|
| SeqWM (ICLR 2026) | FULL | CORRECTED | high for (c), on the part without calibration; none for (a), (b) |
| CALL (2025) | FULL | CORRECTED | low for (c); none for (a), (b) |
| DMAWM, disentangled multi-agent world model (ICML 2026) | PARTIAL (no open full text) | CORRECTED | low for (c); none for (a), (b) |
| DWM-RO (2025, v3 2026) | FULL | CORRECTED | none |
| SEER (NeurIPS 2026) | FULL | CORRECTED | low for (c); none for (a), (b) |

## Summary of the extra checks

| Work | Decentralized execution | Messages: content | Teammate in the world model | Delay, age, or loss | Test-time planning | Uncertainty | Images | Robots | Environments |
|---|---|---|---|---|---|---|---|---|---|
| SeqWM | Distributed: own world model and MPPI planner on each agent; a sequential message chain | Predicted latent states and planned actions of all predecessors (concatenation) | Through the received predicted latents and actions of predecessors; no explicit teammate model | Loss: random skip of communication in training; a cache gives the predecessor's predicted trajectory when a message fails. Delay and age: no explicit model | Yes, MPPI in the latent world model at each step | None | No (state vectors; motion capture on real robots) | Yes: two Unitree Go2-W | Bi-DexHands, Multi-Quad (Gate, PushBox, Shepherd), real Go2-W |
| CALL | Yes, each agent has its own world model and policy; peer-to-peer sharing | RSSM latent z, hidden state h, and waypoint intention w at time t | Shared [z, h, w] enters the receiver's encoder and sequence model; decoded into the receiver's BEV | Not treated; exchange is synchronous in the same step | DreamerV3 actor-critic in imagination; Eq. 3 writes a K-step argmax but no test-time search procedure is described | Prediction error bound (theory); realized error vs threshold c sets the range; no calibration | BEV semantic images built from CARLA privileged data, not camera images | No (simulated vehicles) | CARLA Town04, 150 and 250 (also 230) vehicles |
| DMAWM | Yes, fully decentralized; no communication at execution | None at execution | Shared transformer environment module predicts joint latents in imagination only | Not applicable (no messages) | Policy trained in imagination only | Not seen | Melting Pot is vision-based; SMAC, SMACv2 are vectors | No | SMAC, SMACv2, Melting Pot |
| DWM-RO | Local world model and policy per agent; optional offload to a central edge server | Agent's 32-dim stochastic latent z_k(t) up; decorrelated z_k(t) minus group mean down | Not modelled; group mean of offloaded latents is subtracted | Argued away: round trip "well within a single time slot" (0.2 ms at 1 ms slot) | Policy trained in imagination only | Gate inputs are interference and reconstruction error; not calibrated, not tested | No | No (wireless network nodes) | Simulated SWIPT satellite-terrestrial HetNet, K = 2 to 10 FUEs |
| SEER | Each robot has its own downstream policy, but the shared pool, retrieval, world model, and policies run on one server | Raw egocentric RGB observations with timestamps into an anonymous pool | Not modelled; teammate views are anonymous memory entries | Age: retrieval probability decays with age (t minus tau)/T; old views are down-weighted, not moved forward. Loss and delay: not treated | No search; frozen world model gives one-step latent hints for FORWARD, LEFT, RIGHT to the VLN policy | None | Yes (RGB) | Yes: AgileX LiMO Pro, Unitree Go2 | Habitat VLN-CE R2R, RxR, paired R2R episodes, real indoor |

---

### SeqWM (2025; ICLR 2026)

- Source read: https://arxiv.org/pdf/2509.13095 (v3, 4 Apr 2026, "Published as a conference paper at ICLR 2026"). All main text, appendices A.1 to A.3, B, C.1 to C.3; 8,662 words. Repository README and GitHub metadata of https://github.com/zhaozijie2022/seqwm.
- What it does: Each agent has an independent latent world model (MLP encoder, dynamics, reward, critic, actor; no decoder; TD-MPC2 style losses). Agents act in a fixed or random order. Agent i conditions its dynamics on a message that concatenates the predicted latents and planned actions of all predecessors (Eq. 2, Eq. 6). Each agent plans with an MPPI planner over horizon H = 3, warm-started by a HASAC actor, then sends its optimized action sequence and predicted trajectory to the next agent. Training uses random permutation of the order and random skips of communication. Inputs are state vectors (Bi-DexHands up to O in R^229, A in R^26).
- Results that matter to us: SeqWM beats HASAC, MAT, MARIE, MAPPO on Bi-DexHands and Multi-Quad (Fig. 3, Fig. 12). Per-step execution time 12.8 ms on one RTX A6000 with default settings (App. C.2). Early stop at KL threshold 0.5 cuts time by about 57.3% with about 5.9% performance loss. Real deployment on two Unitree Go2-W in an 8 m x 5 m room with NOKOV motion capture (App. C.3). Ablation: SeqWM > DecWM (no trajectory passing) > SeqFree (no world model) (Fig. 9). No number is given for performance under communication failure.
- Confidence: None. The planner uses point predictions. No calibration test.
- Code, weights, licence: Code at https://github.com/zhaozijie2022/seqwm (the paper says "Demos and code are available at: SeqWM"). The GitHub API reports no licence, and the repository has no licence file in its top level. Weights: not stated.
- Check of our entry:
  - "Independent autoregressive world models for each agent": CONFIRMED (Sec. 4.1).
  - "each agent plans on the predicted trajectories of its predecessors ('explicit intention sharing')": CONFIRMED (Sec. 4.2, abstract).
  - "Tests: Bi-DexHands, Multi-Quadruped, and physical quadrupeds": CONFIRMED (two Unitree Go2-W; 5-robot Gate in simulation).
  - "The abstract does not treat delay": CONFIRMED for the abstract. But the body treats message loss: add this.
  - "random masking during training simulates communication interruption": CONFIRMED (Sec. 4.1, last paragraph).
  - "Code: https://github.com/zhaozijie2022/seqwm": CONFIRMED.
  - Missing fact: a "communication cache" replaces a failed message with the predecessor's cached prediction for that step (Sec. 4.2), and the same cache removes serial blocking (App. A.3). Venue is ICLR 2026, not only "2025".
- Relation to the claim:
  - (a) No. No image model and no velocity estimate.
  - (b) No. No confidence of any kind.
  - (c) Partly, and close. It is a robot team with a learned world model and a test-time planner. When a message fails, the agent uses the predecessor's earlier prediction for the current step, so a stale message is replaced by a forward prediction. It has no confidence, no calibration, no age-dependent trust, no image input, and no test of performance against message age.
- Use for the design: A strong baseline for (c): "stale message moved forward by the sender's own world model, no confidence". Use its cache rule as the no-calibration arm. Its MPPI planner settings (H = 3, K = 6, N_p = 512, M = 64, N_a = 24) are a reference. Bi-DexHands and Multi-Quad are candidate environments.
- Quotes:
  - "we introduce a cache that stores the predicted messages from the previous agent, enabling the current agent to retrieve them when communication fails." (Sec. 4.2)
  - "we randomly permute the order among agents and allow each agent to skip communication with a certain probability." (Sec. 4.1)
  - "Each agent runs MPPI-based planner at a fixed control frequency and simply reads the latest available multi-step trajectory from the cache" (App. A.3)

### CALL, communicative world models for driving (2025)

- Source read: https://arxiv.org/pdf/2506.08149 (v1, 9 Jun 2025; title "Ego-centric Learning of Communicative World Models for Autonomous Driving"). All main text, appendix A, D, E.1 to E.5, F, G, H, I. Appendix B and C (proofs) were not read in full; they hold no method detail. 16,512 words in the file.
- What it does: Each vehicle learns a DreamerV3 world model (RSSM, 77M parameters) on a 128 x 128 BEV semantic image. Agents share the latent state z, the recurrent state h, and a waypoint intention w. The receiver feeds the shared information into its encoder and sequence model and can decode the sender's state into its own BEV (homogeneous case). An agent compares its past K-step predictions against reality; if the error exceeds a threshold c, it widens its communication range by 5 m. The policy is a DreamerV3 actor-critic trained in imagination.
- Results that matter to us: Sharing gives about 100% return gain over local observation (Fig. 2a). Test success rate: Full observation 80%, LSI 87%, LSS 52%; collision rate 0.59%, 0.28%, 0.63% (Table 6). Average bandwidth 0.106 MB vs more than 5.417 MB per 0.1 s for full sharing in a 230-vehicle system (App. D). Prediction accuracy without sharing vs CALL: 75% vs 87% at 5 steps, 63% vs 80% at 30 steps, 58% vs 72% at 60 steps (Table 1). Good c range: 10 to 80 (App. G). Training: one A100 per agent, about 20 hours (App. E).
- Confidence: The paper bounds the prediction error in theory (Theorem 1). The communication rule uses the realized prediction error, not a predicted uncertainty. No calibration. The conclusion lists "the uncertainty during the information sharing" as future work.
- Code, weights, licence: "The source code and numerical results will be open sourced" (App. E). No link found on the PDF or the arXiv page. Licence: not stated.
- Check of our entry:
  - "Each agent learns a latent world model": CONFIRMED (DreamerV3 RSSM).
  - "shares compact latent states and intentions": CONFIRMED (z, h, and waypoints w).
  - "sends only the information that most improves prediction": WRONG. The rule widens the communication radius by 5 m when the agent's own K-step prediction error exceeds c (Sec. 3.3, App. G). It does not select the content by its effect on prediction.
  - "Delay treatment not seen": CONFIRMED. The exchange is synchronous at step t (Algorithm 1).
  - Missing facts: inputs are BEV images built from CARLA privileged data, not camera images (App. E.2); agents are simulated cars, not robots.
- Extra check 3 (CALL):
  - What agents share: T_{i,t} = {z_{j,t}, h_{j,t}, w_{j,t}} for j in the selected range G_t (Algorithm 1). Size: h is 2,048 floats (8,192 bytes); z is 32 categoricals of 32 classes; a waypoint is about 14 bits (App. D).
  - Is the shared content predicted forward: No, not as a step of the method. The receiver's world model rolls K steps forward from its own state with T_{i,t} held as an input. The waypoints w are a K-step plan, so they carry the sender's future intention.
  - Late message: Not handled. Not found in the source.
- Relation to the claim:
  - (a) No.
  - (b) No.
  - (c) Partly. Decentralized agents share world-model latents and intentions, but no message is stale, the agents are not robots, and there is no confidence.
- Use for the design: The "error above a threshold triggers more communication" rule is a simple baseline for when to ask teammates. Their Table 1 metric (prediction accuracy vs lookahead with and without sharing) is a metric shape we can reuse.
- Quotes:
  - "If this error exceeds a predefined threshold c, the agent increase its communication range Gi,t (e.g., increase by 5 meters)" (Sec. 3.3)
  - "the consideration on the uncertainty during the information sharing is also worth to explore." (Sec. 5)
  - "we leverage the privileged information provided by CARLA ... such as location information and map topology to construct the BEVs." (App. E.2)

### Disentangled multi-agent world model for decentralized control, DMAWM (ICML 2026)

- Source read: NOT READ IN FULL. The poster page https://icml.cc/virtual/2026/poster/61713 names the paper "Learning Disentangled Multi-Agent World Model for Decentralized Control" (Di Xue, Jing Jiang, Shaowei Zhang, Wenhao Guo, Lei Yuan, Zongzhang Zhang, Yang Yu; Nanjing University). The paper copy is https://openreview.net/forum?id=nYyfpPubnW. OpenReview returned 403 and a challenge page to the fetch; I did not bypass it. arXiv title search and a web search found no open copy. PMLR gave no usable index. What I read: the abstract and lay summary on the ICML page, the full poster image (https://icml.cc/media/PosterPDFs/ICML%202026/61713.png), and the README of https://github.com/DiXue98/DMAWM.
- What it does: Under centralized training and decentralized execution, each agent module (recurrent model plus representation model) updates its own latent state from local observations. A shared environment module with a transformer interaction predictor generates the joint stochastic latents from the agents' deterministic states in imagination. KL losses align this joint prior with the factorized posterior of the agent modules, so that imagined rollouts respect the information limits of decentralized execution. Policies and critics train on imagined trajectories (DreamerV3 base).
- Results that matter to us: Poster table, final performance (win rate % or return): for example SMACv2 protoss_5_vs_5 77.0 vs MAMBA 51.4 and MAPPO 16.9; Melting Pot Coop Mining 405.7 vs MAPPO 6.6. Disentanglement probe: prediction of an unobservable teammate's action from an agent's latent transition is 42.3% for DMAWM, 40.0% for the observation-only baseline, 85.0% for MAMBA. Wall-clock time is "comparable to MAPPO" (poster).
- Confidence: Not seen in the abstract, poster, or README.
- Code, weights, licence: https://github.com/DiXue98/DMAWM, MIT licence. Weights: not stated.
- Check of our entry:
  - "Agent modules process local information; a shared environment module supports decentralized control in latent space": CONFIRMED, with a correction: the environment module is used only in imagination during training. At execution, each agent acts on its own latent with no communication.
  - "No delay treatment in the snippet": CONFIRMED. No messages exist at execution, so delay does not apply.
  - Missing facts: name DMAWM; tests SMAC, SMACv2, Melting Pot (Melting Pot is vision-based); code exists under MIT.
- Relation to the claim:
  - (a) No.
  - (b) No.
  - (c) Partly. It shows how to keep a teammate model inside a learned world model without communication at execution. It has no messages, no planner at test time (policy only, as far as I could read), and no robots.
- Use for the design: A no-communication baseline that still models teammates in imagination. The leakage probe (predict an unobservable teammate's action from one agent's latent) is a useful check if our world model must not depend on fresh teammate data.
- Quotes:
  - "agent modules independently process local information to form a factorized latent representation." (ICML abstract)
  - "requiring no communication or access to teammates' mental models in real time." (ICML lay summary)
  - "imagined rollouts respect the information constraints of decentralized execution instead of relying on latent-state communication" (README, Overview)

### DWM-RO (2025; v3 June 2026)

- Source read: https://arxiv.org/pdf/2511.05972 (v3, 11 Jun 2026). All text, Sections I to VI; 13,277 words in the file. There is no appendix.
- What it does: Each FBS-FUE pair in a simulated SWIPT satellite-terrestrial network is an agent with its own RSSM world model (256-dim deterministic state, 32-dim stochastic state). The observation is local channel state, interference, last harvested power, last rate, and violation flags. An actor-critic trains in imagination (H = 5). A learned offloading gate decides each slot whether to send the agent's latent to the base-station edge server. The server subtracts the group mean of the offloaded latents and returns the residual; the agent acts on it with its own policy.
- Results that matter to us: Spectral efficiency 0.62 bps/Hz vs 0.46 for Pure DWM (34.7% gain); violation rate 0.44% vs 0.74% (Fig. 8). With K = 10, violation rate just under 20% vs over 70% for MAPPO (Fig. 9). Action correlation drops from 0.771 to -0.063 (Fig. 5). Offload rate about 33% at K = 2 and near 100% at K = 10. RSSM observation NRMSE below 0.13 for H at most 5 and 0.46 at H = 20 (Fig. 10).
- Confidence: The paper names interference and reconstruction error "uncertainty indicators". It does not calibrate them and does not test them as uncertainty.
- Code, weights, licence: Not stated.
- Check of our entry:
  - "Each agent has a world model and learns in imagination": CONFIRMED (Sec. IV-A).
  - "an uncertainty gate (interference and reconstruction error) triggers edge coordination": CONFIRMED, with the exact rule below.
  - "Domain: satellite-terrestrial wireless networks, not robots": CONFIRMED.
  - "Teammate model and delay are not described": CONFIRMED for a teammate model. Delay is discussed: the round trip is 0.2 ms inside a 1 ms slot, and the paper argues the channel change is negligible (rho about 0.99996). There is no delay model and no delay test.
- Extra check 2 ("DWM-RO gates coordination on reconstruction error"): PARTLY CORRECT. The gate is a learned stochastic policy, not a threshold on reconstruction error. Exact rule: u_k(t) = [I_k^total(t), E_k^rec(t)], with I_k^total = I_k^co + I_k^sat and E_k^rec(t) = ||o_hat_k(t) - o_k(t)||_2^2 (Eq. 39). The decision is sampled as D_k(t) ~ pi_k^gate(. | u_k(t)), a two-layer MLP with hidden size 64 trained as an actor-critic (Algorithm 1, line 5). The gate reward is r_k^local(t) if D_k(t) = 0, and r_k^dec(t) - c if D_k(t) = 1, with c > 0 a communication cost (Eq. 40). If D_k(t) = 1, the action is pi_k(d_k(t), z_k(t) - z_bar(t)), where z_bar is the mean of the offloaded latents (Eq. 38, 42, 43). The correct statement: "DWM-RO samples coordination from a learned gate whose inputs are total interference and world-model reconstruction error."
- Relation to the claim:
  - (a) No.
  - (b) No.
  - (c) No. Not robots, no stale messages, no planner at test time, and the "uncertainty" is not calibrated.
- Use for the design: Nothing direct. At most, the reconstruction error of the world model as a cheap input to a "trust or ask" decision, as a weak baseline against a calibrated confidence.
- Quotes:
  - "The gate bases its decision on uncertainty indicators which are defined as uk (t) = [Iktotal (t), Ekrec (t)]" (Sec. IV-B)
  - "The offloading round-trip is designed to complete well within a single time slot." (Sec. IV-D)
  - "This metric is logged for analysis but not directly used in training, as the gate learns from the actual rewards received." (Sec. IV-B)

### SEER (2026; NeurIPS 2026)

- Source read: https://arxiv.org/pdf/2611.30310 (v1, 23 Nov 2026; PDF header "Technical Report, LeapWing AI, August 2026"; arXiv comment "NeurIPS 2026"). All main text, appendices A.1 to A.7; 12,346 words in the file.
- What it does: Robots upload egocentric RGB observations with timestamps to an anonymous FIFO pool (1,024 records). For each robot, retrieval samples K = 8 observations with weight (1 - eps) exp(gamma_T (S_T - 1)) exp(gamma_S (S_S - 1)) + eps, where S_T = 1 - (t - tau)/T and S_S is channel-wise SSIM of visual features (Eq. 3 to 5). SEER-World, a V-JEPA style action-conditioned latent predictor, encodes the context. It predicts one next latent for each of FORWARD, LEFT, RIGHT, and a projector turns these into soft tokens for a VLN agent (StreamVLN 7B or Qwen3.5-4B). Each robot's VLN policy picks its own action.
- Results that matter to us: Paired-R2R, same scene with intersection: CSR 31.2% to 35.9% (StreamVLN) and 18.1% to 23.9% (Qwen3.5-4B) (Table 2, App. A.7). Single-agent R2R-CE SR 56.9% to 58.1% (StreamVLN) (Table 1). LIDA (action recovery from latent transitions) 95.4% vs 78.2% for V-JEPA2 (Table 3). Real deployment: AgileX LiMO Pro and Unitree Go2; one RTX 4090 workstation runs the pool, retrieval, SEER-World, and the VLN models; open-loop velocity commands; camera thread about 10 Hz (App. A.6). No latency number for the loop.
- Confidence: None.
- Code, weights, licence: Not stated (no link on the PDF or the arXiv page).
- Check of our entry:
  - "Robots pool egocentric observations into a shared memory, retrieve context by spatio-temporal similarity, and encode it with a predictive latent world model for decentralized navigation": CONFIRMED, with a correction: in the real deployment all computation runs on one server, so "decentralized" means separate policies, not separate computers.
  - "The abstract does not treat delay or teammate policy": CONFIRMED. The body treats age only as a retrieval weight; it does not model delay or a teammate policy.
  - "No code link": CONFIRMED.
  - Venue NeurIPS 2026: CONFIRMED by the arXiv comment only; the PDF says "Technical Report".
- Relation to the claim:
  - (a) No. It predicts latent effects of discrete motions, not object velocity.
  - (b) No.
  - (c) Partly. Robots share timestamped images and down-weight old views by age. They do not move an old view forward in time, there is no confidence, and there is no planner (only one-step hints to a policy).
- Use for the design: An age-weighted retrieval baseline: "trust an old teammate view less by a fixed decay of its age". This is the uncalibrated counterpart of our confidence-weighted trust. LIDA is a metric idea for checking that a latent captures action effects.
- Quotes:
  - "The temporal similarity ST (n, t) is defined as ST (n, t) = 1 − (t − τn )+ / T" (Sec. 3.2.1)
  - "A remote workstation with an NVIDIA RTX 4090 runs the shared pool, retrieval, SEER-World, and downstream navigation models." (App. A.6)
  - "our paired-R2R evaluation is not intended to model full physical multi-robot coordination" (Sec. 4.1)

---

## Nearer works that the sources cite

1. Sun, Jiang, Qiu, Nobel, Kochenderfer, Schwager, "Conformal prediction for uncertainty-aware planning with diffusion dynamics model", NeurIPS 2023 (cited by SeqWM). A planner with a learned dynamics model and a conformal (calibrated) uncertainty; nearer to (b) plus planning than any entry here.
2. Pretorius and others, 2020, "MACI" (cited by CALL). Agents share their imagined trajectories from a world model rollout; a form of forward-predicted messages.
3. Kim and others, 2020 (cited by CALL). Compresses an imagined trajectory into an intention message for all other agents.
4. Ding and others, "Multi-agent coordination via multi-level communication" (SeqComm), NeurIPS 2024 (cited by SeqWM). Sequential communication that SeqWM says reduces reliance on synchronization and improves robustness to packet loss.
5. Wang and others, "V2VNet: Vehicle-to-vehicle communication for joint perception and prediction", ECCV 2020 (cited by SEER). Shared perception and motion prediction across vehicles; check it for message delay handling.

## Open questions for the authors

1. SeqWM already replaces a failed message with the sender's earlier forward prediction inside an MPPI planner on real robots. Does the design need a SeqWM-style cache as a named baseline arm for claim (c), and must the claim text say what our method adds beyond it (calibrated confidence, image input, age beyond one step)?
2. SeqWM's cache covers a one-step loss. Should our stale-message tests start at an age of 1 step to match SeqWM, or only test larger ages where SeqWM gives no evidence?
3. SEER down-weights old observations by a fixed age decay. Should the design include a fixed age-decay trust as a control, to show that the calibrated confidence, not the age alone, causes the gain?
4. DMAWM is fully decentralized with no messages. Should a "no messages" arm be part of the controls, to bound the value of the stale messages?
5. DMAWM was read only in part. Does the team have access to the OpenReview PDF, so that a reader can confirm whether it plans at test time or has any uncertainty?
