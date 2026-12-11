# C1b. Communication delay, second half: control and collaborative perception

Reader: one agent, 2026-12-10. Source: `part_C_teams_and_world_models.md`, lines 25 to 42.

| Entry | Read | Our entry | Threat to a claim part |
|---|---|---|---|
| Herald (2026) | FULL | CORRECTED | high, part (c) |
| Safe distributed control with delays (2024, IEEE T-VT 2025) | FULL | CORRECTED | low, part (c) |
| SyncNet (ECCV 2022) | FULL | CORRECTED | low, parts (b) and (c) |
| V2X-ViT (ECCV 2022) | FULL | CONFIRMED | none |
| FFNet (NeurIPS 2023) | FULL | CORRECTED | low, parts (a) and (c) |
| CoBEVFlow (NeurIPS 2023) | FULL | CONFIRMED | low, parts (a) and (c) |

## Extra check: what each work moves forward in time

| Work | What it moves forward | By what | Uncertainty on the motion | Uncertainty weights the fusion | Delay settings | Planner or learned world model after fusion |
|---|---|---|---|---|---|---|
| Herald | A lost teammate message (a latent state of 32 categorical variables and an action) | A learned Mamba-3 tracker plus an attention predictor | Yes: a confidence c in (0, 1] for each rebuilt message, trained to match exp(-reconstruction loss). No calibration test. | Yes: log(max(c, eps)) is an additive bias on the attention score of the frozen communication Transformer | Packet loss, not delay. Bernoulli p = 0.9 by default, 0.6 to 0.975 in Fig. 5a, Gilbert-Elliott in Fig. 5b. Mean gap 1/(1-p) steps. No ms. | Yes: the frozen MAS is a world-model MARL system (Egorov and Shpilman, RSSM of DreamerV2). The actor acts on the world-model state. No planner at execution. |
| Ballotta and Talak | The relative state of each neighbor robot | A learned LSTM predictor on time-stamped past states, past actions, and age of information | No. Section VII names prediction uncertainty as future work. | No | Delay in steps, δ ~ Pois(c_del |N_i|), Ts = 0.03 (no unit stated). c_del in {0.2, 0.5, 0.8} (single integrator), 0.5 to 1.2 (Dubins). Messages older than 5 or 10 steps are dropped. | No world model. A GNN safety controller adds a correction to a nominal controller. |
| SyncNet | A full BEV feature map and its collaboration attention map | A learned dual-branch pyramid LSTM on k = 3 past frames, then a gate | Partly: a learned "confidence matrix" per cell, conditioned on the latency. No supervision of it and no calibration test. | Yes, in part: the matrix blends the estimated and the stale feature. The estimated attention map weights the fusion. | 1 to 10 frames. V2X-Sim records at 5 Hz, so 1 frame is 200 ms (my inference). Training: curriculum to 10, then exponential with mean 5. | No. Detection only. |
| V2X-ViT | Nothing is moved by object motion. The ego pose change warps the received feature map. | A spatial warp for ego motion, plus a delay-aware positional encoding added to the features | No | No | 100 ms in the Noisy setting. Sweep 0 to 400 ms. Size test: fs/v + U(0, 200) ms, discretized to 10 Hz. | No. Detection only. |
| FFNet | A full BEV feature map of the infrastructure | A learned first-order time derivative of the feature (from 2 frames), applied linearly: F(t_v) = F(t_i) + (t_v - t_i) F' | No. A point estimate trained with a cosine loss. | No | 100 to 500 ms. On DAIR-V2X the latency is simulated as k x 100 ms by frame replacement. Training uses k in [1, 2]. | No. Detection only. |
| CoBEVFlow | The sparse BEV features inside each region of interest (each detected box) | A BEV flow map from box tracklets. Multi-head attention with a time code predicts each box position and yaw at the ego time. | No. The flow is trained with MSE. | No. Fusion is a multi-scale max. | IRV2V: 100 ms ideal interval, shift U(-50, 50) ms, jitter U(-10, 10) ms. Benchmarks: binomial frame intervals with an expectation of 0 to 500 ms. | No. Detection only. |

None of the six works gives a calibrated uncertainty on the motion of an object. Only Herald and, in part, SyncNet use a learned confidence to weight the fusion. Only Herald has a learned world model after the fusion.

## Herald (2026)

- Source read: https://arxiv.org/pdf/2611.41454 (v1, 30 Nov 2026). All of Sections 1 to 6, Table 1, Figs. 1 to 6. About 12,500 words. I viewed page 11 as an image to read Table 1 and Fig. 2.
- What it does: Herald is a receiver-side module that retrofits a communicative MARL team, trained under ideal communication, with resilience to extreme packet loss and to manipulated messages. The base team is the world-model MARL framework of Egorov and Shpilman (AAMAS 2022), built on the RSSM of DreamerV2; each message is the latent state (32 categorical variables of 32 classes) and the action of the previous step. A Mamba-3 tracker (two blocks, 1.37M parameters) keeps a team-level state from the received messages and the gap since the last reception. A predictor rebuilds each lost message as soft categorical distributions and outputs a confidence. A verifier scores each received message and rejects it below a threshold of 0.5. Training is two-stage distillation from the frozen team: off-policy on 240 clean episodes with synthetic loss, then on-policy (DAgger) on 240 episodes with Herald in the loop.
- Results that matter to us: Table 1, p = 0.9, 1000 episodes, Wilson 95% CI. Herald recovers 92.1% of the ideal win rate on average. On corridor: Ideal 57.9, Herald 52.5, MATCH 41.7, MARO 41.6, ZOH (hold the last message) 16.5, Mask-out 13.5. Fig. 2 ablation on corridor: without the confidence loss 50.5 against 52.5 for full Herald; the error bars overlap. Fig. 3: a Transformer tracker reaches 53.4% but costs 2.42 GFLOPs per step, 19.7 times Mamba-3. No hardware or wall-clock time is stated.
- Confidence: yes. The predictor outputs c in (0, 1] for each rebuilt message. The target is exp(-reconstruction loss), with an MSE loss (Eq. 29). The confidence becomes an attention bias log(max(c, eps)) in every attention layer of the frozen communication module (Eqs. 16 and 17). The paper does not test calibration. The verifier also uses the entropy of its reference distribution as an input.
- Code, weights, licence: not stated. No code link in the source.
- Check of our entry:
  - "uses a Mamba-3 state-space model to predict latent dynamics, rebuild lost packets, and filter manipulated packets": CONFIRMED.
  - "retrofits a pre-trained system with no parameter change": CONFIRMED.
  - "Tests on SMAC with packet loss up to 90%": PARTLY. The default is 90%. Fig. 5a tests up to 97.5%, and Fig. 5b tests bursty Gilbert-Elliott loss.
  - "No uncertainty estimate is mentioned": WRONG. The predictor outputs a confidence that weights the attention (Sec. 3.1.3, Eqs. 14 to 17, Eq. 29).
  - "no code link": CONFIRMED.
  - Not in our entry: the base team plans with a learned world model (MAMBA, DreamerV2 RSSM). This fact raises the threat to part (c).
- Relation to the claim:
  - (a) No. The messages are learned latent states, not images, and the work estimates no velocity.
  - (b) No. The confidence is on a rebuilt latent message, not on the velocity of an object from a camera, and it has no calibration test.
  - (c) Partly, and near. A decentralized team with a learned world model fills missing teammate messages with a learned dynamics model and weights them by a learned confidence. It does not handle delay with a known age, it has no velocity, and no control shows calibration as a cause.
- Use for the design: a baseline in the method family (confidence-biased attention over predicted messages). A method choice: the attention bias log(max(c, eps)) is a simple way to let confidence weight fusion. A metric: Wilson 95% CI over 1000 fixed-seed episodes.
- Quotes:
  - "Along with each prediction, the predictor also outputs a confidence estimate that regulates how much the prediction can be relied upon." (Sec. 1)
  - "Lcfd encourages the predicted confidence to reflect the actual reconstruction quality" (Sec. 3.2.1)

## Safe distributed control with delays (Ballotta, Talak), arXiv 2024, IEEE T-VT 2025

- Source read: https://arxiv.org/pdf/2402.09382 (v4, 20 May 2025, accepted in IEEE Transactions on Vehicular Technology). All of Sections I to VIII and Appendices A and B. About 12,600 words. I viewed page 10 as an image to read Fig. 6.
- What it does: the paper defines a distributed control barrier function (CBF) and proves that local safety of each robot gives safety of the team (Theorem 11). A GNN learns the CBF and a corrective controller that adds to a nominal goal-reaching controller. Under delay, each robot j sends its state, its last action, and a time stamp. A 4-layer LSTM predictor at robot i maps the received history and its age of information to the current relative state, and the controller uses that estimate. The predictor and the CBF and controller train in alternation on simulated trajectories, because joint training failed.
- Results that matter to us: 10 robots in a 3 x 3 plane, collision at 0.1, Rc = 1, 100 Monte Carlo runs. Fig. 6a (single integrator), safety rate read from the plot: with the predictor about 0.99, 0.98, 0.93 at c_del = 0.2, 0.5, 0.8; without it about 0.60, 0.45, 0.38. Fig. 6b (Dubins car): with the predictor about 0.89 to 0.68, without it about 0.82 to 0.37 over c_del 0.5 to 1.2. Training takes about 5 hours on one NVIDIA RTX A4000 (single integrator).
- Confidence: no. Section VII names "embedding prediction uncertainty" as future work.
- Code, weights, licence: code at https://github.com/lucaballotta/macbf-gnn (footnote 3). The README gives train and test commands. The repository has no licence file (I checked the full git tree, 42 entries). Weights: not stated.
- Check of our entry:
  - "defines a distributed control barrier function and learns a safe controller with a graph neural network": CONFIRMED.
  - "A predictor estimates the current state of nearby robots from received data and its age of information": CONFIRMED.
  - "Tests: simulated multi-robot collision avoidance": CONFIRMED (single integrator and Dubins car, 2D).
  - "The baseline is a learned controller that ignores delay": CONFIRMED.
  - "No code link": WRONG. The code is at https://github.com/lucaballotta/macbf-gnn (Sec. VI-A, footnote 3).
  - Year: arXiv 2024; the journal version is IEEE T-VT 2025.
- Relation to the claim:
  - (a) No. The robots exchange true states; no image model.
  - (b) No. No uncertainty.
  - (c) Partly. Robots move stale teammate states forward with a learned model and the age of information, but with no confidence, no camera, and no world model.
- Use for the design: a method choice (send the last action and a time stamp with the state, and feed the age of information to the predictor). A failure fact: the authors state that the predictor is "a serious bottleneck for safety" for more complex dynamics.
- Quotes:
  - "the current state of nearby robots is predicted from received data and age-of-information." (Abstract)
  - "This could involve a different predictor architecture or embedding prediction uncertainty, such as via Gaussian Processes or Stochastic Barrier Functions [26]." (Sec. VII)

## SyncNet (Lei, Ren, Hu, Zhang, Chen), ECCV 2022

- Source read: https://arxiv.org/pdf/2207.08560 (v4, 25 Jul 2022). All of Sections 1 to 5, Algorithm 1, Table 1, Figs. 1 to 11. About 7,000 words. The paper has no appendix.
- What it does: SyncNet is a latency compensation module for intermediate-feature collaborative 3D detection from LiDAR. From the k = 3 latest received feature maps of a teammate and the current ego feature, a dual-branch pyramid ConvLSTM estimates both the current feature map and the current collaboration attention map. A time modulation step computes a per-cell confidence matrix from the estimate, the latest stale feature, and the latency, and blends the estimate with the stale feature. The fusion is DiscoNet; SyncNet also plugs into V2VNet and a Transformer fusion. The loss supervises the output, the fused feature, the estimated feature, and the estimated attention.
- Results that matter to us: V2X-Sim, about 2.67 agents per sample, LiDAR at 5 Hz recording. DiscoNet + SyncNet beats DiscoNet by up to 15.6% / 12.6% in AP@0.5 / AP@0.7, and stays above no collaboration up to 10 frames of latency (Fig. 6). Table 1, full model: 59.7 / 51.2 at τ = 1, 56.1 / 48.8 at τ = 5. A late-fusion Kalman filter baseline is in Fig. 6. Training on one NVIDIA RTX 3090. No inference time is stated.
- Confidence: partly. The time modulation has "a confidence matrix to reflect the estimation uncertainty level of each spatial region". It is a sigmoid output of a small CNN with no direct supervision and no calibration test.
- Code, weights, licence: the paper gives https://github.com/MediaBrain-SJTU/SyncNet. The GitHub API reports the MIT licence. The README builds on the coperception repository. Weights: not stated.
- Check of our entry:
  - "aligns asynchronous features from several agents to a common time with joint estimation of features and attention weights plus time modulation": CONFIRMED.
  - "uses the history of received messages": CONFIRMED (k = 3 frames).
  - "Dataset: V2X-Sim": CONFIRMED (also in v4).
  - "Code: https://github.com/hhjj233/SyncNet": WRONG. That repository returns "Not Found" from the GitHub API. The paper gives https://github.com/MediaBrain-SJTU/SyncNet (MIT).
- Relation to the claim:
  - (a) No. It predicts a whole feature map from LiDAR features, not a typed object velocity.
  - (b) Partly, weak. A learned per-cell confidence gates the estimate, but it is not on velocity and has no calibration.
  - (c) Partly, weak. It moves stale features forward and weights them, but for detection only, with no planner and no world model.
- Use for the design: a baseline in the feature-prediction family. A data set (V2X-Sim). A fact for the design: the authors aim at detection, not at a correct state estimate (quote below).
- Quotes:
  - "a confidence matrix to reflect the estimation uncertainty level of each spatial region" (Sec. 3.2)
  - "unlike standard prediction, our goal is to maximize the final perception performance, instead of precisely estimating the current state." (Sec. 2.3)

## V2X-ViT (Xu and others), ECCV 2022

- Source read: https://arxiv.org/pdf/2203.10638 (v3, 8 Aug 2022). All of Sections 1 to 5 and Appendices A to D. About 10,500 words. The text extraction lost part of Sec. 3.2; I read pages 8 and 9 again with a second extraction.
- What it does: V2X-ViT fuses intermediate LiDAR features (PointPillars) from vehicles and infrastructure with a Transformer for 3D vehicle detection. A spatial-temporal correction module warps each received feature map from the past ego pose to the current ego pose. A delay-aware positional encoding (a sinusoid of the delay through a learned linear map) is added to each agent feature to handle "object motions during the delay-induced time lag". Heterogeneous multi-agent attention and multi-scale window attention handle agent types and pose error. The authors build V2XSet in CARLA with OpenCDA (11,447 frames, 2 to 7 agents, 10 Hz).
- Results that matter to us: Table 1, Noisy setting (100 ms, pose noise 0.2 m and 0.2°): AP@0.7 0.614 against 0.541 for DiscoNet and 0.402 for no fusion. Table 3, AP@0.7 without / with the delay encoding: 0.639 / 0.650 at 100 ms, 0.458 / 0.478 at 400 ms. Table T3: AP@0.7 falls from 0.693 (objects below 20 km/h) to 0.488 (above 40 km/h). Table 4: 57 ms inference on a Tesla V100, 28 ms for the 1-layer variant.
- Confidence: no uncertainty on motion or delay. The detection head gives an object score only.
- Code, weights, licence: https://github.com/DerrickXuNu/v2x-vit, MIT licence (GitHub API). The README links pretrained weights on Google Drive and states that new work moves to OpenCOOD.
- Check of our entry:
  - "A transformer handles asynchronous sharing, pose error, and agent heterogeneity": CONFIRMED.
  - "A delay-aware positional encoding conditions the features on the time delay": CONFIRMED.
  - "Dataset: V2XSet, simulated in CARLA with OpenCDA": CONFIRMED.
  - "At 400 ms delay the encoding raises AP@0.7 from 0.458 to 0.478": CONFIRMED (Table 3).
  - "Code: https://github.com/DerrickXuNu/v2x-vit": CONFIRMED.
- Relation to the claim:
  - (a) No. It estimates no velocity.
  - (b) No. No uncertainty.
  - (c) No. It does not move objects forward; it gives the network the delay and lets attention adapt. Detection only.
- Use for the design: a baseline of the "delay as an input" family. A metric fact: AP by object speed (Table T3) shows that delay hurts fast objects most, which is the case our velocity method must win.
- Quotes:
  - "another type of local misalignment, arising from object motions during the delay-induced time lag, also needs to be considered." (Sec. 3.2)
  - "The time delay is set to 100 ms for all the evaluated models" (Sec. 4.2)

## FFNet (Yu and others), NeurIPS 2023

- Source read: https://arxiv.org/pdf/2303.10552 (v1, 19 Mar 2023, the entry link). All of Sections 1 to 5 and Appendices A to E. About 10,000 words. The FFNet README states that the NeurIPS 2023 paper is https://arxiv.org/abs/2311.01682, so I also read its Sections 3.2 to 5 and Tables 1 and 2 (about 10,400 words in all; I did not read its appendix in full).
- What it does: the infrastructure sends a "feature flow": its current BEV feature map and a learned first-order time derivative of that map. A SECOND backbone computes the derivative from two consecutive infrastructure point clouds. The vehicle predicts the infrastructure feature at its own time by linear extrapolation, F(t_v) = F(t_i) + (t_v - t_i) F', then warps it to its frame and fuses it by concatenation and a conv block. Stage 1 trains the fusion detector without latency. Stage 2 trains the derivative generator self-supervised with a cosine loss against the real feature k frames later, with k in [1, 2]. The NeurIPS version adds an attention mask and quantization (FFNet-C1, 1.7 x 10^4 bytes).
- Results that matter to us: DAIR-V2X, Car class, BEV mAP@0.5. Table 2: FFNet 63.54 at 0 ms and 63.20 at 200 ms; without prediction 57.93 at 200 ms. At 500 ms FFNet drops 4.39 points and the version without prediction drops 9.38 (Sec. 4.3). NeurIPS Table 1 at 200 ms: FFNet 63.20, early fusion 61.08, DiscoNet 58.20, V2VNet 56.02, PointPillars 52.24. Cost 1.2 x 10^5 bytes against 1.4 x 10^6 for raw points. The latency on DAIR-V2X is simulated in steps of 100 ms by frame replacement. Training on one NVIDIA GeForce RTX 3090. No inference time is stated.
- Confidence: no. The derivative is a point estimate.
- Code, weights, licence: https://github.com/haibao-yu/FFNet-VIC3D. The README links trained weights on Google Drive (DAIR-V2X and V2X-Seq-SPD) and evaluation through OpenDAIRV2X. The repository has no licence file (full git tree, 407 entries) and GitHub detects no licence. Its setup.py is the MMDetection3D file and declares "Apache License 2.0"; that is the licence of the upstream codebase, not a licence statement by the FFNet authors.
- Check of our entry:
  - "The infrastructure sends a feature flow: the feature and its first-order time derivative": CONFIRMED.
  - "The vehicle uses the flow to predict aligned features at its own time": CONFIRMED (linear extrapolation, Eq. 3).
  - "Dataset: DAIR-V2X, asynchrony above 200 ms": CONFIRMED for v1 ("when temporal asynchrony exceeds 200ms"). The NeurIPS abstract instead says "covers all latency in one model".
  - "Code: https://github.com/haibao-yu/FFNet-VIC3D": CONFIRMED.
  - "NeurIPS 2023" with the link 2303.10552: WRONG pairing. The NeurIPS 2023 paper is arXiv 2311.01682, "Flow-Based Feature Fusion for Vehicle-Infrastructure Cooperative 3D Object Detection". 2303.10552 is the earlier preprint with another title.
- Relation to the claim:
  - (a) Partly, weak. It learns a time derivative of a feature map from two frames, which is a dense velocity in feature space, but from LiDAR and with no typed per-object output.
  - (b) No. No uncertainty.
  - (c) Partly, weak. It moves stale features forward to the receiver time, but in a one-way infrastructure-to-vehicle link, for detection only.
- Use for the design: a candidate baseline, as the brief says. The method is a linear extrapolation that is simple to reimplement; the licence of the code is not stated. A method choice: self-supervised training of the motion term from future frames, with no labels.
- Quotes:
  - "we use the simplest first-order expansion to represent the continuous feature flow over time" (Sec. 3.2, v1)
  - "we simulate a latency of k ∗ 100ms by replacing the first k frames of the infrastructure frame with current infrastructure frame for each pair." (Sec. 4.1, NeurIPS version)

## CoBEVFlow (Wei and others), NeurIPS 2023

- Source read: https://arxiv.org/pdf/2309.16940 (v2, 9 Oct 2023). All of Sections 1 to 6 and Appendices A to C. About 8,300 words. The text extraction scrambled the columns of Tables 3 and 4, so I use only numbers that the text states or that are in clean tables.
- What it does: each agent sends a sparse BEV feature map (features inside detected boxes only) and its set of boxes (ROIs). The receiver matches boxes across the irregular past messages of a sender with a greedy matcher, which gives tracklets. Multi-head attention, queried by a sinusoidal code of the target time, predicts each box position and yaw at the ego time. The box motions become a per-cell BEV flow map, and the features inside each box move to the new position; the background stays still. Fusion is a multi-scale max. The ROI generator and the flow model train apart; the flow uses an MSE loss.
- Results that matter to us: IRV2V at an expected interval of 300 ms, CoBEVFlow beats the best baseline by 23.3% and 35.3% in AP@0.50 and AP@0.70; at 500 ms by 30.3% and 28.2% (Sec. 5.2). Over all asynchrony levels it loses only 4.94% and 14.0%. Table 2 ablation, AP@0.50 / AP@0.70 at 300 ms: warp boxes with the same matcher 0.764 / 0.611; warp features 0.831 / 0.757. Table 5, V2XSet AP@0.70: 0.776 at 300 ms and 0.713 at 500 ms. No hardware or inference time is stated.
- Confidence: no. The flow is a point estimate. The only score is the class confidence of each ROI, used for a threshold and NMS.
- Code, weights, licence: https://github.com/MediaBrain-SJTU/CoBEVFlow, MIT licence (README badge and GitHub API). The README says the IRV2V data set is "Coming Soon!". Weights: not stated.
- Check of our entry:
  - "A BEV flow (a motion vector for each region of interest) moves the received features to the current time": CONFIRMED, with one detail. The flow is a motion vector for each grid cell; the cells take the motion of their box.
  - "It handles irregular, continuous time stamps": CONFIRMED.
  - "Datasets: IRV2V (new, synthetic) and DAIR-V2X": CONFIRMED. Appendix C adds V2XSet.
  - "Delay in IRV2V: 100 ms ideal interval, agent shift U(-50, 50) ms, jitter U(-10, 10) ms": CONFIRMED.
  - "in benchmarks a binomial interval up to 500 ms": CONFIRMED (the expectation of the interval is 0 to 500 ms).
  - "Baselines: single agent, Late Fusion, V2VNet, V2X-ViT, DiscoNet, Where2comm, Where2comm+SyncNet": CONFIRMED.
  - "The flow is a point estimate trained with MSE, with no confidence output": CONFIRMED (Sec. 4.5).
  - "Code: https://github.com/MediaBrain-SJTU/CoBEVFlow": CONFIRMED.
- Relation to the claim:
  - (a) Partly. It estimates the motion of each object (box) from past messages, but with a small attention model on box tracks, not an image decision model, and with no velocity output.
  - (b) No. No uncertainty.
  - (c) Partly, weak. It moves stale object information forward with an object motion estimate, but for detection only, with no confidence and no planner.
- Use for the design: the nearest perception baseline for "move each object forward by its own motion". A method choice: the ablation favors moving features over moving boxes. A data set: IRV2V, if the authors release it.
- Quotes:
  - "MSE loss is used for flow estimation." (Sec. 4.5)
  - "Warping the features outperforms warping the boxes directly a lot" (Sec. 5.4)

## Nearer works that the sources cite

- Santos and others, "Centralized training with hybrid execution in multi-agent reinforcement learning via predictive observation imputation", Artificial Intelligence 348, 2025 (MARO, cited by Herald). Herald states that MARO trains an LSTM predictor of the missing team state "under a Gaussian predictive likelihood loss", so it may output a variance on the predicted teammate state.
- Shi, Liu, Sun, Zheng, Dong, "Robust model-based MARL via masked cross-agent completion under observation loss", Sci. China Inf. Sci. 69, 2026 (cited by Herald). A model-based MARL team that completes missing teammate information.
- Ding and others, "Communication-efficient multi-agent reinforcement learning with spatiotemporal information hub", AAAI 2026 (MATCH, cited by Herald). A Transformer predictor that interpolates missing packets; second best in Herald Table 1.
- Mathiesen, Calvert, Laurenti, "Safety certification for stochastic systems via neural barrier functions", IEEE Control Syst. Lett. 7, 2023 (cited by Ballotta and Talak as a way to add prediction uncertainty to the CBF controller).
- Hu, Fang, Lei, Zhong, Chen, "Where2comm: Communication-efficient collaborative perception via spatial confidence maps", NeurIPS 2022 (cited by FFNet and CoBEVFlow). A spatial confidence map in collaborative perception; it selects what to send, not how far to trust a moved object.

## Open questions for the authors

1. Herald already weights predicted teammate messages by a learned confidence inside a world-model MARL team. Must claim (c) now rest on the velocity, the calibration, and the causal controls, and should the paper name Herald as the nearest prior work?
2. Herald has no public code. Is a reimplementation of its confidence bias (log(max(c, eps)) on the attention score) a required baseline, or is a citation enough?
3. The FFNet code has no licence file. Do we ask the authors for a licence, use only a reimplementation of the linear first-order extrapolation, or drop FFNet as a baseline?
4. These works test delays of 100 to 500 ms (perception) or 1 to 10 steps. Which delay range in ms and in steps does our design use, so that the baselines are compared at the same settings?
5. CoBEVFlow shows that moving features beats moving boxes. Does our design move features, boxes, or world-model states with the velocity? The design must state this before the baseline set is fixed.
