# Group C1a: learned methods for communication delay (first half)

Reader: one agent, 2026-12-10. Source of the entries: `part_C_teams_and_world_models.md`, lines 5 to 24.
Each PDF came from arXiv and was converted with `pdftotext`. For Decoupled Delay Compensation, the
result figures are raster images, so I rendered pages 6 and 7 to PNG and read the axes from the images.

| Entry | Read | Our entry | Threat to a claim part |
|---|---|---|---|
| Delay-Aware MARL (2020) | FULL | CORRECTED | none |
| Delay-aware MARL for CACC (2024) | FULL | CONFIRMED | none |
| DACOM (2023) | FULL (main text; the arXiv v1 PDF has no appendix) | CORRECTED | none |
| CoDe (2025) | FULL (main text; the arXiv v1 PDF has no appendix) | CORRECTED | low, (c) |
| CDCMA (2026) | FULL (main text, Appendix B, D.3, D.4, E.1 to E.7; proofs C and D.1, D.2 not read line by line) | CONFIRMED | low, (c) |
| Decoupled Delay Compensation (2026) | FULL | CONFIRMED | high, (c) |

## Check list for claim part (c)

All six works use simulator state vectors as input. None uses a camera or an image. None runs on a
physical robot. None uses a planner or a search.

| Work | Perception model | Explicit velocity | Confidence or uncertainty | Learned world model | Planner or search | Robots | Images | Kalman or classical comparison | Delay settings |
|---|---|---|---|---|---|---|---|---|---|
| Delay-Aware MARL | no | velocity is a raw state input in MPE and traffic; not estimated, not used to move data forward | no | no (model-free; model-based named as an alternative) | no | no (MPE particles, simulated cars) | no | no (Smith predictor, Artstein reduction, H-infinity named in the intro only) | 1 step at 0.1 s or 0.2 s; 0 to 10 steps; 0.2, 0.4, 0.6 s; traffic 0.4 and 0.8 s |
| Delay-aware MARL for CACC | no | speed and speed difference are state inputs; an analytic velocity model filters the action | no | no (the "model-based" part is an analytic velocity optimization model) | no (one-step choice between two candidate accelerations by the reward) | no (simulated platoon) | no | no | one setting: 0.5 s total, 0.1 s step, 5 steps |
| DACOM | no | predator-prey observation has relative velocities | no (the word "uncertainty" means unknown arrival time) | no | no | no | no | no (mentions a weighted moving average to estimate network delay, not state) | mean delay 10%, 30%, 50%, 70%, 90% of one step; example step 100 ms |
| CoDe | no | no | intent is a Gaussian latent for regularization; no confidence, no calibration | no (a seq-to-seq decoder predicts the agent's own future actions) | no | no | no | no | fixed 3 and 5 steps; Gaussian N(3,2) and N(5,2) steps; seconds not stated |
| CDCMA | no | prey velocity is an observation input; no velocity estimate is used to move data forward | no; CGDC is a learned utility score, not a probability | partly: OTG is a learned one-step observation-residual model rolled out H steps by the sender | no | no | no | no | integer 1 to 5 steps per link and send step; truncated normal with mean 1, 2, 3, 4; seconds not stated |
| Decoupled Delay Compensation | no | the communicated state vector can hold "position, velocity"; the Naive Kalman baseline is first-order kinematic | yes: Kalman covariance; not calibrated, not tested, not given to the policy | yes: GRU residual transition model, called a "world model" by the authors | no (MAPPO-style and QMIX policies) | simulated only (VMAS, MaMuJoCo Reacher and Walker2d) | no | yes: compares with a damped first-order kinematic Kalman filter ("Naive Kalman") and a standalone GRU | 0 to 12 steps (figure axes); fixed 6 and 12 steps in the window study; seconds not stated |

### Delay-Aware MARL (2020)

- Source read: https://arxiv.org/pdf/2005.05441 (v2, 29 Aug 2020). All sections I to VI and the
  appendix proof. 8,459 words with references.
- What it does: the paper defines the Delay-Aware Markov Game (DA-MG). It augments the state with
  the k-step buffer of actions that each agent has chosen but not yet executed. It proves that this
  augmented game gives the same Markov reward process as the delayed game. It trains DAMA-DDPG, a
  MADDPG variant with centralized critics and decentralized actors, on this augmented state. The tests
  use three MPE tasks and a four-car unsignalized intersection built on highway-env.
- Results that matter to us: in predator-prey (Table II), the gain from delay-awareness grows with
  delay and is larger than the gain from centralized training at 0.6 s. In the intersection, the
  delay-unaware MA-DDPG has less than 40% success at 0.8 s delay (Fig. 8). Speed and hardware: not
  stated.
- Confidence: none.
- Code, weights, licence: code at https://github.com/baimingc/delay-aware-MARL. Weights and licence
  not stated.
- Check of our entry:
  - "defines a Delay-Aware Markov Game that includes the delays of all agents": CONFIRMED.
  - "trains with centralized training and decentralized execution": CONFIRMED.
  - "models action delay and observation delay, not communication delay": WRONG in part. The method
    models action delay only, and cites [32] to say observation delay is the same problem (Sec. II-B).
    In the traffic test, the total delay is a sum that includes communication delay (Sec. V-B).
  - "tests use multi-agent particle environments and autonomous vehicle traffic scenarios": CONFIRMED.
  - Code link: CONFIRMED.
  - "The abstract does not name the baselines": the paper names DDPG, MA-DDPG, and DA-DDPG (Sec. V-A1).
- Relation to the claim: (a) no, it has no perception model. (b) no, it has no confidence. (c) no,
  it has no forward model of stale messages; it adds the pending actions to the policy input.
- Use for the design: the state-augmentation baseline (stale input plus pending actions). The delay
  values in seconds for cars (0.4 to 0.8 s) can anchor our step-to-second mapping.
- Quotes:
  - "For simplicity, we will focus on the action delay in this paper" (Sec. II-B).
  - "we approximately assume that the total delay time is the sum of all the components" (Sec. V-B).
  - "under 0.8 seconds delay, the success rate is less than 40% for the unsignalized intersection task" (Sec. V-B).

### Delay-aware MARL for cooperative adaptive cruise control (2024)

- Source read: https://arxiv.org/pdf/2404.15696 (v2, 12 May 2024). All sections I to VI. 6,387 words
  with references. The paper has no appendix.
- What it does: the paper defines a Multi-Agent Delay-Aware MDP (MADA-MDP) for a car platoon. It
  folds observation delay and action delay into one action delay. Each car has an attention policy
  (MLP encoder, two-head attention, MLP decoder) and a centralized critic (CTDE, DDPG-style update). An
  action filter computes a safe acceleration from an analytic velocity optimization model and keeps
  the action with the higher reward. The tests use Catchup and Slowdown scenarios with 5, 8, and 10 cars.
- Results that matter to us: the method has the best average reward in most settings (Table II) and
  the lowest collision count in Slowdown (Table I, Sec. V-C). The table text from the PDF is
  scrambled, so I do not copy cell values. Hardware: Intel Xeon Silver 4214R and an RTX 3090 for
  training (1M steps). Inference speed not stated.
- Confidence: none.
- Code, weights, licence: not stated.
- Check of our entry:
  - "extends the Delay-Aware Markov Game to a Multi-Agent Delay-Aware MDP for vehicle platoons": CONFIRMED.
  - "adds an attention policy and a velocity action filter": CONFIRMED (Sec. IV-B, IV-C).
  - "No code link was seen": CONFIRMED; the full text has no code link.
  - Added facts: one delay setting, 0.5 s total at a 0.1 s step (5 steps); baselines MADDPG,
    ConseNet, NeurComm.
- Relation to the claim: (a) no. (b) no. (c) no, it does not move stale data forward with a model.
- Use for the design: nothing beyond the delay values for cars.
- Quotes:
  - "we configure the total delay τ to be 0.5 seconds." (Sec. V-A)
  - "The simulation spans T = 60 seconds with an interaction period ∆t = 0.1 seconds" (Sec. V-B).

### DACOM (2023)

- Source read: https://arxiv.org/pdf/2212.01619 (v1, 3 Dec 2022; AAAI 2023). All main sections. 6,998
  words with references. The text cites an appendix (proofs, baseline table, delay distribution,
  traffic rewards), but the arXiv PDF does not contain it. I did not find another open copy in this pass.
- What it does: each agent has an Encoder, a TimeNet, an attention aggregator, and an ActorNet. The
  TimeNet takes the local observation and the network state and outputs a waiting time. The agent uses
  the messages that arrive within that time plus a buffer of the latest earlier messages. A
  centralized critic estimates a delay-aware value Q(O, Onet, A, D). The delay comes from a wireless
  model: bitrate from bandwidth and SINR, delay equals message size over bitrate.
- Results that matter to us: DACOM has higher normalized reward than the baselines at 30% mean delay
  (Fig. 3, Fig. 6). Above a 70% mean delay ratio, DACOM is close to MADDPG without communication
  (Fig. 5). In SMAC 3m and 8m, most delays are less than a step, so DACOM gains little. Hardware:
  trained on Intel Core i7-8700K CPUs. Inference speed not stated.
- Confidence: none.
- Code, weights, licence: not stated.
- Check of our entry:
  - Actor, TimeNet, attention aggregator, central critic: CONFIRMED.
  - "Delays are 10% to 90% of one step interval": CONFIRMED as the mean delay ratio.
  - "so a message never arrives more than one step late": WRONG as stated. The paper gives a mean,
    not a bound. A buffer keeps "the latest messages", and the agent can use them in a later step
    (Sec. "Architecture Design"). CoDe (Sec. "Introduction") states that DACOM assumes delays shorter
    than one decision interval.
  - Tests in particle games, traffic control, and StarCraft II: CONFIRMED.
  - "high-latency communication can be worse than no communication": CONFIRMED (Introduction).
- Relation to the claim: (a) no. (b) no. (c) no, it decides how long to wait and does not move old
  messages forward in time.
- Use for the design: a metric idea (reward against mean delay as a fraction of the step), and the
  finding that communication can hurt at high delay, which our no-message control must show.
- Quotes:
  - "with delays ranging from 10% to 90% of step intervals" (Introduction).
  - "the performance is even worse than in non-communication mechanisms in high-latency networks" (Introduction).
  - "A buffer is designed to store the latest messages" (Architecture Design).

### CoDe (2025)

- Source read: https://arxiv.org/pdf/2501.05207 (v1, 9 Jan 2025; AAAI 2025). All main sections. 6,049
  words with references. The text cites an appendix (pseudocode, new maps), but the arXiv PDF does not
  contain it.
- What it does: each agent encodes its history with a GRU and samples an intent vector from a Gaussian.
  A GRU decoder predicts the agent's own next K actions from the intent (inference loss). A continuity
  loss keeps adjacent intents similar. The receiver weights messages by attention between intents and
  then multiplies each weight by a decay γ_T to the power of the message age. The backbone is QMIX.
  Training uses zero delay; tests add the delay.
- Results that matter to us: under fixed delay 5, CoDe has 87.3 ± 4.9 win rate on 2s3z_vs_1ul against
  32.8 ± 5.4 for TarMAC (Table 1). CoDe is not best on every map: on 1o_2r_vs_4r at delay 3, NDQ has
  63.1 ± 7.4 and CoDe has 60.8 ± 7.5 (Table 1). The ablation shows that intent alignment matters more
  than timeliness alignment (Table 3). Speed and hardware: not stated.
- Confidence: no. The Gaussian intent has a KL term for diversity only.
- Code, weights, licence: not stated.
- Check of our entry:
  - Intent from future action inference, fusion by intent and timeliness: CONFIRMED.
  - Fixed and time-varying delay settings: CONFIRMED (fixed d_f; Gaussian N(µ, δ)).
  - "The abstract mentions three benchmarks and does not name them": the paper names SMAC, GRF, and
    Hallway. The delayed tests run in SMAC only (Tables 1, 2).
  - "No code link on the abstract page": the full text also has no code link.
  - Added facts: delay values 3 and 5 steps fixed, N(3,2) and N(5,2) time-varying; the delay unit is
    the decision interval; the receiver uses the message age.
- Relation to the claim: (a) no. (b) no. (c) partly in idea only: it sends a forecast of future
  behaviour so that a late message is still useful, but it has no velocity, no confidence, and no
  world model.
- Use for the design: a learned baseline that sends intent instead of state; a protocol detail (drop
  out-of-order messages, keep the newest).
- Quotes:
  - "Notably, we assume zero channel delays during training." (Method)
  - "Notably, the unit of delay is the decision time interval." (Fig. 1 caption)
  - "CoDe is limited by the length of future action prediction and struggles with more severe delays" (Conclusions).

### CDCMA (2026)

- Source read: https://arxiv.org/pdf/2604.03785 (v3, 27 Sep 2026). Sections 1 to 6, Appendix B
  (extended related work), D.3 (training scheme), D.4 (complexity), E.1 to E.7 (implementation, delay
  model, curves, delay-free, MMM2, OTG diagnostics, CGDC diagnostics). I read the proofs in C and D.1,
  D.2 by their statements only. 15,530 words with references.
- What it does: the paper defines a delayed-communication POMG and a gain-cost score (CGDC): the value
  gain of a delayed message over no message, minus a KL cost against the timely message. It bounds the
  return loss from delay by the accumulated KL gap. DCOS predicts CGDC per teammate and requests a
  message only if the score is positive. OTG, on the sender side, predicts teammate actions and a
  one-step observation residual, and rolls this out H steps to build a future-aware message. CAMA
  weights received messages by content attention times the stored CGDC score. Training is CTDE with a
  full critic and a gain critic.
- Results that matter to us: CDCMA has the best mean on all four tasks and all four delay levels
  (Table 1). On 1o_10b_vs_1r super_hard: CDCMA 73.44%, TGCNet 44.53%, CoDe 25.00%. On CN
  super_hard: CDCMA -1.89, CoDe -4.42. The prediction horizon is best at H = d_max = 5; H = 2·d_max is
  worse (Fig. 3b). Removing OTG gives the largest drop among module ablations (Fig. 3a). The decision
  KL gap on PP super_hard is 0.09 for CDCMA and 1.87 for DACOM (Fig. 4a). On MMM2 (Table 5), CDCMA
  wins in all five settings. Speed and hardware: not stated.
- Confidence: no. CGDC is a learned utility score used as an attention prior. The paper does not
  report a probability or test calibration.
- Code, weights, licence: not stated. The full text has no code link.
- Check of our entry:
  - Request when predicted CGDC is positive; predict future observations; attention fusion: CONFIRMED.
  - Integer delay 1 to 5 steps per pair and send step, PMF with four levels: CONFIRMED (truncated
    discrete normal; mean 1, 2, 3, 4; sigma 1.00, 0.80, 0.70, 0.70; Appendix E.2, Fig. 5a).
  - MPE CN and PP without teammate vision, SMAC 1o_2r_vs_4r and 1o_10b_vs_1r: CONFIRMED. Add MMM2
    in Appendix E.5.
  - Baselines CoDe, DACOM without TimeNet, TGCNet, T2MAC, SMS, G2ANet, ATOC: CONFIRMED. CoDe is a
    reimplementation; the others use official code.
  - Cites RDC (Fu and others, 2025) for stochastic individual observation delays: CONFIRMED (NeurIPS 38, 2025).
  - No code link: CONFIRMED.
  - Added facts: the agents do not observe the delay or the message age; the delay is bounded,
    discrete, and reliably delivered.
- Relation to the claim: (a) no. (b) no. (c) partly: it moves information forward with a learned
  dynamics model, but on the sender side, before the delay is known, with no velocity term, no
  uncertainty, no planner, and no images.
- Use for the design: a learned baseline for stale messages; the decision KL gap between timely and
  delayed messages as a metric; the delay PMF as a test protocol; the finding that the forecast horizon
  should match the delay.
- Quotes:
  - "OTG mitigates this temporal misalignment by constructing future-aware outgoing messages from predicted observations." (Sec. 4.3)
  - "CoDe uses framework-provided message ages; CDCMA does not." (Sec. 5.1)
  - "Our study assumes bounded, discrete, reliably delivered, exogenous message delays, instantaneous requests, and a fixed OTG prediction horizon." (Sec. 6)

### Decoupled Delay Compensation (2026)

- Source read: https://arxiv.org/pdf/2605.26286 (v1, 25 May 2026). All sections I to VII and the
  references. 5,789 words. I read Fig. 4, 6, and 7 from rendered page images because the plots are
  raster images.
- What it does: an execution-time layer sits between the environment and a pre-trained policy. For
  each teammate, the agent keeps a state estimate and a covariance. A GRU, trained on delay-free
  rollouts, predicts a residual next state and acts as the transition model in a Kalman
  predict-update cycle. The transition Jacobian is the identity. When a timestamped packet arrives, the
  layer updates at the packet time and rolls forward to the current step; with packet loss it rolls
  forward open loop. The policy sees only the estimate, not the covariance.
- Results that matter to us: read from Fig. 4 (approximate): at 12 steps of delay, Balance return is
  about 120 with the layer, about 88 with Naive Kalman, and about 20 with no compensation; Walker2D is
  about 1,400 with the layer and about 100 for both others. In Buzz-wire, Naive Kalman equals the layer.
  In MPE (Fig. 6), the text calls the result "comparable to the RDC framework"; in my reading of the
  Spread plot, the layer is below the RDC variants Echo and Flash above about 5 steps. With 10% and
  20% observation noise, the Kalman layer beats a standalone GRU, most in Walker2D (Fig. 5). Speed:
  about 0.007 s per filtering step for a six-step delay, "on hardware comparable to that reported in
  the original RDC study".
- Confidence: yes, a Kalman covariance. The process covariance comes from the GRU training MSE; the
  observation covariance is a fixed scale of it. The paper does not test calibration. It names
  exposing the covariance to the policy as future work.
- Code, weights, licence: not stated.
- Check of our entry:
  - Learned gated transition model plus recursive Kalman filter: CONFIRMED (GRU).
  - Replaces delayed observations with a current belief, plugs into a pre-trained policy: CONFIRMED.
  - Stochastic delays and packet loss: CONFIRMED.
  - "The abstract does not name environments, baselines, or code": the paper names MPE Spread and
    Tag, VMAS Buzz-wire and Balance, MaMuJoCo Reacher and Walker2d; baselines are no compensation,
    Naive Kalman, a standalone GRU, and RDC (Echo, Flash) in MPE. Code is not stated.
- Relation to the claim: (a) no, it has no perception model. (b) no, it has a covariance but no
  camera and no calibration test. (c) partly and closely: it moves stale teammate state forward with a
  learned model and a covariance, and it compares with a classical Kalman filter. It does not use
  images, a calibrated confidence, a planner, or controls that show the confidence as a cause.
- Use for the design: the nearest learned baseline for the "move forward" step; its Naive Kalman
  baseline matches our classical control; its delay range (0 to 12 steps) and its noise study (0%,
  10%, 20%) are a usable protocol.
- Quotes:
  - "we integrate a learned Gated Recurrent Unit (GRU) transition model [7] into a recursive Kalman structure [8]." (Sec. I)
  - "we approximate the transition Jacobian with an identity matrix." (Sec. V-B)
  - "we perform an ablation study comparing our approach to a damped first-order kinematic Kalman filter (Naive Kalman)." (Sec. VI-B)

## Nearer works that the sources cite

- Fu, Chen, Zhao, Bai, Liang, Li, Yan. Rainbow Delay Compensation (RDC). NeurIPS 2025, arXiv
  2505.03586. Learned compensation of stochastic observation delays in MARL; the baseline of
  Decoupled Delay Compensation.
- Karamzade, Kim, Lanier, Corsi, Fox. Model-Based Reinforcement Learning under Random Observation
  Delays. 2025. A learned world model under random observation delay, single agent.
- Marino, Guglieri. Beyond Static Obstacles: Integrating Kalman Filter with Reinforcement Learning
  for Drone Navigation. Aerospace 11(5), 2024. A Kalman prediction of moving obstacles inside an RL
  drone controller.
- Revach and others. KalmanNet: Neural Network Aided Kalman Filtering for Partially Known Dynamics.
  IEEE TSP 70, 2022. A learned Kalman gain; a candidate baseline for a learned filter.
- Chen, Xu, Li, Zhao. Delay-Aware Model-Based Reinforcement Learning for Continuous Control. arXiv
  2005.05440, 2020. A learned dynamics model predicts the state forward through the delay.

## Open questions for the authors

- Decoupled Delay Compensation already moves stale teammate state forward with a learned model and a
  Kalman covariance. Does the claim text of part (c) need to say that the join with an image model, a
  calibrated confidence, and a learned-world-model planner is the new part?
- Do we add Decoupled Delay Compensation (GRU plus Kalman) as a baseline, next to the classical
  Kalman filter and a no-forward control?
- Does our robot see the age of each message? CoDe uses the age; CDCMA does not; Decoupled Delay
  Compensation needs timestamps.
- Which delay range in steps and in seconds do we test? These works use 1 to 12 steps; only the two
  car papers give seconds (0.2 to 0.8 s).
- Does the planner see the confidence, or does the confidence only weight the update? Decoupled Delay
  Compensation lists the first option as future work.
