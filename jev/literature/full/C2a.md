# C2a: world models in multi-agent RL and decentralized planning (first half)

Reader pass of 2026-12-10/11. Downloads are in the scratchpad folder of this reader. Part file:
`jev/literature/part_C_teams_and_world_models.md`, lines 43 to 62.

| Entry | Read | Our entry | Threat to a claim part |
|---|---|---|---|
| MAMBA (2022) | FULL | CONFIRMED | low, (c) |
| MAZero (2024) | FULL | CORRECTED (more environments) | low, (c) |
| MARIE (2025) | FULL | CORRECTED (venue is TMLR, not ICLR 2025) | none |
| CoDreamer (2024) | FULL | CONFIRMED (code link not given; none found) | low, (c) |
| DIMA (2025) | FULL | CONFIRMED | none |
| CLWPO (2025) | NOT READ IN FULL | CONFIRMED at abstract level only | unknown; low from the abstract, (c) |

## Extra checks for this group (summary)

| Item | MAMBA | MAZero | MARIE | CoDreamer | DIMA | CLWPO (abstract only) |
|---|---|---|---|---|---|---|
| Decentralized execution | Yes, with messages | Policy net yes; MCTS needs team model | Yes, no messages | Yes, with messages to neighbours | Yes, no messages | not found in the source |
| Messages and content | Previous stochastic state z (32x32 categoricals, 160 bits) and previous action of each agent | In MCTS the attention block takes latent states and actions of all agents; not framed as messages | None at execution | GNN (GATv2) node features inside the RSSM and the actor-critic; neighbours within range C | None at execution | not found in the source |
| Teammate in the world model | Attention over teammates' (z, a) gives a feature e for the own GRU | Attention block gives e for each agent; centralized reward and value | Perceiver aggregates all agents' tokens and actions into e per agent | GNN layers over agent graph; edge feature is the distance | Teammate action is one denoising step on the global state | "queue of teammate models" (abstract) |
| Delay, age, loss of a message | Not treated | Not treated | Not treated | Not treated; only notes that edge features "may become outdated" during imagination | Not treated | not found in the source |
| Planning at test time | No; PPO in imagination, H = 15 | Yes, sampled MCTS (K = 10, N = 100); also tested without it | No | No; DreamerV3 actor-critic in imagination | No | "model-based planning" with adaptive rollout length (abstract); details not read |
| Uncertainty, calibration | Stochastic latent only; not used as confidence; no calibration | Deterministic model; optimistic quantile in search; no calibration | None | None (CIs only on benchmark scores) | Diffusion sampling; no confidence output; no calibration | not found in the source |
| Images | No (vector features) | No (1-D vectors) | No (vector) | Yes in Melting Pot (pixels); VMAS is vector | No (non-vision global state) | Yes ("visual-based") |
| Robots | No | No | No (MAMujoco simulated bodies) | No (VMAS 2D physics tasks) | No (MAMuJoCo, simulated ShadowHands) | not found in the source |
| Environments | SMAC, Flatland | SMAC, GRF (1 scenario), LunarLander and Walker2D (single agent) | SMAC, SMACv2, MAMujoco | Sequential Estimate Game, VMAS, Melting Pot | MAMuJoCo, Bi-DexHands | PettingZoo |
| Code, licence | github.com/jbr-ai-labs/mamba, MIT (GitHub metadata) | github.com/liuqh16/MAZero, GPL-3.0 (GitHub metadata) | github.com/breez3young/MARIE, MIT (GitHub metadata) | not stated; no official repository found | github.com/breez3young/DIMA, no licence file | not stated |

### MAMBA (2022)

- Source read: https://arxiv.org/pdf/2205.15023 (v1, AAMAS 2022 version). All main text, appendices A to D (hyperparameters, Flatland parameters, ablation, SMAC table). About 9,600 words with references.
- What it does: a DreamerV2 world model for each agent, with a Transformer "Communication Block" (3 layers) that encodes the previous stochastic states and actions of all agents into a feature e for each agent's GRU. Training uses PPO on imagined rollouts of length H = 15 with a centralized attention critic. During execution each agent keeps its own copy of the world model and updates it from messages: the previous stochastic state z (32 categoricals of 32 classes) and the previous action. A mutual-information loss makes each latent depend mostly on its own action, so the latents can be split by agent. In Flatland, messages come only from neighbours on the railroad, by attention masking.
- Results that matter to us: Table 3 (3 runs): 3s_vs_3z 90 % win at 100k samples (MAPPO 0); 8m_vs_9m 50(14) at 200k; corridor 39(10) at 500k, all baselines 0. Flatland: good arrival rate with 5 agents at 300k; with 15 agents MAMBA is less sample efficient than the 1RL baseline (Sec. 4.2). Section 3.4 promises wall-clock times "in Appendix"; the arXiv v1 appendix does not hold them: not found in the source.
- Confidence: no confidence output. The latent is a categorical distribution, but the paper does not use it as a confidence and does not test calibration.
- Code, weights, licence: https://github.com/jbr-ai-labs/mamba (paper footnote 1). Licence MIT (GitHub repository metadata). Weights: not stated.
- Check of our entry: AAMAS 2022: CONFIRMED. "Centralized training; each agent keeps a world model during execution through communication": CONFIRMED (abstract, Fig. 2). "Training uses imagined rollouts": CONFIRMED (Sec. 3.2). "Tests: SMAC and Flatland": CONFIRMED. "Delay is not treated": CONFIRMED for the full text. Code link: CONFIRMED.
- Relation to the claim: (a) no, it has no velocity or motion estimator. (b) no, no calibrated confidence. (c) partly: decentralized agents keep world models alive through one-step messages, but messages are assumed fresh, there is no planner at test time, and no confidence weights the messages.
- Use for the design: a baseline for "world model kept in sync by messages". We can inject message age into its Communication Block to show the failure that our method fixes. Its 160-bit message is a useful bandwidth reference.
- Quotes:
  - "communication between agents is enough to sustain a world model for each agent during execution phase" (Abstract)
  - "By design, stochastic state is the only message that can be broadcasted by the agent, which amounts only to 32 log 32 = 160 bits" (Sec. 3.2)
  - "we allow agents to broadcast their latent state representations from the previous step" (Sec. 3.3)

### MAZero (2024)

- Source read: https://arxiv.org/pdf/2405.11778 (v1, ICLR 2024). All main text and appendices A, B (network, training, baselines, bandit), C, D (ablations incl. Table 8), E, F, G. About 10,800 words with references.
- What it does: MuZero for cooperative multi-agent tasks. Each agent has a shared representation net h, a shared individual dynamics net g, and a policy head P; an attention communication block e mixes the latent states and actions of all agents at each model step; reward and value heads take the global latent state. It searches with sampled MCTS over the joint action, with two additions: Optimistic Search Lambda (an optimistic quantile value with depth discount λ) and an advantage-weighted policy loss (AWPO). Input is 1-D observations, 4 stacked.
- Results that matter to us: beats MAMBA and model-free baselines on 8 SMAC maps (Fig. 3, 10 seeds) and in wall clock against MAMBA (Fig. 4; hardware not found in the source). Table 8: without MCTS, "directly using the final model and local observations", agents keep 90.1 % of the win rate on average, from 65.7 % (2s_vs_1sc) to 100 % (2m_vs_1z). GRF academy pass and shoot with keeper: 0.619 at 2M steps (Table 11).
- Confidence: the model is deterministic. The search uses an optimistic quantile (ρ = 0.75) and a depth discount (λ = 0.8) for model error. No confidence output; no calibration.
- Code, weights, licence: https://github.com/liuqh16/MAZero (abstract). The reproducibility section says code "will be made available". Licence GPL-3.0 (GitHub metadata). Weights: not stated.
- Check of our entry: ICLR 2024: CONFIRMED. "A centralized model with MCTS, plus a network for distributed execution and parameter sharing": CONFIRMED (Sec. 4.1: "centralized-value, individual-dynamic model with shared parameters"). "Tests: SMAC": INCOMPLETE; Appendix F adds Google Research Football (one academy scenario) and Appendix E adds single-agent LunarLander and Walker2D with discretized actions. "Does not treat delay": CONFIRMED for the full text. Code: CONFIRMED.
- Relation to the claim: (a) no. (b) no. (c) partly: it plans with a learned model at test time, but the search needs the latent states of all agents and a global reward, so it is centralized planning; no delay, no confidence.
- Use for the design: evidence that test-time search over a learned multi-agent model adds a little over the distilled policy (Table 8), which sets a bar for what our planner must add. A possible baseline for "centralized planner with fresh information" as an upper bound.
- Quotes:
  - "the representation function hθ , the dynamic function gθ , and the policy prediction function Pθ all operate using local information, enabling distributed execution" (Sec. 4.1)
  - "directly using the final model and local observations without global reward, communication and MCTS planning" (App. D, Table 8 text)

### MARIE (2025)

- Source read: https://arxiv.org/pdf/2406.15836 (v2, 2 Sep 2025; header "Published in Transactions on Machine Learning Research (04/2025)"). All main text and appendices A, B, E.1 to E.6, F, G, H. About 13,900 words with references.
- What it does: an IRIS-style world model for each agent. A shared VQ-VAE turns each local observation into K tokens; a shared GPT-like Transformer predicts the next tokens, the reward, and the discount for each agent. A Perceiver reads the tokens and actions of all agents at one step and returns one aggregated feature e for each agent, inserted into the agent's sequence. Policies train with a MAPPO-like method only in imagination. At execution the actor uses the VQ-VAE reconstruction of its own observation; the world model and the aggregation are not used.
- Results that matter to us: Table 1 (4 seeds): 3s_vs_5z 78.4(11.2) vs MAMBA 13.4(14.0); corridor 71.0(13.8) vs MAMBA 26.5(15.2). Model size 55.35 MB vs MAMBA 23.72 MB. Fig. 8: lower accumulated L1 error than MAMBA over 25 steps. Hardware: one NVIDIA RTX 3090, 36-core CPU, 128 GB RAM (App. H). Limit: slow inference for long horizons, 4 seeds only (Sec. 5).
- Confidence: none. No calibration.
- Code, weights, licence: https://github.com/breez3young/MARIE (abstract). Licence MIT (GitHub metadata). Weights: not stated.
- Check of our entry: "ICLR 2025": WRONG; the paper is published in TMLR (04/2025), OpenReview id xT8BEgXmVc (header, p. 1). "Transformer world model with decentralized dynamics for each agent and a centralized aggregation": CONFIRMED. "Tests: SMAC in a low-data regime": INCOMPLETE; also SMACv2 (App. E.2) and MAMujoco (App. E.1). "No delay treatment": CONFIRMED. Code: CONFIRMED.
- Relation to the claim: (a) no. (b) no. (c) no: the world model is used only in training; execution has no messages and no planner.
- Use for the design: nothing direct. Its accumulated-error metric (L1 per dimension over the horizon) is a simple metric for our world model.
- Quotes:
  - "the world model in our MARIE is solely utilized to accelerate policy learning during the training phase" (Sec. 2)
  - "we allow fast inference in the environment without the participation of the world model" (Sec. 3.3)

### CoDreamer (2024)

- Source read: https://arxiv.org/pdf/2406.13600 (v1, "Published at the CoCoMARL workshop RLC 2024"). All main text and appendices A, B, C, D.1 to D.8. About 11,600 words with references.
- What it does: IDreamer is DreamerV3 for each agent with a shared world model and no communication. CoDreamer adds GATv2 GNN layers inside the RSSM and the reward and continue heads (level 1), and inside the actor and the critic (level 2). The graph links agents within a range C by Euclidean distance, with the distance as the edge feature; the adjacency changes with positions. Imagination keeps the start graph fixed for the whole horizon. Agents use their world models during execution, so they communicate with neighbours at each step.
- Results that matter to us: 500k steps, 4 runs per task (D.3, D.8). VMAS: CoDreamer beats IDreamer and IPPO, but "the performance improvements are relatively marginal" (Sec. 3.1). Melting Pot (pixels): CoDreamer beats IDreamer with no CI overlap (Sec. 3.2). Ablation: world-model communication gives most of the gain in Melting Pot (C.3). Hardware: TPU v2 and v3, 6 to 12 hours per run (D.8).
- Confidence: no confidence output. CIs are only on benchmark scores.
- Code, weights, licence: not stated. A GitHub search found no official repository.
- Check of our entry: "RLC 2024 workshop": CONFIRMED (CoCoMARL workshop). "GNN communication at two levels: inside the world models and inside the policies": CONFIRMED. "Decentralized": CONFIRMED (Sec. 1, 4.2). "IDreamer gives each agent an independent world model with no communication": CONFIRMED, with the note that IDreamer shares parameters across agents (Sec. 2.1). "No delay treatment": CONFIRMED.
- Relation to the claim: (a) no. (b) no. (c) partly: decentralized world models that exchange messages with neighbours at execution, and image input in Melting Pot; but no delay, no motion forward of old data, no planner, no confidence.
- Use for the design: a baseline for decentralized message-passing world models on images. Its fixed start graph during imagination is a known weak point that stale messages make worse.
- Quotes:
  - "As agents use their world models during execution, decentralised communication is essential." (Sec. 1)
  - "However, original edge features may become outdated over time." (Sec. 2.2.3)
  - "Melting Pot's observation space is pixel-based and partially observable" (Sec. 3.2)

### DIMA (2025)

- Source read: https://arxiv.org/pdf/2505.20922 (v2, 24 Oct 2025, NeurIPS 2025). All main text and appendices B, C, E.2 to E.5, G.1; Appendix A (ELBO proof) and the checklist skimmed. About 15,300 words with references.
- What it does: a centralized world model that predicts the next global state with an EDM diffusion model. Each denoising step conditions on the action of one agent, so the agents' actions enter in sequence; training samples the order at random for permutation invariance. A MinGPT Transformer predicts reward and termination; an FSQ VQ-VAE decodes the global state into the joint local observations. Actors use the local observation (decentralized execution); the critic uses the global state; MAPPO in imagination with H = 15.
- Results that matter to us: MAMuJoCo (1M steps) and Bi-DexHands (300k steps), 4 seeds: DIMA beats MAMBA, MARIE, MAPPO, HAPPO, HASAC (Figs. 4, 5). Table 1 (Ant 2x4): DIMA has the lowest accumulated observation and reward errors at H = 15 and H = 25; the extracted text puts the observation error at H = 15 as 4.32 (DIMA), 6.62 (MARIE), 6.85 (MAMBA). Table 7 (one RTX 4090, Ant 2x4): DIMA 1d 19h and 3.10 GB, MARIE 3d 17h and 14.33 GB, MAMBA 1d 1h and 2.74 GB. Limit: scale to hundreds of agents (Sec. 6).
- Confidence: no confidence output. The text says the joint action "progressively resolve[s] uncertainty", but this is a framing of the denoising, not a measured or calibrated quantity.
- Code, weights, licence: https://github.com/breez3young/DIMA (abstract). No licence file in the repository (LICENSE returns 404; GitHub licence field null). Weights: not stated.
- Check of our entry: NeurIPS 2025: CONFIRMED. "A centralized diffusion world model in which each denoising step adds the action of one agent": CONFIRMED (Fig. 1, Sec. 3.1). "Tests: MAMuJoCo and Bi-DexHands": CONFIRMED. "No delay treatment": CONFIRMED. Code: CONFIRMED.
- Relation to the claim: (a) no. (b) no. (c) no: centralized model used only in training; no messages and no planner at execution.
- Use for the design: nothing direct. Do not use the code without a licence.
- Quotes:
  - "the introduction of each individual agent's action information represents a single denoising step" (Fig. 1 caption)
  - "each agent must make decisions based solely on its local observation rather than the shared global state" (App. G.1)

### CLWPO (2025)

- Source read: NOT READ IN FULL. The AAAI page https://ojs.aaai.org/index.php/AAAI/article/view/35502 answers with a bot check ("Making sure you're not a bot!"). A second request to the AAAI PDF link was refused by the permission system of this session; I did not retry. Searches found no arXiv or author copy. I read the abstract through the ML Anthology index page and the Semantic Scholar API record (both as tool summaries, not the full abstract text). Semantic Scholar marks the paper as open access (GOLD) only through the AAAI DOI.
- What it does (from the abstract only): visual multi-agent cooperation. A state representation model and a latent world model trained with a contrastive variational bound. A heuristic policy optimization mixes model-free learning with model-based planning; planning keeps a queue of teammate models and an adaptive rollout length for each agent to reduce the model-based return discrepancy. Authors: Huanhuan Yang, Dianxi Shi, Songchang Jin, Guojun Xie, Yang Chen, Chunping Qiu, Shaowu Yang. AAAI 2025, vol. 39 no. 20, pp. 21947 to 21955, DOI 10.1609/aaai.v39i20.35502.
- Results that matter to us: not found in the source that I could read.
- Confidence: not found in the source.
- Code, weights, licence: not stated on the pages read.
- Check of our entry: "Yang, Shi and others, AAAI 2025": CONFIRMED. "Latent world model trained with a contrastive variational bound, for visual multi-agent cooperation": CONFIRMED (abstract). "Adaptive rollout length for each agent and a queue of teammate models": CONFIRMED (abstract). "Tests: PettingZoo": CONFIRMED (abstract). "No delay treatment seen": NOT FOUND (full text not read).
- Relation to the claim: (a) no from the abstract. (b) unknown. (c) unknown; the "queue of teammate models" may hold old teammate models, which is near our stale-message idea. This needs the full text.
- Use for the design: unknown until read. A human with a browser can pass the AAAI bot check and get the PDF.
- Quotes: none; I did not read the exact text.

## Nearer works that the sources cite

- Kim et al., 2021, Intention Sharing (IS), cited by CoDreamer Sec. 4.2: agents send imagined future trajectories as messages; nearer to (c) because messages carry predictions.
- Pretorius et al., Multi-Agent Communication through Imagination (MACI), cited by CoDreamer Sec. 4.2: environment models convey long-term predictions between agents.
- Krupnik, Mordatch, Tamar, 2020, "Multi-agent reinforcement learning with multi-step generative models", CoRL, cited by MAMBA Sec. 3.2: multi-step generative models for planning in multi-agent control.
- Zhang et al., 2021, AORPO (Adaptive Opponent-wise Rollout Policy Optimisation), cited by CoDreamer Sec. 4.2: explicit models of other agents with a rollout length chosen per opponent; near to CLWPO's teammate queue.
- Long et al., 2018, decentralized multi-robot collision avoidance via deep RL, cited by MAZero Appendix A: real robots, decentralized, no world model.

## Open questions for the authors

- Must the planner of claim (c) run at test time on each robot? MAZero shows search over a learned model adds only about 10 % over the distilled policy on SMAC (Table 8). Which gain does the design expect from planning, and which control shows it?
- Which message does a robot send: a latent state (MAMBA, CoDreamer) or object velocities with confidence? The answer decides which baseline gets stale messages injected.
- Is MAMBA (code MIT) the baseline for "world model kept in sync by fresh messages", with an age added to its messages? CoDreamer has no public code.
- CLWPO: does its "queue of teammate models" hold old teammate states, and does it treat their age? Someone must read the AAAI PDF through a browser.
- DIMA code has no licence. Do we exclude it from any baseline that we release?
