# A2b: open training recipes of the "System One" class, second half

Reader: group A2b. Pass date: 2026-12-10 to 2026-12-11. Entries: part A, lines 57 to 73.

| Entry | Read | Our entry | Threat to a claim part |
|---|---|---|---|
| Objev (Ying and Ding) | FULL (main text; appendix parts on optimization, runtime, calibration, frame test) | CORRECTED | low, (a) |
| VLX-Decide (Zhao et al.) | FULL (paper, README, inference guide, both model cards, licence) | CORRECTED | low, (a) |
| MJev-Spatial (Qin et al.) | FULL (main text; appendix C and D.3; README and model card) | CORRECTED | none |
| OneJev (OmniJev) | FULL (README, 4B config, 18 model cards, dataset card, website and its result data) | CONFIRMED | low, (b) |
| PlayJev (OmniJev) | FULL (README and model card) | CORRECTED | none |
| Small text recipes | PARTIAL (three READMEs in full; bekko recipe doc in full; ms-swift `Decision.md` in parts) | CONFIRMED | none |
| Extra: the second "OmniJev" (tinnel123666888) | PARTIAL (ModelScope card, README by search, v1.2 page, templates file, score audit by search) | not in our list | low, (a) |

### Objev (2026)

- Source read: https://arxiv.org/pdf/2612.04416 (v1, 39,223 words with appendix). I read the main text from the abstract to the Limitations paragraph. In the appendix I read the prompt, model and optimization paragraphs, the latency paragraphs, the Brier and ECE paragraph, the "Calibration of Objev-4B" paragraph, and the frame-replacement test. I also read https://github.com/FudanCVL/Objev README (722 words) and the GitHub licence field.
- What it does: Objev selects object candidates that an external detector, segmenter or tracker gives. The input is an image or 8 video frames, a question, and N candidate boxes, masks or tracks. Each candidate enters a Qwen3.5 model as a "hybrid instance": a token pooled from visual tokens inside the box, then the box as text. One Yes/No readout gives P(yes) for each candidate in one prefill. Training uses LoRA rank 64 on Qwen3.5 0.8B, 4B or 9B, a two-logit cross-entropy per candidate, and 428,781 questions in 335,651 groups (referring, ReasonSeg, video tracks, association).
- Results that matter to us: Objev-4B gets 77.8 gIoU on gRefCOCO val (Table 22 setting), 64.6% exact on Objev-Bench test (Table 1), 48.2 J&F on MeViS valid (Table 4). Median 114.8 ms per query for Objev-4B and 60.5 ms for Objev-0.8B on one H100 with about 30 Co-DETR candidates (Table 22). End to end with UPN and SAM2-L candidates: 216 ms (4B), 177 ms (0.8B); generation and selection peak at 13.6 and 6.0 GiB (appendix, Table 25 text).
- Video and motion: Objev takes video (T = 8 frames, at most 640x480). It gives no motion, velocity or direction output. The output is one probability per candidate. Frame replacement shows that decisions use other frames, but the authors state that the test "does not separate motion from appearance".
- Confidence: Yes. Each candidate has P(yes). Appendix "Calibration of Objev-4B": existence ECE over 15 bins is 0.7, 0.7 and 1.5 points on gRefCOCO val, testA, testB, and 2.3 on Objev-Bench dev; existence AUROC 0.938, 0.935, 0.852. The confidence is about object selection, not about a quantity.
- Training compute: "Runs use four or eight 80 GB GPUs"; grouped-question models train on 8 GPUs, one question per GPU, 4 accumulation steps (appendix, Model and Optimization). The README instead shows stage 1 on 16 GPUs with 2 accumulation steps. Both give effective batch 32. Updates: 13,400 plus 2,000 (Section 5.1). GPU type and training time: not found in the source. Training memory: not found.
- Code, weights, licence: code (inference, evaluation, training) Apache-2.0. Weights for 0.8B, 4B, 9B and Objev-Bench on Hugging Face under CC BY-NC-SA 4.0, "for non-commercial research purpose only" (README, License).
- Check of our entry:
  - "scores candidate masks, boxes or tracks from an external generator ... one probability per candidate in one pass": CONFIRMED (Section 3.1).
  - "hybrid instance: a pooled visual token plus its box as text": CONFIRMED (Section 3.2).
  - "Sizes 0.8B, 4B, 9B": CONFIRMED.
  - "77.8 gIoU on gRefCOCO val": CONFIRMED (abstract, Section 5.3).
  - "Accuracy is bounded by candidate recall": CONFIRMED (abstract, Limitations).
  - "No code link": WRONG. The paper names https://github.com/FudanCVL/Objev and https://huggingface.co/FudanCVL/Objev on page 1. Training code is public.
  - "loss, data and compute not in the abstract": now found. Loss: two-logit cross-entropy per candidate (Section 3.4). Data: 428,781 questions (Section 3.4). Compute: 8 GPUs of 80 GB, 15,400 updates (appendix).
  - Earlier-pass limit 1, "does not generate, refine or propagate masks and tracks": CONFIRMED, exact words in Section 3.1.
  - Earlier-pass limit 2, a token "carries no motion": CONFIRMED, exact words in the Limitations paragraph after the Conclusion.
- Relation to the claim:
  - (a) No. It selects among supplied tracks and outputs no motion or velocity.
  - (b) Partly. It reports ECE for object existence, but not for any velocity.
  - (c) No. It has no team, no stale messages and no planner.
- Use for the design: a method choice. Its 15-bin ECE with a held-out split and an AUROC is a usable calibration report format. Its frame-replacement control is a model for a "does the model use time" test.
- Quotes:
  - "Objev does not generate, refine or propagate masks and tracks." (Section 3.1)
  - "A video track enters as one token pooled from the last sampled frame in which it is visible, so the token itself carries no motion." (Limitations)
  - "the test does not separate motion from appearance, visibility or context" (appendix, frame-replacement test)

### VLX-Decide (2026)

- Source read: https://arxiv.org/pdf/2612.11416 (v2, 9,014 words, all of it; the paper has no appendix). https://github.com/om-ai-lab/VLX-Decide README, `docs/inference.md`, `LICENSE` (head and Section 5), file tree. Hugging Face cards `omlab/VLX-Decide-1.0-2B` and `omlab/VLX-Decide-1.0-27B` (searched in parts).
- What it does: VLX-Decide maps an observation (text, images or video), an instruction and a supplied candidate set to a probability distribution over the candidates in one forward pass. Candidates can be text, boxes, points, video intervals or trajectories with waypoints, rendered as text, marks or media. A Mixture of Readouts adds a gated query-to-candidate match to a 255-code linear readout. Training uses weighted cross-entropy against hard, geometric (exp of IoU or negative ADE) or teacher targets, on 3.89M questions (2.50M text records, about 0.53M multimodal records). A "recursive self-improvement" loop of planning agents chose data and settings between runs.
- What it decides from a video: (1) a temporal interval that matches an event (Charades-STA, ActivityNet, QVHighlights); (2) a box on a video frame for "embodied target tracking" (MADI track L6, Habitat person following, 400 items); (3) one of several supplied trajectories for "action selection" (track R6, Habitat person following, 400 items); (4) task progress, success and failure judgments (RoboVQA, RoboFAC, MolmoAct). Table 2.
- Motion, velocity, direction: no output is a velocity or a direction of an object. The motion capability "compares observed tracks or supplied paths" (Section 5.1). The output is a probability over supplied trajectory candidates for the agent's own next motion. The model card shows trajectories as image points, for example `"m19": {"trajectory": {"image": 0, "points": [[500, 920], [420, 740], [340, 560]]}}`.
- Results that matter to us: MADI6 80.4 (2B) and 85.9 (27B), Table 4. Motion and trajectory capability 89.0 (2B) and 91.0 (27B), against 66.9 for the best baseline (Section 7, Table 7). MADI is "separate from the training data but in-distribution for the sources" (Section 7).
- Speed with hardware: the paper gives no latency. The 2B card example JSON shows `"latency_ms": 68.4` with no hardware and no protocol, so it is not a measurement. Official evaluation: 8 x H100 80 GB, one replica per GPU, batch 8 (2B card). Inference memory: 2B BF16 weights about 4.4 GB, "8–16 GB GPU"; 27B about 51 GB, "80 GB GPU" (inference guide).
- Confidence: the README and cards say "calibrated probability distribution". The paper tests no calibration: no ECE, no Brier, no reliability diagram. The only probabilistic number is NLL in the 0.8B text readout study (0.715 to 0.683, Section 7.1). Calibration of the confidence on any video or trajectory decision: not tested.
- Base model and training: base model of the released 2B and 27B is not stated by name. The Decision Index readout study uses a "Qwen3.5-2B backbone" (Table 6), and the card describes a "hybrid backbone (noncausal full attention + Gated DeltaNet)". Parameters: 2.21B and 26.09B (cards). Optimizer settings for 2B: AdamW, backbone lr 1e-5, sequence 6,144 tokens, FSDP2 (Section 6.2). Training hardware, time and memory: not found in the source.
- Code, weights, licence: inference code and an HTTP server are public. Training code is not in the repository (tree lists runtime, server, `vlx_decide/` inference modules only). Weights of 2B and 27B are on Hugging Face. Licence: "OmAI Model License v1.0". Section 5 requires a separate commercial licence when annual revenue is at or above US$10,000,000; non-commercial research is permitted.
- Check of our entry:
  - "2B and 27B models output a distribution over supplied candidates, including feasible robot trajectories": CONFIRMED (abstract).
  - "A Mixture of Readouts gates answer-code prediction against candidate representations": CONFIRMED (Section 4.3).
  - "The 2B scores 80.4 on the 4,400-item MADI image and video benchmark": CONFIRMED.
  - "custom OmAI licence": CONFIRMED, name is "OmAI Model License v1.0".
  - "no code link in the abstract": CORRECTED. Page 1 links https://github.com/om-ai-lab/VLX-Decide. Inference code and weights are public; training code is not.
- Relation to the claim:
  - (a) Partly. It is a video model of the class that selects among supplied trajectories, but it outputs no object velocity or direction.
  - (b) No. It claims calibration but reports no calibration test.
  - (c) No. Single agent, no messages, no world model.
- Use for the design: a baseline for part (a). It can serve as the "select a trajectory from video" control against a velocity output. Its geometric soft target (softmax of exp(sim/β) over candidates, Eq. 10) is a method choice for training a binned velocity.
- Quotes:
  - "Motion and trajectories compares observed tracks or supplied paths, with their coordinate system and temporal horizon recorded explicitly." (Section 5.1)
  - "Similarity can be box IoU, temporal IoU, or negative average displacement error for a trajectory." (Section 4.4)
  - "Probabilities are conditional on the supplied set." (Section 3.3)

### MJev-Spatial (2026)

- Source read: https://arxiv.org/pdf/2610.22276 (18,828 words with appendix). I read the main text in full (abstract to Section 5), appendix C (C.1, C.2, C.3), D.3 and the memory profile text (Table 27). I did not read appendix E and F (readout and refinement studies). https://github.com/Fr0zenCrane/MJev-Spatial README (975 words, in full); https://huggingface.co/mindlab-research/MJev-Spatial-4B card (same text as the README plus a header).
- What it does: MJev-Spatial answers spatial questions about images by classification over finite candidate sets. Candidates are the supplied options, value bins, or image regions. It scores candidates with the final full-attention layer's pretrained query and key projections, with no new head and no new parameters. Built on Qwen3.5-4B, full fine-tuning of the language side, vision encoder frozen. Data: 12.3M QA from RefSpatial, SAT, SenseNova-SI, VSI-590K-image and VST-P (7.1M choice, 3.5M point, 1.6M length, 120K angle, 38K count).
- How it reads a scalar as bins (Section 3.1):
  - Lengths: two stages. Stage 1 picks one of 30 positive coarse intervals over (0, 16384 m] with log1p spacing (s = 0.01 m), plus an exact-zero class and an overflow class. Stage 2 splits the chosen interval linearly into 4 or 8 cells: 4 in each of the first 6 intervals, 8 in each of the other 24, so 216 positive leaf cells.
  - Target: the cell that holds the annotated value; the quantization bound is max(1 cm, 5% y).
  - Decoding: argmax at both stages, then the midpoint of the fine cell. A conditional expectation gave higher error (0.3300 m against 0.3202 m), so they do not use it (Table 4).
  - Loss: categorical cross-entropy over the current candidate set at each stage, averaged over the stages of one question (Section 3.3).
  - Angles: twelve 30-degree intervals over (0, 360], 32 cells each, plus zero and overflow. Counts: n in [0, 1023] as (n // 32, n mod 32).
  - Points: three nine-way decisions on a 3x3 grid with crop re-encoding, an effective 27x27 grid.
- Spatial quantities: distance or length in metres, angle in degrees with a frame declared by the question, count, 2D point in normalized image coordinates, and multiple-choice spatial relations. No velocity and no motion output. The model reads still images (up to 5 source images per QA); video is not an input in the method.
- Results that matter to us: mean 65.64% over 12 benchmarks, first on 7 (Table 2). Length MAE 0.103 m on VST-300 dev (Section 4.2). Mean latency 160.6 ms per query on one NVIDIA B200, batch 1, end to end (Section 4.2, Table 11).
- Training: one pass over 12.3M QA, 24,032 updates, global batch 512 on eight GPUs, microbatch 8, accumulation 8 (Table 9). Peak allocated memory "approximately 242 decimal GB per rank" for the successful profiles (appendix, Table 27). GPU type of the full run and its total time: not found in the source. The 72K-QA study pass takes 1,413 s on eight NVIDIA L20D GPUs (3.14 GPU-hours, appendix C.1).
- Confidence: a softmax over candidates at each stage. No calibration test: no ECE, no Brier, no reliability analysis in the parts I read.
- Code, weights, licence: code Apache-2.0 with "the model runtime, the basic training loop, a public evaluator" (README). Weights on Hugging Face, card licence apache-2.0. The full 12.3M-QA training pipeline is not stated as public.
- Check of our entry:
  - "Qwen3.5-4B with no new head: candidates are scored by the backbone's own query and key projections": CONFIRMED (Section 3.2).
  - "Scalars (distances) are value bins ... refined through coarse-to-fine classification": CONFIRMED. Bin counts now known (above).
  - "points use a 3×3 grid over three stages": CONFIRMED.
  - "12.3M question-answer pairs": CONFIRMED.
  - "Apache-2.0, basic training loop public": CONFIRMED.
  - "Bin counts and compute are not in the sources I read": CORRECTED. 30 coarse log1p intervals plus zero and overflow, 216 fine leaf cells; 8 GPUs, 24,032 updates, about 242 GB peak per rank.
- Relation to the claim:
  - (a) No. Its scalars are static lengths, angles and counts; MMSI-Bench object-motion questions appear only as multiple-choice categories in evaluation.
  - (b) No. It reports no calibration of the binned scalar.
  - (c) No.
- Use for the design: a method choice. Its two-stage log1p-coarse plus linear-fine codebook with per-stage cross-entropy is a direct template to read a speed as bins. Its finding that coarser bins gave lower MAE is a warning against very fine velocity bins.
- Quotes:
  - "Lengths cover (0, U] with U = 16384 m through 30 positive coarse intervals, plus exact-zero and overflow classes." (Section 3.1)
  - "We take the argmax at both stages and output the midpoint of the selected fine cell" (Section 3.1, Decoding)
  - "finer representational precision does not necessarily translate into better learned predictions" (Section 4.3)

### OneJev (OmniJev, 2026)

- Source read: https://github.com/OmniJev/OneJev README (1,014 words), `train/configs/onejev_4b_full.yaml`, repository file tree. Hugging Face cards of all 18 models of the OmniJev account (searched for robot, gripper, camera, motion, velocity), the `OneJev-Data` card, https://omnijev.github.io/OneJev/ (1,125 words) and its `data/results.json`.
- What it does: OneJev fine-tunes Qwen3.5-0.8B, 4B, 9B and Qwen3.8-27B for one epoch, vision tower frozen, full fine-tune. Input: a state with screenshots, photos or video frames, and typed questions (noul, choice, score). Output: one probability per option, read as a softmax over option-letter logits at the last position. Loss: "cross-entropy plus Brier loss over answer probabilities", `brier_weight: 1.0`, lr 5e-6. Data: 99,193 questions (94,707 public, 17.7 GB). Later versions: OneJev 1.6 (390,000 to 440,000 questions, weight average of three fine-tunes) and 1.7g-31B on Gemma 4 31B.
- Results that matter to us: on one H200 with a 1280x720 screenshot, 0.8B: 31 ms for 1 question, 51 ms for 10; 4B: 64 ms and 104 ms; 9B: 81 ms and 131 ms; 27B: 189 ms and 324 ms (README speed chart text). Test accuracy on its own held-out set of 5,701 questions: 0.700 (0.8B) to 0.774 (27B) (`results.json`).
- Confidence: yes, and tested. `results.json` gives ECE on the held-out test set: OneJev-0.8B 0.0257, OneJev-4B 0.0214, OneJev-9B 0.0291, OneJev-27B 0.0273, against 0.149, 0.126, 0.148, 0.117 for the base models. The bin count of the ECE is not stated. The site shows a reliability chart titled "When It Says 0.9, It Is Right Nine Times In Ten".
- Video: video enters as frames. The website lists clips "that need motion to answer: which of 174 hand actions, which of 47 dives, what caused a collision". These are action classes, not velocities.
- Training compute: the README shows a 4B run on four GPUs with `torchrun --nproc-per-node 4`; 9B and 27B use FSDP. GPU type, training time and training memory: not found in the source.
- Code, weights, licence: Apache-2.0 for code and weights (README, cards). Training code public.
- Robot model check (extra check 2): the OmniJev GitHub organisation has five repositories: `awesome-jev-gallery`, `PlayJev`, `OneJev`, `awesome-jev-papers`, `Flide`. The Hugging Face account has 18 models (OneJev 1.0 to 1.7g, PlayJev-0.8B) and 3 data sets. No card and no repository of this organisation names robot camera views or a gripper direction output. The model with those features is a different project with the same name, `tinnel123666888/OmniJev` (see the extra section below). The `awesome-jev-gallery` list names other robot projects (Embodied Jev, Jev x LIBERO, jev-robot-control, quackd, jev-drone), none by OmniJev.
- Check of our entry:
  - "Fine-tunes Qwen3.5-0.8B, 4B, 9B and Qwen3.8-27B for one epoch with the vision tower frozen": CONFIRMED.
  - "Loss: cross-entropy plus Brier loss over answer probabilities": CONFIRMED.
  - "The README shows a 4B run on four GPUs": CONFIRMED.
  - "Latency on one H200: 31 ms for one question on the 0.8B": CONFIRMED (with a 1280x720 screenshot).
  - "Apache-2.0, training code public": CONFIRMED.
- Relation to the claim:
  - (a) No. Its outputs are typed answers about screens, photos and clips, not object motion.
  - (b) Partly. It reports held-out ECE near 0.02, but for typed questions, not for a velocity.
  - (c) No.
- Use for the design: a baseline and a recipe. It is the most open recipe of the group (Apache weights and code, CE plus Brier, H200 latency) to fine-tune a velocity head. Its ECE table is a reference point for a calibrated typed output.
- Quotes:
  - "cross-entropy plus Brier loss over answer probabilities" (README, Fine-tune)
  - "The answer is the softmax over the logits of the option letters at the last position, computed in float32." (website, How It Works)

### PlayJev (OmniJev, 2026)

- Source read: https://github.com/OmniJev/PlayJev README (2,157 words, in full); https://huggingface.co/OmniJev/PlayJev-0.8B card (1,292 words, in full).
- What it does: PlayJev fine-tunes Qwen3.5-0.8B-Base to play ten browser games from raw pixels. One 448 px frame goes in; one move comes out as a probability over the legal moves. Teachers are search programs on the game state. Training is behaviour cloning, then three DAgger rounds, with 20% general image questions and 20% text questions as replay.
- Results that matter to us: 43 ms per decision on an H200 (README). Mean score against the teacher 0.57; Breakout 0.14 and Infinite Mario 0.32 (README, Results). The card states "at 83 to 100 ms per step the decision lands one step late".
- Training compute: 2,166,984 released decisions from 11,416 episodes. The replay model "Restarts from the base model on all 1.8M frames (12 h on one H200), then one more round (7 h)". Memory: "about 3 GB for inference and 17 GB for training at batch 64".
- Velocity: the card says that one still frame carries no velocity. The README says the vision tower's temporal patch can carry a second frame, and "this release leaves that off".
- Confidence: the model returns a confidence per step. The README says a reliability chart exists ("how often the move matched the teacher against how sure the model was"); I read no numeric calibration metric. Handing the least confident steps to a slower solver raises the score to the teacher's (README, More Charts).
- Code, weights, licence: code and weights Apache-2.0. Training code and all training records are public.
- Check of our entry:
  - "Qwen3.5-0.8B-Base reads one game frame and outputs one move, 43 ms on an H200": CONFIRMED.
  - "Training on 2.2M frames needs about 17 GB at batch 64": CORRECTED in part. 17 GB at batch 64 is CONFIRMED. The released record count is 2,166,984; the final replay run trains on 1.8M frames for 12 h plus 7 h on one H200.
  - "fits one consumer GPU": NOT FOUND as a statement. It is an inference from 17 GB.
  - "Apache-2.0, training code and data public": CONFIRMED.
- Relation to the claim:
  - (a) No. It outputs a move, and its authors state that one frame carries no velocity.
  - (b) No. It reports no calibration metric that I could read.
  - (c) No.
- Use for the design: evidence for a design choice. A single-frame model of this class fails on the games that need velocity (Breakout, Mario). This supports a two-frame or multi-frame input for a velocity model.
- Quotes:
  - "Motion (Breakout, Mario): one still frame carries no velocity, and these weights get only that one frame." (card, Open Problems)
  - "The vision tower's temporal patch of 2 can carry a second frame at no extra token cost, and this release leaves that off." (README, How a Decision Is Made)

### Small text recipes (2026)

- Source read: https://github.com/intikhab49/open-jev-typed-decision-engine README (2,757 words, in full). https://github.com/hotchpotch/bekko-system-one README (2,170 words, in full) and `docs/training-v0.md` (1,213 words, in full); card of `bekko-system-one-v0-400m` in parts. https://github.com/modelscope/ms-swift README searched for "decision"; `docs/v4/source_en/BestPractices/Decision.md` (9,128 words) read in parts: supported models, loss functions, temperature calibration, multimodal schema, OmniJev section, known limitations, verification report.
- Open Jev: ModernBERT-base, 150M, text only. A `Linear(d, 1)` head reads one logit at each label marker; loss is soft cross-entropy plus a Brier term; per-type temperature after training. Training: "a free Colab T4 in under 30 minutes" (`02_train.py --epochs 20`, "~25 min on a T4"). Inference: "~60 ms per case locally" (hardware not stated); 2.6 s per call on a GitHub `ubuntu-latest` runner. Test on 400 cases: ensemble accuracy 0.6965 with ECE 0.0565; fine-tuned model alone 0.6240, ECE 0.1045. Licence Apache-2.0; training code public.
- bekko-system-one: 17M, 68M and 400M models, initialized from `cross-encoder/ettin-reranker-{17,68,400}m-v1`, text only. Single-GPU recipes, full encoder training, logical batch 512 decisions; GPU type and training time: not found in the source. Inference on an RTX 5090: 1.38 ms (17M), 2.69 ms (68M), 5.03 ms (400M) for a four-option Choice. ONNX for Node.js and browser. Code licence MIT; the 400M card says "This card does not assign a license" to the weights. The README states that "probabilities do not establish calibrated confidence".
- ms-swift: `--task_type decision` since 2026-10-13. "All decision losses are proper scoring rules" (log score, Brier, RPS variants). A `temperature_calibration` callback fits a global and a per-kind temperature on an eval split and reports out-of-fold ECE, Brier and NLL. It supports eight model families (JEV, Clef, OmniJev, Kev, THX-02, Laya, StartLux, H2O-4B) and any CausalLM. Video for the `omnijev` type enters as a 4x4 mosaic of 16 frames. Verification ran on "8× L20X (143 GiB)". Licence of ms-swift: not read in this pass.
- Check of our entry:
  - Open Jev "150M ModernBERT trainable on a Colab T4 in ~30 minutes": CONFIRMED.
  - bekko-system-one "17M to 400M models with ONNX inference": CONFIRMED.
  - ms-swift "a `decision` task with proper-scoring-rule losses and temperature calibration": CONFIRMED.
- Relation to the claim:
  - (a) No. Open Jev and bekko are text only; ms-swift is a training tool.
  - (b) No for velocity. Open Jev and ms-swift test calibration of typed text answers only.
  - (c) No.
- Use for the design: a metric and a method. The ms-swift out-of-fold temperature fit (two folds, per-kind temperature, minimum 10 items) is a ready calibration protocol. The Open Jev note that unbounded temperature on soft targets is degenerate (T = 400) is a failure mode to guard against.
- Quotes:
  - "All decision losses are **proper scoring rules** computed per-question over each question's own option set." (ms-swift `Decision.md`, Loss Functions)
  - "Unbounded temperature scaling on soft targets is degenerate" (Open Jev README, Traps)

### Extra: the second "OmniJev" (tinnel123666888, 2026)

This is not an entry of our list. I report it because extra check 2 asks where the robot model comes from.

- Source read: ModelScope card `AI-ModelScope/OmniJev` (README, in full); https://github.com/tinnel123666888/OmniJev README searched for robot, action, training and latency terms; `docs/v12_development.md` (in full); `mso/templates.py` searched; `docs/dataset_scores_v11.md` searched.
- What it is: a Qwen3.5 (0.8B, 2B, 4B) LoRA rank-32 decision adapter with decision and ordinal heads. Developers: "Beijing Zhongguancun Academy, the Institute of Automation, Chinese Academy of Sciences, and Zevo". The ms-swift document lists it as the `omnijev` model type. It is a different project from the OmniJev GitHub organisation.
- Robot outputs: the `libero` template asks "in which direction should the gripper mainly move?" over seven classes ("forward", "backward", "left", "right", "up", "down", "stay still"), plus a gripper open or close choice and a holding noul. The README shows "two-view robot scenes" and LIBERO-10 replays. Score audit: RoboArena wrist-view and LIBERO-10 families; the Bridge jog `jg_axis` question scores 20.11 to 23.46% (score audit, per question type).
- Confidence: "Mean family ECE" of 5.89% for v1.1 4B; the card says these are raw reports, "not a new evaluation of the calibrated serving outputs".
- Speed: historical 4B 294 ms for one question on one A800-SXM4-40GB (README, Latency).
- Limits: "reliable closed-loop gameplay and robot control have not been established" (README). The v1.2 continuous action head is experimental and its weights are not released.
- Relation to the claim: (a) partly, because it gives a calibrated-style direction class, but for the robot's own gripper command, not for an object. (b) no for velocity. (c) no.
- Licence: Apache-2.0 for adapter and code.

## Nearer works that the sources cite

- VideoJev (Zhu et al., arXiv 2610.18615), cited by MJev-Spatial: a System One model with a shared candidate scorer for temporal grounding and video question answering; it may hold the nearest video design.
- EmbodiedJev (FBddcz and contributors, 2026), cited by MJev-Spatial and the gallery: decision interfaces for skill and action selection in a MuJoCo robot.
- YesTrack (ref. [31] of Objev): verifies tracked objects with Yes/No answers, trained per tracking task; a decision model inside tracking.
- EVT-Bench person-following task settings (ref. [42] of VLX-Decide): the source of the Habitat target-tracking video data that VLX-Decide uses.
- The second OmniJev (tinnel123666888/OmniJev): a gripper direction class from robot camera views; see the extra section.

## Open questions for the authors

1. Does a categorical direction of the robot's own gripper (second OmniJev) or a choice among supplied trajectories (VLX-Decide) count against claim part (a)? Part (a) says "the motion or the velocity of an object". The design must state whether "object" excludes the ego robot.
2. Should the velocity model read one frame, two frames, or a clip? PlayJev reports failure from one frame; Objev and VLX-Decide use 8 sampled frames.
3. Should a speed be read as bins (MJev-Spatial log1p coarse plus linear fine) or as a regression with a variance? MJev-Spatial reports that its finer bins gave higher error.
4. Which calibration metric and protocol does the design adopt: 15-bin ECE with a held-out split (Objev), out-of-fold temperature fit (ms-swift), or another?
5. Which base recipe and licence are acceptable? Objev weights are CC BY-NC-SA 4.0 (non-commercial); VLX-Decide weights are under the OmAI Model License; OneJev and PlayJev are Apache-2.0.
