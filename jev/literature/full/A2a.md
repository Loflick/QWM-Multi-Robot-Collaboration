# A2a. Open training recipes of the "System One" class, first half

Reader of group A2a. Read on 2026-12-10. Entries: part file `part_A_class_and_calibration.md`, lines 37 to 56.

| Entry | Read | Our entry | Threat to a claim part |
|---|---|---|---|
| NanoJev | FULL (README, 5 docs, model card, training recipe) | CORRECTED | low (a) |
| GS1 (BIGAI) | FULL (README, docs model, RLCD, inference, model card, compiler source) | CORRECTED | low (a), low (b) |
| OpenJev-RLCD / PRDO | FULL (README; arXiv v2 main text sections 1 to 7) | CORRECTED | low (b) |
| Tachyone (tachyone-multi) | FULL (model card, docs/training.md, benchmark report header) | CORRECTED | none |
| Jeveration | FULL (arXiv v2 main text and supplement, README, dense code) | CONFIRMED | low (a) |
| GUI-Decisions | FULL (README, HF blog post with appendix, model card, task and training source) | CORRECTED | low (a), low (b) |

No entry of this group is a high threat. No entry estimates the velocity or the motion of an object as an output.

## Answers to the extra checks of the group

### Check 1. GUI-Decisions mask encoding

The encoding is real. Three sources state it.

- Repository, `slotread/tasks.py`, class `SegTask`: "A referred object's mask as a centre + K ray lengths; rays are fractions of the image diagonal, log-warped." The default is `K=24`. `slotread/train.py` has `--rays` with default 24.
- Repository, `slotread/geometry.py`, `radial_encode`: the centre is "the point inside the mask farthest from its boundary". "Ray k at angle 2 pi k / K (0 = right, turning clockwise on screen): the distance to the farthest mask pixel along it."
- Model card of `infinitylogesh/GUI-Decisions-31B`: "It also reads boxes (centre + log size) and coarse masks (centre + 24 rays) for general objects."
- HF blog post, appendix A.2: "Masks are a centre plus 24 ray lengths ("how far the object reaches in each direction"), drawn as a polygon."

The earlier HTTP 401 came from the LoRA card. The cards `GUI-Decisions-31B-LoRA` and `GUI-Decisions-2B-LoRA` return HTTP 401 today. The merged card `GUI-Decisions-31B` returns HTTP 200.

### Check 2. Facts for each recipe

| Recipe | Base model, size | Training hardware | Training time | Training memory | Inference time, hardware | Licence: code / weights | Training code |
|---|---|---|---|---|---|---|---|
| NanoJev | Qwen3-0.6B | A100 80GB (training recipe, "recorded environment") | not stated (600 updates, 24 questions each) | not stated (BF16, gradient checkpointing, 8,192-token maximum) | not stated | MIT / not stated ("the Qwen base model retains its upstream license") | public (configs, `train_unified_games.py`) |
| GS1 | Qwen3.5; 0.88B, 2.3B, 4.7B, 8.8B stored parameters | not stated | not stated | not stated | GS1-0.8B: 12.51 ms P50 with CUDA Graph, 54.10 ms default; GS1-4B: 35.17 ms; RTX 4090 48 GiB, 256 tokens, one question | Apache-2.0 / Apache-2.0 | not public: "it does not supply a complete trainer, training corpus or hyperparameter recipe" |
| OpenJev-RLCD / PRDO | Qwen3-0.6B, Qwen3-1.7B, SmolLM3-3B, Phi-4-mini (3.8B) | one NVIDIA RTX 6000 Ada, 48 GB, per run; 125 GB host memory | 0.7 to 2.3 h (Qwen3), 3 to 4.5 h (3B and 3.8B) per 400 steps | 48 GB GPU; 3B and 3.8B runs put optimizer state in host memory, "about 50–60 GB per run" | not stated | MIT / no weights released | public |
| Tachyone | ModernBERT-large (English), mmBERT-base (multilingual); sizes not stated | model card: NVIDIA L4 23GB; `docs/training.md`: RTX 3060 12GB | not stated; the choice-bank fit takes "~10 min on an L4" | within 12 GB VRAM (design target in `docs/training.md`) | p50 53.2 to 59.2 ms; CUDA-graph path 3.84 ms (multilingual) and 6.83 ms (English); GPU not named in the report environment | Apache-2.0 / Apache-2.0 | public (`training/finetune_rlcd.py` and others) |
| Jeveration | Qwen3.5-4B, frozen; 5.2B parameters with heads and adapters; about 1.0B trainable | four NVIDIA RTX PRO 6000 GPUs, one machine | about four days (92k plus 6.7k steps) | not stated | 77.8 ms text-to-image, 91.7 ms image-to-image, about 78 ms dense prediction; one H200, batch 1 | Apache-2.0 / Apache-2.0 | not public: "This repository contains the inference code." |
| GUI-Decisions | Gemma 4 31B (LoRA r 16); GUI-Owl-1.5-2B | one RTX PRO 6000, 96 GB | about 4 hours for run E3 (model card) | not stated beyond the 96 GB GPU; bf16 weights are 62 GB | 146 ms per step on vLLM with NVFP4 (blog); 152 ms LoRA, 190 ms merged; 2B: 83 to 93 ms; one RTX PRO 6000 | no LICENSE file in the repository / Apache-2.0 on the merged 31B card | public (`slotread/train.py`) |

### Check 3. Jeveration in full

- Dense output to choices. The model resizes the input image to 576 x 768 pixels. It appends 432 decision tokens. Each token is a spatial query aligned with the visual token of one 32 x 32-pixel cell. Each query starts from a learned vector plus a projection of its visual token. A task head decodes each query into a 2 x 2-cell window of per-pixel values. The code blends the overlapping windows by a tent-weighted overlap-add (`jeveration/dense.py`). Segmentation takes the argmax of 13 class logits at each pixel. Depth is the exponent of a log-depth value. Normals are unit vectors.
- Speed. About 78 ms per dense prediction on one H200 at batch 1, the median of five calls after two warm-up calls.
- Training cost. Phase 1: 80k steps (generation) plus 12k steps (all tasks), batch 256. Phase 2: 5k plus 1.7k steps, batch 64. About four days on one machine with four RTX PRO 6000 GPUs. The paper gives no memory figure. The weights download is 6.5 GB.
- Uncertainty. Depth and normals are point values with an l1 and a 1 − cos loss. Segmentation logits exist, but the paper does not test their calibration. The only use of confidence is in training: the correction step "re-masks the 50% least confident positions" of a generated image.
- Video, motion, more than one frame. Not found in the source. The text has no word "video", "temporal", "motion" or "frame" in this sense. Each task takes one image or one prompt. The conclusion states only: "We expect this paradigm to extend to further visual tasks and modalities."

### Check 4. Image input and a second or third frame

| Recipe | Image input | Second or third frame without a change of the architecture |
|---|---|---|
| NanoJev | No. The state is text, a dict or a list. ViZDoom states are a "structured visible-state observation". | Yes as text. The Predict Position state already holds "Up to 4 observations" of visible history. No image path exists. |
| GS1 | Yes in the code. The model keeps the Qwen3.5 vision tower. The template accepts a state that is a list of text items and inline base64 images. The reported benchmarks are text only. | Yes in format. The template loops over all image items of the state, so two or three images fit one state. No result on images is reported, so the quality is unknown. |
| OpenJev-RLCD / PRDO | No. Text LLMs only. | No image path. |
| Tachyone | No. Text encoders; pipeline tag `text-classification`. | No image path. |
| Jeveration | Yes. One input image for image-to-image and dense tasks. | Not stated. The 432 dense queries align with the visual tokens of one image. A second frame needs a decision on which visual tokens the queries read. I do not decide whether that is an architecture change. |
| GUI-Decisions | Yes. One screenshot or photo per request. | Not stated. Earlier steps enter as text lines ("`previous` takes earlier steps as numbered lines"). The 2B serve command sets `--limit-mm-per-prompt {"image":1}`. The model card states "no memory". |

## Entries

### NanoJev (2026)

- Source read: https://github.com/TianyuCodings/NanoJev README (1,128 words); docs `UNIFIED_DEVELOPMENT_RELEASE.md`, `TYPESAFE_CONTRACT.md`, `SONIC_PREDICT_POSITION.md`, `SONIC_PREDICT_POSITION_RESULTS.md`, first part of `RLCD_EXPERIMENT.md`; config `sonic_unified_sft_v1.json`; HF model card `C-Tianyu/NanoJev`; HF `TRAINING_RECIPE.md` (645 words). GitHub API licence field.
- What it does: A 0.6B decision model gets a text state, a question and 2 to 255 candidates. It returns a probability for each candidate with no output tokens. Choice uses set attention and a softmax; Boolean uses a sigmoid; Score is a distribution over 2 to 10 levels. One checkpoint plays Maze, Snake, ViZDoom Basic and ViZDoom Predict Position. Training is mixed-task supervised cross entropy on 10,893 eligible questions. Predict Position targets come from the Sonic Doom visual expert, a CNN and GRU on RGB frames; the student gets structured text.
- Results that matter to us: Predict Position (a moving target) test 27/128 for NanoJev against 11/128 for Jev (`SONIC_PREDICT_POSITION_RESULTS.md`, Test results). The visual expert scores 125/128. OOD (eight-tick cadence) 10/128 against 8/128, p = 0.8145. No inference latency figure.
- Confidence: The model outputs a softmax. The data has a calibration split of 1,709 rows, but I found no calibration result in the documents I read. `TYPESAFE_CONTRACT.md` states: "A normalized distribution alone does not establish empirical probability calibration." `RLCD_EXPERIMENT.md` tests a sampled proper-reward objective and states that the evidence "does not establish that the sampled method is better than direct controls".
- Code, weights, licence: code MIT. Weights public on HF without login; weights licence not stated beyond the Qwen upstream licence. Training script and configs public.
- Check of our entry:
  - Backbone Qwen3-0.6B: CONFIRMED.
  - Heads (Choice 2 to 255 by set attention and softmax, Boolean sigmoid, Score 2 to 10 levels with expectation): CONFIRMED.
  - Loss "complete-question cross entropy": CONFIRMED.
  - 10,898 training questions from game tasks: CONFIRMED (10,893 pass the target filter).
  - MIT licence, configs and scripts in the repo: CONFIRMED for code. Weights licence not stated.
  - RLCD is a roadmap item: CONFIRMED. Add: an RLCD-inspired experiment exists in `docs/RLCD_EXPERIMENT.md`; the release does not use it.
  - Compute not stated: WRONG. `TRAINING_RECIPE.md` records "A100 80GB". Time and memory are not stated.
  - Image input not stated: WRONG. Input is text only. The visual expert is the teacher, not the model.
- Relation to the claim: (a) partly: it acts on a moving target from up to four text observations, but it outputs an action, not a velocity. (b) no: no calibration test. (c) no: one agent, no messages.
- Use for the design: a method choice. A text history of several observations is a cheap way to give a decision model motion cues. Predict Position is a possible small test bed.
- Quotes:
  - "The student receives the existing 320x240 structured visible-state observation with the current materials." (`SONIC_PREDICT_POSITION.md`, Expert collection)
  - "The recorded environment is Python 3.14.4, PyTorch 2.14.0, Transformers 5.17.0, Safetensors 0.8.0, NumPy 2.5.3, ViZDoom 1.3.0 and A100 80GB." (`TRAINING_RECIPE.md`)

### GS1 (BIGAI) (2026)

- Source read: https://github.com/bigai-nlco/GS1 README (1,332 words); `docs/model.md` (846), `docs/RLCD.md` (2,042), `docs/inference.md` (764); grep of `docs/api.md`; `gs1/model/compiler.py` template and visual-state lines; HF model card `bigai/GS1-0.8B` (grep); LICENSE head.
- What it does: GS1 is a family of decision models on Qwen3.5 at four sizes. Candidates read their joint context through segmented bidirectional attention. A cross-attention decision head pools question and candidate spans and queries the state. It gives one FP32 logit per candidate. Choice, Noul and Score come out with zero generated tokens. Training is supervised adaptation with NLL plus Brier loss, then CRPO, a GRPO-like update with a Brier-shaped reward on the sampled action probability.
- Results that matter to us: Decision Index 56.12 (0.8B) to 70.45 (9B) on 43 text benchmarks (README). Latency GS1-0.8B 12.51 ms P50 with CUDA Graph on an RTX 4090, 4.07 GiB graph memory (README, Inference performance).
- Confidence: Choice confidence is (K max q − 1)/(K − 1). The RLCD doc states it "is a monotone transformation of the maximum probability and supplies no independent evidence". An optional scalar temperature loads with the model. The doc lists ECE and reliability bins as the evaluation, but I found no calibration number in the pages I read.
- Code, weights, licence: "Code and released model weights use Apache-2.0". Inference, serving and evaluation code public. No trainer.
- Check of our entry:
  - Sizes 0.8B, 2B, 4B, 9B on Qwen3.5, segmented bidirectional attention, native cross-attention decision head: CONFIRMED.
  - Score returns the expected zero-based level: CONFIRMED.
  - RL uses a Brier reward: CONFIRMED (CRPO). The multi-step form is "a proposed extension".
  - Apache-2.0 for code and weights: CONFIRMED.
  - Data scale and compute not stated: CONFIRMED.
  - Training code release not stated: WRONG. The source states that the repository does not supply a trainer, corpus or recipe.
  - Input is text only: WRONG. The vision tower is kept and the template accepts images in the state (`compiler.py`, lines 40 to 58). The benchmarks are text only.
- Relation to the claim: (a) partly: an open decision model that can take images, with no motion output. (b) partly: a Brier-trained distribution, but its confidence is the top probability and no calibration on images exists. (c) no.
- Use for the design: a baseline candidate. It is the only open model in this group with typed decisions, open weights and a multi-image state. Its quality on images is untested.
- Quotes:
  - "The retained vision tower uses the complete-branch path; the reported decision benchmarks are text-only." (`docs/model.md`, Published configurations)
  - "This document explains the training objectives; it does not supply a complete trainer, training corpus or hyperparameter recipe." (`docs/RLCD.md`, last section)
  - "It measures concentration, not a separately estimated probability of correctness." (`docs/RLCD.md`, Confidence thresholds)

### OpenJev-RLCD / PRDO (2026)

- Source read: https://github.com/ZimmyGao/openjev-rlcd README (3,064 words). https://arxiv.org/pdf/2609.38850 (v2, 1 Nov 2026, 45 pages). I read sections 1 to 7 in full. I read only the titles of appendices A to F; they hold provenance, statistics, thinking mode, CREDO, post-hoc runs and prompts. The arXiv v2 title is now "Beyond Outcome Rewards: Post-Rationale Distribution Optimization for Selective Prediction in Reasoning Models". The README names v1 "OpenJev-RLCD: A Working RLCD Implementation" (tag `arxiv-v1`).
- What it does: A reasoning LLM samples a rationale, then the method reads the next-token distribution over answer options at "Answer:". PRDO samples M = 4 rationales and maximizes a strictly proper score (Brier or log) of each readout. A token-level KL anchor (λ = 0.01) keeps rationales near the initial model; rationales get no reward. Tasks: MMLU-Pro, GSM8K-Verify, ChaosNLI, with ARC-Challenge and SVAMP-Verify for transfer.
- Results that matter to us: Against GRPO+TS on MMLU-Pro, Brier −0.080 to −0.068 and AURC −0.161 to −0.106 on all four models (Sec. 5.1). GRPO puts at least 0.99 confidence on 60.6 to 68.5% of its wrong answers; the Brier objective on 0.3 to 1.2% (Sec. 5.2). Temperature scaling does not repair the ranking.
- Confidence: yes. The confidence is the readout maximum. Tests: Brier, ECE, Murphy decomposition, AURC, oracle coverage, and risk-controlled thresholds with a Clopper–Pearson bound on a calibration split.
- Code, weights, licence: code MIT. Dataset licences listed (ChaosNLI CC BY-NC 4.0). No released weights found; runs save to a local `checkpoints/` folder.
- Check of our entry:
  - M = 4, strictly proper score, KL anchor λ = 0.01: CONFIRMED.
  - Models Qwen3-0.6B, Qwen3-1.7B, SmolLM3-3B, Phi-4-mini, text only: CONFIRMED.
  - Brier 0.068 to 0.080 lower on MMLU-Pro, AURC improves: CONFIRMED (AURC 0.106 to 0.161 lower).
  - Code and run data public: CONFIRMED for code and per-item results. Other run folders come with a data deposit that is not in the repository.
  - Licence not checked: now checked, MIT for code.
  - "paper https://arxiv.org/abs/2609.38850": the arXiv v2 is the PRDO paper, not the OpenJev-RLCD v1 text.
- Relation to the claim: (a) no: text only. (b) partly: it trains a calibrated answer distribution, on text questions, not on velocity. (c) no.
- Use for the design: a metric set. AURC, Brier, Murphy terms and the share of wrong answers at confidence ≥ 0.99 fit our calibration tests. The finding that temperature scaling does not fix a ranking supports a cause test of calibration.
- Quotes:
  - "Temperature scaling can correct a global confidence level after training, but it cannot repair a binary confidence ranking" (Sec. 1)
  - "Each run used one of two NVIDIA RTX 6000 Ada GPUs (48 GB; 125 GB host memory), for about 0.7–2.3 h (Qwen3)" (Sec. 4.12)

### Tachyone (tachyone-multi) (2026)

- Source read: https://huggingface.co/munod/tachyone-multi model card (3,121 words). Extra: `docs/training.md` of https://github.com/munod/tachyone (grep and three excerpts), `benchmarks/report.md` environment block, GitHub API licence field. Self-reported numbers.
- What it does: A text encoder answers `noul`, `choice` and `score` questions about a state in one forward pass. Trunks are ModernBERT-large (English) and mmBERT-base (multilingual) with LoRA. Data is deterministic synthetic JSONL over five domains and seven languages. Training uses an "RLCD proper-scoring objective", then a `choice` head refit on the frozen trunk, then temperature calibration.
- Results that matter to us: holdout phrasing accuracy 0.9825 (English) and 0.9828 (multilingual), ECE 0.032 and 0.006. External probes: XNLI 0.333 (chance 0.333), typed-decisions 0.306.
- Confidence: yes, and the card discloses its limits. English `choice` confidence is a 2D "peakedness × strength" map fitted "on the basis the acceptance reads", so it is an in-sample read. Multilingual temperatures are fitted on 15,000 pooled in-template and holdout predictions. The card states: "Confidence is a property of the distribution, not a guarantee of correctness."
- Code, weights, licence: Apache-2.0 for code and adapters. Training scripts public.
- Check of our entry:
  - ModernBERT-large and mmBERT-base: CONFIRMED.
  - LoRA r = 64: PARTLY WRONG. r = 64 is the multilingual arm; English is r = 16. The `choice` bank is refit at rank 128 on the frozen trunk.
  - RLCD proper-scoring objective: CONFIRMED.
  - Per-type temperature scaling on 15,000 held-out predictions: WRONG in part. The 15,000 predictions are "pooled in-template + holdout". English uses a fitted cell map, not one temperature.
  - 52,200 records, 8 epochs: CONFIRMED for multilingual. English: 36,000 records, 6 epochs.
  - Trained on an NVIDIA L4: CONFIRMED on the card. `docs/training.md` names an RTX 3060 12GB for its full-scale run. The two sources differ.
  - Apache-2.0, training scripts public: CONFIRMED.
  - ECE 0.003 to 0.032, p50 about 54 ms: CONFIRMED (English p50 58.2 to 59.2 ms).
  - Text only: CONFIRMED.
- Relation to the claim: (a) no. (b) no: text classification calibration. (c) no.
- Use for the design: nothing direct. The card shows how an in-sample calibration fit can look good, which is a warning for our calibration protocol.
- Quotes:
  - "the map is fitted on the basis the acceptance reads" (model card, v0.12.0 note)
  - "Probabilities are only meaningful after **calibration**; the shipped temperature must be applied" (model card, Bias, risks, and limitations)

### Jeveration (Liu et al.) (2026)

- Source read: https://arxiv.org/pdf/2611.24738 (v2, 20 Nov 2026, 15 pages, 8,021 words): all main text, references, and the supplement (sections 1 to 4). README of https://github.com/Carol-lyh/Jeveration. Code `jeveration/dense.py`.
- What it does: A frozen Qwen3.5-4B VLM with shared rank-256 LoRA adapters and task heads returns an image or a dense map in one forward pass. For images, 128 decision tokens each choose a TA-TiTok code; all codes condition on one shared random state for coherence. Training has two phases: a masked model, then distribution matching (after Di[M]O) with a confidence-guided correction. Dense tasks are trained on NYUv2 with ground truth. Text-to-image data: FLUX-Reason-6M images and Qwen-Image renderings of text-to-image-2M prompts.
- Results that matter to us: NYUv2 67.7 mIoU, depth abs. 0.267 m, δ1 0.898, normals 24.2° (Tab. 3). Dense-only single-task models: 67.8, 0.246 m, 21.2°. Text-to-image GenEval 0.74 at 77.8 ms on one H200 (Tab. 1).
- Confidence: no output uncertainty. Depth and normals are point values. Per-position confidence is used only inside training.
- Code, weights, licence: "The code and the Jeveration weights are released under the Apache License 2.0". The repository holds inference code only. Weights 6.5 GB on HF.
- Check of our entry:
  - Frozen Qwen3.5-4B, LoRA rank 256: CONFIRMED.
  - Quote on segmentation Choice and depth and normal Scores: CONFIRMED (Sec. 3.1).
  - Dense heads decode spatial queries aligned to visual tokens: CONFIRMED (Sec. 3.2; 432 queries, supplement Sec. 4).
  - Losses cross-entropy, ℓ1, 1 − cos; no depth uncertainty: CONFIRMED.
  - NYUv2, about four days on four RTX PRO 6000 GPUs: CONFIRMED. The four days cover all training, not only the dense tasks.
  - 67.7 mIoU, 0.267 m, 78 ms on one H200: CONFIRMED.
  - Apache-2.0, only inference code public: CONFIRMED.
- Relation to the claim: (a) partly: a System One model gives a real-valued Score per image position (depth), but not motion or velocity. (b) no: no uncertainty on the Scores. (c) no.
- Use for the design: a method choice. Spatial queries aligned to visual tokens, with a head per query and an overlap-add, is a plain way to get dense per-position outputs from a VLM decision model. A per-object velocity head could use the same query pattern. The cost reference is four days on four RTX PRO 6000 GPUs.
- Quotes:
  - "segmentation is a Choice over semantic classes at each spatial position, and depth and surface normals are real-valued Scores at every position." (Sec. 3.1)
  - "For dense prediction, the decision tokens are spatial queries aligned with the visual tokens of the input image." (Sec. 3.2)
  - "which take about four days on a single machine with four NVIDIA RTX PRO 6000 GPUs." (Sec. 4.1)

### GUI-Decisions (2026)

- Source read: https://github.com/infinitylogesh/GUI-Decisions README (1,214 words); `slotread/tasks.py` (seg task), `slotread/geometry.py` (grep), `slotread/train.py` (arguments), `scripts/sam2_refine.py` (header), `space/README.md` (licence field). HF blog post https://huggingface.co/blog/infinitylogesh/gui-decisions-stop-decoding-coordinates (2,932 words, all sections and appendix). Model card `infinitylogesh/GUI-Decisions-31B` (1,189 words). The author blog URL on `logeshumapathi.com` returns HTTP 404.
- What it does: A multimodal LLM gets one screenshot, an instruction and earlier actions as text. The assistant turn is a fixed template of slots. Each slot answer is the next-token distribution over its labels: action words, or 256 byte-like bins per coordinate. A LoRA trains these slots with cross-entropy on soft ordinal (Gaussian) targets. Data: AGUVIS, Wave-UI, RefCOCO. Boxes are a centre and a log size; masks are a centre and 24 ray lengths.
- Results that matter to us: ScreenSpot clicks 0.866 (LoRA) and 0.869 (merged). RefCOCO val box IoU 0.770. 24-ray masks about 0.56 mIoU on RefCOCO val; SAM 2 prompted by the read box and centre gives 0.792 (blog, A.2). Speed 146 ms per step against 472 to 546 ms for JSON decoding, one RTX PRO 6000 (blog, Latency).
- Confidence: Each coordinate is a full distribution over 256 bins. The blog calls zero-shot reads "a calibrated-ish distribution". On typed decisions, a LoRA with cross-entropy gives Brier 0.041 (blog, 1.1). No calibration test of the coordinate distributions exists.
- Code, weights, licence: Training and serving code public. The repository has no LICENSE file (GitHub API licence field empty). The merged 31B card and the Space state Apache-2.0. The LoRA cards return HTTP 401.
- Check of our entry:
  - Gemma 4 31B LoRA "GUI-Decisions-31B-LoRA" and a 2B variant: CONFIRMED. The 2B base is GUI-Owl-1.5-2B.
  - 256 bins per edge: WRONG word. It is 256 bins per coordinate, one slot for each number.
  - Bin k maps to (k + 0.5)/256: CONFIRMED.
  - Loss "cross-entropy against soft ordinal targets": CONFIRMED.
  - Training on "one RTX PRO 6000, 96 GB", scripts public: CONFIRMED. Add: about 4 hours for run E3.
  - Masks and SAM 2 only in an appendix; "centre and 24 ray lengths" not verified: now CONFIRMED (see check 1).
  - Licence not found: PARTLY. Apache-2.0 on the merged weights card; no licence for the code.
- Relation to the claim: (a) partly: a System One read of continuous values from one image as binned distributions; no motion. (b) partly: the binned output is a distribution, so a spread exists, but nobody tests its calibration. (c) no.
- Use for the design: a method choice. Binned slots with soft ordinal targets give a full distribution over a continuous value in one forward pass. A velocity component could use the same encoding. The design must test the calibration of such bins itself.
- Quotes:
  - "Masks are a centre plus 24 ray lengths ("how far the object reaches in each direction"), drawn as a polygon." (blog, A.2)
  - "Training used cross-entropy against soft ordinal (Gaussian) targets, so the bins form a real distribution over the screen." (model card, How it works)
  - "One step at a time from the screenshot, the instruction and the previous actions: no memory and no acting." (model card, Limits)

## Nearer works that the sources cite

- Wang et al., "JevVLA: Jev-inspired energy-based adaptation for vision-language-action policies", arXiv 2610.35010 (cited by Jeveration). A decision model that scores and corrects robot actions; nearer to robot use than this group.
- Li and Wang, "Jeva: System one models from first principles", arXiv 2610.18773 (cited by Jeveration). Full-set decisions with up to 2,048 candidates; relevant if velocity bins become many candidates.
- Geuter, Cheng and Alvarez-Melis, "Releasing the inner jev: A simple recipe for open decision models", arXiv 2610.17205 (cited by Jeveration). Another open recipe.
- TypeSafe AI, "Box" primitive, docs.typesafe.ai/primitives/box (cited by Jeveration). Jev predicts the four edges of a box; the nearest commercial spatial output.
- Li et al., "So-arena: Benchmarking the capability spectrum and reliability of system one models", arXiv 2611.15777 (cited by Jeveration). A reliability benchmark that may hold calibration tests.

## Open questions for the authors

1. GS1 keeps a vision tower and accepts images, but reports only text results. Do we test GS1 on image states as a baseline for part (a), or do we treat it as text only?
2. For a velocity output, do we use binned slots with soft ordinal targets (GUI-Decisions) or a real-valued Score per spatial query (Jeveration)? The first gives a distribution; the second gives a point value.
3. For two or three frames, do we pass several images in one state (GS1 format), or a text history of earlier observations (NanoJev format)? The choice sets what "without a change of the architecture" means.
4. Tachyone and GS1 show that a confidence can be a monotone map of the top probability or an in-sample fit. Which held-out split and which metrics (ECE, Brier, AURC) define "calibrated" for part (b)?
