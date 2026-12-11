# B1a: full reads of segmentation and point tracking (part B, lines 5 to 32)

Reader: one agent of the literature team. Read date: 2026-12-11. Sources are in the order of `part_B_perception.md`.
All numbers are self-reported by the authors. "Not stated" means the sources that I read do not give the value.

| Entry | Read | Our entry | Threat to a claim part |
|---|---|---|---|
| SAM 2 and SAM 2.1 | PARTIAL (main text §1 to §4 and §6.3 to §8, limitations, App. D parts; §5 data engine and most appendices not read) | CONFIRMED, with an addition | none |
| EdgeTAM | FULL | CORRECTED (it has a mask confidence head) | none |
| EfficientTAM | FULL | CORRECTED (10 FPS needs 512x512 input; it has an IoU head) | none |
| YOLO26-seg | FULL (docs page and licence page) | CONFIRMED | none |
| RTMDet-Ins | FULL (main text; App. A on rotated boxes skimmed) | CORRECTED (licence is Apache 2.0; it gives a score per instance) | none |
| CoTracker3 | FULL | CORRECTED (the paper has a confidence head) | low (b) |
| TAPIR and Online TAPIR | FULL (main text, App. A to C; App. D diffusion skimmed) | CONFIRMED, with an addition (uncertainty head) | low (b) |
| BootsTAP / BootsTAPIR | FULL (main text, App. B) | CORRECTED (the paper gives a speed) | low (b) |

## Answer to the extra check on point tracker confidence (part file line 177)

The line 177 note is incomplete. All three point tracker papers have a per-point position confidence head.

- TAPIR outputs, for each frame, a probability `u_t` that the position is more than a threshold δ from the truth.
  The target is 1 if the prediction error is larger than δ, else 0. The loss is a binary cross entropy.
  The open-source model sets δ to 6 pixels (§6). The test uses it only as a gate: visible if (1 − u)(1 − o) > 0.5.
- BootsTAPIR keeps the same head and the same loss with δ = 6 pixels (§3). On real video, the target is the
  distance between the teacher and the student prediction (Eq. 2).
- CoTracker3 outputs a confidence `C_t` in [0, 1]. The target is 1 if the track is within 12 pixels of the truth (Eq. 3).
  During training on pseudo-labels, the authors freeze the confidence and visibility head (§3.3, Table 7).
  At test time, "We multiply predicted visibility by predicted confidence and apply a threshold" (§4.1).
- The public CoTracker predictor returns a boolean visibility only. In online mode it multiplies visibility by confidence
  before the threshold (`cotracker/predictor.py`, lines 288 to 308). In offline mode it thresholds visibility only.
- No paper tests calibration. No paper reports ECE, a reliability diagram, NLL, or a sharpness metric.
  The only test is the AJ and OA gain from the gate (TAPIR Table 6: AJ on Kinetics 57.2 with, 54.4 without).
- The confidence is a binary "error below δ" probability on a 2D image position. It is not a variance, and it is not on a velocity.

## Entries

### SAM 2 and SAM 2.1 (2024)

- Source read: https://arxiv.org/abs/2408.00714 (v2, PDF, 24,965 words in total). I read §1 to §4, §6.3, §7, §8,
  the limitations, App. D.1 (architecture), the loss and the speed benchmark text. I did not read §5 (data engine), §6.1, §6.2,
  and most of the appendix. README and LICENSE of https://github.com/facebookresearch/sam2.
- What it does: promptable segmentation of an object in images and video. Input is a video stream and a prompt
  (click, box, or mask) on any frame. Output is a mask for each prompted object in each frame. A streaming memory bank holds
  up to N recent frames and M prompted frames. Training data is SA-1B and the SA-V video set (35.5M masks, 50.9K videos).
  Input size is 1024x1024.
- Results that matter to us: README, SAM 2.1 (29 September 2024), A100, "torch 2.5.1, cuda 12.4", all components compiled:
  tiny 38.9M params, 91.2 FPS, SA-V test J&F 76.5, MOSE val 71.8; small 46M, 84.8 FPS, 76.6, 73.5; base_plus 80.8M,
  64.1 FPS, 78.2, 73.7; large 224.4M, 39.5 FPS, 79.5, 74.6. Paper §7: Hiera-B+ 43.8 FPS and Hiera-L 30.2 FPS, A100, batch 1,
  PyTorch 2.3.1, CUDA 12.1, bfloat16 autocast, only the image encoder compiled. Paper Table 6 (Hiera-B+): DAVIS 2017 val J&F 90.2.
- Smallest model speed: sam2.1_hiera_tiny, 91.2 FPS on an A100 (README). EfficientTAM measures SAM 2 tiny at 47.2 FPS on an A100.
  EdgeTAM states that the smallest SAM 2 runs at about 1 FPS on an iPhone 15 Pro Max.
- Confidence: yes, two heads, not calibrated. A predicted IoU per mask (sigmoid, trained with an L1 or MAE loss) and an
  object presence (occlusion) score trained with cross entropy (App. D). No calibration test.
- Code, weights, licence: code, training code and checkpoints under Apache 2.0 (README and LICENSE). Demo fonts under SIL OFL 1.1.
  An optional connected component step uses `cc_torch` under its own licence. Python >= 3.10, torch >= 2.5.1, torchvision >= 0.20.1.
- Check of our entry:
  - Input video and prompt, output a mask per object per frame, streaming memory: CONFIRMED.
  - Speeds 91.2, 84.8, 64.1, 39.5 FPS on an A100 with torch 2.5.1 and CUDA 12.4: CONFIRMED (README).
  - Licence Apache 2.0: CONFIRMED.
  - Checkpoints from 29 September 2024: CONFIRMED.
  - README does not describe a confidence output: CONFIRMED for the README. The paper describes an IoU head and an object presence head.
- Relation to the claim: (a) no, it outputs masks, not motion. (b) no, its confidence is on mask quality, not on velocity.
  (c) no, single camera and no team.
- Use for the design: a baseline mask source for the modular pipeline. The IoU score is a candidate input for the confidence.
- Quotes:
  - "we add an additional head that predicts whether the object of interest is present on the current frame" (§4).
  - "to apply a sigmoid activation to the IoU logits to restrict the output into the range between 0 and 1" (App. D).
  - "Speed measured on an A100 with `torch 2.5.1, cuda 12.4`." (README).

### EdgeTAM (2025)

- Source read: https://arxiv.org/abs/2501.07256 (v1, PDF, 8,397 words): all main text and App. A to C.
  README and LICENSE of https://github.com/facebookresearch/EdgeTAM.
- What it does: a SAM 2 variant for phones. It uses a RepViT-M1 image encoder and two memory attention blocks.
  A "2D Spatial Perceiver" compresses each frame memory to 256 global and 256 2D latents. Distillation from SAM2-HieraB+
  aligns the image encoder features and the memory attention output. Training data is SA-1B, SA-V, DAVIS, MOSE and YTVOS,
  without the SAM 2 internal data. Input size is 1024x1024.
- Results that matter to us: Table 2: J&F MOSE val 70.0, DAVIS 2017 val 87.7, SA-V val 72.3, SA-V test 71.7, YTVOS G 86.2.
  Speed 150.9 FPS on an A100 with torch compile, 15.7 FPS on an iPhone 15 Pro Max. App. C: the iPhone speed uses CoreML
  on CPU and NPU with iOS 18.1. On the A100 the GPU use is below 50 percent, and the CPU and IO limit the speed.
  Ablation Table 3(c): RepViT-M1 with one memory attention block gives 22.2 FPS on the iPhone (SA-V val 64.3).
- Smallest model speed: one released model. 15.7 FPS on an iPhone 15 Pro Max, 150.9 FPS on an A100. Precision on the phone:
  the README says "without quantization". Parameter count: not stated.
- Confidence: yes, inherited from SAM 2. The paper trains "L1 loss for mask confidence prediction" and a BCE loss for occlusion
  (§3.3). No calibration test.
- Code, weights, licence: "The EdgeTAM model checkpoints and code are licensed under Apache 2.0" (README). LICENSE is Apache 2.0.
  Python >= 3.10, torch >= 2.3.1, torchvision >= 0.18.1. A CoreML export script exists.
- Check of our entry:
  - Light SAM 2 variant for video object segmentation: CONFIRMED.
  - 16 FPS on an iPhone 15 Pro Max without quantization: CONFIRMED (Table 2 gives 15.7).
  - 150.9 FPS on an A100 with torch compile: CONFIRMED.
  - J&F 87.7 DAVIS, 70.0 MOSE, 72.3 SA-V val: CONFIRMED.
  - Code and checkpoint public under Apache 2.0: CONFIRMED.
  - No confidence output described: WRONG. The paper keeps the mask confidence (IoU) head and the occlusion head (§3.3).
- Relation to the claim: (a) no. (b) no. (c) no. Same reasons as SAM 2.
- Use for the design: the smallest SAM 2 class mask tracker for an edge device baseline.
- Quotes:
  - "dice loss [54] and focal loss [35] for mask prediction and L1 loss for mask confidence prediction" (§3.3).
  - "benchmark with the performance report tool of XCode with iOS 18.1 on an iPhone 15 Pro Max" (App. C).

### EfficientTAM (2024)

- Source read: https://arxiv.org/abs/2411.18933 (v1, PDF, 11,175 words): all main text and App. A to C.
  README and LICENSE of https://github.com/yformer/EfficientTAM.
- What it does: a SAM 2 variant with a plain ViT-Tiny or ViT-Small encoder (SAMI pretrained) and a memory cross-attention
  that average-pools the spatial memory keys and values in 2x2 windows (the "/2" models). Training data is SA-1B and SA-V only.
  Input size is 1024x1024 by default.
- Results that matter to us: Table 1 (A100, batch 1, 1024x1024): EfficientTAM-Ti/2 18M params, 109.4 FPS, 261.4 ms per frame on
  an iPhone 15 Pro Max, SA-V test 70.8; Ti 18M, 96.2 FPS, 840.5 ms, 70.7; S/2 34M, 109.4 FPS, 450 ms, 74.0; S 34M, 85.0 FPS,
  1010.8 ms, 74.5. SAM 2 (B+) 81M, 43.8 FPS, SA-V test 74.7. Table 5: EfficientTAM-S at 512x512 runs 134 FPS on the A100 and
  80.6 ms on the iPhone, with SA-V test 71.5.
- Smallest model speed: EfficientTAM-Ti/2, 109.4 FPS on an A100 and 261.4 ms per frame (about 3.8 FPS) on an iPhone 15 Pro Max,
  at 1024x1024. Precision for the speed test: not stated (training uses bfloat16).
- Confidence: yes, inherited from SAM 2. Training uses an MAE loss for the IoU prediction and cross entropy for object presence (§4.1).
  No calibration test.
- Code, weights, licence: "Efficient track anything checkpoints and codebase are licensed under Apache 2.0" (README). LICENSE is
  Apache 2.0. The README example loads `efficienttam_s`. The README gives Python 3.12 in its conda example.
- Check of our entry:
  - SAM 2 variant with a plain ViT encoder: CONFIRMED.
  - About 2x faster than SAM 2 on an A100: CONFIRMED (85.0 against 43.8 FPS, Table 1).
  - About 10 FPS on an iPhone 15 Pro Max: CORRECTED. This needs 512x512 input (80.6 ms, Table 5). At 1024x1024 the
    fastest model takes 261.4 ms per frame.
  - Code and checkpoints (efficienttam_s) under Apache 2.0: CONFIRMED.
  - No confidence output described: WRONG. The model trains an IoU head and an object presence head (§4.1).
- Relation to the claim: (a) no. (b) no. (c) no.
- Use for the design: an alternative edge mask tracker. Table 5 shows the resolution trade-off on a phone.
- Quotes:
  - "it improves the efficiency, especially on mobile device, 12.5x speedup on iPhone 15" (§4.3, about 512x512 input).
  - "mean-absolution-error loss for IoU prediction, and cross-entropy loss for object prediction" (§4.1).

### YOLO26-seg (Ultralytics) (2026 docs)

- Source read: https://docs.ultralytics.com/tasks/segment/ (full page, about 13,000 words with the scripts removed),
  https://www.ultralytics.com/license (full page), and the LICENSE file of https://github.com/ultralytics/ultralytics (AGPL-3.0).
- What it does: single-image instance segmentation of the 80 COCO classes. Input is one image at 640. Output per instance is a
  binary mask, a polygon, a box, a class, and a confidence. It has no identity across frames by itself. Training on a custom set
  uses a YAML data file, for example 100 epochs at 640.
- Results that matter to us: COCO val2017, "e2e" mAP, T4 TensorRT10 latency: YOLO26n-seg 2.7M params, box 39.6, mask 33.9,
  2.1 ms; s 10.4M, 47.3, 40.0, 3.3 ms; m 23.6M, 52.5, 44.1, 6.7 ms; l 28.0M, 54.4, 45.5, 8.0 ms; x 62.8M, 56.5, 47.0, 16.4 ms.
  CPU ONNX latency for n is 53.3 ms. The precision of the TensorRT test is not stated. The page also points to an unreleased
  YOLO27 preview.
- Confidence: a per-instance class confidence. No calibration test on the page.
- Code, weights, licence: AGPL-3.0 or the Ultralytics Enterprise License. The docs state that models trained on own data are
  AGPL-3.0 by default. The licence page says AGPL compliance can include release of model weights.
- Check of our entry:
  - Output is mask, box, class and confidence per instance: CONFIRMED.
  - No identity across frames by itself: CONFIRMED (the page describes per-image results only).
  - YOLO26n-seg 2.1 ms (33.9), s 3.3 ms (40.0), x 16.4 ms (47.0) on T4 TensorRT10: CONFIRMED.
  - AGPL-3.0 or Enterprise licence for closed source: CONFIRMED.
- Relation to the claim: (a) no. (b) no. (c) no.
- Use for the design: an alternative detector baseline. The AGPL terms are a constraint.
- Quotes:
  - "segmentation models you train on your own data are AGPL-3.0 by default" (docs FAQ).
  - "Speed averaged over COCO val images with ONNX on CPU and TensorRT10 on an NVIDIA T4 GPU." (docs, Models).

### RTMDet-Ins (2022)

- Source read: https://arxiv.org/abs/2212.07784 (v2, PDF, 11,187 words): all main text; App. A (rotated boxes) skimmed.
  mmdetection: `LICENSE`, `README.md`, `configs/rtmdet/README.md`, the configs `rtmdet-ins_tiny_8xb32-300e_coco.py`,
  `rtmdet-ins_s_8xb32-300e_coco.py`, `rtmdet-ins_l_8xb32-300e_coco.py`, `rtmdet_l_8xb32-300e_coco.py`,
  `docs/en/get_started.md`, `docs/en/user_guides/train.md`, `requirements/mminstall.txt`, `mmdet/__init__.py`, `mmdet/version.py`.
- What it does: a one-stage real-time detector with CSPNeXt blocks (5x5 depth-wise convolution) and a shared head with separate
  BN. RTMDet-Ins adds a kernel head and a mask feature head (CondInst style) and a dice loss. Input is one image at 640x640.
  Output per instance is a box, a class score, and a mask. Training data is COCO train2017.
- Results that matter to us: paper Table 3 and README, COCO val2017, TensorRT 8.4.3, cuDNN 8.2.0, FP16, batch 1, RTX 3090,
  box NMS and top-100 mask post-processing included: RTMDet-Ins-tiny 5.6M params, 11.8 GFLOPs, 1.70 ms, box AP 40.5,
  mask AP 35.4; -s 10.18M, 1.93 ms, 38.7; -m 27.58M, 2.69 ms, 42.1; -l 57.37M, 3.68 ms, 43.7; -x 102.7M, 5.31 ms, 44.6.
- Confidence: a class score per instance. The class loss is QualityFocalLoss, with the IoU as a soft target (config).
  The test config keeps instances with score above 0.05 and at most 100 per image. No calibration test.
- Code, weights, licence: the mmdetection `LICENSE` file starts "Copyright 2018-2023 OpenMMLab. All rights reserved." and is the
  Apache License 2.0. The README states Apache 2.0. The weights are links in the README; no separate weight licence is stated.
- Training recipe for a new data set (as the repository documents it):
  - Config: `configs/rtmdet/rtmdet-ins_tiny_8xb32-300e_coco.py`. It inherits `-s`, then `-l`, then `rtmdet_l_8xb32-300e_coco.py`.
  - Backbone init: `cspnext-tiny_imagenet_600e.pth`. Model: deepen 0.167, widen 0.375, neck 96 channels, head 96 channels.
  - Schedule: 300 epochs. The pipeline switches at epoch 280 to the stage-2 pipeline (20 epochs). AdamW, lr 0.004, weight decay
    0.05, 1000 warm-up iterations, flat then cosine. Batch 32 per GPU on 8 GPUs (256). EMA momentum 0.0002.
  - Augmentation stage 1: CachedMosaic, RandomResize (scale 1280, ratio 0.5 to 2.0), RandomCrop 640, YOLOX HSV, flip,
    CachedMixUp. Stage 2: RandomResize at 640, crop, HSV, flip.
  - Data format: COCO JSON with polygon masks (`LoadAnnotations(with_mask=True, poly2mask=False)`), loaded by `CocoDataset`.
    `train.md` gives the steps: convert the data to COCO format, set `metainfo` classes, `data_root` and `ann_file`, set
    `num_classes` in the head (80 by default), set `load_from` to a COCO checkpoint, then run `python tools/train.py <config>`.
  - Learning rate: the default lr is for the batch in the config name. `--auto-scale-lr` scales it to the real batch.
- Packages and versions: mmdet 3.3.0 (released 5/1/2024). `mmcv>=2.0.0rc4,<2.2.0` and `mmengine>=0.7.1,<1.0.0`
  (`mminstall.txt`, enforced by asserts in `mmdet/__init__.py`). `get_started.md`: Python 3.7+, CUDA 9.2+, PyTorch 1.8+.
  The README: "The main branch works with **PyTorch 1.8+**." The documents give only lower bounds. They name no tested upper
  version of PyTorch or Python. The example environment uses Python 3.8. TensorRT export needs MMDeploy >= v1.0.0rc2.
- Check of our entry:
  - Real-time instance segmentation: CONFIRMED.
  - TensorRT FP16 latency on an RTX 3090, batch 1: tiny 1.70 ms (35.4), -s 1.93 ms (38.7), -x 5.31 ms (44.6): CONFIRMED.
  - The page does not show the licence: CORRECTED. The repository licence is Apache 2.0.
  - A confidence output is not stated: CORRECTED. Each instance has a class score (QualityFocalLoss, `score_thr=0.05`).
- Relation to the claim: (a) no. (b) no. (c) no.
- Use for the design: the detector of the first baseline. The recipe above is the documented path.
- Quotes:
  - "The latency of all models is tested in the half-precision floating-point format (FP16) on an NVIDIA 3090 GPU with TensorRT 8.4.3 and cuDNN 8.2.0." (§4.1).
  - "MMDetection works on Linux, Windows, and macOS. It requires Python 3.7+, CUDA 9.2+, and PyTorch 1.8+." (`get_started.md`).

### CoTracker3 (2024)

- Source read: https://arxiv.org/abs/2410.11831 (v1, PDF, 8,269 words): all main text and App. A to D.
  README, `LICENSE.md` and `cotracker/predictor.py` of https://github.com/facebookresearch/co-tracker.
- What it does: point tracking. Input is a video and query points (t, x, y). Output per point and frame is a 2D position,
  a visibility, and a confidence. A transformer updates tracks, confidence and visibility over M iterations with 4D correlation
  features and cross-track attention. It has an online (sliding window, T' frames, step T'/2) and an offline version.
  Training is Kubric, then about 15k real videos with pseudo-labels from four teacher trackers.
- Results that matter to us: Table 1, TAP-Vid at 256x256, query first: DAVIS AJ online 63.8, offline 64.4; Kinetics AJ 55.8 and 54.7.
  Table 2: 25M params; 405 µs per frame per point online, 209 µs offline (BootsTAPIR 78M, 303 µs). The hardware for the time is
  not stated. App. B: about 30 percent faster than LocoTrack. The README gives no speed.
- Confidence: yes. Per point and frame, trained by BCE with the target "within 12 pixels of the truth". Not supervised during
  pseudo-label training (head frozen). Used only as a gate on visibility. No calibration test. The public API returns visibility only.
- Code, weights, licence: `LICENSE.md` is CC BY-NC 4.0. The README: "The majority of CoTracker is licensed under CC-BY-NC",
  with parts under MIT and Apache 2.0. A separate weight licence is not stated. Weights are on Hugging Face (`facebook/cotracker3`).
- Check of our entry:
  - Input video and query points, output tracks (B T N 2) and visibility (B T N 1), offline and online modes: CONFIRMED.
  - The README gives no speed: CONFIRMED. The paper gives µs per frame per point (Table 2).
  - Licence mostly CC-BY-NC: CONFIRMED.
  - No confidence beyond visibility in the README: CONFIRMED for the README. The paper has a confidence head (§3).
- Relation to the claim: (a) partly, tracks give 2D displacement per frame, but no typed velocity of an object.
  (b) partly, a position confidence exists, but it is not on velocity and nobody tests its calibration. (c) no.
- Use for the design: a point tracker baseline. Its confidence head is the nearest prior art for a per-point confidence.
- Quotes:
  - "confidence measures whether the network is confident that the tracked point is within a certain distance from the ground truth in the current frame" (§3).
  - "an indicator function that checks whether the predicted track is within 12 pixels of the ground truth track" (§3.3).
  - "found it more stable not to supervise confidence and visibility" (§3.3).

### TAPIR and Online TAPIR (2023)

- Source read: https://arxiv.org/abs/2306.08637 (v2, PDF, 15,011 words): all main text, App. A to C; App. D (diffusion) skimmed.
  README and LICENSE of https://github.com/google-deepmind/tapnet. Online TAPIR is in the README and in BootsTAP §5.
- What it does: point tracking in two stages. Stage 1 matches the query feature to every frame (cost volume, soft argmax).
  Stage 2 refines with a depth-wise temporal convolution network over 4 iterations. Output per point and frame is a position,
  an occlusion probability, and a position uncertainty. Training is Kubric MOVi-E with a panning camera. The causal
  ("online") model replaces the temporal convolutions with causal ones (BootsTAP §5).
- Results that matter to us: paper Table 3, query first, DAVIS AJ 56.2 (paper model). README checkpoint table, DAVIS first AJ:
  TAPIR 58.5, Online TAPIR 56.2. Table 1: 29.3M params. Speed: 50 points, 256x256, within 0.3 s, "roughly 150 frames per second",
  JAX JIT on one V100 (§5.1, App. A). Live demo: about 17 FPS on 480x480 on a Quadro RTX 4000. Precision is not stated.
- Confidence: yes. A probability that the position is farther than δ from the truth. Trained by BCE on a self-derived target.
  Used to suppress points. Ablation: removing it drops AJ (Table 6). No calibration test. §4 notes overconfidence at high resolution.
- Code, weights, licence: code Apache 2.0 (LICENSE and README). The README states that all released checkpoints, including
  TAPIR and BootsTAPIR, are under Apache 2.0. TAP-Vid annotations are CC BY 4.0.
- Check of our entry:
  - Output is a 2D track and visibility per query point: CONFIRMED, and it also outputs a position uncertainty.
  - About 17 FPS on 480x480 on a Quadro RTX 4000, causal checkpoint: CONFIRMED.
  - DAVIS AJ (first) TAPIR 58.5, Online TAPIR 56.2: CONFIRMED (README). BootsTAP Table 7 gives 56.7 for causal TAPIR.
  - Licence Apache 2.0: CONFIRMED.
- Relation to the claim: (a) no, positions only. (b) partly, a learned position uncertainty without a calibration test.
  (c) no.
- Use for the design: the online checkpoint is a real-time tracker baseline. The uncertainty loss is a simple method choice.
- Quotes:
  - "the model should estimate its own uncertainty with regard to its position estimate, in a self-supervised manner" (§1).
  - "the prediction is likely to be far enough from the ground truth that it isn't useful, even if the model predicts that it's visible" (§3.1).
  - "In our tests, we achieved ~17 fps on 480x480 images on a quadro RTX 4000 (a 2018 mobile GPU)." (README).

### BootsTAP / BootsTAPIR (2024)

- Source read: https://arxiv.org/abs/2402.00847 (v2, PDF, 10,535 words): all main text, App. B. The tapnet README and LICENSE.
- What it does: self-training of TAPIR on 15 million unlabelled real clips. An EMA teacher labels a clip. The student sees an
  affine-transformed, JPEG-corrupted view and a different query on the same track. A cycle-consistency mask removes bad tracks.
  Training continues on Kubric to avoid forgetting. Five extra residual blocks roughly double the backbone parameters.
- Results that matter to us: Table 5, query first, released model (fix, snap, data): DAVIS AJ 62.4, Kinetics 55.8, RoboTAP 69.2.
  Table 7, causal: Causal BootsTAPIR DAVIS AJ 59.7, Kinetics 55.1. Table 6: 512x512 evaluation, DAVIS strided AJ 70.2.
  §5: on an A100 with JAX, 10,000 points on a 256x256, 50-frame video take 5.6 s; the causal model tracks 400 points at 256x256
  at 30.1 FPS. Precision is not stated. Training: 200,000 iterations on 256 A100 GPUs (App. B.2).
- Confidence: same uncertainty head as TAPIR (δ = 6 pixels). On real data the target is the teacher to student distance.
  No calibration test.
- Code, weights, licence: Apache 2.0 for code and checkpoints (tapnet README and LICENSE). JAX and PyTorch checkpoints.
- Check of our entry:
  - Self-training on real video: CONFIRMED.
  - DAVIS AJ (first) BootsTAPIR 62.4, Online BootsTAPIR 59.7: CONFIRMED (Tables 5 and 7, README).
  - No speed given: WRONG. §5 gives 30.1 FPS for 400 points at 256x256 on an A100 (causal model).
  - Licence Apache 2.0: CONFIRMED.
- Relation to the claim: (a) no. (b) partly, same as TAPIR. (c) no.
- Use for the design: the strongest online tracker of this group with a public speed. The self-training recipe is a method option
  for a domain shift to robot video.
- Quotes:
  - "the uncertainty loss trains the model to predict whether its own prediction is likely to be within a threshold of the ground truth" (§3).
  - "the causal model can track 400 points on a 256 × 256 video at 30.1 frames per second" (§5).

## Nearer works that the sources cite

- Vecerik et al., "RoboTAP: Tracking arbitrary points for few-shot visual imitation", ICRA 2024. It uses TAPIR tracks online to control a robot.
- Wen et al., "Any-point trajectory modeling for policy learning", arXiv 2401.00025. It uses point tracks as a policy input on Libero.
- Koppula et al., "TAPVid-3D: A Benchmark for Tracking Any Point in 3D", NeurIPS 2024 (tapnet README). Metric 3D point trajectories could give a 3D velocity target.
- Le Moing et al., "Dense optical tracking: Connecting the dots", CVPR 2024 (cited by CoTracker3). Dense tracks give a per-pixel motion field.

## Open questions for the authors

1. Does the design derive an object velocity from point tracks (finite differences over a mask)? If yes, how does it turn a
   binary "error below δ" confidence into a velocity uncertainty?
2. Is a CC BY-NC tracker (CoTracker3) acceptable for the paper and for any released code? Is an AGPL detector (YOLO26-seg) acceptable?
3. Which PyTorch version do we pin for mmdet 3.3.0 with `mmcv<2.2.0`? The documents give only "PyTorch 1.8+". The mmcv wheel
   table was not read in this pass.
4. Which SAM 2 speed do we cite: the README (tiny 91.2 FPS, full compile) or the paper setting (B+ 43.8 FPS, encoder compile)?
5. Which Online TAPIR number do we cite: 56.2 (README) or 56.7 (BootsTAP Table 7)?
6. Do we test the calibration of the tracker confidence heads ourselves, as a control for claim part (b)? No source did it.
