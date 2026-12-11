# B1b. Parts of a modular perception pipeline, second half: point tracking, optical flow, depth, pose

Reader: one agent, 2026-12-11. Source of the entries: `part_B_perception.md`, lines 33 to 56. All
PDFs come from arXiv. Repository facts come from `raw.githubusercontent.com` and the GitHub API.
A table value marked "(extraction)" comes from a table that `pdftotext` flattened. I matched the
columns by order. Check such a value against the PDF before a number goes into the paper.

| Entry | Read | Our entry | Threat to a claim part |
|---|---|---|---|
| TAPNext (2025) | FULL | CORRECTED | low (b): a per-point coordinate distribution, no calibration test |
| RAFT (2020) | FULL | CONFIRMED | none |
| SEA-RAFT (2024) | FULL (main text; the MoL is read by B5a) | CORRECTED | low (b): a per-pixel flow uncertainty, see B5a |
| NeuFlow v2 (2024) | FULL | CORRECTED | none |
| Depth Anything V2 (2024) | FULL (main text, appendix B.11, B.12, C, D) | CORRECTED | none |
| Metric3D v2 (2024) | PARTIAL (method, experiments, supplementary details; ablation tables skimmed) | CORRECTED | low (b): a depth confidence, not described and not tested in the paper |
| UniDepth and UniDepthV2 (2024, 2025) | FULL for V2; PARTIAL for V1 (method, results text, efficiency appendix) | CORRECTED | low (b): a per-pixel depth uncertainty, tested for ranking only |
| FoundationPose (2023) | FULL (main text, appendix 5.1 to 5.4) | CORRECTED | low (a): pose tracking at about 32 Hz; a velocity needs a difference of poses |

### TAPNext (2025)

- Source read: https://arxiv.org/pdf/2504.05579 (v2), 11321 words: all sections 1 to 5 and appendices
  A to H. Repository README and licence: https://github.com/google-deepmind/tapnet.
- What it does: online point tracking (Tracking Any Point). The input is a video of RGB frames and Q
  query points (t, x, y). The output is, for each frame and query, an (x, y) position and a visibility
  flag. The model is TRecViT: spatial ViT blocks alternate with temporal SSM (RecurrentGemma) blocks;
  point tokens are "masked" tokens that the model fills. It is causal and runs one frame at a time.
  Training: 500,000 synthetic Kubric MOVi-F panning videos of 48 frames at 256x256; BootsTAPNext then
  fine-tunes on about 15M real clips with the BootsTAP teacher-student method.
- Results that matter to us: Table 1, 256x256, DAVIS query-first: BootsTAPNext-B AJ 65.2, δavg 78.5,
  OA 91.2; TAPNext-B AJ 62.4; TAPNext-S AJ 59.9 (extraction). Speed, Table 2, TAPNext-B, video of 1000
  frames, PyTorch with `torch.compile`: H100 latency 5.05 ms (256 queries), 5.26 ms (512), 5.33 ms
  (1024), average 197, 189, 187 FPS; V100 latency 14.2, 18, 23 ms, average 70, 55, 42 FPS. The table
  does not state the input size or the inference precision; the model evaluates at 256x256 (Sec. 3.1).
  Model size: TAPNext-S 56M, TAPNext-B 194M parameters (Sec. 3.1, Table 6). Limit: "significant
  failure" on videos longer than 150 frames (Sec. 4.3).
- Confidence: the coordinate head outputs a softmax over 256 bins for x and for y (Appendix D). The
  paper says this "can represent multimodal predictions if it is uncertain". It uses the mass outside
  an 8-pixel radius to mark a point as occluded (Sec. 3). The paper does not test the distribution for
  calibration. The visibility head gives a sigmoid probability; its calibration is not tested.
- Code, weights, licence: code and all checkpoints (TAPNext, TAPNext++) are Apache 2.0, stated in the
  README section "License and Disclaimer"; the repository licence file is Apache-2.0. The BootsTAPNext
  checkpoint is Jax; a PyTorch port exists (README, demo 3).
- Check of our entry:
  - "Online point tracking cast as masked token decoding": CONFIRMED (Sec. 3).
  - "The abstract says 'minimal latency' and gives no number": the abstract statement is CONFIRMED,
    but the paper gives numbers. Table 2: 5.05 ms on H100 and 14.2 ms on V100 for 256 queries.
  - "TAP-Vid DAVIS AJ (first) 65.25": CONFIRMED as a README value (tapnet README checkpoint table).
    The paper, Table 1, gives 65.2.
  - "TAPNext++ at 512x512 reaches 67.0": CONFIRMED in the README table (DAVIS First AJ 67.0%). It is
    not in this paper.
  - "Licence Apache 2.0": CONFIRMED for code and weights.
- Relation to the claim: (a) partly: it tracks points online, but it gives no object velocity and is
  not a typed decision model. (b) no: the coordinate distribution is not tested for calibration and is
  not a velocity. (c) no.
- Use for the design: a candidate point source for object motion, with 5 ms latency on an H100. The
  coordinate distribution is a candidate uncertainty source that we must calibrate ourselves.
- Quotes:
  - "the coordinate prediction means that our model can represent multimodal predictions if it is uncertain" (Sec. 3)
  - "we simply mark points as occluded if more than 50% of the probability mass lies outside of an 8-pixel radius" (Sec. 3)
  - "We observe significant failure in long term point tracking the full length of a video greater than 150 frames." (Sec. 4.3)

### RAFT (2020)

- Source read: https://arxiv.org/pdf/2003.12039 (v3), 8349 words: all sections 1 to 5 and the
  supplementary (architecture, training details, Table 4 timing). README and licence of
  https://github.com/princeton-vl/RAFT.
- What it does: dense optical flow from two RGB frames. A feature encoder builds a 4D all-pairs
  correlation volume at 1/8 resolution with a 4-level pyramid. A ConvGRU update operator refines one
  flow field over many iterations. A learned convex upsampler gives full-resolution flow (H x W x 2).
  Training: FlyingChairs, then FlyingThings3D, then Sintel+KITTI+HD1K, then KITTI.
- Results that matter to us: Table 1: Sintel test final EPE 2.855 (warm-start, 2.86 in the table),
  KITTI-15 test Fl-all 5.10%; C+T zero-shot KITTI-15 train EPE 5.04. Speed: 10 FPS at 1088x436 on a
  1080Ti (Sec. 1); 0.10 s for 10 iterations on a GTX 1080Ti (supplementary Table 4); 550 ms for 12
  iterations at 1088x1920 (Sec. 4.5). Precision for timing: not stated. Size: 5.3M parameters;
  RAFT-S 1.0M parameters at 0.05 s (Table 4).
- Confidence: none. The output is a flow field only.
- Code, weights, licence: code BSD-3-Clause (repository licence file). Weights by `download_models.sh`
  or Google Drive (README); a separate weight licence is not stated.
- Check of our entry:
  - "Input is two frames. Output is a dense optical flow field": CONFIRMED (Sec. 3).
  - "The abstract gives no speed figure and no confidence output": CONFIRMED for the abstract. The
    body gives 10 FPS at 1088x436 on a 1080Ti (Sec. 1).
- Relation to the claim: (a) no: pixel motion, not object velocity. (b) no. (c) no.
- Use for the design: the parent of SEA-RAFT; a classic flow baseline.
- Quotes:
  - "RAFT processes 1088×436 videos at 10 frames per second on a 1080Ti GPU." (Sec. 1)
  - "Inference takes 550ms for 12 iterations on 1080p video" (Sec. 4.5)

### SEA-RAFT (2024)

- Source read: https://arxiv.org/pdf/2405.14793 (v1), 7867 words: Sections 1 to 5 in full, read for
  architecture, accuracy, and speed. README and licence of https://github.com/princeton-vl/SEA-RAFT.
- What it does: a RAFT variant for dense optical flow from two frames. Changes: a mixture-of-Laplace
  loss; a directly regressed initial flow from the context encoder; rigid-flow pre-training on
  TartanAir; ResNet encoders (first 6 layers of ResNet-18 for S, first 13 layers of ResNet-34 for M);
  two ConvNeXt blocks in place of the ConvGRU. S and M run 4 iterations; L is M with 12 iterations.
- Results that matter to us: Spring test (Table 1, fine-tuned): SEA-RAFT(M) 1px 3.686, EPE 0.363;
  SEA-RAFT(S) 1px 3.904, EPE 0.377. Table 3 (C+T+S+K+H, test): SEA-RAFT(M) Sintel clean 1.44, final
  2.86, KITTI Fl-all 4.64, 486.9G MACs, 70.96 ms; SEA-RAFT(L) 1.31, 2.60, 4.30, 655.1G MACs, 108.0 ms.
  Table 3 latency: RTX 3090, batch 1, input 540x960. Table 5: S 47.5 ms, M 70.9 ms, L 108 ms; Table 5
  does not restate the hardware. The "1080p" speed uses a downsample-upsample protocol: the 1080p
  image is halved, inferred, and the flow is upsampled (Sec. 4.1). Precision: not stated. Parameter
  count: not stated in the paper.
- Confidence: per-pixel mixture-of-Laplace parameters (one sentence; B5a reads this part).
- Code, weights, licence: code BSD-3-Clause (repository licence file). Weights on Google Drive and on
  Hugging Face (README); a separate weight licence is not stated. Environment: PyTorch 2.2.0, CUDA
  12.2, Python 3.10 (README).
- Check of our entry (line 39):
  - "Output is dense optical flow": CONFIRMED.
  - "latency on an RTX 3090, batch 1, 540x960: S 47.5 ms, M 70.9 ms, L 108 ms": CONFIRMED for M and L
    (Table 3 states the hardware). The S value is in Table 5, which does not restate the hardware.
  - "the smallest model runs at 21 FPS on 1080p images on an RTX 3090": CONFIRMED (Sec. 1), but the
    1080p input is downsampled by 2 before inference (Sec. 4.1). Write this beside the number.
  - "Spring test EPE 0.363 and KITTI Fl-all 4.30 (L)": WRONG in part. EPE 0.363 is SEA-RAFT(M)
    (Table 1). KITTI Fl-all 4.30 is SEA-RAFT(L) (Table 3).
  - "The paper does not state the code licence": CONFIRMED. The repository licence file is
    BSD-3-Clause.
- Relation to the claim: (a) no: pixel motion. (b) partly: a per-pixel flow uncertainty, not per
  object; B5a reports its evaluation. (c) no.
- Use for the design: a flow baseline with an uncertainty output; a reference for latency at 540x960.
- Quotes:
  - "We measure latency on an RTX3090 with a batch size of 1 and input resolution 540 × 960." (Table 3 caption)
  - "We first downsample the 1080p images by 2×, do inference, and then bi-linearly upsample the flow field back to 1080p" (Sec. 4.1)

### NeuFlow v2 (2024)

- Source read: https://arxiv.org/pdf/2408.10161 (v3, 2025-08-03), 5359 words: all sections I to V.
  Repository https://github.com/neufieldrobotics/NeuFlow_v2: README, file list, `infer.py`,
  `infer_hf.py`, LICENSE.
- What it does: dense optical flow from two RGB frames for edge devices. A shallow CNN backbone gives
  features and context at 1/8 and 1/16 scale. Two cross-attention layers and a global matching give an
  initial flow at 1/16 scale. A gate-free recurrent CNN refiner (8 conv layers, HardTanh state) runs 1
  iteration at 1/16 and 8 iterations at 1/8. Convex upsampling gives full-resolution flow.
- Results that matter to us (all models trained on FlyingThings only, evaluated on training sets,
  Table I):
  - Sintel train clean EPE 1.24, final EPE 2.67; KITTI-15 train EPE 4.33, F1 15.3.
  - Speed, half precision: RTX 2080 0.015 s at Sintel 1024x436 and at KITTI 1242x375; Jetson Orin Nano
    (8 GB) 0.106 s at 1024x436 and 0.114 s at 1242x375. Batch that fits in 8 GB: 26 and 21.
  - "over 20 FPS on 512x384" on a Jetson Orin Nano: abstract only; no table gives the 512x384 time.
  - Table III: with 4 iterations at 1/8, Orin Nano 0.082 s; with 10 iterations, 0.119 s.
  - No test-set (benchmark server) numbers are given. Model parameter count: not stated. The checkpoint
    files are 36,195,519 bytes each.
- Training data: the paper trains on FlyingThings only (Sec. IV-A) with the RAFT pipeline. The README
  says `neuflow_mixed.pth` is "trained with multiple datasets" and lists FlyingChairs,
  FlyingThings3D, Sintel, KITTI, and HD1K; the mix of the released checkpoint is not stated.
- Packages (README): Python 3.8; PyTorch 2.0.1; torchvision 0.15.2; pytorch-cuda 11.7; numpy and
  opencv-python without a version; huggingface-hub for `infer_hf.py`. There is no requirements file.
- Pretrained weights: public. Three checkpoints are in the repository (`neuflow_things.pth`,
  `neuflow_sintel.pth`, `neuflow_mixed.pth`). `infer_hf.py` loads "Study-is-happy/neuflow-v2" from
  Hugging Face.
- Inference detail that matters to our baseline: `infer.py` fuses Conv and BatchNorm, casts the model
  to half precision, and calls `model.init_bhwd(1, 432, 768, 'cuda')`. The batch and image size are
  fixed at initialization. The example input is 768x432.
- Confidence: none in the paper or the inference scripts.
- Code, weights, licence: Apache 2.0 (repository licence file). The weights are in the same repository;
  no separate weight licence is stated.
- Check of our entry:
  - "Output is optical flow": CONFIRMED.
  - "over 20 FPS at 512x384 on a Jetson Orin Nano": CONFIRMED as an abstract claim with no table. The
    measured values are 0.106 s (about 9.4 FPS) at 1024x436 and 0.114 s at 1242x375 (Table I).
  - "Licence Apache 2.0": CONFIRMED.
  - "No uncertainty output is stated": CONFIRMED.
- Relation to the claim: (a) no: pixel motion; the velocity comes from our pooling. (b) no. (c) no.
- Use for the design: the flow of the flow-pooling baseline. Measure its speed at our input size on
  our GPU; the paper gives no number for our setting.
- Quotes:
  - "It is capable of running at over 20 FPS on 512x384 resolution images on a Jetson Orin Nano." (Abstract)
  - "Inference time was measured on both an RTX 2080 and an edge computing device, the Jetson Orin Nano, using half-precision models." (Table I caption)

### Depth Anything V2 (2024)

- Source read: https://arxiv.org/pdf/2406.09414 (NeurIPS 2024), 12067 words: Sections 1 to 9 and
  appendix sections on resolution, metric models, DA-2K, and limitations. README of
  https://github.com/DepthAnything/Depth-Anything-V2.
- What it does: monocular depth from one image. A DINOv2 encoder with a DPT decoder predicts
  affine-invariant inverse depth (relative depth). A DINOv2-G teacher trains on 595K synthetic images;
  it pseudo-labels 62M real images; the student models train on the pseudo-labels only. Metric depth
  needs a fine-tuned model (Hypersim for indoor, Virtual KITTI for outdoor) (Sec. 7.3).
- Results that matter to us: Table 2 zero-shot relative depth, ViT-L: KITTI AbsRel 0.074, NYU-D 0.045
  (extraction). Table 3 DA-2K accuracy: 95.3 (S), 97.0 (B), 97.1 (L), 97.4 (G). Speed: Figure 1, V100,
  latency 60 ms for Small (25M) and 213 ms for Large (335M). The figure does not state the input size
  or the precision; the default inference size is 518 (README). Sizes (README): Small 24.8M, Base
  97.5M, Large 335.3M, Giant 1.3B ("Coming soon").
- Confidence: none.
- Code, weights, licence: the repository licence file is Apache-2.0. README: "Depth-Anything-V2-Small
  model is under the Apache-2.0 license. Depth-Anything-V2-Base/Large/Giant models are under the
  CC-BY-NC-4.0 license."
- Check of our entry:
  - "Input is one image. Output is relative depth, and metric depth after fine-tuning (separate metric
    checkpoints)": CONFIRMED (Sec. 5.2 footnote, Sec. 7.3).
  - "Small (24.8M) is Apache 2.0. Base, Large, and Giant are CC-BY-NC-4.0": CONFIRMED (README).
  - "No speed numbers": WRONG. Figure 1 gives V100 latency: 60 ms (Small) and 213 ms (Large).
  - "No confidence output": CONFIRMED.
  - "Video Depth Anything (2025-01-22) is a separate release": CONFIRMED (README news).
- Relation to the claim: (a) no. (b) no. (c) no.
- Use for the design: a depth baseline; only the Small model has a permissive weight licence.
- Quotes:
  - "Similarly, our models produce affine-invariant inverse depth" (Sec. 5.2)

### Metric3D v2 (2024)

- Source read: https://arxiv.org/pdf/2404.15506 (v4), 19959 words. Read: Sections 1, 3 (method), 4
  (setup, Tables 1, 3, 4 and their text), the supplementary model details, and the resource table.
  Ablation tables only skimmed. Repository https://github.com/YvanYin/Metric3D: README, `hubconf.py`,
  `mono/model/decode_heads/RAFTDepthNormalDPTDecoder5.py`, `training/mono/model/losses/
  GRUSequenceLoss.py`, `ConfidenceLoss.py`, one ViT-L training config.
- What it does: metric depth and surface normals from one image. A canonical camera space
  transformation removes the focal-length ambiguity; the paper assumes a known focal length. A DINOv2
  ViT encoder with a DPT decoder gives initial depth (256 bins over 0.1 m to 200 m for ViT models) and
  normals; ConvGRU blocks refine both jointly (4 steps for ViT-S, 8 for ViT-L and ViT-g). Training:
  over 16M images from 16 RGB-D datasets on 48 A100 GPUs.
- Results that matter to us: Table 1 zero-shot: NYUv2 δ1 0.975 and AbsRel 0.063 (ViT-L), 0.980 and
  0.067 (ViT-g); KITTI δ1 0.974 and AbsRel 0.052 (ViT-L), 0.977 and 0.051 (ViT-g) (extraction, matches
  the supplementary resource table). Speed (supplementary Table 1): A100 40G, plain PyTorch, ViT models
  in bfloat16: ViT-S 11.6 fps (2.9 GB), ViT-L 9.5 fps (7.0 GB), ViT-giant 5.0 fps (15.6 GB);
  ConvNeXt-L 10.5 fps. The table does not state the input size; `hubconf.py` uses 616x1064 for ViT
  models. Size: ViT-S 22M, ViT-giant 1011M (Table 4, extraction). UniDepthV2 Table VIII reports
  Metric3Dv2 ViT-L at 411.9M parameters and 133.6 ms (A6000, mixed precision, 0.5 MP).
- Confidence: the paper does not describe a depth confidence. The code does. The decoder outputs one
  depth-confidence channel and one normal-confidence channel; the GRU refines them with the depth.
  `GRUSequenceLoss.conf_loss` trains the depth confidence with an L1 loss to the target
  `1 - |pred - gt| / gt`, only on pixels where `|gt - pred| < gt`. So the confidence regresses one
  minus the relative error. The normal confidence follows the aleatoric loss of Bae et al.
  (arXiv 2109.09881), cited by the paper (Sec. 3.4) and the README. No calibration test is in the paper
  or the README.
- Code, weights, licence: code "under a 2-clause BSD License" (README); the repository licence file is
  BSD-2-Clause. The README does not state a separate weight licence.
- Check of our entry:
  - "Input is one image and, as an option, the focal length": CONFIRMED with a note. The method assumes
    a known focal length; the code uses default intrinsics when the user gives none.
  - "Output is metric depth, surface normals, and a confidence value from the Hub inference call":
    CONFIRMED (README, `hubconf.py`). The paper does not mention the depth confidence.
  - "Variants: ViT-S, ViT-L, ViT-giant2": CONFIRMED. ConvNeXt variants also exist.
  - "Licence BSD-2-Clause": CONFIRMED for code.
  - "No speed numbers on the README": CONFIRMED for the README. The paper supplementary gives A100
    speeds (above).
- Relation to the claim: (a) no. (b) partly: a per-pixel depth confidence exists, but on depth, not
  velocity, and nobody tests its calibration. (c) no.
- Use for the design: a metric depth baseline. Its confidence is a regressed relative error, a
  possible input feature, not a calibrated probability.
- Quotes:
  - "Hereby, we simplify the scenario by assuming known focal lengths for the training/test images." (Sec. 3.1)
  - "For ViT models, inference speed is measured using 16-bit precision (Bfloat16)" (supplementary Table 1 caption)

### UniDepth and UniDepthV2 (2024, 2025)

- Source read: https://arxiv.org/pdf/2502.20110 (V2, v2 of 2025-12-18), 13340 words: all of Sections
  I to V, Tables VII to XII. https://arxiv.org/pdf/2403.18913 (V1), 12185 words: abstract, Sec. 4
  results text, efficiency appendix (Table 13). README and LICENSE of
  https://github.com/lpiccinelli-eth/UniDepth.
- What it does: universal metric depth from one image with no camera input. A ViT encoder feeds a
  camera module that predicts a dense ray field (azimuth, elevation) and a depth module conditioned on
  it by cross-attention. The output is a 3D point per pixel, metric depth, and intrinsics. V2 adds an
  edge-guided loss, an FPN decoder, and an uncertainty output Σ. V2 trains on 23 datasets, 16M images.
- Results that matter to us: V2 zero-shot SUNRGBD δ1 90.8 / 94.4 / 96.4 and IBims-1 δ1 86.6 / 89.7 /
  94.5 for Small / Base / Large (Table I, extraction). V2-Large fine-tuned: KITTI δ1 98.9, A.Rel 3.73
  (Table VI); NYU δ1 98.8, A.Rel 4.68 (Table V). Speed, V2 Table VIII, A6000, mixed precision, 0.5 MP
  input: Small 23.0 ms, 34.18M parameters; Base 35.1 ms, 114.4M; Large 65.4 ms, 353.8M. V1 Table 13,
  RTX 3090, fp32, 480x640: ConvNeXt-L 86.6 ms, 238.9M; ViT-L 146.4 ms, 347.0M.
- Confidence: V2 only. Σ is trained with an L1 loss to the stop-gradient absolute log-depth error,
  weight γ = 0.1 (Eq. 5, 6). So Σ regresses the expected absolute log error; it is not a distribution.
  Test (Table VII): AUSE (sparsification w.r.t. δ1), normalized AUSE, and Spearman ρ. In-domain nAUSE
  0.221 / 0.212 / 0.199 and ρ 0.682 / 0.721 / 0.744; zero-shot nAUSE 0.539 / 0.637 / 0.645 and ρ 0.289 /
  0.291 / 0.299 (S / B / L). These are ranking metrics. No calibration metric (ECE, NLL, coverage) is
  reported. The authors write that calibration "degrades" under domain shift, from the ranking metrics.
  V1 has no uncertainty output.
- Code, weights, licence: README "Creatives Common BY-NC 4.0"; the LICENSE file is CC BY-NC 4.0 (the
  GitHub API reports "NOASSERTION"). Weights on Hugging Face (`lpiccinelli/unidepth-v2-vits14`,
  `-vitb14`, `-vitl14`); no separate weight licence is stated. The README does not name the
  uncertainty key of the output.
- Check of our entry:
  - "Input is one image. Output is metric depth, a camera-frame point cloud, and estimated
    intrinsics": CONFIRMED (README `infer` outputs `depth`, `points`, `intrinsics`).
  - "V2 adds an uncertainty or confidence output": CONFIRMED (Sec. III-D, Eq. 5).
  - "Licence CC BY-NC 4.0": CONFIRMED.
  - "No speed numbers": WRONG. V1 Table 13 and V2 Table VIII give latency (above).
- Relation to the claim: (a) no. (b) partly: a per-pixel depth uncertainty with a ranking test, not a
  velocity and not a calibration test. (c) no.
- Use for the design: the strongest depth candidate with a confidence. Its evaluation (AUSE, nAUSE,
  Spearman) is a metric set that we can report beside a calibration metric. The non-commercial licence
  applies to code and weights.
- Quotes:
  - "Both metrics therefore assess ranking quality: AUSE under progressive masking and ρ as a global monotonicity check." (Sec. IV-A)
  - "indicating that ranking is partly preserved but calibration degrades." (Sec. IV-C, Confidence)

### FoundationPose (2023)

- Source read: https://arxiv.org/pdf/2312.08344, 10810 words: Sections 1 to 5 and appendix 5.1 to
  5.4. README and LICENSE of https://github.com/NVlabs/FoundationPose.
- What it does: 6D pose estimation and tracking of a novel object from RGB-D frames. The input is
  RGB-D plus either a CAD model or about 16 reference images (a neural SDF field renders the object),
  plus an external 2D detection (CNOS or Mask R-CNN). Estimation: uniform pose hypotheses, a
  transformer refiner that predicts Δt and ΔR, and a hierarchical ranking network that scores all
  hypotheses. Tracking: refinement only, from the last pose. Training: synthetic data from Objaverse
  and GSO with LLM-aided texture augmentation, about one week on 4 V100 GPUs.
- Results that matter to us: #1 on the BOP "6D localization of unseen objects" board at submission
  (appendix 5.1). Best tracking on YCBInEOAT and YCB-Video (Tables 4, 5); the extracted tables do not
  let me align the numbers, so I report none. Speed (Sec. 4.5): RTX 3090 and i9-10980XE; estimation
  about 1.3 s per object (initialization 4 ms, refinement 0.88 s, selection 0.42 s); tracking about
  32 Hz. Input size and precision: not stated. Model size: not stated.
- Confidence: the "scorer" is the pose ranking network of Sec. 3.4. It outputs a score S for each of K
  hypotheses after self-attention across them, trained with a pose-conditioned triplet loss with a
  margin. The score is a relative rank, not a probability. No calibration test. No velocity output.
- Code, weights, licence: NVIDIA Source Code License; Section 3.3 "Use Limitation": use "non-
  commercially", meaning "for research or evaluation purposes only". Weights from Google Drive
  (README); a separate weight licence is not stated.
- Check of our entry:
  - "Input is RGB-D frames plus a CAD model or a few reference images": CONFIRMED; it also needs an
    external 2D detection (appendix 5.4).
  - "Output is a 6D object pose, first by estimation and then by tracking": CONFIRMED.
  - "No velocity output": CONFIRMED.
  - "no speed numbers on the pages read": WRONG for the paper. Sec. 4.5 gives 1.3 s estimation and
    about 32 Hz tracking on an RTX 3090.
  - "Licence NVIDIA Source Code License": CONFIRMED, with a non-commercial use limitation.
  - "The repository ships a 'scorer' network; its output is not described": WRONG. Sec. 3.4 describes
    it as a hierarchical pose ranking network with scores over hypotheses.
- Relation to the claim: (a) partly: a pose track at 32 Hz gives object motion by a difference of
  poses, but needs depth, a model of the object, and a detector. (b) no. (c) no.
- Use for the design: a pose baseline for known objects; a velocity from pose differences.
- Quotes:
  - "Tracking runs much faster at ∼32 Hz, since only pose refinement is needed and there are not multiple pose hypotheses." (Sec. 4.5)
  - "We observe false or missing detection frequently bottlenecks the 6D pose estimation." (Sec. 5.4)

## Nearer works that the sources cite

- PoseRBPF, "A Rao-Blackwellized particle filter for 6D object pose tracking", RSS 2019 (FoundationPose
  ref. [8]). It keeps a distribution over object pose in tracking, nearer to (b).
- "Keypoint-based category-level object pose tracking from an RGB sequence with uncertainty"
  (FoundationPose reference list). The title names an uncertainty on a pose track, nearer to (b).
- PDC-Net+ (SEA-RAFT ref. [51]). A dense matcher with a probabilistic, mixture-based confidence, nearer
  to (b) for pixel motion.
- Online TAPIR (TAPNext ref. [53], RoboTAP line). Online point tracking used in robot control, nearer
  to (a) for an online motion signal.
- UniDepthV2 refs [18] to [21]: works on control that "require confidence-aware perception inputs".
  The text does not name them in the part I read; check the reference list.

## Open questions for the authors

1. NeuFlow v2 baseline: which checkpoint (`things`, `sintel`, or `mixed`), and which fixed input size
   for `init_bhwd`? The paper gives no speed at our size; the speed must be measured on our GPU.
2. Flow-pooling baseline: where does its velocity confidence come from: the spread of flow inside the
   mask, or a model with a flow uncertainty such as SEA-RAFT? The design must state one.
3. Depth with a confidence: Metric3D v2 regresses one minus the relative error; UniDepthV2 regresses
   the absolute log error. Neither is tested for calibration. Do we use either as an input feature, and
   do we calibrate it ourselves?
4. Licences: UniDepth (code and weights) and Depth Anything V2 Base and Large are CC BY-NC 4.0;
   FoundationPose is research or evaluation only. Is a non-commercial licence acceptable for each
   baseline in the paper and the released code?
5. TAPNext fails on videos longer than 150 frames (Sec. 4.3). If we use it, does the design reset the
   tracker, and how often?
