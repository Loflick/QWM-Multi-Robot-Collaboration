# Literature review part B: objects and object velocity from camera images

Updated on 2026-12-11 from the full reads in `full/`. Each entry states how it was read.

Read marks: "Read in full", "Read in part" with what was read, or "Not read in full" with the reason. Speed and accuracy numbers are those of the authors unless the entry says otherwise.

## B1. Parts of a modular pipeline

No B1 method outputs an object velocity. Each one gives masks, boxes, 2D tracks, flow, depth, or pose.

**SAM 2 and SAM 2.1** (2024). https://arxiv.org/abs/2408.00714, https://github.com/facebookresearch/sam2. Read in part, 2026-12-11: paper §1 to §4, §6.3, §7, §8, the limitations, and App. D.1; README and LICENSE.
Input is a video and a prompt (click, box, or mask) on any frame. Output is a mask for each prompted object in each frame, with a streaming memory. Self-reported speed on an A100 (torch 2.5.1, CUDA 12.4, all parts compiled): sam2.1_hiera_tiny 91.2 FPS, small 84.8, base_plus 64.1, large 39.5. The paper has two confidence heads, a predicted IoU for each mask and an object presence score, and no calibration test. Code, training code, and checkpoints are Apache 2.0; the SAM 2.1 checkpoints date from 29 September 2024. Claim: none for (a), (b), or (c); the confidence is on mask quality, not on a velocity.

**EdgeTAM** (2025). https://arxiv.org/abs/2501.07256, https://github.com/facebookresearch/EdgeTAM. Read in full, 2026-12-11.
A light SAM 2 variant for video object segmentation, with a RepViT-M1 encoder and a 2D Spatial Perceiver that compresses the memory. Self-reported: 15.7 FPS on an iPhone 15 Pro Max (CoreML, without quantization), 150.9 FPS on an A100 with torch compile. J&F is 87.7 on DAVIS 2017 val, 70.0 on MOSE val, 72.3 on SA-V val. It keeps the mask confidence (IoU) head and the occlusion head of SAM 2, with no calibration test. Code and checkpoint are public under Apache 2.0. Claim: none for (a), (b), or (c).

**EfficientTAM** (2024). https://arxiv.org/abs/2411.18933, https://github.com/yformer/EfficientTAM. Read in full, 2026-12-11.
A SAM 2 variant with a plain ViT-Tiny or ViT-Small encoder and a pooled memory cross-attention. Self-reported on an A100 at 1024x1024: EfficientTAM-S 85.0 FPS against 43.8 FPS for SAM 2 (B+), and the smallest model (Ti/2) 109.4 FPS. On an iPhone 15 Pro Max, about 10 FPS needs 512x512 input (80.6 ms); at 1024x1024 the fastest model takes 261.4 ms per frame. It trains an IoU head and an object presence head, with no calibration test. Code and checkpoints (efficienttam_s) are public under Apache 2.0. Claim: none for (a), (b), or (c).

**YOLO26-seg (Ultralytics)** (2026 docs). https://docs.ultralytics.com/tasks/segment/. Read in full, 2026-12-11: the docs page and the licence page.
Input is one image at 640. Output is a mask, box, class, and confidence score for each instance, with no identity across frames by itself. Self-reported T4 TensorRT10 latency: YOLO26n-seg 2.1 ms (mask mAP 33.9 on COCO), YOLO26s-seg 3.3 ms (40.0), YOLO26x-seg 16.4 ms (47.0); the precision of the test is not stated. The page has no calibration test of the class confidence. Licence AGPL-3.0 or the Ultralytics Enterprise License; models trained on own data are AGPL-3.0 by default. Claim: none for (a), (b), or (c).

**RTMDet-Ins** (2022). https://arxiv.org/abs/2212.07784, https://github.com/open-mmlab/mmdetection/tree/main/configs/rtmdet. Read in full, 2026-12-11: main text; App. A skimmed; mmdetection README, configs, and docs.
Real-time instance segmentation. Input is one image at 640x640, and the output for each instance is a box, a class score, and a mask. Self-reported TensorRT 8.4.3 FP16 latency on an RTX 3090, batch 1: RTMDet-Ins-tiny 1.70 ms (mask AP 35.4), -s 1.93 ms (38.7), -x 5.31 ms (44.6). The class score trains with QualityFocalLoss on an IoU soft target and has no calibration test. The mmdetection licence is Apache 2.0; mmdet 3.3.0 needs `mmcv>=2.0.0rc4,<2.2.0`. Claim: none for (a), (b), or (c).

**CoTracker3** (2024). https://arxiv.org/abs/2410.11831, https://github.com/facebookresearch/co-tracker. Read in full, 2026-12-11.
Input is a video and query points. Output is 2D tracks (B T N 2) and visibility (B T N 1), in an offline mode and an online mode for streams; the paper model also outputs a confidence for each point and frame. The README gives no speed; paper Table 2 gives 405 µs per frame per point online (25M parameters), with no hardware stated. The confidence trains by BCE on the target "within 12 pixels of the truth", acts only as a gate on visibility, and has no calibration test. The public API returns visibility only. Licence mostly CC-BY-NC (`LICENSE.md` is CC BY-NC 4.0). Claim: low for (b); the confidence is on a 2D position, not on a velocity, and nobody tests its calibration.

**TAPIR and Online TAPIR** (2023). https://arxiv.org/abs/2306.08637, https://github.com/google-deepmind/tapnet. Read in full, 2026-12-11: main text and App. A to C; App. D skimmed.
Output for each query point and frame is a 2D position, an occlusion probability, and a position uncertainty: the probability that the error is more than δ = 6 pixels. Self-reported: about 17 FPS on 480x480 frames on a Quadro RTX 4000 in the live demo, which uses the causal (online) checkpoint. TAP-Vid DAVIS AJ (first, README): TAPIR 58.5, Online TAPIR 56.2. The uncertainty only suppresses points and has no calibration test. Code and checkpoints are Apache 2.0. Claim: low for (b); a learned position uncertainty without a calibration test.

**BootsTAP / BootsTAPIR** (2024). https://arxiv.org/abs/2402.00847, tapnet repo. Read in full, 2026-12-11: main text and App. B.
Self-training of TAPIR on 15 million unlabelled real clips with an EMA teacher. TAP-Vid DAVIS AJ (first): BootsTAPIR 62.4, Online BootsTAPIR 59.7. Self-reported speed: the causal model tracks 400 points at 256x256 at 30.1 FPS on an A100 (JAX). It keeps the TAPIR uncertainty head (δ = 6 pixels), with no calibration test. Code and checkpoints are Apache 2.0. Claim: low for (b); same as TAPIR.

**TAPNext** (2025). https://arxiv.org/abs/2504.05579, tapnet repo. Read in full, 2026-12-11.
Online point tracking cast as masked token decoding; it is causal and runs one frame at a time. The abstract gives no latency number, but paper Table 2 gives 5.05 ms on an H100 and 14.2 ms on a V100 for TAPNext-B with 256 queries (input size and precision not stated). TAP-Vid DAVIS AJ (first) 65.25 in the README (65.2 in paper Table 1); TAPNext++ at 512x512 reaches 67.0 in the README only. The coordinate head is a softmax over 256 bins for x and for y, with no calibration test; tracking fails on videos longer than 150 frames. Code and checkpoints are Apache 2.0. Claim: low for (b); a coordinate distribution on a position, not a velocity, and not tested for calibration.

**RAFT** (2020). https://arxiv.org/abs/2003.12039, https://github.com/princeton-vl/RAFT. Read in full, 2026-12-11.
Input is two frames. Output is a dense optical flow field, with no confidence. Self-reported: 10 FPS at 1088x436 on a 1080Ti (5.3M parameters). Code is BSD-3-Clause. Claim: none for (a), (b), or (c); it gives pixel motion, not object velocity.

**SEA-RAFT** (2024). https://arxiv.org/abs/2405.14793, https://github.com/princeton-vl/SEA-RAFT. Read in full, 2026-12-11.
Output is dense optical flow, with mixture-of-Laplace parameters at each pixel (see B5). Self-reported latency on an RTX 3090, batch 1, 540x960: M 70.9 ms, L 108 ms; S 47.5 ms comes from a table that does not restate the hardware. The smallest model runs at 21 FPS on 1080p images on an RTX 3090, but it halves the 1080p image before inference. Spring test EPE 0.363 is SEA-RAFT(M); KITTI Fl-all 4.30 is SEA-RAFT(L). The paper does not state the licence; the repository code is BSD-3-Clause. Claim: low for (b); a flow uncertainty at each pixel, not for each object.

**NeuFlow v2** (2024). https://arxiv.org/abs/2408.10161, https://github.com/neufieldrobotics/NeuFlow_v2. Read in full, 2026-12-11.
Output is optical flow, with no uncertainty output. The abstract claims over 20 FPS at 512x384 on a Jetson Orin Nano, but no table gives that number. Measured in half precision: 0.106 s (about 9.4 FPS) at 1024x436 and 0.114 s at 1242x375 on the Orin Nano, 0.015 s on an RTX 2080. `infer.py` fixes the batch and the image size at initialization (example 768x432). Code and weights are in the repository under Apache 2.0. Claim: none for (a), (b), or (c).

**Depth Anything V2** (2024). https://arxiv.org/abs/2406.09414, https://github.com/DepthAnything/Depth-Anything-V2. Read in full, 2026-12-11: main text and appendix B.11, B.12, C, D.
Input is one image. Output is affine-invariant inverse (relative) depth, and metric depth after fine-tuning (separate metric checkpoints). Self-reported V100 latency: 60 ms for Small and 213 ms for Large (input size and precision not stated). It has no confidence output. Small (24.8M) is Apache 2.0; Base, Large, and Giant are CC-BY-NC-4.0. Video Depth Anything (2025-01-22) is a separate release. Claim: none for (a), (b), or (c).

**Metric3D v2** (2024). https://arxiv.org/abs/2404.15506, https://github.com/YvanYin/Metric3D. Read in part, 2026-12-11: method, experiments, and supplementary details; ablation tables skimmed; README and the confidence loss code.
Input is one image and the focal length; the method assumes a known focal length, and the code uses default intrinsics when the user gives none. Output is metric depth, surface normals, and a confidence value from the Hub inference call. Variants: ViT-S, ViT-L, ViT-giant2, and ConvNeXt. Self-reported on an A100 40G in bfloat16: ViT-S 11.6 fps, ViT-L 9.5 fps, ViT-giant 5.0 fps. The paper does not describe the depth confidence; the code trains it by L1 to one minus the relative depth error, with no calibration test. Code is BSD-2-Clause. Claim: low for (b); a depth confidence, not a velocity confidence, and not calibrated.

**UniDepth and UniDepthV2** (2024, 2025). https://arxiv.org/abs/2403.18913, https://arxiv.org/abs/2502.20110, https://github.com/lpiccinelli-eth/UniDepth. Read in part, 2026-12-11: V2 in full; V1 abstract, results text, and efficiency appendix.
Input is one image, with no camera input. Output is metric depth, a camera-frame point cloud, and estimated intrinsics. V2 adds an uncertainty Σ that regresses the absolute log-depth error; the tests are ranking metrics only (AUSE, nAUSE, Spearman ρ, zero-shot ρ about 0.29), with no calibration metric. Self-reported V2 latency on an A6000 (mixed precision, 0.5 MP): Small 23.0 ms, Base 35.1 ms, Large 65.4 ms. Code and weights are CC BY-NC 4.0. Claim: low for (b); a depth uncertainty tested for ranking, not a velocity and not a calibration test.

**FoundationPose** (2023). https://arxiv.org/abs/2312.08344, https://github.com/NVlabs/FoundationPose. Read in full, 2026-12-11: main text and appendix 5.1 to 5.4.
Input is RGB-D frames plus a CAD model or about 16 reference images, and an external 2D detection. Output is a 6D object pose, first by estimation and then by tracking; it has no velocity output. Self-reported on an RTX 3090: estimation about 1.3 s for each object, tracking about 32 Hz. The "scorer" is the pose ranking network: its score ranks pose hypotheses and is not a probability. Licence NVIDIA Source Code License, for non-commercial research or evaluation only. Claim: low for (a); a velocity needs a difference of poses, plus depth, an object model, and a detector.

## B2. End-to-end models with a motion or velocity output for each object

**CenterTrack** (2020). https://arxiv.org/abs/2004.01177, https://github.com/xingyizhou/CenterTrack. Read in full, 2026-12-11: main text, supplement A to H, and the code for the offset sign.
Input is two frames plus a heatmap of the prior tracked centers. Output is objects as points with a 2D offset to the prior frame (L1 loss, target previous center minus current center, in pixels of the stride-4 map, with no time normalization), and 3D attributes in the monocular 3D variant; the offset is not a velocity. The speed numbers conflict inside the paper: the abstract gives 22 FPS (MOT17), 15 FPS (KITTI), 28 FPS (nuScenes 3D), and the tables give 57 ms, 82 ms, and 45 ms, on a Titan Xp with an Intel Core i7-8086K. The only confidence is the detection score at the peak, with no uncertainty on the offset and no calibration test. Code and models are MIT. Claim: low for (a); a typed motion output for each object, but a pixel offset with no probability.

**StreamPETR** (2023). https://arxiv.org/abs/2303.11926, https://github.com/exiawsh/StreamPETR. Read in full, 2026-12-11: main text and appendix A.1 to A.3; README and LICENSE.
Input is six camera views, online. Output is 3D boxes (x, y, z, l, w, h, θ, vx, vy, cls) with query propagation over time; the velocity is a regression output, and the paper does not state its loss, unit, or frame. A memory queue moves stored queries forward with the estimated velocity, Δt, and the ego pose (motion-aware layer normalization). Self-reported on nuScenes val: R50 with 428 queries, NDS 54.6 (README; 0.550 in the paper), mAVE 0.265, 31.7 FPS on an RTX 3090 (FP32, batch 1); the README table has no mAVE column, but the paper reports it. The only confidence is a classification score for each box, with no velocity uncertainty. The LICENSE file is Apache 2.0. Claim: low for (a) and (c); a velocity without a probability, and a forward step of stale states inside one agent only, with no team and no confidence weight.

**CenterPoint** (2020). https://arxiv.org/abs/2006.11275, https://github.com/tianweiy/CenterPoint. Read in full, 2026-12-11.
Input is a LiDAR point cloud, not a camera. Output is a 3D center, size, yaw, and a 2D ground plane velocity for each object (an L1 regression of the position change between the current and the past frame; the unit is not stated). Self-reported nuScenes test NDS 65.5, AMOTA 63.8; 11 FPS on Waymo and 16 FPS on nuScenes, on a Titan RTX with an Intel Core i7. The paper does not report mAVE; StreamPETR Table 2 gives CenterPoint test mAVE 0.288. The scores are a heatmap score and an IoU-guided score, with no velocity uncertainty. Licence MIT. Claim: none for (a), (b), or (c); the input is LiDAR.

**BEVDet4D** (2022). https://arxiv.org/abs/2203.17054, https://github.com/HuangJunJie2017/BEVDet. Read in full, 2026-12-11.
Input is multi-camera images from two time steps. Output is 3D boxes with velocity; the target is the object offset between two ego-aligned frames, with the time factor removed. Self-reported velocity error reduction of 62.9 percent (BEVDet-Tiny mAVE 0.909 to BEVDet4D-Tiny 0.337); BEVDet4D-Base val NDS 54.5 and mAVE 0.301; test NDS 0.569 and mAVE 0.301. The velocity accuracy depends on the interval to the reference frame (best near 15T, about 1.25 s). Self-reported 1.9 FPS for Base, with no inference GPU named. No uncertainty on the velocity; code Apache-2.0. Claim: low for (a); a typed velocity regression with no probability.

**ROFT** (2021). https://arxiv.org/abs/2111.03821, https://github.com/hsp-iit/roft. Read in full, 2026-12-11.
Input is an RGB-D stream at 30 fps, real-time optical flow, and delayed segmentation and pose outputs, plus a mesh and an initial pose of the object. Output is a 6D pose and a 6D velocity (m/s and rad/s, camera frame) for one given object, from a linear Kalman filter for the velocity and a UKF for the pose; the paper shows no multi-object run. Self-reported: 96.2 fps on an RTX 2080S laptop; Fast-YCB velocity RMSE 11.409 cm/s and 32.119 deg/s. The filters carry covariances, but the paper does not report or test them; Q and R are set by hand. Code GPL-2.0 with a Docker image. Claim: low for (b); a velocity covariance exists for one object from RGB-D, but it is not reported and not tested for calibration.

**GMOS** (2026). https://arxiv.org/abs/2605.30352, https://github.com/Jyxarthur/gmos. Read in full, 2026-12-11: main text and appendices A to G; project page and README.
Input is RGB video, with no precomputed flow. Output is a mask for each moving object with a moving or static state over time (a probability with a 0.5 threshold); it gives no velocity value. Self-reported: 0.26 s (GMOS-S) and 0.38 s (GMOS) per frame on an RTX A6000; the proposer window is centred on the frame, so the online mode needs about 0.25 s of future frames. The motion probability has no calibration test. Code and checkpoints are Apache-2.0; paper licence CC BY 4.0; the project page gives NeurIPS 2026; it introduces GMOS-2K (2,210 videos). Claim: low for (a); a typed output with a probability, but moving or static, not a velocity.

**EV-IMO** (2019). https://arxiv.org/abs/1903.07520. Read in full, 2026-12-11; project and dataset pages.
Input is event camera data in 25 ms slices. Output is a soft mask for each independently moving object, egomotion, dense depth, and a 3D translational velocity for each moving object; depth and translation are up to scale, and every test applies the ground-truth scale. Self-reported object velocity AEE 0.19 to 0.43 m/s against VICON; over 100 fps on one GTX 1080Ti. It has no uncertainty on the velocity. The code link (github.com/yechengxi/DVS) has no licence; the dataset tools are GPL-3.0. Claim: high for (a) on a literal reading of (a), from an event camera and up to scale with no probability; none for (b) and (c).

**RigidMask** (2021). https://arxiv.org/abs/2101.03694, https://github.com/gengshan-y/rigidmask. Read in full, 2026-12-11.
Input is two RGB frames with known intrinsics, or two stereo pairs. Output is masks for the background and each rigid moving object, each with a 3D rigid transform from a geometric fit after the network; the monocular translation is up to scale. Self-reported KITTI scene flow error 4.89 percent in the stereo setup (22.19 percent monocular); the paper and README give no speed. Flow confidence and expansion variance are inputs; the output motion has no uncertainty. Code MIT, a partial release. Claim: low for (a); none for (b) and (c).

**RAFT-3D** (2020). https://arxiv.org/abs/2012.00726, https://github.com/princeton-vl/RAFT-3D. Read in full, 2026-12-11.
Input is stereo or RGB-D frame pairs. Output is dense SE(3) scene flow, metric if the input depth is metric. Rigid-motion embeddings give a soft grouping of pixels into rigid objects, with no explicit instances. Self-reported 386 ms for one 540x960 pair on a GTX 1080Ti (45M parameters). The weights in [0, 1] are internal solver weights, not an uncertainty; code BSD-3-Clause. Claim: low for (a); none for (b) and (c).

## B3. Dynamic 3D perception of 2024 to 2026

**MonST3R** (2024). https://arxiv.org/abs/2410.03825, https://github.com/Junyi42/monst3r. Read in full, 2026-12-11: main text and Appendix A, C, D; Appendix B in part.
Input is a monocular dynamic video. Output is a pointmap for each time step, video depth, camera pose, intrinsics, and a static or dynamic mask; it gives no motion output. Self-reported: about 30 s of inference and about 1 minute of optimization for a 60-frame video on one RTX 6000; the feed-forward mode of Appendix C runs at about 40 FPS on one RTX 4090. The confidence maps are on the pointmaps, not on motion, with no calibration test. Code licence CC BY-NC-SA 4.0. Claim: none for (a), (b), or (c).

**CUT3R** (2025). https://arxiv.org/abs/2501.12387, https://github.com/CUT3R/CUT3R. Read in full, 2026-12-11: main text and the prose of Appendix A to C; Tables 6 to 8 in part.
Input is an image stream with no camera information. Output is metric pointmaps (meters) online with a persistent state, plus a 6-DoF pose; it gives no correspondence over time and no motion. Self-reported 16.58 FPS on an A100 at 512x144. The abstract has no code link; the repository is under CC BY-NC-SA 4.0. Claim: none for (a), (b), or (c).

**St4RTrack** (2025). https://arxiv.org/abs/2504.13152, https://github.com/HavenFeng/St4RTrack. Read in full, 2026-12-11: main text and Appendix A to D; Tables 3 to 5 in part.
Input is a pair of RGB frames. Output is two pointmaps in one world frame (the first camera frame), chained into long-range 3D correspondences; every test aligns the scale by the median. Self-reported 30 FPS on an RTX 4090. It has no uncertainty on motion, and the pointmap confidence is low on moving pixels. The code is now released, "available for non-commercial scientific research purposes", with no LICENSE file. Claim: low for (a); 3D point motion, not a velocity of each object.

**SpatialTrackerV2** (2025). https://arxiv.org/abs/2507.12462, https://github.com/henry123-boy/SpaTrackerV2. Read in full, 2026-12-11.
Input is monocular video (or RGB-D plus camera poses). Output is 3D point tracks, with depth, camera ego-motion, and a dynamic and a visibility probability for each track; it runs offline, and the online version is not released. Self-reported 5 to 10 s for a 100-frame video against 5 to 10 minutes for MegaSAM (about 50x faster); hardware not stated. It has no uncertainty on position or motion. Code licence CC BY-NC 4.0. Claim: low for (a); motion of each point, with no probability.

**TAPIP3D** (2025). https://arxiv.org/abs/2504.14717, https://github.com/zbw001/TAPIP3D. Read in full, 2026-12-11.
Input is RGB-D video, or RGB video with MegaSaM depth and poses. Output is long-term 3D point tracks and visibility in camera or world coordinates, where "world" is the first camera frame. Self-reported 10 FPS (11.3 FPS in appendix C) on one L40S in BF16 for 1024 queries over 32 frames, without the depth and pose step. It has visibility only, with no uncertainty on position. Code Apache-2.0. Claim: low for (a); motion of each point, with no probability.

**V-JEPA 2.1** (2026). https://arxiv.org/abs/2603.14482, https://github.com/facebookresearch/vjepa2. Read in full, 2026-12-11: main text and appendix C.3, the only appendix part on motion, tracking, or robots.
Self-supervised dense image and video features, with no motion output. Reported tasks include NYUv2 linear-probe depth RMSE 0.307, video object segmentation (DAVIS-17 J&F 69.0), and real-robot grasping with a learned world model by MPC (70 percent at 3 s planning). Encoder speed is not stated. Paper licence CC BY-NC-ND 4.0; the PDF names the code repository, mostly MIT. Claim: low for (c); it plans one robot with a learned world model, with no messages and no staleness.

**Track4World** (2026). https://arxiv.org/abs/2603.02573, https://github.com/TencentARC/Track4World. Read in full, 2026-12-11.
Input is monocular video with a geometry encoder (DA3 by default, or Pi3 or MoGe). Output is dense 2D and 3D flow between any frame pair, fused into world-frame tracks; the paper aligns the scale before each metric, and the README says that the DA3 `--metric_scale` mode gives meters. Self-reported 3.4 s for a dense 16-frame ADT clip; hardware not stated. Only the 2D branch has a confidence, with no calibration test. Licence for academic use only. Claim: low for (a); motion of each pixel, with no probability.

**MoSE3** (2026). https://arxiv.org/abs/2610.03716, https://github.com/mose3-tracker/MoSE3. Read in full, 2026-12-11: main text and the appendix parts on method, metrics, and data.
Input is monocular RGB video, processed offline. Output is a world-space SE(3) transform at every pixel, with rigidity embeddings; clustering gives the SE(3) of each object or part. The unit is the mean scene scale, not a meter. Labelled NeurIPS 2026 Spotlight. No speed numbers, and no confidence on the motion. Code BSD 3-Clause; weights CC BY-NC 4.0. Claim: low for (a); the nearest work of B3 to (a), with object rigid motion in relative scale and no probability.

**MotionForesight** (2026). https://arxiv.org/abs/2607.16192, https://github.com/brains-bots-n-behavior/motionforesight. Read in full, 2026-12-11.
Input is 7 frames of a monocular video of a hand-object interaction, with estimated pointmaps and an object mask. Output is 15 future steps of 3D trajectories of points on the object, metric (cm), in the last camera frame. Self-reported SSv2 ADE 4.47 cm; the model under-predicts motion (motion ratio 0.72). No speed numbers. It predicts one deterministic future and names calibrated uncertainty as future work; code MIT. Claim: low for (a); none for (b).

**World scene graph from monocular video** (2026). https://arxiv.org/abs/2603.13185, https://github.com/rohithpeddi/WorldSGG. Read in full, 2026-12-11: main text and the supplement parts on motion, sampling, detector, and PWG.
It reconstructs world-frame scenes offline with pi3 and bundle adjustment, and it outputs 3D boxes and relationship predicates for each object. It uses the 3D velocity and acceleration of each object as an input feature, not as an output; the step is a keyframe step, not a fixed time. A staleness value "serves as a learned confidence indicator" for unseen objects. No speed is given; checkpoints are "available upon request by email", and no licence file is found. Claim: low for (c); a staleness value for one camera, with no teammates and no forward step.

The full reads confirm that no 2026 model of B3 outputs a 3D velocity for each object from RGB as its main output. MoSE3 is the nearest (object SE(3) in relative scale).

## B4. Datasets, benchmarks, and metrics

**nuScenes** (2019). https://arxiv.org/abs/1903.11027, https://github.com/nutonomy/nuscenes-devkit. Read in full, 2026-12-11: sections 1 to 5, appendix A, the tables of appendix B and C, and the devkit; the terms page needs JavaScript and is not read.
1000 scenes of 20 s, 6 cameras, 5 radars, 1 lidar, 3D boxes at 2 Hz keyframes. No velocity is stored in the annotation: the devkit computes it as a centred difference of box translations, in m/s in the global frame. AVE is the absolute velocity error in m/s for matched true positives (2 m center distance), ignored for barriers and cones. mAVE is the mean over classes. NDS weights mAP by 5 and each of five TP scores, max(1 - error, 0), by 1. Data CC BY-NC-SA 4.0; devkit Apache 2.0. Claim: none for (a), (b), or (c); it is a data set and a metric.

**Waymo Open Dataset** (2019). https://arxiv.org/abs/1912.04838, https://github.com/waymo-research/waymo-open-dataset. Read in full, 2026-12-11: sections 1 to 6, `label.proto`, README, and the terms.
1150 scenes of 20 s with camera and LiDAR, 2D and 3D boxes with consistent IDs, at 10 Hz. The paper names no velocity label and no velocity metric; the current `label.proto` has `speed_x`, `speed_y`, `speed_z` for each object, with no unit, frame, or method stated. Data under a non-commercial licence; models trained on it must not be used "in operation of a vehicle or to assist in the operation of a vehicle". Claim: none for (a), (b), or (c).

**KITTI Scene Flow 2015** (2015). https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php, https://www.cvlibs.net/publications/Menze2015CVPR.pdf. Read in full, 2026-12-11: the benchmark page and the Menze and Geiger paper.
200 training and 200 test scenes from stereo cameras and a Velodyne at 10 fps; it has no velocity label and no pedestrian ground truth. A pixel is correct when the end-point error is under 3 px or under 5 percent. D1, D2, and Fl are outlier percentages for the two disparities and the flow. SF counts a pixel as an outlier when any of the three fails. The current top entry (SEA-Flow3D + Monster, SF-all 3.31) runs in 0.17 s on a GPU. Data CC BY-NC-SA 3.0. Claim: none for (a), (b), or (c).

**Kubric and MOVi** (2022). https://arxiv.org/abs/2203.03570, https://github.com/google-research/kubric/blob/main/challenges/movi/README.md. Read in full, 2026-12-11: main text, the MOVi README, and the worker and simulator code.
A generator built on PyBullet and Blender. MOVi A to E: 24 frames at 12 fps, about 9.75k training videos at 256x256; MOVi-F renders at 512x512 with 256 and 128 copies. The camera is static in A to D and moves on a straight line at a constant velocity in E and F. Ground truth for each instance includes positions, quaternions, linear velocities, and angular velocities, and each frame has flow, depth, and segmentation. The README and the paper do not state the velocity unit; the code stores the PyBullet velocity, so the unit is scene units per second, probably in the world frame (an inference of the reader). Generator Apache 2.0; the MOVi data licence is not found. Claim: none for (a), (b), or (c).

**PointOdyssey** (2023). https://arxiv.org/abs/2307.15055, https://github.com/y-zheng18/point_odyssey. Read in full, 2026-12-11: sections 1 to 7 and the appendix by headings.
104 synthetic videos of about 2,000 frames each at 540x960 and 30 FPS in the paper; the current data (v1.2) has 159 videos. Labels are 2D and 3D point trajectories with visibility, depth, masks, and camera parameters; there is no object velocity label. Data CC BY-NC-SA 4.0. Claim: none for (a), (b), or (c).

**Dynamic Replica** (2023). https://arxiv.org/abs/2305.02296, https://github.com/facebookresearch/dynamic_stereo. Read in full, 2026-12-11: sections 1 to 6; section 3.1 to 3.2 skimmed.
A synthetic stereo video dataset from DynamicStereo: 524 videos at 1280x720 of humans and animals in indoor scans. The labels are depth, optical flow, instance and foreground masks, camera parameters for both views, and long-range pixel trajectories; there is no velocity label. Data for non-commercial use only. Claim: none for (a), (b), or (c).

**TAP-Vid** (2022). https://arxiv.org/abs/2211.03726, https://github.com/deepmind/tapnet. Read in full, 2026-12-11: main text and Appendix B, D, F.1, H.
Real and synthetic videos with 2D point tracks in pixels and an occlusion flag; no depth, camera pose, or velocity label. Frames are resized to 256x256. δ_avg is the mean fraction of visible points within 1, 2, 4, 8, and 16 px. OA is the occlusion accuracy. AJ is the mean Jaccard over the same thresholds. Annotations CC BY 4.0; code Apache 2.0. Claim: none for (a), (b), or (c).

**EVIMO2** (2022). https://arxiv.org/abs/2205.03467, https://better-flow.github.io/evimo/index.html. Read in full, 2026-12-11: the report and the data format pages.
173 sequences, 41 minutes, three event cameras and one colour camera, with a moving camera and independently moving objects. Ground truth is depth, segmentation, and Vicon camera and object poses at 200 Hz, not evenly spaced in time. Velocity is not a direct label; the docs say that an old `vel` key "should be ignored". Data CC BY-SA 4.0. Claim: none for (a), (b), or (c); it is the best real source here for a velocity by a finite difference of object-to-camera poses.

**ROFT sequences (Fast-YCB)** (2021). https://arxiv.org/pdf/2111.03821, https://github.com/hsp-iit/fast-ycb, DOI 10.48557/G2QJDM. Read in part, 2026-12-11: the data set and metric sections of the paper, the Fast-YCB README, the Dataverse record, and the evaluation code.
Six rendered YCB sequences (RGB-D, 1280x720) with 6D pose and 6D velocity ground truth at 30 fps, with trajectories from real hand-object motion. The file `gt/velocities.txt` holds m/s and rad/s by the evaluation code; the frame is probably the camera frame (an inference of the reader). Object speeds reach 63 cm/s and 266 deg/s. Data CC BY-SA 4.0. Claim: none for the data set; the ROFT entry in B2 gives the verdict on the method.

**YCBInEOAT** (2021). https://arxiv.org/abs/2105.14391, https://github.com/wenbowen123/iros20-6d-pose-tracking. Read in full, 2026-12-11.
Real dual-arm robot manipulation, filmed by a static Azure Kinect at 20 to 30 Hz, with manual 6D pose labels for each frame (9 videos, 7449 RGB-D frames). No velocity labels are reported; the arXiv version is a 2021 workshop paper, and the data set first appeared at IROS 2020. The repository has a BSD-style licence, with no separate data licence. Claim: none for (a), (b), or (c).

**DTTD** (2023). https://arxiv.org/abs/2302.05991, https://github.com/augcog/DTTDv1. Read in full, 2026-12-11.
A real RGB-D data set (Azure Kinect, 30 fps) of static objects on a surface. OptiTrack tracks the camera on a cart, not the objects; manual and ICP annotation gives the object poses, and the camera poses carry them to each frame. Velocity is not a label, and the objects do not move, so it tests only ego-motion. No licence is stated. Claim: none for (a), (b), or (c).

**RoPT** (2026). https://arxiv.org/abs/2610.28962. Read in full, 2026-12-11.
RoPT is a 6-DoF pose tracking method on FoundationPose, and the benchmark is a second contribution (App. C.1). The benchmark uses the robot tool-center-point pose as ground truth, with the maximum speed capped at 10, 15, and 20 cm/s and a camera at 25 fps; the data is not released. A factor graph keeps an internal velocity, but the paper does not output or test it; a failure flag comes from a score threshold. Self-reported 53.7 ms (18.6 fps) on an NVIDIA 6000 Ada; the code "will be released". Claim: low for (a) and (b); an internal velocity with no output, and a threshold, not a calibrated confidence.

End-point error (EPE) is the Euclidean distance between the predicted and true flow vector, averaged over pixels.

## B5. Uncertainty for flow, tracking, and velocity

**SEA-RAFT mixture of Laplace** (2024). https://arxiv.org/html/2405.14793, https://github.com/princeton-vl/SEA-RAFT. Read in full, 2026-12-11.
The training loss mixes two Laplace components with a weight α. The first scale is fixed (β1 = 0) so that it matches L1. The network predicts α and the second scale β2 at each iteration; x and y are independent at each pixel. The paper does not evaluate the uncertainty with any metric (no AUSE, no calibration, no coverage). It does call its output an uncertainty (Fig. 3 and Fig. 6), but it does not say which scalar the map shows. Claim: low for (b); a flow uncertainty at each pixel, not tested.

**ProbFlow** (2017). https://arxiv.org/abs/1708.06509. Read in full, 2026-12-11: main text and supplement C to E; A and B by headings.
Joint flow and uncertainty estimation with no network: a mean-field variational posterior gives a Gaussian marginal at each pixel, reported as an entropy. It evaluates uncertainty with sparsification plots, the normalized sparsification AUC, and Spearman's rank correlation, not with a calibration metric. Runtime 38.1 s on a CPU. Claim: low for (b); a ranking test at each pixel only.

**Ilg et al., flow uncertainty and multi-hypotheses** (2018). https://arxiv.org/abs/1802.07095. Read in full, 2026-12-11.
It defines the sparsification error: the gap between the curve from removing pixels by predicted uncertainty and the oracle curve. AUSE is the area under it. AUSE measures ranking, not the magnitude of the variance: the curve depends only on the order of the pixels, and each curve is normalized (the paper does not state it in these words). One predictive network (FlowNetC-Pred, 38 ms on a GTX 1080Ti) is nearly as good as an 8-member ensemble (AUSE 0.133 against 0.127). Deployment code only, under GPL v3.0. Claim: low for (b); a ranking test at each pixel only.

**PDC-Net** (2021). https://arxiv.org/abs/2101.01710, https://github.com/PruneTruong/PDCNet. Read in full, 2026-12-11: main text and appendix A to E; F skimmed.
Dense flow with a pixel-wise confidence map from a constrained mixture of two Laplace components; P_R is the probability that the true flow is within R pixels. It reports AUSE on MegaDepth, RobotCar, and KITTI-2015, and no calibration metric; P_R is not checked against an empirical frequency. Code GNU LGPL 2.1. Claim: low for (b); a confidence for each match, tested for ranking only.

**U2Flow** (2026). https://arxiv.org/abs/2604.10056, https://github.com/sunzunyi/U2FLOW. Read in full, 2026-12-11.
Unsupervised flow with a Laplace likelihood uncertainty (a log-variance at each pixel), trained against an augmentation-consistency target. It reports AUSE and rank correlation on Sintel and KITTI, and no calibration metric; the uncertainty measures augmentation sensitivity, not the error against ground truth. Self-reported 0.0663 s at 376x1242 on an RTX 3090. No licence file. Claim: low for (b); a ranking test at each pixel only.

**Point tracker confidence.** CoTracker3, TAPIR, BootsTAPIR, and TAPNext papers and READMEs (checks of B1a and B1b). Read in full, 2026-12-11.
All four papers have a confidence on the 2D position of each point. TAPIR and BootsTAPIR output the probability that the error is more than 6 pixels. CoTracker3 outputs the probability that the track is within 12 pixels, and TAPNext outputs a softmax over 256 bins for x and for y. Each confidence acts only as a gate on visibility, and no paper tests calibration (no ECE, reliability diagram, or NLL). The public CoTracker API returns visibility only. Claim: low for (b); a binary error probability or a distribution on a position, not a variance on a velocity.

**Depth confidence.** Metric3D v2 and UniDepthV2 papers and code (checks of B1b). Read in part, 2026-12-11: see the two entries in B1.
Both return a confidence output with depth. The Metric3D v2 paper does not describe its depth confidence; the code trains it by L1 to one minus the relative depth error, with no calibration test. The UniDepthV2 uncertainty regresses the absolute log-depth error and has ranking tests only (AUSE, nAUSE, Spearman ρ); the authors write that calibration "degrades" under domain shift. Claim: low for (b); a depth confidence, not a velocity confidence, with no calibration metric.

**Query2Uncertainty** (2026, CVPR 2026). https://arxiv.org/abs/2605.05328, https://github.com/TillBeemelmanns/query2uncertainty. Read in full, 2026-12-11.
It recalibrates class confidence and box regression uncertainty from the object queries of DETR-style 3D detectors (PETR on six cameras, SECOND on LiDAR), with a density estimator and post-hoc calibrators. The box holds a velocity (v̂x, v̂y), but the paper gives it no variance and no metric. The calibration metrics are D-ECE, LaECE, and MCA, a coverage metric on standardized residuals; PETR MCAxyz falls from 4.384 (uncalibrated) to 1.538 in distribution, but the post-hoc calibration drops under corruptions to near the uncalibrated model. The density estimator adds 8.99 ms (NF) or 0.58 ms (GMM) on an A100; the code is "coming soon". Claim: low for (b), with a design risk; a variance head on the velocity, tested by MCA, is a direct extension of this work.

**MOT-CUP** (2023). https://arxiv.org/abs/2303.14346, https://github.com/susanbao/mot_cup. Read in full, 2026-12-11.
Conformal prediction on collaborative LiDAR detections of 2 to 5 vehicles, propagated into the Kalman prediction and association, on V2X-Sim. Self-reported 2 percent accuracy gain and 2.67x reduction in uncertainty (measured as NLL). The paper uses NLL and CRPS, with no empirical coverage and no velocity uncertainty. The tracker runs at 877 to 1457 FPS on Quadro RTX 6000 GPUs; no licence is stated. Claim: low for (b) and (c); agents share detections, but with LiDAR, no velocity, no stale message, and no planner.

**Taming Perception Jitter** (2026). https://arxiv.org/abs/2606.09350, https://github.com/TUMFTM/autoware_motion_classifier. Read in full, 2026-12-11.
A LiDAR detector (CenterPoint) with variance heads for x, y, vx, vy, and yaw, and a two-sample z-test over short windows decides moving or static. It reports parity with velocity thresholding on nuScenes and fewer false dynamic predictions. The positional ECE is 0.056 on nuScenes; the authors drop the velocity variances for "poor calibration", with no number. Speed is not stated; code Apache-2.0. Claim: low for (b); a negative result that supports (b).

**PAC multi-object detection and tracking** (2022). https://arxiv.org/abs/2204.07482. Read in full, 2026-12-11; proofs skimmed.
Prediction sets for camera detections and frame-to-frame associations with a PAC coverage guarantee, on COCO and MOT17. The measured error stays below the target (edge FNR 0.004 against 0.005). It gives no velocity uncertainty; code is a Google Drive file. Claim: low for (b).

**Two-step conformal bounding boxes** (2024). https://arxiv.org/abs/2403.07263, https://github.com/alextimans/conformal-od. Read in full, 2026-12-11: main text and App. A and B; App. C plots skimmed.
Intervals on 2D box coordinates with class-conditional coverage guarantees, plus a conformal step over class labels. Box-Std reaches coverage 0.88 to 0.89 against a 0.9 target on COCO, and a raw Gaussian head undercovers. The guarantee holds only for detected true objects. Code AGPL-3.0. Claim: low for (b); image-plane boxes in single frames, no velocity.

**Adaptive conformal prediction for motion planning** (2023, PMLR 211). https://arxiv.org/abs/2212.00278, https://proceedings.mlr.press/v211/dixit23a.html. Read in full, 2026-12-11, from the arXiv copy.
Multistep prediction regions for dynamic agents from streaming data, used in a model predictive controller: the region radius enlarges the safety margin. The adaptive update handles time-correlated errors. In the frisbee case the paper reports no coverage, and the plan is less conservative but less often feasible, with no gain in safety. Code is not stated. Claim: low for (c); one robot with calibrated regions, no team, no stale messages, and no causal test of calibration.

**CUQDS** (2025, AAAI). https://arxiv.org/abs/2406.12100. Read in full, 2026-12-11.
Trajectory prediction from past tracks that updates the conformal quantile during inference to handle distribution shift. The measured coverage stays below the 0.9 target (0.716 to 0.832). No velocity uncertainty and no code is stated. Claim: low for (b).

**Kalman filter covariance as a baseline: CANMOT** (2026). https://arxiv.org/abs/2606.03590, https://github.com/rst-tu-dortmund/CANMOT. Read in full, 2026-12-11.
It measures ANEES for LiDAR MOT in the 9D measurement space, against an expected value of 9. Sample covariance variants give ANEES of 42.3 to 52.3. The best value, 20.4, is CANMOT-SC: Q tuned per class and R kept at the sample covariance; tuning both Q and R gives 2092.3 (per class) and 1902.5 (shared). No evaluated filter is consistent, and the velocity has no separate NEES. Code BSD-3-Clause. Claim: low for (b); the velocity is only inside a joint 9D test.

**ModTrack** (2026). https://arxiv.org/abs/2603.15812, https://github.com/JackRobs25/ModTrack. Read in full, 2026-12-11: main text and Supp. A, B.1, B.2, C, G, H, L.
A multi-camera BEV tracker with a state [x, y, xdot, ydot]. It computes NEES on matched track pairs; E[NEES] = 2 for a 2D position covariance. It also checks the 1σ and 2σ empirical coverage: mean NEES 0.46 (WildTrack) and 0.38 (MultiviewX), 1σ coverage 88.4 and 91.9 percent against 39.3 nominal. So the covariance is conservative by a factor of about 4, and the velocity block is not tested. Self-reported 443.9 ms perception plus 103.2 ms tracking per frame on an RTX 3090; no licence. Claim: low for (b); the nearest camera work, but only the position is tested.

## B6. Works added by the second pass (2026-12-11)

These works come from the second pass (notes `full/P2-B1.md` and `full/P2-B2.md`). Kinematic3D is the nearest work to claim part (b) in this file.

**Kinematic 3D Object Detection in Monocular Video (Kinematic3D)** (Brazil et al., 2020). https://arxiv.org/pdf/2007.09548, https://github.com/brazgardian/kinematic3d. Read in full, 2026-12-11.
Kinematic3D (Brazil et al., ECCV 2020) detects 3D cars in monocular KITTI video and fuses the boxes with a 3D Kalman filter whose state holds a scalar speed along the heading. All filter covariances are an identity scaled by (1 − µ), where µ is a learned "self-balancing" box confidence; the paper reports a speed error of 7.036 MPH but never tests the covariance or the calibration of the speed. The network does not measure velocity; the speed comes only from the filter, in metres per frame, converted to miles per hour. The repository has no licence file. Claim: low for (b), the nearest work to (b); low for (a) on the narrow reading of "System One"; none for (c).

**Probabilistic 3D Multi-Object Tracking for Autonomous Driving** (Chiu et al., 2020). https://arxiv.org/pdf/2001.05673, https://github.com/eddyhkchiu/mahalanobis_3d_multi_object_tracking. Read in full, 2026-12-11.
Chiu et al. (arXiv 2001.05673, first place of the nuScenes tracking challenge 2019) track LiDAR detections with a constant-velocity Kalman filter. They estimate the process and measurement noise covariances from training-set statistics and gate with the Mahalanobis distance, but they evaluate only AMOTA and never the velocity or the covariance. The licence is for noncommercial research use only. Claim: low for (b); LiDAR input, and the velocity covariance is not tested.

**Calibrating Uncertainties in Object Localization Task** (Phan, Salay, Abdelzad, Denouden, Vernekar, Czarnecki, 2018). https://arxiv.org/pdf/1811.11210. Read in full, 2026-12-11.
Phan et al. (arXiv 1811.11210, NeurIPS 2018 workshop) show that MC-dropout box-coordinate variances from a camera network are miscalibrated. They recalibrate each coordinate with the method of Kuleshov et al. and test it with reliability diagrams, on one 2D data set and with no velocity. The average calibration MSE over the four coordinates falls from 2.7E-02 to 2.7E-04. Claim: low for (b); a 2D box, not a velocity, but the method transfers to a velocity head.

**MaskUKF** (Piga et al., 2021). https://www.frontiersin.org/articles/10.3389/frobt.2021.594583/pdf, https://github.com/robotology/mask-ukf. Read in full, 2026-12-11, from the open access journal version.
MaskUKF (Piga et al., Frontiers in Robotics and AI 2021) tracks the 6D pose and the linear and angular velocity of a known object from RGB-D with segmentation masks and a serial Unscented Kalman Filter. The velocity is a filter state with a covariance, but the paper shows it only qualitatively and never tests the covariance. Self-reported 52.6 fps on an Intel i7-9750H CPU, without the segmentation time; code GPL-2.0. Claim: low for (b); a velocity with a covariance from RGB-D for one object, with a known mesh and no calibration test.

**Robust Ego and Object 6-DoF Motion Estimation and Tracking** (Zhang et al., 2020). https://arxiv.org/pdf/2007.13993, https://github.com/halajun/multimot_track. Read in full, 2026-12-11.
Zhang et al. (IROS 2020) estimate the camera motion and the SE(3) motion of each object from stereo or RGB-D with instance masks and optical flow refined jointly with the motion. They report object speed errors of about 2 to 5 km/h on KITTI but give no uncertainty. It runs at about 6 fps on an i7 2.6 GHz laptop; code GPL-3.0. Claim: none for (a), (b), or (c).

**PF-Track** (Pang et al., 2023). https://arxiv.org/pdf/2302.03802, https://github.com/TRI-ML/PF-Track. Read in full, 2026-12-11.
PF-Track (Pang et al., CVPR 2023) is a query-based multi-camera 3D tracker that refines boxes and velocities with attention over past queries and predicts 4 s trajectories to carry tracks through occlusion. It gives no uncertainty on the velocity or the trajectory, and its own decoder velocity forecasts worse than its learned trajectory (Table 5). The paper does not state the unit or the frame of the velocity, or the inference speed; licence CC BY-NC-SA 4.0. Claim: none for (b); low for (a) on the narrow reading of "System One"; none for (c), but its track extension is near the forward step of (c).

**Distribution Calibration for Regression** (Song, Diethe, Kull, Flach, 2019). https://arxiv.org/pdf/1905.06023. Read in full, 2026-12-11.
Song and others (ICML 2019) define distribution calibration for regression, p(Y = y | S = s) = s(y), which is stronger than quantile calibration. Their GP-BETA method applies a Beta calibration map to the predicted CDF, with map parameters from a Gaussian process over the predicted mean and variance, and tests the result with NLL and pinball loss. It gives no finite-sample guarantee, and no code is stated. Claim: low for (b); a calibration method, not a velocity model.

**Conformal calibrators** (Vovk, Petej, Toccaceli, Gammerman, 2019). https://arxiv.org/pdf/1902.06579. Read in full, 2026-12-11.
Vovk and others (2019) give split-conformal and cross-conformal calibrators that turn any predictive CDF into one whose PIT value is exactly uniform under IID data. The calibrator maps the base CDF value through the empirical distribution of base CDF values on a held-out calibration set; a toy experiment shows lower CRPS. The guarantee is marginal over x, and without IID data the calibrators "have no validity guarantees". Claim: low for (b); a calibration method, not a velocity model.

**DynamicVLA** (Xie and others, 2026). https://arxiv.org/pdf/2601.22153, https://github.com/hzxie/DynamicVLA. Read in full, 2026-12-11: main text and the appendix parts on architecture, training, temporal context, latency, data, and licences.
DynamicVLA (Xie and others, NeurIPS 2026) is a 0.4B vision-language-action model that grasps and places objects that move at up to 1 m/s, on a Franka and a PiPER arm. It perceives object motion implicitly from two frames, and it compensates the inference delay of about 0.226 s by dropping the stale prefix of each action chunk. It has no explicit velocity output and no confidence; the licence is "S-Lab License 1.0", for non-commercial use only. Claim: low for (a) and (c); none for (b); it handles its own inference delay, not stale messages.

**EARL** (Huang, Yu, Jain, 2023). https://arxiv.org/html/2310.06751. Read in full, 2026-12-11, from the arXiv HTML version (the PDF text is not readable).
EARL (Huang, Yu, Jain, MERL, 2023) grasps slowly moving objects (up to about 8.5 cm/s) with an eye-on-hand RGB-D camera, a BundleTrack-based 6D pose tracker and a PPO policy trained in simulation. The policy sees only the frame-to-frame change of grasp keypoints; it has no explicit velocity, no uncertainty and no motion prediction. The pipeline runs at 15 FPS on one Nvidia 3090. Claim: none for (a), (b), or (c).

**SAM 3: Segment Anything with Concepts** (Carion and others, 2025, v2 2026). https://arxiv.org/pdf/2511.16719, https://github.com/facebookresearch/sam3. Read in full, 2026-12-11: main text and the appendix parts on limits, video, metrics, speed, and the model card.
SAM 3 (Meta, ICLR 2026) detects, segments and tracks all instances of a concept from a noun phrase or an exemplar, with one ~850M model that runs about 30 to 36 FPS for one object on one H100 or H200 and slows linearly with the object count. It outputs masks, identities and scores, but no motion, and it does not test the calibration of its scores. Real-time 30 FPS needs 2 H200 for up to 10 objects; the licence is the "SAM License", which bars ITAR and military uses. Claim: none for (a), (b), or (c).

**EfficientSAM3** (2025). https://arxiv.org/pdf/2511.15833. Read in full, 2026-12-11.
EfficientSAM3 (arXiv 2511.15833) describes a three-stage distillation of SAM 3 into small backbones with an EdgeTAM-style Perceiver memory. Version 1 gives training details only and no speed or accuracy numbers. Claim: none for (a), (b), or (c).

**6-DoF Object Tracking with Event-based Optical Flow and Frames** (Li, Glover, Bartolozzi, Natale, 2025). https://arxiv.org/pdf/2508.14776. Read in full, 2026-12-11.
Li and others (IIT, 2025) track the 6-DoF velocity of one known object with a Kalman filter on event-based optical flow and RGB-D depth, and fuse it with 5 Hz DOPE poses. They report pose error only, run offline, and do not test the filter uncertainty. On synthetic YCB sequences with fast motion, the pose error is 3.94 cm and 11.56 deg, against 22.27 cm and 36.60 deg for ROFT. Claim: low for (b); an explicit velocity with a filter covariance for one object, with no calibration test.

**Real-time Motion Segmentation with Event-based Normal Flow** (Zhong and others, 2026). https://arxiv.org/pdf/2602.20790, https://github.com/NAIL-HNU/EvMotionSeg. Read in full, 2026-12-11.
Zhong and others (2026) segment independently moving objects from event-based normal flow in real time (about 22 ms per step on a CPU) and fit one affine image motion model per object. They test segmentation only (IoU, detection rate), not velocity, and give no uncertainty. The time excludes the normal flow, which is an input. Claim: none for (a), (b), or (c).

## Baseline candidates

| Method | What it gives | Frames in one second and hardware (self-reported) | Public code | Confidence output |
|---|---|---|---|---|
| SAM 2.1 tiny | Masks with identity, prompted | 91.2, A100 | yes | IoU and object presence heads, not tested for calibration |
| EdgeTAM | Masks with identity, prompted | 150.9 A100 (compiled); 15.7 iPhone 15 Pro Max | yes | IoU and occlusion heads, not tested for calibration |
| EfficientTAM | Masks with identity, prompted | 109.4 (Ti/2), A100; about 10 at 512x512, iPhone 15 Pro Max | yes | IoU and object presence heads, not tested for calibration |
| YOLO26n-seg | Instance masks, boxes, classes, no identity | 2.1 ms per image, T4 TensorRT10 | yes | yes, class score, not tested for calibration |
| RTMDet-Ins-tiny | Instance masks, boxes | 1.70 ms per image, RTX 3090 TRT FP16 | yes | class score, not tested for calibration |
| CoTracker3 online | 2D point tracks, visibility | 405 µs per frame per point, hardware not stated | yes | visibility in the API; the paper has a confidence head, not tested for calibration |
| Online TAPIR | 2D point tracks, visibility | about 17 at 480x480, Quadro RTX 4000 | yes | visibility and a position uncertainty, not tested for calibration |
| TAPNext | 2D point tracks, visibility | 5.05 ms latency for 256 queries, H100 | yes | coordinate distribution, not tested for calibration |
| SEA-RAFT (S) | Dense optical flow | 21 at 1080p (input halved), RTX 3090 | yes | MoL parameters, not evaluated |
| NeuFlow v2 | Dense optical flow | over 20 at 512x384 (abstract only); 0.106 s at 1024x436 in FP16, Jetson Orin Nano | yes | no |
| Metric3D v2 | Metric depth, normals | 11.6 (ViT-S), A100, bfloat16 | yes | yes, a regressed relative error, not tested for calibration |
| UniDepthV2 | Metric depth, points, intrinsics | 23.0 ms (Small), A6000, mixed precision | yes | yes, ranking tests only |
| FoundationPose | 6D pose for each object (RGB-D, model) | about 32 Hz tracking, RTX 3090 | yes | a pose ranking score, not a probability |
| ROFT | 6D pose and 6D velocity for one object (RGB-D) | 96.2, RTX 2080S laptop | yes | filter covariance, not reported or tested |
| CenterTrack | 2D or 3D objects with offset to prior frame | 28 on nuScenes 3D (abstract; Table 3 gives 45 ms), Titan Xp | yes | detection score only |
| StreamPETR R50 | 3D boxes with velocity from six cameras | 31.7, RTX 3090 | yes | classification score only |
| CenterPoint | 3D boxes with velocity (LiDAR) | 16 nuScenes, 11 Waymo, Titan RTX | yes | heatmap and IoU scores, no velocity uncertainty |
| BEVDet4D | 3D boxes with velocity (cameras) | 1.9 (Base), GPU not named | yes | none on velocity |
| RigidMask | Rigid motion masks with SE(3) for each object | not stated | yes | none on the motion |
| GMOS | Masks with moving or static state | 0.38 s per frame, RTX A6000 | yes | motion probability, not tested for calibration |
| SpatialTrackerV2 | 3D point tracks, depth, camera motion | 50x faster than dynamic reconstruction | yes | dynamic and visibility probabilities only |
| Track4World | Dense world-frame 3D flow | 3.4 s per dense 16-frame clip, hardware not stated | yes | 2D branch only, not tested |
| MOT-CUP | Tracks with conformal uncertainty (LiDAR) | tracker 877 to 1457, Quadro RTX 6000 | yes | yes, tested by NLL and CRPS only |

## Not covered

- SAMURAI is not read. B6 now covers SAM 3 and EfficientSAM3, the segmentation models after EdgeTAM.
- Speed on an RTX 5090. No source that I read reports it.
- The speed of MoSE3. The paper does not give it.
- The unit, frame, and method of the Waymo speed fields (not in the sources); the definitions of the nuScenes tracking metrics (AMOTA, AMOTP).
- Joint segmentation and scene flow methods beyond RigidMask and RAFT-3D, and the KITTI leaderboard entries (SEA-Flow3D, UniSceneFlow) beyond their rank.

The full reads of 2026-12-11 close these earlier gaps: the calibration metrics of Query2Uncertainty, MOT-CUP, and Taming Perception Jitter (B5); the point tracker uncertainty heads and the SAM 2 object score (B1 and the note "Point tracker confidence" in B5); the mAVE values of StreamPETR, BEVDet4D, and CenterPoint (B2); the speeds of MonST3R, CUT3R, St4RTrack, TAPIP3D, and Track4World (B3); the Dynamic Replica labels and the EVIMO2 velocity (B4); and the licences of RAFT, SEA-RAFT, mmdetection, StreamPETR, CenterTrack, ROFT, TAPIP3D, SpatialTrackerV2, and the KITTI data (B1 to B4).
