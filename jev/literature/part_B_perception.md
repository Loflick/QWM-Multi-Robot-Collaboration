# Literature review part B: objects and object velocity from camera images

Read date: 2026-12-10. Read marks: "primary full", "primary partial", "abstract only", "snippet only". "Primary partial" means a part of the paper, the official repository README, or the official documentation page. Speed and accuracy numbers are self-reported by the authors unless the entry says otherwise. "Not stated" means the sources that I read do not give the value. It does not mean that the value does not exist.

## B1. Parts of a modular pipeline

No B1 method outputs an object velocity. Each one gives masks, boxes, 2D tracks, flow, depth, or pose.

**SAM 2 and SAM 2.1** (2024). https://arxiv.org/abs/2408.00714, https://github.com/facebookresearch/sam2. Primary partial.
Input is a video and a prompt (point, box, or mask). Output is a mask for each prompted object in each frame, with a streaming memory. Self-reported speed on an A100 (torch 2.5.1, CUDA 12.4): sam2.1_hiera_tiny 91.2 FPS, small 84.8, base_plus 64.1, large 39.5. Licence Apache 2.0. SAM 2.1 checkpoints date from 29 September 2024. The README does not describe a confidence output.

**EdgeTAM** (2025). https://arxiv.org/abs/2501.07256, https://github.com/facebookresearch/EdgeTAM. Primary partial.
A light SAM 2 variant for video object segmentation. Self-reported: 16 FPS on an iPhone 15 Pro Max without quantization, 150.9 FPS on an A100 with torch compile. J&F is 87.7 on DAVIS 2017 val, 70.0 on MOSE val, 72.3 on SA-V val. Code and checkpoint are public under Apache 2.0. No confidence output is described.

**EfficientTAM** (2024). https://arxiv.org/abs/2411.18933, https://github.com/yformer/EfficientTAM. Primary partial.
A SAM 2 variant with a plain ViT encoder. Self-reported: about 2x faster than SAM 2 on an A100 for video, about 10 FPS on an iPhone 15 Pro Max. Code and checkpoints (efficienttam_s) are public under Apache 2.0. No confidence output is described.

**YOLO26-seg (Ultralytics)** (2026 docs). https://docs.ultralytics.com/tasks/segment/. Primary partial.
Output is a mask, box, class, and confidence score for each instance. It gives no identity across frames by itself. Self-reported T4 TensorRT10 latency: YOLO26n-seg 2.1 ms (mask mAP 33.9 on COCO), YOLO26s-seg 3.3 ms (40.0), YOLO26x-seg 16.4 ms (47.0). Licence AGPL-3.0 or the Ultralytics Enterprise License for closed-source use.

**RTMDet-Ins** (2022). https://arxiv.org/abs/2212.07784, https://github.com/open-mmlab/mmdetection/tree/main/configs/rtmdet. Primary partial.
Real-time instance segmentation. Self-reported TensorRT FP16 latency on an RTX 3090, batch 1: RTMDet-Ins-tiny 1.70 ms (mask AP 35.4), -s 1.93 ms (38.7), -x 5.31 ms (44.6). The page that I read does not show the licence. A confidence output is not stated in the sources read.

**CoTracker3** (2024). https://arxiv.org/abs/2410.11831, https://github.com/facebookresearch/co-tracker. Primary partial.
Input is a video and query points. Output is 2D tracks (B T N 2) and visibility (B T N 1), in an offline mode and an online mode for streams. The README gives no speed. Licence mostly CC-BY-NC. The README does not describe a confidence output beyond visibility.

**TAPIR and Online TAPIR** (2023). https://arxiv.org/abs/2306.08637, https://github.com/google-deepmind/tapnet. Primary partial.
Output is a 2D track and visibility for each query point. Self-reported: about 17 FPS on 480x480 frames on a Quadro RTX 4000 in the live demo, which uses the causal (online) checkpoint. TAP-Vid DAVIS AJ (first): TAPIR 58.5, Online TAPIR 56.2. Licence Apache 2.0.

**BootsTAP / BootsTAPIR** (2024). https://arxiv.org/abs/2402.00847, tapnet repo. Primary partial.
A self-training method on real video. TAP-Vid DAVIS AJ (first): BootsTAPIR 62.4, Online BootsTAPIR 59.7. No speed given. Licence Apache 2.0.

**TAPNext** (2025). https://arxiv.org/abs/2504.05579, tapnet repo. Primary partial.
Online point tracking cast as masked token decoding. The abstract says "minimal latency" and gives no number. TAP-Vid DAVIS AJ (first) 65.25. TAPNext++ at 512x512 reaches 67.0. Licence Apache 2.0.

**RAFT** (2020). https://arxiv.org/abs/2003.12039, https://github.com/princeton-vl/RAFT. Abstract only.
Input is two frames. Output is a dense optical flow field. The abstract gives no speed figure and no confidence output.

**SEA-RAFT** (2024). https://arxiv.org/abs/2405.14793, https://github.com/princeton-vl/SEA-RAFT. Primary partial.
Output is dense optical flow. Self-reported latency on an RTX 3090, batch 1, 540x960: S 47.5 ms, M 70.9 ms, L 108 ms. The text also says that the smallest model runs at 21 FPS on 1080p images on an RTX 3090. Spring test EPE 0.363 and KITTI Fl-all 4.30 (L). The paper does not state the code licence.

**NeuFlow v2** (2024). https://arxiv.org/abs/2408.10161, https://github.com/neufieldrobotics/NeuFlow_v2. Primary partial.
Output is optical flow. Self-reported: over 20 FPS at 512x384 on a Jetson Orin Nano. Licence Apache 2.0. No uncertainty output is stated.

**Depth Anything V2** (2024). https://arxiv.org/abs/2406.09414, https://github.com/DepthAnything/Depth-Anything-V2. Primary partial.
Input is one image. Output is relative depth, and metric depth after fine-tuning (separate metric checkpoints). Small (24.8M) is Apache 2.0. Base, Large, and Giant are CC-BY-NC-4.0. No speed numbers or confidence output are given. Video Depth Anything (2025-01-22) is a separate release.

**Metric3D v2** (2024). https://arxiv.org/abs/2404.15506, https://github.com/YvanYin/Metric3D. Primary partial.
Input is one image and, as an option, the focal length. Output is metric depth, surface normals, and a confidence value from the Hub inference call. Variants: ViT-S, ViT-L, ViT-giant2. Licence BSD-2-Clause. No speed numbers on the README.

**UniDepth and UniDepthV2** (2024, 2025). https://arxiv.org/abs/2403.18913, https://arxiv.org/abs/2502.20110, https://github.com/lpiccinelli-eth/UniDepth. Primary partial.
Input is one image. Output is metric depth, a camera-frame point cloud, and estimated intrinsics. V2 adds an uncertainty or confidence output. Licence CC BY-NC 4.0. No speed numbers.

**FoundationPose** (2023). https://arxiv.org/abs/2312.08344, https://github.com/NVlabs/FoundationPose. Primary partial.
Input is RGB-D frames plus a CAD model or a few reference images. Output is a 6D object pose, first by estimation and then by tracking. No velocity output and no speed numbers on the pages read. Licence NVIDIA Source Code License. The repository ships a "scorer" network; its output is not described.

## B2. End-to-end models with a motion or velocity output for each object

**CenterTrack** (2020). https://arxiv.org/abs/2004.01177, https://github.com/xingyizhou/CenterTrack. Abstract only.
Input is two frames plus the prior detections. Output is objects as points with a 2D offset to the prior frame, and 3D attributes in the monocular 3D variant. Self-reported 22 FPS (MOT17), 15 FPS (KITTI), 28 FPS (nuScenes 3D). The abstract does not name the hardware.

**StreamPETR** (2023). https://arxiv.org/abs/2303.11926, https://github.com/exiawsh/StreamPETR. Primary partial.
Input is six camera views, online. Output is 3D boxes with query propagation over time. Self-reported on nuScenes val: R50 with 428 queries, NDS 54.6, 31.7 FPS on an RTX 3090 (FP32, batch 1). The README table has no mAVE column. Licence not shown on the page.

**CenterPoint** (2020). https://arxiv.org/abs/2006.11275, https://github.com/tianweiy/CenterPoint. Primary partial.
Input is a LiDAR point cloud, not a camera. Output is a 3D center, size, yaw, and velocity for each object. Self-reported nuScenes test NDS 65.5, AMOTA 63.8, 11 FPS on a Titan RTX. Licence MIT.

**BEVDet4D** (2022). https://arxiv.org/abs/2203.17054, https://github.com/HuangJunJie2017/BEVDet. Abstract only.
Input is multi-camera images from two time steps. Output is 3D boxes with velocity. The target removes ego-motion and time to simplify velocity learning. Self-reported velocity error reduction of up to 62.9 percent and NDS 54.5. No speed in the abstract.

**ROFT** (2021). https://arxiv.org/abs/2111.03821, https://github.com/hsp-iit/roft. Abstract only.
Input is an RGB-D stream, real-time optical flow, and delayed segmentation and pose outputs. Output is a 6D pose and a 6D velocity for each object, from a Kalman filter. The abstract says "real-time" without a number.

**GMOS** (2026). https://arxiv.org/abs/2605.30352. Abstract only.
Input is RGB video, with no precomputed flow. Output is a mask for each moving object with a moving or static state over time. It gives no velocity value. No FPS or code link; paper licence CC BY 4.0; it introduces GMOS-2K (2,210 videos).

**EV-IMO** (2019). https://arxiv.org/abs/1903.07520. Abstract only.
Input is event camera data. Output is a mask for each independently moving object, egomotion, dense depth, and a 3D translational velocity for each moving object. No speed in the abstract.

**RigidMask** (2021). https://arxiv.org/abs/2101.03694, https://github.com/gengshan-y/rigidmask. Abstract only.
Input is two frames. Output is masks for the background and each rigid moving object, each with a 3D rigid transform. Self-reported KITTI scene flow error 4.89 percent. No speed in the abstract.

**RAFT-3D** (2020). https://arxiv.org/abs/2012.00726, https://github.com/princeton-vl/RAFT-3D. Abstract only.
Input is stereo or RGB-D frame pairs. Output is dense SE(3) scene flow. Rigid-motion embeddings give a soft grouping of pixels into rigid objects. No speed in the abstract.

## B3. Dynamic 3D perception of 2024 to 2026

**MonST3R** (2024). https://arxiv.org/abs/2410.03825. Abstract only.
Input is a dynamic video. Output is a pointmap for each time step, video depth, and camera pose. No speed numbers.

**CUT3R** (2025). https://arxiv.org/abs/2501.12387. Abstract only.
Input is an image stream. Output is metric pointmaps online with a persistent state. No speed numbers and no code link in the abstract.

**St4RTrack** (2025). https://arxiv.org/abs/2504.13152. Abstract only.
Input is a pair of RGB frames. Output is two pointmaps in one world frame, chained into long-range 3D correspondences. No speed numbers. Code was "to be released" at the time of the abstract.

**SpatialTrackerV2** (2025). https://arxiv.org/abs/2507.12462, https://github.com/henry123-boy/SpaTrackerV2. Abstract only.
Input is monocular video. Output is 3D point tracks, with depth, camera ego-motion, and pixel-wise object motion. Self-reported 50x faster than dynamic 3D reconstruction methods; hardware not stated.

**TAPIP3D** (2025). https://arxiv.org/abs/2504.14717, https://github.com/zbw001/TAPIP3D. Abstract only.
Input is monocular RGB or RGB-D video. Output is long-term 3D point tracks in camera or world coordinates. No speed numbers.

**V-JEPA 2.1** (2026). https://arxiv.org/abs/2603.14482. Abstract only.
Self-supervised dense image and video features. Reported tasks include NYUv2 linear-probe depth RMSE 0.307 and real-robot grasping. The abstract reports no tracking or motion task and no speed. Paper licence CC BY-NC-ND 4.0; no code link on the abstract page.

**Track4World** (2026). https://arxiv.org/abs/2603.02573, https://github.com/TencentARC/Track4World. Abstract only.
Input is monocular video with a VGGT-style encoder. Output is dense 2D and 3D flow between any frame pair in world coordinates. No speed numbers.

**MoSE3** (2026). https://arxiv.org/abs/2610.03716. Abstract only.
Input is monocular RGB video. Output is a world-space SE(3) transform at every pixel, with rigidity embeddings. Labelled NeurIPS 2026 Spotlight. No speed numbers and no code link.

**MotionForesight** (2026). https://arxiv.org/abs/2607.16192. Abstract only.
Input is a short monocular video of a hand-object interaction. Output is future 3D trajectories of points on the object. No speed numbers.

**World scene graph from monocular video** (2026). https://arxiv.org/abs/2603.13185, https://github.com/rohithpeddi/WorldSGG. Abstract only.
It reconstructs world-frame scenes with a feed-forward model. A search snippet says that it uses the 3D velocity and acceleration of each object as an input feature, not as an output.

I found no 2026 model that outputs a 3D velocity for each object from RGB as its main output.

## B4. Datasets, benchmarks, and metrics

**nuScenes** (2019). https://arxiv.org/abs/1903.11027, https://github.com/nutonomy/nuscenes-devkit. Primary partial.
1000 scenes of 20 s, 6 cameras, 5 radars, 1 lidar, 3D boxes with velocity. AVE is the absolute velocity error in m/s for matched true positives (2 m center distance), ignored for barriers and cones. mAVE is the mean over classes. NDS weights mAP by 5 and each of five TP scores, max(1 - error, 0), by 1.

**Waymo Open Dataset** (2019). https://arxiv.org/abs/1912.04838. Abstract only.
1150 scenes of 20 s with camera and LiDAR, 2D and 3D boxes with consistent IDs. I did not read its velocity fields or metrics.

**KITTI Scene Flow 2015** (2015). https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php. Primary partial.
200 training and 200 test scenes. A pixel is correct when the end-point error is under 3 px or under 5 percent. D1, D2, and Fl are outlier percentages for the two disparities and the flow. SF counts a pixel as an outlier when any of the three fails. The current top entry (SF-all 3.31) runs in 0.17 s on a GPU.

**Kubric and MOVi** (2022). https://arxiv.org/abs/2203.03570, https://github.com/google-research/kubric/blob/main/challenges/movi/README.md. Primary partial.
A generator built on PyBullet and Blender. MOVi A to F: 24 frames at 12 fps, about 9.75k training videos at 256x256. Ground truth for each instance includes positions, quaternions, linear velocities, and angular velocities, and each frame has flow, depth, and segmentation. Velocity units are not stated.

**PointOdyssey** (2023). https://arxiv.org/abs/2307.15055. Abstract only.
104 synthetic videos of about 2,000 frames each with long point correspondences.

**Dynamic Replica** (2023). https://arxiv.org/abs/2305.02296. Abstract only.
A synthetic stereo video dataset from DynamicStereo. The abstract does not list its ground-truth types.

**TAP-Vid** (2022). https://arxiv.org/abs/2211.03726. Abstract only (metrics from a search snippet).
Real and synthetic videos with point tracks. Frames are resized to 256x256. δ_avg is the mean fraction of visible points within 1, 2, 4, 8, and 16 px. OA is the occlusion accuracy. AJ is the mean Jaccard over the same thresholds.

**EVIMO2** (2022). https://arxiv.org/abs/2205.03467. Abstract only.
173 sequences, 41 minutes, three event cameras and one colour camera. Ground truth is depth, segmentation, and Vicon camera and object poses. Velocity is not listed as a direct label.

**ROFT sequences** (2021). https://arxiv.org/pdf/2111.03821. Snippet only.
Rendered YCB sequences with 6D pose and 6D velocity ground truth at 30 fps, with trajectories from real hand-object motion.

**YCBInEOAT** (2021). https://arxiv.org/abs/2105.14391. Snippet only.
Real dual-arm robot manipulation with manual 6D pose labels for each frame. No velocity labels reported.

**DTTD** (2023). https://arxiv.org/abs/2302.05991. Snippet only.
Object poses from OptiTrack motion capture. Velocity is not stated as a label.

**RoPT** (2026). https://arxiv.org/abs/2610.28962. Snippet only.
Pose tracking benchmark with the robot tool-center-point pose as ground truth at maximum speeds of 10, 15, and 20 cm/s.

End-point error (EPE) is the Euclidean distance between the predicted and true flow vector, averaged over pixels.

## B5. Uncertainty for flow, tracking, and velocity

**SEA-RAFT mixture of Laplace** (2024). https://arxiv.org/html/2405.14793. Primary partial.
The training loss mixes two Laplace components with a weight α. The first scale is fixed so that it matches L1. The network predicts α and the second scale β2 at each iteration. The paper does not evaluate calibration and does not call α an uncertainty.

**ProbFlow** (2017). https://arxiv.org/abs/1708.06509. Snippet only.
Joint flow and uncertainty estimation. It evaluates uncertainty with sparsification plots, not a calibration metric.

**Ilg et al., flow uncertainty and multi-hypotheses** (2018). https://arxiv.org/abs/1802.07095. Snippet only.
It defines the sparsification error: the gap between the curve from removing pixels by predicted uncertainty and the oracle curve. AUSE is the area under it. AUSE measures ranking, not the magnitude of the variance.

**PDC-Net** (2021). https://arxiv.org/abs/2101.01710, https://github.com/PruneTruong/PDCNet. Abstract only.
Dense flow with a pixel-wise confidence map from a constrained mixture model. A snippet says that it reports AUSE on MegaDepth.

**U2Flow** (2026). https://arxiv.org/abs/2604.10056. Snippet only.
Unsupervised flow with a Laplace likelihood uncertainty. It reports AUSE and rank correlation on Sintel and KITTI.

**Point tracker confidence.** CoTracker3 and tapnet READMEs. Primary partial.
The CoTracker3 API returns tracks and visibility. The tapnet README describes tracks and visibility for TAPIR. Neither README describes a calibrated confidence. I did not check the papers for an uncertainty head.

**Depth confidence.** Metric3D v2 and UniDepthV2 READMEs. Primary partial.
Both return a confidence output with depth. I found no calibration metric for it in the pages read.

**Query2Uncertainty** (2026, CVPR 2026). https://arxiv.org/abs/2605.05328. Abstract only.
It recalibrates class confidence and box regression uncertainty from the object queries of DETR-style 3D detectors (camera and LiDAR), with a density estimator and post-hoc calibrators. It claims gains in and out of distribution. The abstract does not name the calibration metric.

**MOT-CUP** (2023). https://arxiv.org/abs/2303.14346. Abstract only.
Conformal prediction on collaborative detections, propagated into the Kalman prediction and association, on V2X-Sim. Self-reported 2 percent accuracy gain and 2.67x reduction in uncertainty. The abstract names no calibration metric.

**Taming Perception Jitter** (2026). https://arxiv.org/abs/2606.09350. Abstract only.
A LiDAR detector with aleatoric uncertainty and a two-sample z-test over short windows decides moving or static. It reports parity with velocity thresholding on nuScenes and fewer false dynamic predictions. The abstract gives no calibration metric and no speed.

**PAC multi-object detection and tracking** (2022). https://arxiv.org/abs/2204.07482. Snippet only.
Prediction sets for detections and frame-to-frame associations with a PAC coverage guarantee.

**Two-step conformal bounding boxes** (2024). https://arxiv.org/abs/2403.07263. Snippet only.
Box intervals with coverage guarantees, plus a conformal step over class labels.

**Adaptive conformal prediction for motion planning** (2023, PMLR 211). Snippet only.
Multistep prediction regions for dynamic agents from streaming data, used in a model predictive controller.

**CUQDS** (AAAI). https://arxiv.org/abs/2406.12100. Snippet only.
Trajectory prediction that updates the conformal quantile during inference to handle distribution shift.

**Kalman filter covariance as a baseline: CANMOT** (2026). https://arxiv.org/abs/2606.03590. Snippet only.
It measures ANEES for MOT. Sample covariance variants give ANEES of about 40 to 50, and tuned noise gives 20.4, against an expected value of 9.

**ModTrack** (2026). https://arxiv.org/abs/2603.15812. Snippet only.
It computes NEES on matched track pairs; E[NEES] = 2 for a 2D position covariance. It also checks the 1σ and 2σ empirical coverage.

## Baseline candidates

| Method | What it gives | Frames in one second and hardware (self-reported) | Public code | Confidence output |
|---|---|---|---|---|
| SAM 2.1 tiny | Masks with identity, prompted | 91.2, A100 | yes | not stated in sources read |
| EdgeTAM | Masks with identity, prompted | 150.9 A100 (compiled); 16 iPhone 15 Pro Max | yes | not stated in sources read |
| EfficientTAM | Masks with identity, prompted | about 10, iPhone 15 Pro Max | yes | not stated in sources read |
| YOLO26n-seg | Instance masks, boxes, classes, no identity | 2.1 ms per image, T4 TensorRT10 | yes | yes |
| RTMDet-Ins-tiny | Instance masks, boxes | 1.70 ms per image, RTX 3090 TRT FP16 | yes | not stated in sources read |
| CoTracker3 online | 2D point tracks, visibility | not stated | yes | visibility only |
| Online TAPIR | 2D point tracks, visibility | about 17 at 480x480, Quadro RTX 4000 | yes | visibility only |
| TAPNext | 2D point tracks, visibility | not stated | yes | not stated in sources read |
| SEA-RAFT (S) | Dense optical flow | 21 at 1080p, RTX 3090 | yes | MoL parameters, not evaluated |
| NeuFlow v2 | Dense optical flow | over 20 at 512x384, Jetson Orin Nano | yes | no |
| Metric3D v2 | Metric depth, normals | not stated | yes | yes |
| UniDepthV2 | Metric depth, points, intrinsics | not stated | yes | yes |
| FoundationPose | 6D pose for each object (RGB-D, model) | not stated | yes | not stated in sources read |
| ROFT | 6D pose and 6D velocity for each object (RGB-D) | "real-time", no number | yes | not stated in sources read |
| CenterTrack | 2D or 3D objects with offset to prior frame | 28 on nuScenes 3D, hardware not stated | yes | not stated in sources read |
| StreamPETR R50 | 3D boxes from six cameras | 31.7, RTX 3090 | yes | not stated in sources read |
| CenterPoint | 3D boxes with velocity (LiDAR) | 11, Titan RTX | yes | not stated in sources read |
| BEVDet4D | 3D boxes with velocity (cameras) | not stated | yes | not stated in sources read |
| RigidMask | Rigid motion masks with SE(3) for each object | not stated | yes | not stated in sources read |
| GMOS | Masks with moving or static state | not stated | no link found | not stated in sources read |
| SpatialTrackerV2 | 3D point tracks, depth, camera motion | 50x faster than dynamic reconstruction | yes | not stated in sources read |
| Track4World | Dense world-frame 3D flow | not stated | yes | not stated in sources read |
| MOT-CUP | Tracks with conformal uncertainty | not stated | project page | yes |

## Not covered

- Newer video segmentation models after EdgeTAM (for example SAM 3 and SAMURAI). I did not search for them.
- Speed on an RTX 5090. No source that I read reports it.
- The full text of every paper. Calibration metrics in Query2Uncertainty, MOT-CUP, and Taming Perception Jitter need the full papers.
- Whether TAPIR or CoTracker3 papers define an uncertainty head beyond visibility.
- Whether SAM 2 returns an object score; the README does not say.
- mAVE values for StreamPETR, BEVDet4D, and CenterPoint.
- Speed of MonST3R, CUT3R, St4RTrack, TAPIP3D, Track4World, MoSE3.
- Waymo velocity labels and metrics; nuScenes tracking metrics (AMOTA, AMOTP).
- The ground-truth contents of Dynamic Replica and the derivation of velocity in EVIMO2.
- Licences of RAFT, SEA-RAFT, mmdetection, StreamPETR, CenterTrack, ROFT, TAPIP3D, SpatialTrackerV2, and the KITTI data.
- Joint segmentation and scene flow methods beyond RigidMask and RAFT-3D, and the KITTI leaderboard entries (SEA-Flow3D, UniSceneFlow) beyond their rank.
