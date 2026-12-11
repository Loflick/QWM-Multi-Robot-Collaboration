# B4b. Data sets, benchmarks, and metrics, second half: tracking and robot data

Reader: one agent. Date: 2026-12-11. Entries: `part_B_perception.md` lines 140 to 159.

| Entry | Read | Our entry | Threat to a claim part |
|---|---|---|---|
| TAP-Vid (2022) | FULL | CONFIRMED | none |
| EVIMO2 (2022) | FULL | CONFIRMED | none |
| ROFT sequences, Fast-YCB (2021) | PARTIAL (data set and metrics only, by assignment) | CONFIRMED | low, (a), for the ROFT method; the method group owns that verdict |
| YCBInEOAT (2021 version; data set from 2020) | FULL | CONFIRMED, with a note on the paper version | none |
| DTTD (2023) | FULL | CORRECTED | none |
| RoPT (2026) | FULL | CORRECTED | low, (a) and (b) |

## Summary of the velocity checks

| Data set | Real or synthetic | Velocity label of an object | Pose rate | Pose error that the authors report | Camera moves? | Relative velocity to a moving camera |
|---|---|---|---|---|---|---|
| TAP-Vid | both | no; 2D point tracks in pixels | 25 fps (Kinetics) | human tracks: 1.46 px mean gap between two raters at 256x256 | yes, in many Kinetics clips | only 2D image motion in pixels; no depth, no metric scale |
| EVIMO2 | real | no; the docs say an old `vel` key "should be ignored" | Vicon 200 Hz; masks and depth 60 Hz (event) and 30 Hz (colour) | "millimeter accurate object poses" (abstract); no rotation error | yes | yes, by a finite difference of the object-to-camera pose |
| Fast-YCB | synthetic | yes, `gt/velocities.txt`, "exact" | 30 fps | exact (rendered) | not stated in the source | yes, directly (labels are relative to the camera) |
| YCBInEOAT | real | no | 20 to 30 Hz | not found in the source | no, the camera is static | only for a static camera |
| DTTD | real | no | camera 30 fps; OptiTrack 60 Hz | OptiTrack calibration: mean 3D reprojection error 0.8 mm | yes, on a cart | yes, but objects are static, so the relative velocity is only camera ego-motion |
| RoPT benchmark | real | no | camera 25 fps; robot pose rate not stated | not stated | not stated for the benchmark ("third-view") | only after a hand-eye calibration that the paper does not describe; the data is not released |

Result of check 2: the earlier pass holds for these six entries. No real data set here gives a direct
velocity label for an object. Only the synthetic Fast-YCB gives one. EVIMO2 is the best real source for a
computed velocity: object poses relative to the camera at 200 Hz, a moving camera, and independently
moving objects.

Our own estimate, not a fact of a source: a finite-difference velocity has a noise of about
sqrt(2) times the pose error divided by the time step. A 1 mm pose error at 30 Hz gives about 4.2 cm/s.
YCBInEOAT moves a mean 2.1 mm per frame (RoPT, Table 1), that is about 4 to 6 cm/s at 20 to 30 Hz. So
per-frame manual labels cannot give a usable velocity without smoothing. At 200 Hz, a 1 mm error gives
about 28 cm/s for one step, so EVIMO2 also needs a window of several Vicon samples.

### TAP-Vid (2022)

- Source read: https://arxiv.org/pdf/2211.03726 (v2, NeurIPS 2022 Datasets and Benchmarks). All main text
  (Sections 1 to 8), Appendix B (website), D (simulated data), F.1 (annotation validation), H (query
  sampling). I skipped the TAP-Net details of G and I and the category list of Table 9. Also the
  repository README files `tapnet/README.md` and `tapnet/tapvid/README.md`. The text has 17,021 words.
- What it does: it defines the task "Tracking Any Point" (TAP). The input is a video and query points
  (x, y, t). The output is a 2D track in pixels and a binary occlusion flag on each frame. The benchmark
  has four parts: TAP-Vid-Kinetics (1,189 real YouTube clips), TAP-Vid-DAVIS (30 real videos),
  TAP-Vid-Kubric (synthetic MOVi-E, 38,325 train and 799 validation videos), and TAP-Vid-RGB-Stacking (50
  simulated robot videos). Humans annotate the real videos with an optical-flow track assist (RAFT plus a
  shortest-path fit). The baseline TAP-Net trains on Kubric only.
- Data set facts:
  - Sensors: none of their own. Real data comes from Kinetics-700 (720p or more) and DAVIS 2017 (1080p).
    Synthetic data comes from Kubric and a simulated stacking set-up (front-left camera).
  - Size: 31,951 real points on 1,219 real videos (Sec. 1). Table 2: Kinetics 26.3 points and 250 frames
    per video; DAVIS 21.7 points and 34 to 104 frames; RGB-Stacking 30 points and 250 frames; Kubric 24
    frames. The README now lists 1000 Kinetics videos (YouTube removals, see footnote 1 of the paper).
  - Frame rate: Kinetics clips "resample at 25 fps". DAVIS and RGB-Stacking: not found in the source.
    Kubric MOVi-E is 12 fps (App. F.1).
  - Velocity label: no. The labels are 2D positions in pixels and an occlusion flag. A pixel velocity
    follows from two frames. No depth, no camera pose, no metric unit.
  - Metrics (Sec. 4.3), all at 256x256: OA is the per-frame accuracy of the occlusion flag. < δ^x is the
    fraction of visible points within δ pixels; < δ^x_avg averages δ = 1, 2, 4, 8, 16. Jaccard at δ is
    TP / (TP + FP + FN). An FP is a point predicted visible where the truth is occluded or farther than δ.
    An FN is a visible truth point that is predicted occluded or farther than δ. AJ averages Jaccard over
    the same five thresholds. Two query modes: "First" and "Strided" (every 5 frames; App. H).
  - Licence: annotations under CC BY 4.0 (Sec. 3). The README adds: RGB-Stacking videos are CC BY; DAVIS
    videos are under Creative Commons licences of their creators; Kinetics videos are "subject to their own
    individual licenses". Code and checkpoints are Apache 2.0.
  - Access: zip files on `storage.googleapis.com/dm-tapnet/` (DAVIS, RGB-Stacking, Kinetics labels as
    CSV). The user downloads the Kinetics700-2020 validation clips separately.
- Results that matter to us: Table 3, TAP-Net AJ: Kinetics 46.6, Kubric 65.4, DAVIS 38.4, RGB-Stacking
  59.9. Annotation quality: on Kubric, 99% of human points are within 8 px, 96% within 4 px, 87% within
  2 px (Sec. 5.2). Inter-rater mean gap is 1.46 px at 256x256. Speed and hardware of TAP-Net: not found in
  the main text.
- Confidence: TAP-Net gives an occlusion logit. The paper does not test calibration of any output.
- Code, weights, licence: https://github.com/deepmind/tapnet, Apache 2.0.
- Check of our entry:
  - "Real and synthetic videos with point tracks": CONFIRMED.
  - "Frames are resized to 256x256": CONFIRMED (Table 2, eval resolution).
  - "δ_avg is the mean fraction of visible points within 1, 2, 4, 8, and 16 px": CONFIRMED (Sec. 4.3).
  - "OA is the occlusion accuracy": CONFIRMED.
  - "AJ is the mean Jaccard over the same thresholds": CONFIRMED.
  - Read status "Abstract only": now FULL.
- Relation to the claim: (a) no, it tracks 2D points, not object velocity. (b) no, it has no calibrated
  confidence. (c) no, it has no team and no planner.
- Use for the design: a metric. AJ and OA are a model for a joint "position plus visibility" score. A 2D
  check of image motion is possible on DAVIS or Kinetics. It cannot test metric velocity.
- Quotes:
  - "our metric simply assumes images are resized to 256x256 and measures in pixels." (Sec. 4.3)
  - "Our annotations are released under a Creative Commons Attribution 4.0 License." (Sec. 3)

### EVIMO2 (2022)

- Source read: https://arxiv.org/pdf/2205.03467 (technical report, 3,211 words, all of it). Also the
  pages https://better-flow.github.io/evimo/index.html, `download_evimo_2.html`, and
  `docs/ground-truth-format.html`.
- What it does: a real event-camera data set for motion segmentation, optical flow, structure from
  motion, and visual-inertial odometry. Indoor tabletop scenes with over 20 objects (toy blocks, remote
  control cars, small drones). Vicon tracks the camera rig and each object. 3D scans of the objects plus
  the Vicon poses give per-pixel depth and masks.
- Data set facts:
  - Sensors: two Prophesee Gen3 event cameras (640x480, stereo, baseline about 22 cm), one Samsung DVS
    Gen3 (640x480), one Flea3 colour camera (2080x1552, 30 Hz), two MPU9250 IMUs at 1 kHz, and Vicon.
  - Size: 173 sequences, 41 minutes (Table 1: 81 train and 92 test sequences). IMO 3.75 min, SfM 22.55
    min, Sanity 14.85 min. Download: about 350 GB of bandwidth; 525 GB (npz) or 842 GB (txt) on disk.
  - Rate: Vicon poses at 200 Hz. Depth and masks at 60 Hz for event cameras and 30 Hz for the colour
    camera; the tools regenerate masks up to 200 Hz. Ground truth has gaps when markers are occluded,
    so "the ground truth data is not evenly spaced in time" (Sec. 2.2).
  - Velocity label: no. The format page gives `frames` (poses per ground-truth frame) and
    `full_trajectory` (one entry per Vicon sample, 200 Hz) with a quaternion and a translation per object
    and for `cam`. It states: "The 'vel' key is available in older versions of the dataset, it should be
    ignored." The paper computes ground-truth flow by "finite-differencing object positions within a time
    interval of 10 milliseconds" (Sec. 2.5).
  - Frames: "Object poses represent transforms from the object frame to the camera frame. Camera poses
    represent transforms from the camera frame to the world frame." Translation unit: not stated on the
    page; the example values look like metres.
  - Pose error: "millimeter accurate object poses" (abstract). No rotation error and no number for the
    pose noise.
  - Metric for motion: none defined in the report.
  - Licence: CC BY-SA 4.0 (download page). Commercial use and adaptation are allowed.
  - Access: tar.gz files on `obj.umiacs.umd.edu/evimo2v2npz/` and a download script in
    https://github.com/better-flow/evimo. Use EVIMO2v2 (synchronized timestamps, less jitter).
- Results that matter to us: no method results.
- Confidence: not applicable.
- Code, weights, licence: tools in https://github.com/better-flow/evimo; data CC BY-SA 4.0.
- Check of our entry:
  - "173 sequences, 41 minutes": CONFIRMED.
  - "three event cameras and one colour camera": CONFIRMED (plus two IMUs).
  - "Ground truth is depth, segmentation, and Vicon camera and object poses": CONFIRMED.
  - "Velocity is not listed as a direct label": CONFIRMED; the docs say to ignore the old `vel` key.
- Relation to the claim: (a) no. (b) no. (c) no. It is a data set.
- Use for the design: the best real test set in this group for velocity relative to a moving camera.
  Object poses relative to the camera at 200 Hz, a moving camera, and independently moving objects. A
  velocity label needs a finite difference over a window, with care at the time gaps.
- Quotes:
  - "millimeter accurate object poses from a Vicon motion capture system." (Abstract)
  - "users must take care to respect that the ground truth data is not evenly spaced in time." (Sec. 2.2)
  - "The 'vel' key is available in older versions of the dataset, it should be ignored." (format page)

### ROFT sequences, Fast-YCB (2021)

- Source read: https://arxiv.org/pdf/2111.03821 (RA-L author version, 7,640 words). By assignment I read
  only the data set and metric parts: Sec. III-B.1 (definition of the velocity state), IV-A (evaluation
  data sets), V intro, V-A.1 and V-A.2 (metrics and Tables I, II). Also the Fast-YCB README, the IIT
  Dataverse record (DOI 10.48557/G2QJDM), and `evaluation/metrics.py` and `evaluation/data_loader.py` of
  https://github.com/hsp-iit/roft (read as text).
- What it does (data set only): Fast-YCB has six photorealistic synthetic sequences. Each has fast motion
  of one YCB object on a tabletop. The object trajectories come from real hand-object manipulation,
  captured with a marker board on the object. The paper also uses 18 HO-3D sequences (real, 30 fps,
  640x480 RGB-D, pose labels, no velocity labels).
- Data set facts:
  - Sensors: rendered RGB-D, 1280x720, 30 fps, "bright static light conditions". Extra unlabelled real
    sequences come from an Intel RealSense D415.
  - Size: 6 labelled sequences (003 cracker box, 004 sugar box, 005 tomato soup can, 006 mustard bottle,
    009 gelatin box, 010 potted meat can). The Dataverse record has 41 files, about 40.2 GB. Frame count
    per sequence: not found in the source.
  - Velocity label: yes, `gt/velocities.txt`, described as "exact ground-truth 6D object poses and
    velocities". How the authors compute it: not found in the source. Layout from the evaluation code:
    columns 0 to 2 linear velocity, columns 3 to 5 angular velocity. Units from the code: the code
    multiplies the linear part by 100 to give cm/s, and the angular part by 180/π to give deg/s, so the
    file holds m/s and rad/s.
  - Frame of the velocity: the README does not state it. The paper defines the tracked velocity as
    V = (v_O, ω), where v_O "is the velocity of a point which coincides with the origin of the camera
    instantaneously and moves as it was rigidly attached to the object". The code compares the ground
    truth with this estimate directly, so the ground truth likely uses the same camera-frame twist. This
    is an inference, not a statement of the source.
  - Pose format: [x, y, z, axis, angle]; "the transformation from the camera frame to the object frame"
    (README).
  - Motion range: "the objects motion reaches velocities up to 63 cm/s and 266 deg/s" (Sec. V-A.2).
  - Metrics: ADD-AUC (from PoseCNN). RMSE e_t in cm: per-frame 3D position error, then the RMSE over
    frames. RMSE e_a in deg: per-frame geodesic angle between true and estimated rotation. RMSE e_v
    (cm/s) and e_ω (deg/s): per-frame Euclidean norm of the difference of the linear (or angular)
    velocity vectors, then the root of the mean square over all frames (metrics.py).
  - Licence: CC BY-SA 4.0 (Dataverse terms).
  - Access: IIT Dataverse, DOI 10.48557/G2QJDM; script `tools/download/download_dataset.sh`.
- Results that matter to us: Table II, ROFT velocity RMSE over all objects: 11.409 cm/s and 32.119 deg/s.
  Without the flow-aided mask synchronization: 20.931 cm/s and 70.164 deg/s. Table IV: full pipeline
  ADD-AUC 76.59% and angular RMSE 12.675 deg. Segmentation and pose networks run at 5 fps; flow and the
  filter run at 30 fps.
- Confidence: the method uses Kalman filters. The parts I read do not evaluate a covariance or a
  calibration. The method group owns this verdict.
- Code, weights, licence: https://github.com/hsp-iit/roft; data CC BY-SA 4.0; code licence not read.
- Check of our entry:
  - "Rendered YCB sequences with 6D pose and 6D velocity ground truth at 30 fps": CONFIRMED (Sec. IV-A).
  - "with trajectories from real hand-object motion": CONFIRMED.
- Relation to the claim: (a) partly for the method, which estimates a 6D object velocity from optical
  flow and a Kalman filter; it is not a "System One" decision model. (b) not in the parts I read.
  (c) no.
- Use for the design: a metric (RMSE of linear and angular velocity, with its exact code definition) and
  the only data set here with a direct velocity label. It is synthetic and has six sequences, so it is a
  check, not a training set.
- Quotes:
  - "provided with 30 frames per second (fps) 1280x720 RGB-D frames and exact groundtruth 6D object poses
    and velocities." (Sec. IV-A)
  - "object trajectories ... were captured from real-world hand-object manipulation using a marker board
    attached to the manipulated object." (Sec. IV-A)
  - "This dataset offers ground-truth 6D object pose labels for benchmarking while it lacks annotations of
    the 6D object velocity." (Sec. IV-A, on HO-3D)

### YCBInEOAT (2021 paper version; data set from IROS 2020)

- Source read: https://arxiv.org/pdf/2105.14391 (v2). This is the CVPR 2021 workshop version of
  se(3)-TrackNet; footnote 1 says the work first appeared at IROS 2020 (arXiv 2007.13866, not read). I
  read all main text (4,466 words). Also the README and LICENSE of
  https://github.com/wenbowen123/iros20-6d-pose-tracking.
- What it does: se(3)-TrackNet tracks the 6D pose of a known object from RGB-D. It renders the object at
  the previous pose, compares it with the current frame, and regresses the relative pose in se(3). It
  trains only on synthetic data (PPDR). The paper adds the YCBInEOAT data set for robot manipulation.
- Data set facts:
  - Sensors: one Azure Kinect, "mounted statically on the robot", RGB-D at "20 to 30 Hz". Robot: dual-arm
    Yaskawa Motoman SDA10f with a vacuum gripper, a Robotiq 2F-85, and a Yale T42 Hand.
  - Size: 5 YCB objects (Table 1). The README adds "9 videos for evaluation, 7449 RGBD in total" and 22 GB.
  - Tasks: single-arm pick-and-place, within-hand manipulation, and pick, handoff, and place.
  - Velocity label: no. "Ground-truth 6D object poses in camera's frame have been accurately annotated
    manually for each frame". The README adds "Forward-kinematics recorded" and "Camera extrinsic
    parameters calibrated".
  - Pose error of the labels: not found in the source.
  - Metric: AUC of ADD and ADD-S, as in YCB-Video. ADD = mean over model points of
    ||(Rx + T) - (R̂x + T̂)||. ADD-S uses the nearest model point.
  - Licence: the repository LICENSE is a BSD-style text, "Copyright (c) Rutgers University, 2020 All
    rights reserved", with redistribution conditions. A separate data licence: not stated.
  - Access: `archive.cs.rutgers.edu/archive/a/2020/pracsys/Bowen/iros2020/YCBInEOAT/` (22 GB).
- Results that matter to us: Table 1, se(3)-TrackNet on YCBInEOAT: ADD 92.66, ADD-S 95.53 (all objects).
  It runs at 90.9 Hz on an Intel Xeon E5-1660 v3 with an NVIDIA Tesla K40c.
- Confidence: none.
- Code, weights, licence: code and weights in the repository above; licence as stated.
- Check of our entry:
  - "Real dual-arm robot manipulation": CONFIRMED.
  - "manual 6D pose labels for each frame": CONFIRMED.
  - "No velocity labels reported": CONFIRMED.
  - Year "2021": the arXiv ID is the 2021 workshop version; the data set first appeared at IROS 2020.
- Relation to the claim: (a) no. (b) no. (c) no.
- Use for the design: a pose-tracking benchmark with a static camera and slow motion. A computed velocity
  is weak (see the summary). The recorded forward kinematics could give a second velocity reference while
  the object is in the gripper; the paper does not evaluate this.
- Quotes:
  - "Ground-truth 6D object poses in camera's frame have been accurately annotated manually for each frame
    of the video." (Sec. 4.1)
  - "RGB-D images are captured by an Azure Kinect sensor mounted statically on the robot with a frequency
    of 20 to 30 Hz." (Sec. 4.1)

### DTTD (2023)

- Source read: https://arxiv.org/pdf/2302.05991 (v2, CVPR 2023 workshop), all text (6,436 words). Also the
  README of https://github.com/augcog/DTTDv1.
- What it does: a real RGB-D data set for 6-DoF object pose estimation at room scale (about 0.7 to 1.5 m)
  for augmented reality. It has 10 objects and 103 scenes under four lighting and occlusion conditions.
  Baselines: DenseFusion, DenseFusion with abc loss, FFB6D.
- Data set facts:
  - Sensors: Microsoft Azure Kinect, aligned RGB and depth at 1280x720 and 30 fps. OptiTrack with 10
    Prime 17W cameras, output at 60 Hz.
  - Size: 103 scenes, 55,691 frames, 136,226 annotations (Table 1). Split: 8,726 train keyframes from 92
    videos and 1,111 test keyframes from 11 videos, plus 20,000 synthetic images.
  - Scene design: "A scene in DTTD consists of a static assortment of objects placed on a flat surface."
    The camera is on a cart and moves in half circles around the objects.
  - What OptiTrack tracks: the camera, not the objects. Markers sit on the camera body. An ARUCO marker
    gives the camera-to-OptiTrack extrinsic. Annotators fit the object poses in the first frame (ICP plus
    manual work). The camera poses carry the object poses to every frame. A global ICP step and a manual
    2D review refine the result.
  - Synchronization: linear interpolation of OptiTrack poses, and a Kalman filter "with a constant
    velocity model" to smooth jitter.
  - Velocity label: no. Object velocity in the world is zero by design.
  - Pose error: OptiTrack calibration reports "a mean 3D reprojection error of 0.8mm". The error of the
    final object labels: not found in the source.
  - Metric: AUC of ADD and ADD-S, with the threshold normalized to [0, 1].
  - Licence: not stated in the paper; the repository has no LICENSE file (HTTP 404).
  - Access: a Google Drive folder linked from the README (DTTDv1 and the iPhone set DTTDv2).
- Results that matter to us: Table 2, DenseFusion averages ADD-S AUC 84.21 and ADD AUC 51.45; FFB6D
  37.45 and 14.33. Hardware: one GTX 1080 Ti for training and evaluation.
- Confidence: none evaluated.
- Code, weights, licence: code at https://github.com/augcog/DTTDv1; licence not stated.
- Check of our entry:
  - "Object poses from OptiTrack motion capture": WRONG in part. OptiTrack tracks the camera. Object
    poses come from a manual and ICP annotation, carried to each frame by the OptiTrack camera poses.
    The objects do not move (Sec. 3.1, 4.1, 4.4).
  - "Velocity is not stated as a label": CONFIRMED.
- Relation to the claim: (a) no. (b) no. (c) no.
- Use for the design: only a test of ego-motion. The relative velocity of an object is the camera motion
  seen from the object. It has no independent object motion, so it cannot test the main case.
- Quotes:
  - "A scene in DTTD consists of a static assortment of objects placed on a flat surface." (Sec. 3.1)
  - "OptiTrack tracks the camera movement by OptiTrack markers glued onto the camera body." (Fig. 4)

### RoPT (2026)

- Source read: https://arxiv.org/pdf/2610.28962 (v1, 20 Oct 2026, New York University and General
  Motors). All text and Appendices A, B, C (6,973 words). No project page or data link is in the paper.
- What it does: RoPT is a 6-DoF object pose tracker for RGB-D video with a known CAD model, not mainly a
  benchmark. It builds on FoundationPose (render and compare). It adds EdgeTAM mask tracking for a
  translation guess, a GTSAM factor graph with a constant-velocity prior, four pose hypotheses (H0 to
  H3), a spherical-harmonics lighting fit, and a failure-triggered re-localization with MASt3R and PnP.
  It uses pretrained weights only, with no fine-tuning.
- What it measures: only 6-DoF pose accuracy, as the AUC of ADD and ADD-S. It does not report a velocity
  error, a tracking-loss rate, or a calibration of any score. "Survivability" is shown only through ADD
  and ADD-S at higher speeds. The failure awareness is shown only in qualitative figures (Fig. 10).
- Speed tests:
  - YCBInEOAT with frame dropping by 2x, 4x, 8x, 16x. Table 1 gives the mean motion per frame: 2.1 mm and
    1.4 deg (original), 3.6 mm and 1.8 deg (2x), 6.6 mm and 2.4 deg (4x), 12.4 mm and 3.5 deg (8x), 23.2
    mm and 5.8 deg (16x).
  - YCB-Video (App. B, Table 4).
  - A new real benchmark (App. C.1, Table 5).
- New benchmark facts (App. C.1):
  - Set-up: a FANUC CRX robot holds the object and runs "random trajectories with variable speeds and
    directions", with the maximum velocity capped at 10, 15, and 20 cm/s. An Astra 2 RGB-D camera in "the
    third-view" records at a fixed 25 fps.
  - Ground truth: "the calibrated Tool Center Point location of the robotic arm as the 6-DoF pose ground
    truth".
  - Not stated: the number of sequences, frames, or objects; the robot pose rate; the hand-eye
    calibration method and error; the offset of the object in the gripper; the time synchronization; a
    licence; a release. The main text (Sec. 4.3) uses a wrist-mounted Astra 2 for the grasp demo, and the
    appendix uses a third-view camera for the benchmark. These are two different set-ups.
  - Velocity label: no. A velocity is computable from the robot TCP poses, but the data is not released.
- Results that matter to us:
  - Table 5, average over the three speeds, ADD and ADD-S: RoPT 60.13 and 85.66; FoundationPose 53.98 and
    75.51; FoundationPose++ 55.88 and 79.14; RGBTrack 8.89 and 23.44.
  - Table 1 at 16x (23.2 mm and 5.8 deg per frame), all objects: RoPT ADD 90.85 and ADD-S 94.55;
    FoundationPose 38.87 and 42.00.
  - Runtime (Table 2): RoPT 53.7 ms (18.6 fps); FoundationPose 23.3 ms (42.9 fps). Hardware: NVIDIA 6000
    Ada (App. A).
- Confidence: the paper claims "failure-awareness" and "dynamically quantifying uncertainty", but the
  mechanism is a threshold. Recovery starts when the FoundationPose score exceeds τs = 140 (normal value
  about 100), and the pose jump stays within 50 mm and 15 deg (App. A). The paper does not test a
  calibration.
- Internal velocity: the factor graph keeps a velocity ν_t in se(3), smoothed by an EMA. It predicts
  P_t = P_{t-1} exp(ν_{t-1} Δt). The paper does not output or evaluate this velocity.
- Code, weights, licence: code "will be released to the robotic community" (App. A). No licence stated.
- Check of our entry:
  - "Pose tracking benchmark": WRONG in part. RoPT is a tracking method. The benchmark is a secondary
    contribution in App. C.1.
  - "the robot tool-center-point pose as ground truth": CONFIRMED.
  - "maximum speeds of 10, 15, and 20 cm/s": CONFIRMED (caps on the maximum velocity).
- Relation to the claim:
  - (a) partly: it estimates an object velocity inside a factor graph to predict the pose forward, but
    it does not output the velocity, and the method is not a "System One" model.
  - (b) partly: it has a binary failure flag from a score threshold, not a calibrated confidence on
    velocity.
  - (c) no: it uses one robot and has no team messages.
- Use for the design:
  - The frame-drop protocol is a cheap stress test for speed on existing data.
  - FoundationPose and RoPT are baselines for pose tracking under fast motion.
  - The benchmark is not usable until the authors release it.
- Quotes:
  - "We leveraged the calibrated Tool Center Point location of the robotic arm as the 6-DoF pose ground
    truth" (App. C.1)
  - "capping the maximum velocity at 10 cm/s, 15 cm/s, and 20 cm/s. The camera recording frame rate is
    fixed at 25 fps." (App. C.1)
  - "We emperically used it as a trigger condition." (App. A, on τs = 140)

## Nearer works that the sources cite

- RoboTAP (Vecerik et al., ICRA 2024; RoPT ref. [5], and the tapnet README): real robot manipulation
  videos with manual point tracks (265 videos). It is the real-robot form of TAP-Vid, but it still has no
  velocity label.
- "Catch It!" (Zhang et al., ICRA 2025; RoPT ref. [10]): a mobile robot catches flying objects. It needs
  an object velocity estimate in real time, so it is near to part (a).
- Rueckauer and Delbruck, "Evaluation of event-based algorithms for optical flow with ground-truth from
  inertial measurement sensor" (Frontiers in Neuroscience 2016; EVIMO2 ref. [32]): it uses IMU data as
  ground truth for motion. That is a direct rate label, but only for ego-motion.
- HO-3D (ROFT ref. [10]): real hand-held YCB objects with 6D pose labels at 30 fps and no velocity labels.
  It is a real source for computed object velocity relative to a camera.
- EV-IMO (Mitrokhin et al., IROS 2019; EVIMO2 ref. [24]): the predecessor of EVIMO2, with the same Vicon
  method.

## Open questions for the authors

These are questions for the design. I do not decide them.

1. Ground truth for a real test. Does the design accept a velocity that we compute by a finite
   difference of motion-capture poses (EVIMO2, 200 Hz) as ground truth? If yes, what window and what
   smoothing, and how do we treat the time gaps?
2. Frame of the velocity label. The design must choose one convention:
   - the camera-frame twist of ROFT (the velocity of the point at the camera origin);
   - the velocity of the object centre in the camera frame;
   - a body-frame twist.
   The choice changes what the model learns and what a teammate can move forward in time.
3. Does the design need independent object motion and camera motion together? Only EVIMO2 has both here.
   DTTD has only camera motion. YCBInEOAT has only object motion.
4. Is a synthetic velocity label (Fast-YCB, Kubric MOVi) enough for calibration tests, with real data
   only for a computed-velocity check?
5. For the RoPT authors: will they release the benchmark? What is the robot pose rate, the hand-eye
   calibration error, and the time synchronization method? Does the controller log TCP velocity?
6. For the Fast-YCB authors: how do they compute `gt/velocities.txt`, and in which frame?
7. For the YCBInEOAT authors: what is the error of the manual pose labels?
