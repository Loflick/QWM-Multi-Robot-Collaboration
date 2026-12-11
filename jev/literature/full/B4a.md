# B4a. Data sets, benchmarks, and metrics (first half)

Reader: group B4a. Read on 2026-12-11. Entries: `part_B_perception.md` lines 120 to 139.

| Entry | Read | Our entry | Threat to a claim part |
|---|---|---|---|
| nuScenes | FULL | CONFIRMED (add: velocity label is a finite difference, global frame) | none |
| Waymo Open Dataset | FULL | CONFIRMED (add: velocity fields exist outside the paper) | none |
| KITTI Scene Flow 2015 | FULL | CONFIRMED | none |
| Kubric and MOVi | FULL | CORRECTED (MOVi-F at 512x512; MOVi-E camera moves; unit found only by inference) | none |
| PointOdyssey | FULL | CORRECTED (104 videos in the paper, 159 videos in data v1.2) | none |
| Dynamic Replica | FULL | CORRECTED (ground-truth types are now known) | none |

No entry in this group gives a confidence on a velocity, a "System One" model, or a robot team. Each entry is a data source or a metric for the design.

---

### nuScenes (2019)

- Source read: https://arxiv.org/abs/1903.11027 (PDF v5 text, 12,007 words): sections 1 to 5 and appendix A in full, appendix B and C by their tables. Also the devkit: `python-sdk/nuscenes/nuscenes.py` (function `box_velocity`), `python-sdk/nuscenes/eval/detection/README.md`, `README.md`, `LICENSE.txt` at https://github.com/nutonomy/nuscenes-devkit. The terms page https://www.nuscenes.org/terms-of-use needs JavaScript; I could not read it.
- What it does: a driving data set from Boston and Singapore with 1000 scenes of 20 s. It gives sensor data, human 3D boxes of 23 classes at 2 Hz keyframes, attributes, maps, and CAN bus data. It defines the detection task (10 classes, boxes, attributes, velocity) and the tracking task, with the metrics NDS, mAP, the TP errors, and sAMOTA.
- Sensors (Table 2): 6 RGB cameras at 12 Hz, 1600x900; 1 spinning 32-beam lidar at 20 Hz, range at most 70 m; 5 radars at 13 Hz, range at most 250 m, "±0.1km/h vel. accuracy"; GPS and IMU at 1000 Hz. Size: 15 h selected, 1000 scenes, 40k keyframes, 1.4M images. Annotation rate: 2 Hz. Sweeps between keyframes are released.
- Velocity label: no velocity is stored in the annotation. The devkit computes it. `box_velocity` takes the centred difference of the box translations of the previous and next annotation divided by the time difference. At a scene end it uses the one-sided difference. It returns NaN if the time gap exceeds 1.5 s (3 s for the centred case). Unit m/s. Frame: global, because `translation` is in the global frame. The detection submission gives "velocity in m/s in the global frame: vx, vy".
- Metric: AVE is the L2 norm of the 2D velocity difference in m/s for each true positive matched at 2 m centre distance on the ground plane. It is the mean over recall levels above 10 %. AVE is not computed for barriers and cones. mAVE is the mean over classes. NDS = 1/10 [5 mAP + Σ over 5 mTP of (1 − min(1, mTP))]. Class detection ranges: 30 m to 50 m. The input window is about 0.5 s.
- Results that matter to us: Table 4 (test): camera-only MonoDIS mAVE 1.55 m/s, OFT 1.73, SSD+3D 1.31; lidar PointPillars 0.32, Megvii 0.25. Table 3: PointPillars mAVE 1.21 m/s with 1 sweep, 0.30 with 10 sweeps. Mean speed of moving cars, pedestrians, bicycles: 6.6, 1.3, 4 m/s (appendix A).
- Confidence: the detection score ranks boxes for AP. No uncertainty on velocity and no calibration test.
- Code, weights, licence: data CC BY-NC-SA 4.0 (section 1.1). Devkit Apache 2.0. Download from https://www.nuscenes.org/download after an account and acceptance of the Terms of Use (devkit README).
- Velocity relative to a moving camera: yes, it can be computed. It needs the ego pose of each sample (ego_pose table) for the ego velocity, and the sensor extrinsics (calibrated_sensor) to rotate into the camera frame. The label rate is 2 Hz, so the label velocity is a 1 s centred difference of human boxes.
- Check of our entry:
  - "1000 scenes of 20 s, 6 cameras, 5 radars, 1 lidar, 3D boxes with velocity": CONFIRMED. Note: the velocity comes from box differences in the devkit, not from a stored label.
  - "AVE ... m/s for matched true positives (2 m center distance), ignored for barriers and cones": CONFIRMED (section 3.1).
  - "mAVE is the mean over classes": CONFIRMED (Eq. 2).
  - "NDS weights mAP by 5 and each of five TP scores, max(1 - error, 0), by 1": CONFIRMED; the paper writes 1 − min(1, mTP), which is the same.
- Relation to the claim: (a) no, it is a data set. (b) no, no uncertainty label or metric. (c) no.
- Use for the design: a metric (AVE in m/s, 2 m matching) and a real camera data set with velocity in a world frame.
- Quotes:
  - "Average Velocity Error (AVE) is the absolute velocity error as the L2 norm of the velocity differences in 2D (m/s)." (section 3.1)
  - "If possible, we compute the centered difference between the previous and next frame." (devkit, `box_velocity`)
  - "The nuScenes data is published under CC BY-NC-SA 4.0 license" (section 1.1)

### Waymo Open Dataset (2019)

- Source read: https://arxiv.org/abs/1912.04838 (PDF text, 6,538 words): sections 1 to 6 in full. Also `src/waymo_open_dataset/label.proto` and `README.md` of https://github.com/waymo-research/waymo-open-dataset, and the terms at https://waymo.com/open/terms/ (grant, sharing, and restriction clauses).
- What it does: a driving data set from San Francisco, Mountain View, and Phoenix. It gives 5 lidars and 5 cameras, human 3D lidar boxes (7-DOF) and 2D camera boxes with consistent track IDs, and benchmarks for 2D and 3D detection and tracking.
- Sensors and size: 5 cameras at 1920x1280 (front, front-left, front-right) and 1920x1040 (side), rolling shutter (Table 3). Lidar range 75 m (top) and 20 m (others), 2 returns (Table 2). Data at 10 Hz (section 4.2). 1150 scenes of 20 s: 798 train, 202 validation, 150 test (section 4). About 12M 3D labels and 12M 2D labels (section 3.5).
- Velocity label: the paper does not name one. The current `label.proto` has `Label.Metadata` with `speed_x`, `speed_y`, `speed_z`, `accel_x`, `accel_y`, `accel_z`. The proto gives no unit, no frame, and no method. Boxes are "in vehicle frame". The `camera_synced_box` comment moves the box by `c + v * (t_capture - t_frame)`, so the velocity is a per-object field. Unit, frame, and method: not found in the source.
- Metric: AP and APH (AP weighted by heading accuracy) with IoU 0.7 (vehicle) and 0.5 (pedestrian); MOTA and MOTP for tracking. No velocity metric in the paper.
- Results that matter to us: the 3D tracking baseline is a Kalman filter with a constant velocity state (cx, cy, cz, w, l, h, α, vx, vy, vz) (section 5.2). Camera-lidar sync error is within [-6 ms, 7 ms] at 99.7 % (section 3.4).
- Confidence: none on velocity.
- Code, weights, licence: code Apache 2.0 (README). Data: Waymo Dataset License Agreement for Non-Commercial Use. Weights trained on the data may be published only under the same agreement. Models trained on it must not be used "in operation of a vehicle or to assist in the operation of a vehicle". Access by registration at waymo.com/open.
- Velocity relative to a moving camera: probably yes. The vehicle pose of each frame and the camera extrinsics are given (section 3.2). It needs the unit and frame of `speed_x` and `speed_y`, which I did not find.
- Check of our entry:
  - "1150 scenes of 20 s with camera and LiDAR, 2D and 3D boxes with consistent IDs": CONFIRMED (section 1, 3.3, 4.2).
  - "I did not read its velocity fields or metrics": now read; see above.
- Relation to the claim: (a) no. (b) no. (c) no.
- Use for the design: likely none. The licence clause on vehicle operation is an open question for a robot use.
- Quotes:
  - "Our dataset currently consists of 1000 scenes for training and validation, and 150 scenes for testing, where each scene spans 20 s." (section 1)
  - "in operation of a vehicle or to assist in the operation of a vehicle, (ii) in any Production Systems" (terms, Additional Restrictions)

### KITTI Scene Flow 2015 (2015)

- Source read: https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php (full page and current table head). The page names "Object Scene Flow for Autonomous Vehicles (CVPR 2015)" by Menze and Geiger; I read the authors' copy https://www.cvlibs.net/publications/Menze2015CVPR.pdf in full (6,789 words). Licence from https://www.cvlibs.net/datasets/kitti/index.php.
- What it does: 400 dynamic scenes from KITTI raw with semi-dense scene flow ground truth. Static parts come from 7 accumulated lidar scans with ego-motion compensation. Moving vehicles come from CAD models (16 models) fitted to lidar points, SGM disparity, and 5 to 10 manual correspondences. Non-rigid objects (pedestrians, cyclists) are masked out. The paper also proposes a slanted-plane CRF method.
- Sensors and size: stereo colour cameras and a Velodyne at 10 fps (section 4). 200 training and 200 test scenes, 4 colour images each, lossless PNG. Data 2 GB; calibration 1 MB; multi-view extension with 20 frames per scene, 14 GB. Resolution: not stated on the page or in the paper; the Dynamic Replica paper (Table 1) lists 1242x375.
- Velocity label: none. Ground truth is disparity in two frames and optical flow. The rigid motion of each car is fit internally; its release is not stated.
- Metric: a pixel is correct if the disparity or flow end-point error is under 3 px or under 5 %. D1, D2, Fl are outlier percentages; SF counts a pixel as an outlier if D1, D2, or Fl fails. Each is reported for bg, fg, and all.
- Results that matter to us: the top entry on 2026-12-11 is SEA-Flow3D + Monster (CVPR 2026), SF-all 3.31 %, 0.17 s on a GPU. The page notes a server restore to 2026-08-07.
- Confidence: none.
- Code, weights, licence: data CC BY-NC-SA 3.0. Download from the page.
- Velocity relative to a moving camera: per pixel, yes for rigid vehicles and background. The two disparities, the flow, the calibration, and the 0.1 s frame gap give a 3D displacement in the camera frame of the first image. A per-object value needs the object map, which I did not check. No pedestrian ground truth.
- Check of our entry:
  - "200 training and 200 test scenes": CONFIRMED.
  - "A pixel is correct when the end-point error is under 3 px or under 5 percent": CONFIRMED.
  - "D1, D2, and Fl are outlier percentages ... SF counts a pixel as an outlier when any of the three fails": CONFIRMED.
  - "The current top entry (SF-all 3.31) runs in 0.17 s on a GPU": CONFIRMED.
- Relation to the claim: (a) no. (b) no. (c) no.
- Use for the design: a metric pattern (EPE with an absolute and a relative threshold) for a camera-relative motion test.
- Quotes:
  - "we consider a pixel to be correctly estimated if the disparity or flow end-point error is <3px or <5%" (benchmark page)
  - "We only count errors if the disparity or flow exceeds 3 pixels and 5% of its true value." (Menze 2015, section 5)

### Kubric and MOVi (2022)

- Source read: https://arxiv.org/abs/2203.03570 (v1, 15,789 words): main text sections 1 to 6 in full. https://github.com/google-research/kubric/blob/main/challenges/movi/README.md in full (741 lines). The repository `README.md` and `LICENSE`. Code read as text, not run: `challenges/movi/movi_ab_worker.py`, `movi_def_worker.py`, `movi_e.py` (TFDS definition), `kubric/simulator/pybullet.py`, `kubric/core/objects.py`, `kubric/core/scene.py`, `kubric/utils.py`.
- What it does: Kubric is a Python generator that joins PyBullet (rigid-body physics) and Blender Cycles (ray tracing). It exports RGB, depth, instance segmentation, optical flow, normals, object coordinates, and object and camera metadata. The paper shows 13 challenge data sets. MOVi is the object discovery set; the paper describes MOVi-A to -E, and the README adds MOVi-F.
- Common to all variants (README, workers): each scene is a 2 s rigid-body simulation, 24 frames at 12 fps, 256x256 with a 128x128 copy. About 9.75k training and 250 validation videos. C, D, and E add a `test` split with held-out objects and backgrounds; the MOVi-E TFDS config reads a 1k test job. Dynamic objects start with a random horizontal velocity in [(-4,-4,0),(4,4,0)] minus the object position. Size on disk: not given in the README. The paper (Table 2) puts the object discovery data at the "TB" scale.

| Variant | Camera | Objects | Resolution |
|---|---|---|---|
| A | static for the video; position "randomly jittered in a small area around a fixed position", looks at the origin | 3 to 10 CLEVR shapes (cube, sphere, cylinder), 2 sizes, 2 materials, 8 colours; grey floor, 4 lights | 256x256 |
| B | static; random point in a half-sphere shell (radius 7 to 9 in the worker), looks at the centre | 3 to 10 of 11 shapes, random hue, scale 0.7 to 1.4; random background colour | 256x256 |
| C | static, `fixed_random` | 3 to 10 Google Scanned Objects, scale 0.75 to 3.0; HDRI dome as floor, background, and light | 256x256 |
| D | static, `fixed_random` (radius 7 to 9) | 10 to 20 static objects and 1 to 3 tossed objects (GSO) | 256x256 |
| E | moves on a straight line with a random constant velocity; start in a shell of radius 8 to 12; path length 0 to 4 units over the clip; looks at the origin | as D | 256x256 |
| F | as E, with motion blur strength 0 to 2 | as D | 512x512, with 256 and 128 copies |

  A separate `panning_movi_e` uses `linear_movement_linear_lookat` with up to 8 units of camera motion (used to train TAPIR).
- Field names: `instances/positions` (k, s, 3), "Position of the object for each frame in world-coordinates". `instances/velocities` (k, s, 3), "Velocity of the object for each frame". `instances/angular_velocities` (k, s, 3). `instances/quaternions`, `bboxes_3d` (world corners), `image_positions`, `visibility`. Camera: `camera/positions` (s, 3) and `camera/quaternions` (s, 4) for each frame, "given for each frame even if the camera is static"; `focal_length` and `sensor_width` in mm; `K`.
- Velocity unit and frame: not stated in the README, the paper, or the TFDS docstring. From the code: the simulator reads `getBaseVelocity` from PyBullet at each frame boundary (`current_step % steps_per_frame == 0`) and stores it as `velocity`. So it is the instantaneous simulator velocity, not a difference of positions. Gravity is (0, 0, -10) and mass is "in kg", so the unit is scene units per second of simulated time (inferred). The frame is most likely the world frame, the same frame as `positions` (inferred; the PyBullet documentation was not read). The step rate is 240 Hz by default (`kubric/utils.py`); the simulator comment says "TODO: setTimeStep if scene.step_rate != 240 Hz".
- Two errors in the README: (1) `field_of_view` is said to be "in degrees", but the value 0.85755605 matches 2·atan(16/35) in radians. (2) It says "positive X values point leftwards" in the camera frame with Y up and Z backwards; a right-handed frame gives X to the right. Check both before use.
- Metric: the paper reports FG-ARI for object discovery (Table 3) and AJ, δavg, OA for point tracking on MOVi-E (Table 11). No velocity metric.
- Results that matter to us: none on velocity.
- Confidence: none.
- Code, weights, licence: generator Apache 2.0 ("open-source with an Apache2 licence", section 3.1; `LICENSE` file). GSO assets CC-BY 4.0, Poly Haven HDRIs CC0 (section 3.3). Licence of the MOVi data: not found in the source. Get the data with `tfds.load("movi_e", data_dir="gs://kubric-public/tfds")`, or render with the Docker image `kubricdockerhub/kubruntu`.
- Velocity relative to a moving camera: yes. For A to D the camera is static, so the relative velocity in world axes is `velocities`. For E and F the camera velocity is constant, so `(camera/positions[t+1] − camera/positions[t]) × 12` gives it exactly. Subtract it, then rotate into camera axes with the transpose of the rotation from `camera/quaternions` (camera-to-world). The camera turns to look at the origin, so a value in a rotating camera frame also has a term from the camera angular velocity.
- Check of our entry:
  - "A generator built on PyBullet and Blender": CONFIRMED.
  - "MOVi A to F: 24 frames at 12 fps, about 9.75k training videos at 256x256": CONFIRMED for A to E. WRONG for F: rendered at 512x512 with 256 and 128 copies (README, MOVi-F).
  - "Ground truth for each instance includes positions, quaternions, linear velocities, and angular velocities, and each frame has flow, depth, and segmentation": CONFIRMED.
  - "Velocity units are not stated": CONFIRMED for the README and paper; the code implies scene units per second (see above).
- Relation to the claim: (a) no. (b) no. (c) no.
- Use for the design: the training and test data for the perception part. Use MOVi-E or MOVi-F for a moving camera.
- Quotes:
  - "Velocity of the object for each frame." (README, Annotations and Format)
  - "The camera moves on a straight line with a random (but constant) velocity." (README, MOVi-E)
  - "MOVi-F ... was rendered in 512x512 resolution (with downscaled variants for 256x256 and 128x128)." (README, MOVi-F)

### PointOdyssey (2023)

- Source read: https://arxiv.org/abs/2307.15055 (v1, 8,001 words): sections 1 to 7 in full, appendix by headings. Also https://pointodyssey.com/, `README.md` and `utils/reprojection.py` of https://github.com/y-zheng18/point_odyssey. The `LICENSE` path returned 404.
- What it does: a synthetic data set and generator for long-term point tracking. Humans, robots, and animals move by motion capture in 20 rebuilt indoor scenes and in outdoor scenes with GSO objects. Cameras follow SfM paths from real video, hand-made paths, or head-mounted paths. It proposes PIPs++.
- Sensors and size: synthetic RGB at 540x960, 30 FPS. The paper has 104 videos (43 outdoor, 61 indoor), 216K frames: 166K train, 24K validation, 26K test, about 2,000 frames per video. The site lists data v1.2 with 159 videos and about 200,000 frames. Labels: 2D and 3D point trajectories with visibility, depth, normals, instance masks, camera intrinsics and extrinsics. `trajs_3d` is in world coordinates and the extrinsics map world to camera (`reprojection.py`).
- Velocity label: none for objects. A point velocity follows from a finite difference of `trajs_3d` at 30 FPS.
- Metric: δavg (fraction within 1, 2, 4, 8, 16 px at 256x256), MTE (median trajectory error), and Survival (frames until the L2 error exceeds 50 px, as a ratio of video length).
- Results that matter to us: PIPs++ on the PointOdyssey test set: MTE 26.95, δ 33.64 %, Survival 50.47 % (Table 2). PIPs+ runs at 55 FPS at 720x1080 on a V100 (section 4.2).
- Confidence: visibility only. No uncertainty on position.
- Code, weights, licence: data CC BY-NC-SA 4.0 (README). Code licence: not found. Download from Google Drive or HuggingFace (site).
- Velocity relative to a moving camera: yes for points. Map `trajs_3d` into the camera frame with the extrinsics of each frame and difference. A per-object value needs a grouping of points by instance mask.
- Check of our entry:
  - "104 synthetic videos of about 2,000 frames each with long point correspondences": CONFIRMED for the paper. The current data (v1.2) has 159 videos.
- Relation to the claim: (a) no. (b) no. (c) no.
- Use for the design: possibly a source of camera-relative point motion with non-rigid actors. Not needed if MOVi is enough.
- Quotes:
  - "Our dataset consists of 43 outdoor scenes and 61 indoor scenes, totaling 216K 540 × 960 images at 30 FPS." (section 3.6)
  - "Failure is when L2 distance exceeds 50 pixels in the normalized 256 × 256 resolution." (section 5.2)

### Dynamic Replica (2023)

- Source read: https://arxiv.org/abs/2305.02296 (8,385 words): sections 1 to 6 in full, the architecture section 3.1 to 3.2 by skim. Also `README.md` of https://github.com/facebookresearch/dynamic_stereo and the project page https://dynamic-stereo.github.io/ (licence text).
- What it does: a synthetic stereo video data set of humans (375 RenderPeople scans, mocap) and animals (13 categories) in Facebook Replica indoor scans. It trains and tests DynamicStereo, a transformer for temporally consistent disparity.
- Sensors and size: synthetic stereo at 1280x720. 524 videos: 484 train and 20 validation of 10 s with 300 frames (30 fps by that ratio), 20 test of 30 s. Stereo baselines 4 cm to 30 cm in training. A handheld-like camera path at about 1.25 m height. 145,200 stereo frames. On disk: train 1.8T, test 328G, valid 106G, real 152M (README).
- Labels: depth, optical flow, instance masks, foreground masks, camera intrinsics and extrinsics for both views, long-range pixel trajectories (README). No velocity label.
- Metric: percentage of pixels with disparity EPE over 1 px on DR (Table 3). TEPE, the root of the summed squared difference between predicted and true disparity change over time (Eq. 5), and the share of pixels with TEPE over 1 px and 3 px (Table 5).
- Results that matter to us: none on velocity.
- Confidence: none.
- Code, weights, licence: code mostly CC-BY-NC (README). Data under the Dynamic Replica License Agreement: non-commercial research, educational, or artistic use only. Download `links.json` from the project page after you accept it.
- Velocity relative to a moving camera: per pixel, yes. Depth at two frames with optical flow gives a 3D displacement in the camera frame; extrinsics give the world frame. A per-object value needs the instance masks. The objects are non-rigid.
- Check of our entry:
  - "A synthetic stereo video dataset from DynamicStereo": CONFIRMED.
  - "The abstract does not list its ground-truth types": CONFIRMED for the abstract; section 4 and the README list them (see above).
- Relation to the claim: (a) no. (b) no. (c) no.
- Use for the design: nothing now. A possible indoor test with people if the design needs non-rigid objects.
- Quotes:
  - "Training and validation videos are 10 seconds long and each contain 300 frames." (section 4)
  - "All samples in the dataset contain ground-truth depth maps, optical flow, foreground / background segmentation masks and camera parameters for both stereo views." (section 4)

---

## Nearer works that the sources cite

None of these sources cites a work near part (b) or (c). The nearest cited works are these:

- Weng and Kitani, AB3DMOT, a 3D multi-object tracking baseline (nuScenes [77]). It uses a Kalman filter with a constant velocity model on detections.
- Li et al., CODD, online consistent depth from stereo with a motion network and a memory state (Dynamic Replica [20]).
- Vogel et al., piece-wise rigid scene flow (PRSF) (Menze 2015 [37]). It estimates a rigid motion for each segment from stereo video.
- Doersch et al., TAP-Vid and TAP-Net (PointOdyssey [15]). It is already in our part file.

## Open questions for the authors

1. MOVi velocity unit and frame: the code implies scene units per second in the world frame. Before training, check `velocities[t]` against `(positions[t+1] − positions[t−1]) × 6` on a few videos. Should the design use the stored field or a finite difference?
2. "Velocity relative to the robot" for a rotating camera (MOVi-E, -F): is it the world-frame difference rotated into camera axes, or the full relative velocity with the camera angular velocity term? The design must define it.
3. Scale: MOVi uses scene units, gravity 10, a camera at 7 to 12 units, and a camera path of at most 4 units in 2 s. How does this map to the robot and the world model units?
4. The MOVi data licence is not stated. Does the design need a stated licence before release of weights trained on MOVi?
5. Waymo terms forbid use "to assist in the operation of a vehicle". Does a robot count? This matters only if the design uses Waymo data.
6. nuScenes velocity ground truth is a 1 s centred difference of human boxes at 2 Hz. If nuScenes tests calibration, the label noise enters the calibration result. Does the design accept that?
