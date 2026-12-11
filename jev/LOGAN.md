# jev: work for Logan, from 2026-12-10

Munish decided the open points of `DESIGN.md` section 15 on 2026-12-10. The target is ICML 2027
(abstract 2027-01-14, paper 2027-01-22). The work is split by machine:

- The first machine (Munish) builds the moving obstacles and runs E0a and E0b. These decide if an exact
  velocity helps the team at all.
- Your machine starts the perception side now, in parallel. This file states your tasks.

Risk that you must know: E0b can stop the direction (`DESIGN.md` section 8). Then the perception work
of this file has no use for this paper. Munish knows this and asked that you start now.

## 1. Rules for the two machines

- Pull the branch `jev`. Make the branch `jev-logan` from it. Push your work to `jev-logan` only.
  The first machine merges `jev-logan` into `jev`.
- Your folder is `jev/perception/`. Put every new file there.
- Do not change `qwm/`, `scripts/`, `tests/`, `lgt/`, `jev/DESIGN.md`, or `jev/e0/`. The first machine
  owns these on this branch. If a task needs a change there, write the need in your report. Do not make
  the change.
- No checkpoint, no data set, and no model weight in git. A small JSON file, a markdown file, and a
  small figure are permitted.
- Do not change the root `uv.lock`. A baseline that needs other packages gets its own environment in
  `jev/perception/`.
- If a step fails or a result looks wrong, write what you see in your report. Do not adjust a number
  to make it fit.

## 2. Task 0: report what your machine holds (30 minutes)

Why: the first machine holds no QWM team checkpoint and no `mjlab` package. E0a needs the `mjlab`
checkpoints, so that part must run on your machine.

Write `jev/perception/machine_logan.md` with these facts and push it:

1. For each of `2d`, `2d_momentum`, and `mjlab`: does `checkpoints/belief_best.pt` of run1 exist, in
   which folder, and for which seeds?
2. Does `import mjlab` work in the root `.venv`?
3. The free GPU memory and the free disk space.
4. Did the obstacle experiment of `docs/obstacles.md` (O1 to O4) run? If yes, copy its analysis file
   (`runs/obst_<sim>_analysis.md`) into `jev/perception/`. The design of the movers
   (`jev/e0/MOVERS.md`) needs the answer to O3: does an agent that senses the walls beat a blind agent?

Push this file first. The first machine waits for points 1 and 4.

## 3. Task 1: the renderer and the labels for team scenes (about 1 day)

`DESIGN.md` sections 6.4 and 6.5 are the specification. `lgt/reference/render.py` is the base: it draws
the box and one robot from signed distances with a soft edge of one pixel. Keep that method.

Files: `jev/perception/render.py`, `jev/perception/labels.py`, `jev/perception/test_render_labels.py`.

### 3.1 The scene

The input is a scene: a dictionary of plain tensors. It is not an env object, so the code works with
every simulator. `E` is the number of scenes, `K` the number of robots, `M` the number of movers.

| Key | Shape | Meaning | Exists in `env.state()` today |
|---|---|---|---|
| `payload` | `[E, 3]` | x, y in metres, theta in radians. Half extents 0.8 m and 0.4 m. | yes |
| `robot_pos` | `[E, K, 2]` | Metres. The robot radius is 0.2 m. | yes |
| `robot_type` | `[K]` | 0 pusher, 1 gripper, 2 scout | no, it is `env.team` |
| `mover_pos` | `[E, M, 2]` | Metres. `M` can be 0. | no |
| `mover_vel` | `[E, M, 2]` | Metres per second | no |
| `mover_radius` | `[E, M]` | Metres. A mover is a disc in the first version. | no |
| `seen_payload` | `[E, K]` | True if robot k sees the payload | yes, as the visible flag |
| `seen_robot` | `[E, K, K]` | True if robot i sees robot j | no |
| `seen_mover` | `[E, K, M]` | True if robot k sees mover m | no |

The first machine added the missing keys to `env.state()` with the mover option on 2026-12-11. Each key
of the table exists now, also with `num_movers = 0` (then `M` is 0). Switch the movers on with
`QWM_ENV_OPTS="num_movers=4,mover_speed=0.9:1.5"`. The env decides what a
robot sees (range and occlusion), and it gives the three `seen` keys. Do not compute the sight rule
again in your code. Draw an object only if its `seen` flag is true. Until the mover option exists, build
scenes by hand in the tests.

The arena is 10 m by 10 m with its centre at (0, 0). The step is 0.1 s.

### 3.2 The image

`render_crop(scene, k) -> [E, 3, 224, 224]`, float32 in [0, 1].

- Pusher and gripper: the robot k is at the centre, 37 pixels for one metre, no rotation. The crop
  spans 6.05 m.
- Scout: the full arena with a fixed camera, 22.4 pixels for one metre.
- Draw the payload with its stripe on the +x face, each seen teammate with one colour for each type,
  each seen mover with a colour of its own, the robot k, and the area outside the arena in a dark
  colour. Do not draw the goal.
- Keep the colours and the sizes as named constants. The shift set "look" changes them later.

### 3.3 The labels

`labels(scene, scene_prev, k, grid) -> dict`. `scene_prev` is the scene one step (0.1 s) before.
`grid` is 16 (DINOv2 ViT-S/14) or 14 (SigLIP B/16).

| Key | Shape | Meaning |
|---|---|---|
| `own_vel` | `[E, 2]` | Velocity of robot k, from the two scenes. It is a model input. |
| `patch_type` | `[E, grid, grid]` | 0 none, 1 payload, 2 teammate, 3 mover: the object that covers the most of the patch (rule `cover`, decision of Logan on 2026-12-11; the first rule, the object at the patch centre, left 35 to 48 percent of the seen teammates without a patch, see `perception/README.md`) |
| `patch_vel` | `[E, grid, grid, 2]` | Relative velocity of the object that owns the patch, m/s. Zero where the type is 0. |
| `obj_visible` | `[E, 1 + K + M]` | Order: payload, robots, movers. The entry of robot k itself is false. |
| `obj_pos` | `[E, 1 + K + M, 2]` | Position relative to robot k, metres |
| `obj_vel` | `[E, 1 + K + M, 2]` | Velocity relative to robot k, m/s: the velocity of the object minus `own_vel` |

- The velocity of an object is the difference of its two positions divided by 0.1 s. For a mover it must
  agree with `mover_vel`; test this.
- The velocity of the payload is the velocity of its centre. The rotation is not a label in the first
  version.
- An episode reset between the two scenes gives a wrong velocity. The caller must not pass such a pair.
  Give `labels` a check that raises an error if an object moves more than 0.5 m in one step.

### 3.4 Tests (CPU) and the end of the task

- A disc that moves by one pixel changes the image.
- An object with a false `seen` flag is not in the image, and its `obj_visible` is false.
- For a disc at a known place, the count of mover patches agrees with its area within one patch row.
- For an object that does not move, `obj_vel` equals minus `own_vel`.
- The same input gives the same output.

The task ends when the tests pass and these two results are in git: `jev/perception/sample_frames.png`
with 8 crops and their patch types drawn over them, and the measured time to render 256 crops on the
GPU in `jev/perception/README.md`.

## 4. Task 2: two outside perception baselines, installed and timed (1 to 2 days)

Munish decided the baseline list (`DESIGN.md` section 10). Two of the three perception baselines come
from outside code:

- PB1: RTMDet-Ins-tiny, then an association step, then a Kalman filter with constant velocity for each
  object. Do not use YOLO26: its licence is AGPL-3.0.
- PB3: the optical flow of NeuFlow v2, pooled over the mask of each object.

The third (PB5, a regression head on our backbone) shares code with the velocity model. It is not part
of this task.

Steps:

1. Make one environment for the baselines in `jev/perception/env_baselines/`, with its own
   `pyproject.toml` and lock file. Record the commit of each outside repository.
2. Check the licence of each repository and of each weight file. Write them down. Stop and report if
   one is not Apache-2.0, MIT, or BSD.
3. Measure the time for one frame on your RTX 5090: batch 1 and batch 6 (one team), with the steps
   before and after the network, median of 200 frames after a warm-up. Use frames of task 1 with movers
   that you place by hand at a constant velocity. For PB1 the weights from COCO are enough for the time.
   The training on our data comes later, when the data set exists.
4. PB3: with the exact mask from the labels, give the velocity error in m/s for mover speeds of 0.3,
   0.6, 0.9, and 1.5 m/s. One metre is 37 pixels and one step is 0.1 s.
5. The Kalman filter: state (x, y, vx, vy) for each object. On tracks with a constant velocity and a
   known noise, the mean NEES must be near 4. Report it.

Result: `jev/perception/baseline_timing.md` with one table: method, commit, licence, time for one frame
at batch 1 and at batch 6, GPU memory, and the velocity error of step 4.

The threshold of J1 is 33 ms for one frame, backbone included. This table shows how far below it the
baselines are.

If the mmdetection packages do not install with torch 2.9 and Python 3.13, stop and report. Do not
change to another detector without a decision.

## 5. Task 3: the MOVi data (half a day to one day)

Munish decided that a public data set for the perception part is required (`DESIGN.md` section 15,
number 9). The data set is MOVi of Kubric: https://arxiv.org/abs/2203.03570 and
https://github.com/google-research/kubric/blob/main/challenges/movi/README.md.

What the literature review knows: MOVi A to F, 24 frames at 12 frames per second, about 9,750 training
videos at 256 by 256 pixels. Each object has a position, a quaternion, a linear velocity, and an angular
velocity. Each frame has flow, depth, and segmentation. The review did not find the units of the
velocity.

Steps:

1. Read the README. Write down which variants have a fixed camera and which have a camera that moves,
   the size of each on disk, and the licence.
2. Download one variant with a fixed camera and one with a camera that moves. Start with the smallest.
   Keep the data out of git.
3. Find the units and the frame of the velocity. Check them against the difference of two positions.
4. Write `jev/perception/movi_loader.py`. It gives 2 to 4 frames, the mask of each object, and the
   velocity of each object relative to the camera.

Result: `jev/perception/movi.md` with the facts of steps 1 and 3, and the loader with one test.

## 6. Tasks that follow (the first machine adds them here)

- E0a on `mjlab`: the script is in `jev` now (`jev/e0/e0a_forward_move.py`; `jev/e0/README.md` holds the
  result on the 2D simulators). When task 0 shows where your `mjlab` checkpoints are, run this for
  each seed, from the repository root, and push the JSON file:
  `QWM_SIM=mjlab .venv/bin/python jev/e0/e0a_forward_move.py --ckpt <run folder>/checkpoints/belief_best.pt --out jev/perception/e0a_mjlab_s<seed>.json`
  It takes about one minute on the 2D simulator. Run `--smoke` first.
- The data sets of `DESIGN.md` section 6.5: the base mover option is in `jev` now (`jev/e0/MOVERS.md`
  section 3). Wait with a large data set until Munish decides the two points of `MOVERS.md` section 4,
  because the cost rule changes how the robots move near a mover.
- The training of RTMDet-Ins-tiny on our data: when the data sets exist.

## 7. Report

After each task, add a short section to `jev/perception/README.md`: what you did, what you measured,
what failed, and what is open. Push it to `jev-logan`.

## 8. Facts from the full reads of 2026-12-11 for your tasks

The literature was read in full after this file was written. These facts change how you do a task.
The notes with the quotes are in `jev/literature/full/` (B1a, B1b, B4a, B5b, C3).

Task 2, RTMDet-Ins-tiny:

- mmdetection has the Apache 2.0 licence.
- mmdet 3.3.0 needs mmcv from 2.0.0rc4 to below 2.2.0 and mmengine from 0.7.1 to below 1.0.0. The
  documents name only lower limits: "Python 3.7+, CUDA 9.2+, PyTorch 1.8+". The install with a new
  PyTorch is the risk. If it fails, stop and report, as section 4 says.
- The config is `rtmdet-ins_tiny_8xb32-300e_coco.py`: 300 epochs, input 640, COCO JSON with polygon
  masks. For our data, change `metainfo`, `num_classes`, and `load_from`.

Task 2, NeuFlow v2:

- Code and weights have the Apache 2.0 licence. The weights are public.
- The repository names Python 3.8, PyTorch 2.0.1, torchvision 0.15.2, and CUDA 11.7.
- `infer.py` fixes the batch and the image size when the model is set up, and it runs in half
  precision. Set it up one time for each batch size that you measure.
- The paper gives 0.015 s on an RTX 2080 at 1024 by 436. It gives no number for our size or our card.

Task 2, the Kalman filter:

- Report the NEES of the velocity block alone. Its expected value is 2 for a 2D velocity. The NEES of
  the full state of 4 values has the expected value 4.
- Two 2026 tracking papers find that a filter tuned for accuracy is far from consistent, and neither
  tests the velocity. So keep the noise settings as named constants, and report the NEES for each
  setting that you try.
- `jev/literature/full/C3.md` section 0 holds the steps of the filter for our case.

Task 3, MOVi:

- The velocity of an object comes from the physics engine at each frame. The README and the paper do
  not state its unit or its frame. One reader infers scene units in one second in the world frame, the
  frame of `positions`. Your step 3 (the check against a difference of positions) decides this.
- The camera does not move in variants A to D. In E and F it moves on a line and looks at the origin.
  The pose of the camera is a label for each frame. There is no camera velocity field: take the
  difference of two camera positions times 12, then rotate into the camera axes with the quaternion.
- Because the camera turns in E and F, the relative velocity can need a rotation term. This is an open
  question of the design (`LITERATURE.md` section 9, number 1). Write both forms in the loader and
  name them. Decided by Logan on 2026-12-11: the label is the form with the rotation term
  (`vel_cam_full`), the only form that matches the image motion on MOVi-E (`perception/movi.md`
  section 4). The loader keeps both.
- Variant F is rendered at 512 by 512, with copies at 256 and 128.
- The README has two errors: the field of view is in radians, and the stated direction of the camera X
  axis does not fit the stated frame. Check the axes on one video.
- No licence of the data was found. The generator has the Apache 2.0 licence. Write what you find.
