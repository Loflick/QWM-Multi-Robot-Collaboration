# jev/perception: the work of the second machine

The tasks are in `jev/LOGAN.md`. Each section below is the report of one task.

| File | Content |
|---|---|
| `machine_logan.md` | Task 0: the checkpoints, `mjlab`, and the free resources of this machine |
| `e0a_mjlab_s<seed>.json` | E0a on `mjlab` (`LOGAN.md` section 6) |
| `render.py` | Task 1: `render_crop(scene, k)` |
| `labels.py` | Task 1: `labels(scene, scene_prev, k, grid)` |
| `test_render_labels.py` | Task 1: CPU tests |
| `make_samples.py` | Task 1: `sample_frames.png` and the render time |
| `baseline_timing.md` | Task 2: the table of the outside baselines |
| `pb3_neuflow.py`, `pb3_neuflow.json` | Task 2: PB3, NeuFlow v2 time and velocity error |
| `kalman_nees.py`, `kalman_nees.json` | Task 2: NEES of the constant velocity Kalman filter |
| `pb1_rtmdet.py`, `pb1_rtmdet.json` | Task 2: PB1, RTMDet-Ins-tiny with association and Kalman filter, time |
| `env_baselines/` | Task 2 and 3: the environment of the baselines and the MOVi loader (`pyproject.toml`, `uv.lock`) |
| `movi.md` | Task 3: the facts of MOVi (variants, sizes, licence, units, axes) |
| `movi_loader.py`, `test_movi_loader.py` | Task 3: the loader and its test |

## Task 0: what this machine holds (2026-12-11)

See `machine_logan.md`. In short: no run1 checkpoint here. `mjlab` seeds 0, 1, 2 exist in
`results/run0/final_mjlab_s<seed>/`. `import mjlab` works. The obstacle experiment ran as a smoke test
only, so O3 has no answer.

## E0a on `mjlab` (2026-12-11, `LOGAN.md` section 6)

What I did: ran `jev/e0/e0a_forward_move.py` with its defaults (lags 1, 2, 4, 8; 256 envs; 300 steps;
evaluation seed 2000; search at depth 2) on the three `mjlab` checkpoints of `results/run0/final_mjlab_s<seed>`
(seeds 0, 1, 2), after `--smoke` passed. Run from the main checkout, with
`QWM_SIM=mjlab .venv/Scripts/python.exe` (Windows). Results: `e0a_mjlab_s0.json`, `_s1`, `_s2`.

These are the checkpoints of run0, not of run1 (run1 has none on this machine, see `machine_logan.md`).

The payload relative to the sender, when the sender saw it, mean error in metres, decoded start,
seeds 0 / 1 / 2:

| Lag | fresh | hold | QWM roll | velocity, past step | velocity, next step |
|---|---|---|---|---|---|
| 1 | 0.112 / 0.110 / 0.113 | 0.168 / 0.162 / 0.163 | 0.137 / 0.139 / 0.140 | 0.123 / 0.119 / 0.123 | 0.115 / 0.112 / 0.116 |
| 4 | 0.110 / 0.107 / 0.112 | 0.453 / 0.435 / 0.420 | 0.305 / 0.301 / 0.297 | 0.259 / 0.249 / 0.249 | 0.195 / 0.187 / 0.191 |
| 8 | 0.109 / 0.111 / 0.113 | 0.723 / 0.701 / 0.651 | 0.519 / 0.518 / 0.505 | 0.618 / 0.591 / 0.536 | 0.513 / 0.493 / 0.446 |

The same, exact start (error of the forward move alone): hold 0.113 / 0.108 / 0.103 at lag 1, 0.425 /
0.408 / 0.387 at lag 4, 0.699 / 0.681 / 0.623 at lag 8; velocity of the past step 0.030, 0.201 to 0.214,
and 0.510 to 0.593; velocity of the next step 0.000, 0.132 to 0.139, and 0.418 to 0.486.

What I see, without a reading for the design:

- The three seeds agree within about 0.05 m in every cell.
- At lag 4 the exact velocity of the past step beats the QWM roll (0.25 against 0.30 m). At lag 8 the
  QWM roll beats it (0.51 to 0.52 against 0.54 to 0.62 m), and it is close to the velocity of the next step.
- The teammate read does not work on `mjlab`: the linear probe of the sender's own position has a mean
  error of 2.07 to 2.35 m already for "fresh". So the probe start rows of the teammate tables hold no
  information. The exact start rows do (hold 0.13 to 0.14 m at lag 1, 0.53 to 0.56 m at lag 4, 0.87 to
  0.96 m at lag 8).
- The `.txt` print of each run (all tables) is not in git; the JSON files hold the same numbers.

## Task 1: renderer and labels (2026-12-11)

What I did:

- `render.py` draws the crop of robot k from the scene dict of `LOGAN.md` section 3.1, with the soft
  edge of one pixel of `lgt/reference/render.py`. Pusher and gripper: robot k at the centre, 37 pixels
  for one metre (6.05 m). Scout: the full arena, 22.4 pixels for one metre. Draw order, bottom first:
  the dark area outside the arena, the payload with its stripe on the +x face, the movers, the seen
  teammates, robot k. Pusher and scout are discs, the gripper is a square (as in `lgt`). Every colour,
  size, and the stripe depth are named constants at the top of the file.
- `labels.py` uses the same signed distances (`render.layers`), so the patch type and the image agree.
  The patch type is read at the centre of each patch; the object on top wins.
- Image axes: column is +x, row is +y, row 0 is the lowest y (as in `lgt/reference/render.py`).
  `patch_type[e, row, col]` uses the same order.
- Each object's position and velocity is given even when it is not seen; `obj_visible` marks the seen
  ones. `labels` raises `ValueError` if an object moves more than 0.5 m in one step.

Tests (`python -m pytest jev/perception/test_render_labels.py`, CPU, 15 pass):

- A motion of one pixel changes the image.
- An unseen mover is not in the image (the image equals the one without the mover), has no patch,
  and its `obj_visible` is false. The entry of robot k is false.
- The count of mover patches for a disc of radius 0.8 m at three places, grid 14 and 16, is within
  one patch row of its area.
- For objects that do not move, `obj_vel` equals minus `own_vel`. A moving mover gives its velocity
  on each of its patches and zero on type 0 patches.
- A jump of 4 m raises. The same input gives the same output.
- On the real `2d` env (64 envs, 4 movers at 0.9 to 1.5 m/s, 20 steps), the difference of two mover
  positions over 0.1 s equals `mover_vel` within 1e-3 m/s in more than 95 percent of the cases. The
  rest are bounces: the env reflects `mover_vel` at the arena edge and at the payload after the move,
  so the stored velocity is the one of the next step.

Measured: rendering 256 crops on the RTX 5090 (6 robots, 4 movers, `make_samples.py`) takes a median
of 20.3 ms for a pusher crop and 20.1 ms for a scout crop (50 runs after a warm-up of 10). That is
0.08 ms per crop. No work went into speed.

`sample_frames.png`: 8 crops from the `2d` env with 4 fast movers after 12 random steps, each robot
type, with the patch types of grid 16 drawn over them.

Open:

- A robot is 0.4 m wide, about one patch (14 pixels at grid 16, 0.38 m). With the type read at the
  patch centre only, a seen teammate can get no patch at all (the scout in the first panel of
  `sample_frames.png`). In the scout crop (22.4 pixels for one metre) this holds for most robots and
  for some movers. A rule "the object that covers the most of the patch" or "any cover" would fix
  this. The spec says "at the centre of each patch", so I first kept it as the default.
- Added later on 2026-12-11: `labels(..., rule="cover")` gives each patch to the object that covers the
  most of its 4 x 4 sample points (none only if no object covers one; robot k counts as none). The
  default was first `rule="centre"`. Measured on 256 `2d` env scenes with 4 movers (6 robots, all crops):
  seen objects that get no patch at all.

  | Grid | Rule | Payload | Teammate | Mover |
  |---|---|---|---|---|
  | 16 | centre | 0 / 493 | 849 / 2450 (35 %) | 233 / 1954 (12 %) |
  | 16 | cover | 0 / 493 | 7 / 2450 (0.3 %) | 0 / 1954 |
  | 14 | centre | 0 / 493 | 1181 / 2450 (48 %) | 385 / 1954 (20 %) |
  | 14 | cover | 0 / 493 | 9 / 2450 (0.4 %) | 0 / 1954 |

  My recommendation was to train on `rule="cover"`: with the centre rule, a third to a half of the
  seen teammates have no patch, so their velocity has no target. The few left under "cover" lie under
  another object. 4 more tests (19 in all).
- **Decision, Logan, 2026-12-11: `rule="cover"` is the default.** `rule="centre"` stays available.
  `sample_frames.png` now shows the cover rule. Robot k itself has no patch type (type 0), so its own
  body is not boxed in the figure. This differs from the text of `LOGAN.md` section 3.3 ("at the centre
  of each patch"); that file belongs to the first machine, so I did not change it.
- The scout crop has no robot at its centre, but robot k is still drawn at its place.
- At a bounce the label velocity (from positions) and `mover_vel` differ. The labels use the
  positions, as the spec says.

## Task 2: outside perception baselines (2026-12-11)

The full report and the table are in `baseline_timing.md`. In short:

- PB1 (RTMDet-Ins-tiny) first stopped: mmcv 2.0 to 2.1 has no wheel for torch 2.9 with Python 3.13,
  and its source build needs a CUDA 12 toolkit (see the note at the end of this section).
- PB3 (NeuFlow v2, Apache-2.0, commit `204b5e3`): 10.6 ms for one call at batch 1 and at batch 6, with
  the steps before and after the network, on the free RTX 5090. Velocity error over the exact mask:
  median 0.09, 0.14, 0.17, 0.19 m/s at 0.3, 0.6, 0.9, 1.5 m/s. It underestimates the speed (flat
  coloured discs).
- The Kalman filter, alone, on tracks with a constant velocity and a known noise: mean NEES 4.04 (full
  state) and 1.98 (velocity block) when the noise settings match; 0.5 to 16 when they do not. Every
  setting is in the table.
- The clone of NeuFlow v2 and its weights are outside git (`../jev_external/NeuFlow_v2` next to the
  repository; `NEUFLOW_DIR` sets another place).

Added later on 2026-12-11: PB1 runs. Logan installed the CUDA 12.8 toolkit. mmcv 2.1.0 builds from
source with a small patch (Python 3.13 in `setup.py`; one include in four sparse convolution sources);
`env_baselines/install_pb1.bat` holds the steps. With the COCO weights, the time with association and
Kalman step is 12.8 ms at batch 1 and 33.1 ms at batch 6. The network part is 8.6 ms at both; at batch 6
the mmdet post processing for each image takes most of the rest. Details in `baseline_timing.md`.

Open: the training of RTMDet-Ins-tiny on our data (needs the data sets), a batched post processing for
PB1, and the CUDA context in the memory numbers.

## Task 3: MOVi (2026-12-11)

The facts are in `movi.md`. In short:

- Sizes from the bucket listing: 48 to 308 GB per variant at 128 or 256 pixels, 592 GB for MOVi-F at
  512. The README gives none. MOVi-A to D have a still camera within a video, MOVi-E and F one that
  moves on a line. No licence for the data was found; the code is Apache-2.0.
- Downloaded: the 256x256 validation split of MOVi-A (still camera) and MOVi-E (moving camera), out of
  git. Not the training sets.
- Velocity: scene units per second in the world frame (central difference of positions agrees within
  2 to 4 percent). Quaternions (w, x, y, z), camera to world. The README is wrong twice: the field of
  view is in radians, and camera +X points to the image right, not left.
- `movi_loader.py` reads the files without TensorFlow and gives 2 to 4 frames, the masks, and two named
  forms of the velocity relative to the camera (with and without the rotation term). On MOVi-E the two
  differ by a median of 0.87 units per second; only the form with the rotation term matches the motion
  in camera axes. The test has 6 checks and passes.

Added later on 2026-12-11: free fall in the data is exactly 10 units/s^2, Kubric's rounded gravity, so
a scene unit is a metre within 2 percent. The loader now decodes `forward_flow` (stored as (dy, dx) in
pixels; checked against the object motion) and returns it as (dx, dy). The test has 7 checks.

- **Decision, Logan, 2026-12-11:** the velocity label is the form with the rotation term
  (`vel_cam_full`, key `vel_cam`). It is the only form that matches the image motion on MOVi-E.

- Licence, searched again: none exists for the data. Code Apache-2.0; the paper releases the data
  "for reuse and modification"; Google Scanned Objects (MOVi-C to F) is CC-BY 4.0, so cite and attribute.
  We do not redistribute the data. Details in `movi.md` section 1.

Open: nothing for task 3.
