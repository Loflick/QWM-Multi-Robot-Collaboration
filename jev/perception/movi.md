# MOVi of Kubric: the facts for the perception part (task 3 of `jev/LOGAN.md`)

Checked on 2026-12-11. Sources: the README
(`google-research/kubric`, `challenges/movi/README.md`, read in full), the `dataset_info.json` and
`features.json` of each variant in the public bucket, the bucket listing, and the data itself.

## 1. Variants, camera, size, licence

All variants: TFDS version 1.0.0, 24 frames at 12 frames per second (2 s), about 9,750 training videos
and 250 validation videos (README). Bucket: `gs://kubric-public/tfds/<variant>/<resolution>/1.0.0/`,
also over https at `https://storage.googleapis.com/kubric-public/tfds/...`.

| Variant | Camera (README) | Size on disk, 128x128 | 256x256 | 512x512 |
|---|---|---|---|---|
| MOVi-A | still within a video; its place is jittered around a fixed point between videos, looks at the origin | 63.9 GB | 233.4 GB (validation 5.9 GB) | - |
| MOVi-B | random place on a half-sphere shell, looks at the centre; the README does not say whether it moves within a video | 66.8 GB | 243.7 GB | - |
| MOVi-C | still (`--camera=fixed_random`) | 78.9 GB | 283.7 GB | - |
| MOVi-D | still (`--camera=fixed_random`) | 92.2 GB | 305.6 GB | - |
| MOVi-E | moves on a straight line with a constant velocity, looks at the origin | 92.8 GB | 307.6 GB (validation 7.0 GB) | - |
| MOVi-F | as MOVi-E, plus motion blur | 48.2 GB | 164.1 GB | 592.0 GB |

The sizes are the sums of the bucket listing, train and validation (and test for C, D, E) together.
For C and D the 256x256 folder also holds a leftover `1.0.0.incomplete*` folder, which is in the sum.
The README gives no size.

Licence (searched again on 2026-12-11):

- **No licence for the MOVi data was found.** Not in the Kubric `README.md`, `LICENSE`, or
  `challenges/movi/README.md`; not in the TFDS builders `challenges/movi/movi_a.py` and `movi_e.py`
  (Apache-2.0 file headers for the code, no `redistribution_info` or licence field; only a homepage and
  a citation); not in `dataset_info.json`. The TFDS catalog page for `movi_a` returns 404.
- The Kubric code is Apache-2.0. The paper (arXiv 2203.03570, abstract): "We release Kubric, the used
  assets, all of the generation code, as well as the rendered datasets for reuse and modification."
  That states intent, not a licence. The CC BY 4.0 shown on arXiv is the licence of the paper text.
- Assets: MOVi-C to F use Google Scanned Objects (CC-BY 4.0, Kubric paper section 3.3: "It is licensed
  under the CC-BY 4.0 License") and Poly Haven HDRIs (CC0, polyhaven.com/license). MOVi-A and B use
  primitive shapes; no asset licence is stated for them. ShapeNet is not used in MOVi.
- Reading for our use: training and evaluation on the data, with a citation of the Kubric paper and an
  attribution of Google Scanned Objects for C to F, fits the stated intent and the asset licences. We
  do not redistribute the data. If we ever do, ask the Kubric authors first.

## 2. What is downloaded

The validation split at 256x256 of MOVi-A (fixed camera) and MOVi-E (moving camera), 64 files each,
5.9 GB and 7.0 GB, in `../jev_external/movi/tfds/` next to the repository, out of git. The full
training sets (227 GB and 273 GB at 256x256) are not downloaded; there is room on this machine (1.4 TB
free) if they are needed.

The files are read without TensorFlow: `tfrecord` and `protobuf` parse the `tf.train.Example`; images
are PNG strings, decoded with Pillow.

## 3. Units and frames (checked on the data)

Each check uses the videos of the first validation file.

- **Object velocity: scene units per second, world frame**, the frame of `positions`. The central
  difference of two positions (frames t - 1 and t + 1, times 6) agrees with `velocities` at frame t with
  a median relative error of 2.2 percent (MOVi-A) and 4.3 percent (MOVi-E), for objects faster than 0.5
  units per second. The forward and the backward difference (times 12) are off by 8 to 11 percent: the
  value is the velocity at the instant of the frame, and gravity and contacts change it within 1/12 s.
- The scene unit is not named in the README (it calls depth values "scene units"). Measured from the
  data: objects in free flight fall with exactly 10.00 units/s^2 (234 frame pairs in MOVi-A, 15 in
  MOVi-E, interquartile range 10.00 to 10.00; frames near a collision left out). Kubric sets the
  gravity to 10, a rounded metre value. So one unit is one metre within 2 percent (9.81 against 10),
  if the authors meant metres. The data cannot tell 1 m from 0.981 m.
- `forward_flow` is in pixels, stored as (dy, dx), uint16 with the range in
  `metadata/forward_flow_range`. Checked: the mean flow over an object mask equals the image motion of
  the object centre (from `image_positions`) with a median gap of 1.0 px (380 cases) read as (dy, dx),
  and 7.0 px read as (dx, dy). The loader returns it as (dx, dy). `backward_flow` is not decoded.
- **Quaternions are (w, x, y, z)**, and the rotation maps camera axes to world axes. With this
  order the camera -Z axis points at the world origin in every frame (cosine 0.99999993 or more), as the
  README says ("always points at the origin").
- **Camera axes:** +Y points to the top of the image, -Z into the scene, and **+X to the right of the
  image**. The README says "positive X values point leftwards"; that does not fit. I projected the
  object positions with x / -z and y / -z and the focal length over the sensor width: with +X to the
  right the projection equals `image_positions` (median error below 1e-4 of the image width); with +X to
  the left it is off by 0.37 to 0.58.
- `image_positions` is (column, row), normalised to (0, 1), row 0 at the top. (`bboxes` is
  [ymin, xmin, ymax, xmax], as the README says.)
- **Field of view in radians:** 0.857556, equal to 2 atan(sensor width / (2 focal length)) =
  2 atan(32 / 70). The README says degrees.
- MOVi-E camera: mean speed 0.90 units per second over 9 videos (0.86 in one, constant within it), mean
  angular velocity 0.09 rad/s. MOVi-A camera: speed 0.
- Most objects in MOVi-E do not move (median speed 0.003 units per second; 90th percentile 2.8). MOVi-E
  has 10 to 20 static objects and 1 to 3 tossed ones (dataset description).
- The camera has no velocity field. The loader takes the derivative of the camera positions (central
  difference, one-sided at the first and the last frame).

## 4. The loader (`movi_loader.py`, test `test_movi_loader.py`)

`load_clip(record, start, n_frames)` gives 2 to 4 frames, the mask of each object (segmentation id i + 1
is instance i), the world velocity, and two forms of the velocity relative to the camera, in camera
axes, and the forward flow in pixels. Two forms of that velocity (`LITERATURE.md` section 9, number 1):

- `vel_cam_translation` = R^T (v_object - v_camera): the camera motion as a translation only.
- `vel_cam_full` = R^T (v_object - v_camera) - w x p_cam, with w the angular velocity of the camera in
  its own axes (from R^T dR/dt): the time derivative of the object position in camera axes.

On MOVi-E (9 videos) the derivative of the object position in camera axes, measured from the positions,
differs from `vel_cam_full` by a median of 0.002 units per second and from `vel_cam_translation` by
0.92.

**Decision, Logan, 2026-12-11: the label is `vel_cam_full`** (key `vel_cam` in `load_clip`). Reason:
the model learns from images, and only this form is the motion that the image shows when the camera
turns. `vel_cam_translation` stays in the output. In the QWM crops the camera does not turn (the crop
has no rotation), so there the two forms are the same. The two forms differ by a median of 0.87 (90th percentile 1.55) units per second, about as much
as the camera speed. So for MOVi-E the rotation term is not small. On MOVi-A the two forms are the same.

Tests (environment `env_baselines`, 7 pass): shapes; one object per pixel; the mask pixel count equals
`visibility`; the units check above for A and E; the two forms agree when the camera is still; and on
MOVi-E `vel_cam_full` matches the measured motion in camera axes at least twice as well as
`vel_cam_translation`; the forward flow follows the objects. The tests skip when the data is missing (`MOVI_DIR` sets the folder).

## 5. Open

- The licence of the data: none exists (section 1). Ask the Kubric authors only if we redistribute.
- `backward_flow` is not decoded.
