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

## Task 0: what this machine holds (2026-12-11)

See `machine_logan.md`. In short: no run1 checkpoint here. `mjlab` seeds 0, 1, 2 exist in
`results/run0/final_mjlab_s<seed>/`. `import mjlab` works. The obstacle experiment ran as a smoke test
only, so O3 has no answer.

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
  this. The spec says "at the centre of each patch", so I kept it. Decision for Munish.
- The scout crop has no robot at its centre, but robot k is still drawn at its place.
- At a bounce the label velocity (from positions) and `mover_vel` differ. The labels use the
  positions, as the spec says.
