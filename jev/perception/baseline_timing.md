# Outside perception baselines: licence, time, velocity error (task 2 of `jev/LOGAN.md`)

Measured on 2026-12-11 on the second machine: RTX 5090, Windows 11, torch 2.9.0+cu128, Python 3.13.13.
Environment: `jev/perception/env_baselines/` (`pyproject.toml`, `uv.lock`).

| Method | Commit | Licence (code / weights) | Time, batch 1 (ms) | Time, batch 6 (ms) | GPU memory | Velocity error, median (mean) m/s at 0.3 / 0.6 / 0.9 / 1.5 m/s |
|---|---|---|---|---|---|---|
| PB1 RTMDet-Ins-tiny + association + Kalman | not installed | Apache-2.0 / Apache-2.0 (from `LOGAN.md` section 8, not checked here) | not measured | not measured | not measured | not measured |
| PB3 NeuFlow v2, flow pooled over the exact mask | `neufieldrobotics/NeuFlow_v2` `204b5e3744461d90303b9ff82caa7a1bb56a2ca2` | Apache-2.0 / Apache-2.0 (`LICENSE` of the repository; the weights `neuflow_mixed.pth` ship in the same repository) | 10.57 (p90 11.63) | 10.69 (p90 11.75) | 70 MiB (batch 1), 111 MiB (batch 6) | 0.088 (0.113) / 0.141 (0.202) / 0.168 (0.288) / 0.192 (0.349) |

The threshold of J1 is 33 ms for one frame, backbone included.

## PB3: how it was measured (`pb3_neuflow.py`, result `pb3_neuflow.json`)

- The model is set up as in `infer.py` of the repository: `neuflow_mixed.pth`, convolution and batch
  norm fused, half precision, `init_bhwd` once for each batch size, input 224 by 224.
- Frames: `render.py` crops of a pusher that does not move, with 3 movers of radius 0.3 m placed by
  hand in the crop, each with a constant velocity at a random heading. Two frames 0.1 s apart.
- Time: one call is the steps before the network (RGB to BGR, times 255, to half), the network on
  the pair, and the steps after it (the mean flow over each exact mover mask, to m/s). Median and
  90th percentile of 200 calls after 20 calls of warm-up, CUDA events. Batch 6 is six image pairs in
  one call (one team). The rendering is not in the time.
- Batch 1 and batch 6 take the same time: at this size the call is bound by its latency, not by the
  work.
- GPU memory is the peak of the torch allocator. It does not hold the CUDA context.
- A first run while E0a used the same GPU gave a median of 16 ms and a 90th percentile of 42 to 51 ms.
  The table holds the second run on a free GPU.
- Velocity error: 128 scenes for each speed, 3 movers each, the norm of (estimate minus truth) for
  each mover with a non-empty mask. The robot does not move, so the relative velocity is the mover
  velocity.

What the numbers show: the flow underestimates the speed. The mean estimated speed is 0.22, 0.46,
0.72, and 1.37 m/s for true speeds of 0.3, 0.6, 0.9, and 1.5 m/s. The movers are discs of one flat
colour on a flat background, so the flow inside a disc is not observed and must be filled in from
its edge. The 90th percentile of the error is 0.24 to 0.94 m/s.

## PB1: why it stopped

`LOGAN.md` section 4: "If the mmdetection packages do not install with torch 2.9 and Python 3.13,
stop and report." They do not install on this machine:

- `mmengine` (from 0.7.1 to below 1.0.0) installs.
- `mmcv` from 2.0.0rc4 to below 2.2.0 (the range of mmdet 3.3.0) has no wheel for torch 2.9 or for
  Python 3.13. The install builds mmcv 2.1.0 from source.
- The source build fails first in its `setup.py` on `ModuleNotFoundError: No module named
  'pkg_resources'` (setuptools 81 and later removed it). I did not run the build again with an older
  setuptools, because of the next point.
- The build of the CUDA operators needs a CUDA toolkit with the major version of torch (12.x). This
  machine has the CUDA toolkit 13.2 only. `torch.utils.cpp_extension` raises an error when the major
  versions differ (`cuda_ver.major != torch_cuda_version.major`). A CUDA 12.8 toolkit needs an
  install with administrator rights, which I did not do.
- RTMDet-Ins needs the mmcv operators (for example the NMS) on the GPU, so the `mmcv-lite` package
  (no operators) is no way around this.

Options for a decision (I did none of them): install the CUDA 12.8 toolkit and build mmcv 2.1.0;
use an older torch and Python only in this environment (then the time is not measured with the
torch of the project); or another detector, which `LOGAN.md` says needs a decision.

## Kalman filter (`kalman_nees.py`, result `kalman_nees.json`)

The filter of PB1 alone, without a detector: state (x, y, vx, vy), DCWNA motion model with spectral
density q (`jev/literature/full/C3.md` section 0), position measurements with noise r, a start from
two measurements, Joseph form update. 2,000 tracks of 60 steps at 0.1 s, true speed 0.3 to 1.5 m/s,
the mean NEES over steps 10 to 59. The 95 percent band of the mean of one step is 4 +- 0.12 for the
full state and 2 +- 0.09 for the velocity block.

| Setting | True q | True r (m) | Filter q | Filter r (m) | NEES, full (expected 4) | NEES, velocity (expected 2) | Velocity RMSE at the last step (m/s) |
|---|---|---|---|---|---|---|---|
| matched, no process noise | 0 | 0.05 | 0 | 0.05 | 4.04 | 1.98 | 0.005 |
| matched, q 0.1 | 0.1 | 0.05 | 0.1 | 0.05 | 3.96 | 1.98 | 0.229 |
| matched, q 1.0 | 1.0 | 0.05 | 1.0 | 0.05 | 4.00 | 2.00 | 0.522 |
| filter q 0.1 on constant velocity | 0 | 0.05 | 0.1 | 0.05 | 2.14 | 0.57 | 0.124 |
| filter q 1.0 on constant velocity | 0 | 0.05 | 1.0 | 0.05 | 2.23 | 0.61 | 0.292 |
| filter r x0.5 | 0 | 0.05 | 0 | 0.025 | 16.28 | 7.94 | 0.005 |
| filter r x2 | 0 | 0.05 | 0 | 0.10 | 1.01 | 0.50 | 0.005 |
| matched, r 0.15 (noisy detector) | 0 | 0.15 | 0 | 0.15 | 3.96 | 2.00 | 0.016 |

On tracks with a constant velocity and a known noise, the matched filter is consistent: mean NEES
4.04 (full) and 1.98 (velocity). A filter q above the truth gives a NEES below the expected value
(over-cautious); a filter r below the truth gives a NEES far above it (over-confident). The noise
settings are named constants in `kalman_nees.py` (`SETTINGS`).
