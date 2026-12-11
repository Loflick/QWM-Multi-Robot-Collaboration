# Outside perception baselines: licence, time, velocity error (task 2 of `jev/LOGAN.md`)

Measured on 2026-12-11 on the second machine: RTX 5090, Windows 11, torch 2.9.0+cu128, Python 3.13.13.
Environment: `jev/perception/env_baselines/` (`pyproject.toml`, `uv.lock`).

| Method | Commit | Licence (code / weights) | Time, batch 1 (ms) | Time, batch 6 (ms) | GPU memory | Velocity error, median (mean) m/s at 0.3 / 0.6 / 0.9 / 1.5 m/s |
|---|---|---|---|---|---|---|
| PB1 RTMDet-Ins-tiny + association + Kalman | `open-mmlab/mmdetection` v3.3.0 `44ebd17b145c2372c4b700bfb9cb20dbd28ab64a`; `open-mmlab/mmcv` v2.1.0 `57c4e25e06e2d4f8a9357c84bcd24089a284dc88` (patched, see below) | Apache-2.0 / no separate licence found for the COCO weights; the repository is Apache-2.0 | 12.81 (p90 13.79) | 33.10 (p90 34.47) | 133 MiB (batch 1), 278 MiB (batch 6) | not measured (COCO weights; needs training on our data) |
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

## PB1: how it was measured (`pb1_rtmdet.py`, result `pb1_rtmdet.json`)

- Config `rtmdet-ins_tiny_8xb32-300e_coco.py`, checkpoint
  `rtmdet-ins_tiny_8xb32-300e_coco_20221130_151727-ec670f7e.pth` (COCO; its SHA-256 starts with
  `ec670f7e`, as its name says). Both outside git (`../jev_external/`).
- One call: the crops (224 x 224, a still pusher, 3 movers and the payload) are resized on the GPU to
  640 x 640 (the test scale of the config), then the data preprocessor of the model, the network, and
  the mmdet post processing (NMS, masks, rescale to 224). Then on the CPU for each robot: the centre of
  each mask with score above 0.3 in metres, a greedy nearest-neighbour association with the tracks of
  the last frame (gate 0.5 m), and one Kalman predict and update per track (q 0.1, r 0.05, named
  constants). Median and 90th percentile of 200 calls after 20 of warm-up, CUDA events.
- Parts of the time (separate run, median): the resize, preprocessor, backbone, neck, and head take
  8.6 ms at batch 1 and 8.6 ms at batch 6. With the mmdet post processing (NMS and masks for each image)
  13.4 ms and 28.5 ms. The association and the Kalman step add the rest (about 4 ms at batch 6, a Python
  loop). So at batch 6 most of the time is the post processing for each image, not the network.
- The COCO weights give 7 detections per image above 0.3 on our crops. They are not trained on these
  frames, so the detections and their count mean nothing; a trained model can have another count, and
  the post processing time depends on it. No velocity error is given for this reason.
- At batch 6 PB1 is at the J1 threshold of 33 ms without any backbone of ours. A batched post
  processing would cut most of the 20 ms; I did not write one.

### The install (`env_baselines/install_pb1.bat`)

The packages are not in `uv.lock`: mmcv 2.1.0 has no wheel for torch 2.9 with Python 3.13, so it is
built from source with the CUDA operators.

- Needs the CUDA toolkit 12.8 (Logan installed it on 2026-12-11, next to 13.2) and the Visual Studio
  2022 Build Tools. torch refuses to build with a toolkit of another major version (13.2).
- `TORCH_CUDA_ARCH_LIST=12.0` (RTX 5090). mmengine 0.10.7, mmdet 3.3.0 from PyPI.
- mmcv needs a patch for this combination (`env_baselines/mmcv-2.1.0-py313.patch`, 5 files):
  - `setup.py`: `get_version` reads `locals()` after `exec`, which fails on Python 3.13 (PEP 667).
  - Four sparse convolution sources (`spconv_utils.h`, `spconv_ops_cuda.cu`, `fused_spconv_ops_cuda.cu`,
    `sparse_pool_ops_cuda.cu`) include `<torch/script.h>`. Under nvcc with MSVC this pulls in
    `torch/csrc/dynamo/compiled_autograd.h`, which fails with `error C2872: 'std': ambiguous symbol`.
    The patch includes `<torch/types.h>` instead, which gives `torch::Tensor`. These are 3D sparse
    convolution operators; RTMDet does not use them. Their behaviour is not tested.
- Check after the build: `mmcv.ops.nms` runs on CUDA tensors.

Earlier on 2026-12-11 this section said that PB1 stopped: the install failed without the CUDA 12.8
toolkit. That was the state before Logan installed it.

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
