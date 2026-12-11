"""PB1: RTMDet-Ins-tiny, then association, then a constant velocity Kalman filter per object
(jev/LOGAN.md section 4). Time only: the weights are the COCO weights, as LOGAN.md allows.

Run in jev/perception/env_baselines, from the repository root:
    jev/perception/env_baselines/.venv/Scripts/python jev/perception/pb1_rtmdet.py --out jev/perception/pb1_rtmdet.json
MMDET_DIR is the clone of open-mmlab/mmdetection at v3.3.0, RTMDET_CKPT the COCO checkpoint (both outside git).

One call: the frames of the batch (render.py crops, 224 x 224) are resized on the GPU to 640 x 640
(the test scale of the config), go through the data preprocessor of the model (mean, std, BGR to
RGB) and the network with its post processing (NMS, masks at 640). Then, on the CPU: the centre of
each mask in metres, a greedy nearest-neighbour association with the tracks of the last frame
(gate GATE_M), and one Kalman predict and update per track (kalman_nees.model).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
EXT = os.path.join(HERE, "..", "..", "..", "jev_external")
MMDET_DIR = os.environ.get("MMDET_DIR", os.path.join(EXT, "mmdetection-3.3.0"))
CONFIG = os.path.join(MMDET_DIR, "configs", "rtmdet", "rtmdet-ins_tiny_8xb32-300e_coco.py")
CKPT = os.environ.get("RTMDET_CKPT", os.path.join(EXT, "weights", "rtmdet-ins_tiny_8xb32-300e_coco_20221130_151727-ec670f7e.pth"))

from kalman_nees import H, model  # noqa: E402
from render import DT, PIXELS, SCALE_LOCAL, render_crop  # noqa: E402

INPUT = 640
SCORE_MIN = 0.3
GATE_M = 0.5
Q_FILTER, R_FILTER = 0.1, 0.05  # named noise settings of the filter (m^2/s^3, m)
WARMUP, REPEATS = 20, 200
MOVERS = 3
SEED = 0


def frames(batch: int, gen: torch.Generator) -> torch.Tensor:
    """Crops of a still pusher with MOVERS movers at 0.9 m/s, [B, 3, 224, 224] on the GPU."""
    pos = (torch.rand(batch, MOVERS, 2, generator=gen) * 2 - 1) * 2.2
    s = {
        "payload": torch.tensor([[1.2, -1.0, 0.3]]).repeat(batch, 1),
        "robot_pos": torch.zeros(batch, 1, 2),
        "robot_type": torch.tensor([0]),
        "mover_pos": pos,
        "mover_vel": torch.zeros(batch, MOVERS, 2),
        "mover_radius": torch.full((batch, MOVERS), 0.3),
        "seen_payload": torch.ones(batch, 1, dtype=torch.bool),
        "seen_robot": torch.ones(batch, 1, 1, dtype=torch.bool),
        "seen_mover": torch.ones(batch, 1, MOVERS, dtype=torch.bool),
    }
    return render_crop({k: v.cuda() for k, v in s.items()}, 0)


class Tracker:
    """Tracks of one robot: greedy association by distance, then a Kalman step."""

    def __init__(self):
        self.f, self.q = model(Q_FILTER)
        self.r = R_FILTER**2 * np.eye(2)
        self.x = np.zeros((0, 4))
        self.p = np.zeros((0, 4, 4))

    def step(self, z: np.ndarray) -> None:
        x = self.x @ self.f.T
        p = self.f @ self.p @ self.f.T + self.q
        used = np.zeros(len(z), bool)
        for i in range(len(x)):
            if not len(z):
                break
            d = np.linalg.norm(z - x[i, :2], axis=1) + used * 1e9
            j = int(d.argmin())
            if d[j] > GATE_M:
                continue
            used[j] = True
            s = H @ p[i] @ H.T + self.r
            g = p[i] @ H.T @ np.linalg.inv(s)
            x[i] = x[i] + g @ (z[j] - x[i, :2])
            p[i] = (np.eye(4) - g @ H) @ p[i]
        new = z[~used]
        x0 = np.concatenate([new, np.zeros_like(new)], 1)
        p0 = np.broadcast_to(np.diag([R_FILTER**2] * 2 + [1.0, 1.0]), (len(new), 4, 4))
        self.x, self.p = np.concatenate([x, x0]), np.concatenate([p, p0])


def build():
    from mmdet.apis import init_detector
    from mmdet.utils import register_all_modules

    register_all_modules()
    return init_detector(CONFIG, CKPT, device="cuda")


def call(det, img: torch.Tensor, trackers: list[Tracker]) -> int:
    from mmdet.structures import DetDataSample

    b = img.shape[0]
    x = F.interpolate(img, size=(INPUT, INPUT), mode="bilinear", align_corners=False)
    x = (x.flip(1) * 255).round()  # the model takes BGR 0..255 and converts it itself
    metas = [DetDataSample(metainfo={"img_shape": (INPUT, INPUT), "ori_shape": (PIXELS, PIXELS),
                                     "scale_factor": (INPUT / PIXELS, INPUT / PIXELS), "pad_shape": (INPUT, INPUT),
                                     "batch_input_shape": (INPUT, INPUT)}) for _ in range(b)]
    data = det.data_preprocessor({"inputs": list(x), "data_samples": metas}, False)
    with torch.no_grad():
        out = det.predict(data["inputs"], data["data_samples"], rescale=True)
    n = 0
    for k, res in enumerate(out):
        inst = res.pred_instances
        keep = inst.scores > SCORE_MIN
        masks = inst.masks[keep]  # [N, 224, 224] at the crop size after rescale
        if len(masks):
            ys, xs = torch.meshgrid(torch.arange(PIXELS, device=masks.device), torch.arange(PIXELS, device=masks.device), indexing="ij")
            area = masks.sum((1, 2)).clamp(min=1)
            c = torch.stack(((masks * xs).sum((1, 2)) / area, (masks * ys).sum((1, 2)) / area), 1)
            z = ((c + 0.5 - PIXELS / 2) / SCALE_LOCAL).cpu().numpy()
        else:
            z = np.zeros((0, 2))
        trackers[k].step(z)
        n += len(z)
    return n


def timing(det, batch: int, gen) -> dict:
    img = frames(batch, gen)
    trackers = [Tracker() for _ in range(batch)]
    torch.cuda.reset_peak_memory_stats()
    times, dets = [], []
    for i in range(WARMUP + REPEATS):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        n = call(det, img, trackers)
        e.record()
        torch.cuda.synchronize()
        if i >= WARMUP:
            times.append(s.elapsed_time(e))
            dets.append(n)
    times.sort()
    out = {"batch": batch, "median_ms": times[len(times) // 2], "p90_ms": times[int(0.9 * len(times))],
           "peak_gpu_memory_mib": torch.cuda.max_memory_allocated() / 2**20,
           "detections_per_call_mean": float(np.mean(dets))}
    print(f"batch {batch}: median {out['median_ms']:.2f} ms, p90 {out['p90_ms']:.2f} ms, peak memory "
          f"{out['peak_gpu_memory_mib']:.0f} MiB, detections per call {out['detections_per_call_mean']:.1f} "
          f"(COCO weights; not trained on these frames)")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    gen = torch.Generator().manual_seed(SEED)
    det = build()
    res = {"config": os.path.basename(CONFIG), "checkpoint": os.path.basename(CKPT), "input": INPUT,
           "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "timing": [timing(det, 1, gen), timing(det, 6, gen)]}
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(res, fh, indent=2)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
