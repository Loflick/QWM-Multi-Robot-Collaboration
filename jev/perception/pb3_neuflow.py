"""PB3: the optical flow of NeuFlow v2, pooled over the mask of each object (jev/LOGAN.md section 4).

Run in jev/perception/env_baselines, from the repository root:
    jev/perception/env_baselines/.venv/Scripts/python jev/perception/pb3_neuflow.py --out jev/perception/pb3_neuflow.json
NEUFLOW_DIR is the clone of https://github.com/neufieldrobotics/NeuFlow_v2 (outside git).

Frames come from render.py: a pusher at the centre that does not move, and movers placed by hand
with a constant velocity. Two frames 0.1 s apart. The velocity of a mover is the mean flow over
its exact mask in the first frame, in pixels, divided by 37 pixels per metre and by 0.1 s.
The time covers the steps before the network (to half precision, RGB to BGR, times 255), the
network, and the steps after it (the mean over each mask, to m/s).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
NEUFLOW_DIR = os.environ.get("NEUFLOW_DIR", os.path.join(HERE, "..", "..", "..", "jev_external", "NeuFlow_v2"))
sys.path.insert(0, NEUFLOW_DIR)

from render import DT, PIXELS, SCALE_LOCAL, mover_sdf, pixel_grid, pixel_points, render_crop  # noqa: E402

WEIGHTS = "neuflow_mixed.pth"
SPEEDS = (0.3, 0.6, 0.9, 1.5)
SCENES = 128  # per speed
MOVERS = 3
MOVER_RADIUS = 0.3
WARMUP, REPEATS = 20, 200
SEED = 0


def build(batch: int):
    """The model as infer.py sets it up: fused conv and batch norm, half precision, fixed shape."""
    from NeuFlow.backbone_v7 import ConvBlock
    from NeuFlow.neuflow import NeuFlow

    model = NeuFlow().cuda()
    ck = torch.load(os.path.join(NEUFLOW_DIR, WEIGHTS), map_location="cuda", weights_only=False)
    model.load_state_dict(ck["model"], strict=True)
    for m in model.modules():
        if type(m) is ConvBlock:
            m.conv1 = fuse(m.conv1, m.norm1)
            m.conv2 = fuse(m.conv2, m.norm2)
            delattr(m, "norm1")
            delattr(m, "norm2")
            m.forward = m.forward_fuse
    model.eval().half()
    model.init_bhwd(batch, PIXELS, PIXELS, "cuda")
    return model


def fuse(conv, bn):
    """Copy of fuse_conv_and_bn of NeuFlow_v2/infer.py (that file runs a demo when imported)."""
    fused = torch.nn.Conv2d(conv.in_channels, conv.out_channels, kernel_size=conv.kernel_size,
                            stride=conv.stride, padding=conv.padding, dilation=conv.dilation,
                            groups=conv.groups, bias=True).requires_grad_(False).to(conv.weight.device)
    w_conv = conv.weight.clone().view(conv.out_channels, -1)
    w_bn = torch.diag(bn.weight.div(torch.sqrt(bn.eps + bn.running_var)))
    fused.weight.copy_(torch.mm(w_bn, w_conv).view(fused.weight.shape))
    b_conv = torch.zeros(conv.weight.shape[0], device=conv.weight.device) if conv.bias is None else conv.bias
    b_bn = bn.bias - bn.weight.mul(bn.running_mean).div(torch.sqrt(bn.running_var + bn.eps))
    fused.bias.copy_(torch.mm(w_bn, b_conv.reshape(-1, 1)).reshape(-1) + b_bn)
    return fused


def scenes(n: int, speed: float, gen: torch.Generator):
    """Two scenes 0.1 s apart: robot 0 (pusher) still at the arena centre, movers in the crop."""
    pos = (torch.rand(n, MOVERS, 2, generator=gen) * 2 - 1) * 2.2  # inside the 6.05 m crop
    head = torch.rand(n, MOVERS, generator=gen) * 2 * math.pi
    vel = torch.stack((head.cos(), head.sin()), -1) * speed

    def one(p):
        return {
            "payload": torch.tensor([[4.0, 4.0, 0.0]]).repeat(n, 1),  # out of the crop
            "robot_pos": torch.zeros(n, 1, 2),
            "robot_type": torch.tensor([0]),
            "mover_pos": p,
            "mover_vel": vel,
            "mover_radius": torch.full((n, MOVERS), MOVER_RADIUS),
            "seen_payload": torch.zeros(n, 1, dtype=torch.bool),
            "seen_robot": torch.ones(n, 1, 1, dtype=torch.bool),
            "seen_mover": torch.ones(n, 1, MOVERS, dtype=torch.bool),
        }

    a, b = one(pos), one(pos + vel * DT)
    a, b = ({k: v.cuda() for k, v in s.items()} for s in (a, b))
    return a, b, vel.cuda()


def masks(scene: dict) -> torch.Tensor:
    """Exact pixel masks of each mover in frame 0, [E, M, P, P]."""
    p = pixel_points(scene, 0, pixel_grid("cuda"))
    m = torch.stack([mover_sdf(scene, p, j) < 0 for j in range(MOVERS)], 1)
    return m.reshape(m.shape[0], MOVERS, PIXELS, PIXELS)


def pre(img: torch.Tensor) -> torch.Tensor:
    """[B, 3, H, W] RGB in [0, 1] to the NeuFlow input: BGR in [0, 255], half."""
    return (img.flip(1) * 255).half()


def post(flow: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean flow over each mask, to m/s. flow [B, 2, H, W] in pixels along (column, row) = (+x, +y)."""
    mf = mask.float()
    num = torch.einsum("bmhw,bchw->bmc", mf, flow.float())
    return num / mf.sum((2, 3)).clamp(min=1)[..., None] / SCALE_LOCAL / DT


def velocity_error(model, gen) -> list[dict]:
    rows = []
    for speed in SPEEDS:
        a, b, vel = scenes(SCENES, speed, gen)
        img0, img1, mk = render_crop(a, 0), render_crop(b, 0), masks(a)
        est = []
        with torch.no_grad():
            for i in range(SCENES):
                flow = model(pre(img0[i : i + 1]), pre(img1[i : i + 1]))[-1]
                est.append(post(flow, mk[i : i + 1]))
        est = torch.cat(est)
        ok = mk.flatten(2).sum(-1) > 0
        err = (est - vel).norm(dim=-1)[ok]
        rows.append({"speed_m_s": speed, "pixels_per_step": speed * SCALE_LOCAL * DT, "objects": int(ok.sum()),
                     "mean_error_m_s": float(err.mean()), "median_error_m_s": float(err.median()),
                     "p90_error_m_s": float(err.quantile(0.9)),
                     "mean_speed_estimate_m_s": float(est.norm(dim=-1)[ok].mean())})
        print(f"speed {speed} m/s ({speed * SCALE_LOCAL * DT:.2f} px per step): error mean {err.mean():.3f}, "
              f"median {err.median():.3f}, p90 {err.quantile(0.9):.3f} m/s; "
              f"estimated speed {est.norm(dim=-1)[ok].mean():.3f} m/s")
    return rows


def timing(batch: int, gen) -> dict:
    model = build(batch)
    a, b, _ = scenes(batch, 0.9, gen)
    img0, img1, mk = render_crop(a, 0), render_crop(b, 0), masks(a)
    times = []
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for i in range(WARMUP + REPEATS):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            post(model(pre(img0), pre(img1))[-1], mk)
            e.record()
            torch.cuda.synchronize()
            if i >= WARMUP:
                times.append(s.elapsed_time(e))
    times.sort()
    out = {"batch": batch, "median_ms": times[len(times) // 2], "p90_ms": times[int(0.9 * len(times))],
           "peak_gpu_memory_mib": torch.cuda.max_memory_allocated() / 2**20}
    print(f"batch {batch}: median {out['median_ms']:.2f} ms, p90 {out['p90_ms']:.2f} ms, "
          f"peak memory {out['peak_gpu_memory_mib']:.0f} MiB")
    del model
    torch.cuda.empty_cache()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    gen = torch.Generator().manual_seed(SEED)
    res = {"weights": WEIGHTS, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "timing": [timing(1, gen), timing(6, gen)], "velocity": velocity_error(build(1), gen)}
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(res, fh, indent=2)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
