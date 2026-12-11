"""Sample frames and the render time (jev/LOGAN.md section 3.4).

Run from the repository root: python jev/perception/make_samples.py
Writes jev/perception/sample_frames.png and prints the time to render 256 crops on the GPU.
"""
from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [HERE, ROOT]

from labels import labels  # noqa: E402
from qwm.env import EnvConfig, TransportEnv  # noqa: E402
from render import PIXELS, render_crop  # noqa: E402

GRID = 16
SEED = 0
PATCH_EDGE = {1: "white", 2: "cyan", 3: "magenta"}


def env_scenes(n: int, device: str, steps: int = 12):
    """Two scenes 0.1 s apart from the 2d env with 4 fast movers, random actions."""
    env = TransportEnv(n, device=device, cfg=EnvConfig(num_movers=4, mover_speed=(0.9, 1.5)), seed=SEED)
    env.reset()
    g = torch.Generator(device=device).manual_seed(SEED)
    for _ in range(steps):
        prev = {k: v.clone() for k, v in env.state().items()}
        env.step(torch.rand(n, env.num_robots, 3, generator=g, device=device) * 2 - 1)
    return env.state(), prev


def figure(path: str) -> None:
    now, prev = env_scenes(64, "cpu")
    k_all = now["robot_pos"].shape[1]
    picks, e = [], 0  # 8 (scene, robot) pairs, every robot type, scenes with something seen
    while len(picks) < 8 and e < 64:
        k = len(picks) % k_all
        seen = now["seen_mover"][e, k].any() or now["seen_payload"][e, k]
        if seen:
            picks.append((e, k))
        e += 1
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.6))
    step = PIXELS / GRID
    for ax, (e, k) in zip(axes.flat, picks):
        one = lambda s: {key: (v if key == "robot_type" else v[e : e + 1]) for key, v in s.items()}  # noqa: E731
        img = render_crop(one(now), k)[0].permute(1, 2, 0).numpy()
        lab = labels(one(now), one(prev), k, GRID)
        ax.imshow(img, origin="lower", extent=(0, PIXELS, 0, PIXELS))
        pt = lab["patch_type"][0]
        for r in range(GRID):
            for c in range(GRID):
                t = int(pt[r, c])
                if t:
                    ax.add_patch(plt.Rectangle((c * step, r * step), step, step, fill=False,
                                               edgecolor=PATCH_EDGE[t], linewidth=0.8))
        kind = ["pusher", "gripper", "scout"][int(now["robot_type"][k])]
        ax.set_title(f"scene {e}, robot {k} ({kind})", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Crops of the 2d env with 4 movers (0.9 to 1.5 m/s). Patch type, grid 16, rule cover: "
                 "white payload, cyan teammate, magenta mover. +y is up.", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    print(f"wrote {path}")


def timing() -> None:
    now, _ = env_scenes(256, "cuda")
    for k in (0, now["robot_pos"].shape[1] - 1):
        for _ in range(10):
            render_crop(now, k)
        torch.cuda.synchronize()
        times = []
        for _ in range(50):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            render_crop(now, k)
            b.record()
            torch.cuda.synchronize()
            times.append(a.elapsed_time(b))
        times.sort()
        kind = ["pusher", "gripper", "scout"][int(now["robot_type"][k])]
        print(f"render 256 crops, robot {k} ({kind}), {now['robot_pos'].shape[1]} robots, 4 movers: "
              f"median {times[25]:.2f} ms, min {times[0]:.2f} ms, max {times[-1]:.2f} ms "
              f"on {torch.cuda.get_device_name(0)}")


if __name__ == "__main__":
    figure(os.path.join(HERE, "sample_frames.png"))
    timing()
