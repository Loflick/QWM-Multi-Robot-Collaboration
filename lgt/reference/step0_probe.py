"""Reference for step 0 of the gate: do frozen backbone features hold the scene? CPU tested at
small scale. Usage, from lgt/: uv run python reference/step0_probe.py <timm name> <form> <num scenes> [grids...]

It renders random scenes in chunks, runs a frozen timm backbone, pools the patch tokens to G x G
cells (adaptive average pooling, so G does not have to divide the token grid), reduces each cell
to 64 channels with a PCA fit on the first half, and fits probes to the box and robot position on
the first half. It reports the error on the second half.
"""
from __future__ import annotations

import json
import math
import sys
import time

import timm
import torch

from lgt.lock import check_environment, load_backbone

from render import render
from sim import SimConfig

CHANNELS = 64


def scenes(n: int, cfg: SimConfig, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Box pose and robot position, independent, the robot outside the box."""
    box = torch.cat(((torch.rand(n, 2, generator=gen) * 2 - 1) * cfg.spawn_limit,
                     (torch.rand(n, 1, generator=gen) * 2 - 1) * math.pi), -1)
    limit = cfg.arena_half - cfg.robot_radius
    robot = (torch.rand(n, 2, generator=gen) * 2 - 1) * limit
    for _ in range(64):
        bad = (robot - box[:, :2]).norm(dim=-1) < 1.2
        if not bad.any():
            return box, robot
        robot[bad] = (torch.rand(int(bad.sum()), 2, generator=gen) * 2 - 1) * limit
    raise RuntimeError("no free robot pose in 64 draws; check SimConfig.")


@torch.no_grad()
def token_grid(model: torch.nn.Module, img: torch.Tensor) -> torch.Tensor:
    """Images [B, 3, P, P] in [0, 1] -> patch features [B, H, W, D]."""
    data = timm.data.resolve_model_data_config(model)
    mean = torch.tensor(data["mean"], device=img.device).view(1, 3, 1, 1)
    std = torch.tensor(data["std"], device=img.device).view(1, 3, 1, 1)
    f = model.forward_features((img - mean) / std)
    if f.dim() == 4:                                   # convolution: [B, D, H, W]
        return f.permute(0, 2, 3, 1)
    f = f[:, getattr(model, "num_prefix_tokens", 0):]  # transformer: drop class and register tokens
    side = math.isqrt(f.shape[1])
    if side * side != f.shape[1]:
        raise ValueError(f"{f.shape[1]} patch tokens do not form a square grid.")
    return f.reshape(f.shape[0], side, side, f.shape[-1])


def pooled(f: torch.Tensor, g: int) -> torch.Tensor:
    return torch.nn.functional.adaptive_avg_pool2d(f.permute(0, 3, 1, 2), g).permute(0, 2, 3, 1)


def ridge(x, y, xt, lam=10.0):
    mu, sd = x.mean(0), x.std(0).clamp(min=1e-6)
    x, xt, ym = (x - mu) / sd, (xt - mu) / sd, y.mean(0)
    w = torch.linalg.solve(x.T @ x + lam * torch.eye(x.shape[1]), x.T @ (y - ym))
    return xt @ w + ym


def mlp(x, y, xt, steps=3000, seed=0):
    gen = torch.Generator().manual_seed(seed)
    mu, sd = x.mean(0), x.std(0).clamp(min=1e-6)
    x, xt = (x - mu) / sd, (xt - mu) / sd
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 256), torch.nn.ReLU(), torch.nn.Linear(256, 256),
                              torch.nn.ReLU(), torch.nn.Linear(256, y.shape[1]))
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    for _ in range(steps):
        idx = torch.randint(0, x.shape[0], (256,), generator=gen)
        loss = torch.nn.functional.mse_loss(net(x[idx]), y[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return net(xt)


def main() -> None:
    name, form, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    grids = [int(g) for g in sys.argv[4:]] or [4, 8]
    cfg, gen = SimConfig(), torch.Generator().manual_seed(0)
    torch.manual_seed(0)  # weight init of the probe only
    versions = check_environment()
    model = load_backbone(name)
    box, robot = scenes(n, cfg, gen)
    t0, parts = time.time(), {g: [] for g in grids}
    native = None
    for i in range(0, n, 64):                          # render and encode in chunks
        f = token_grid(model, render(box[i:i + 64], robot[i:i + 64], form, cfg))
        native = list(f.shape[1:])
        for g in grids:
            parts[g].append(pooled(f, g).half())
    report = {"versions": versions, "backbone": name, "form": form, "scenes": n, "token_grid": native[:2], "token_width": native[2],
              "prefix_tokens": int(getattr(model, "num_prefix_tokens", 0)),
              "images_per_second": round(n / (time.time() - t0), 1), "arena_half": cfg.arena_half, "grids": {}}
    half = n // 2
    for g in grids:
        p = torch.cat(parts[g]).float()                # [N, g, g, D]
        cells = p[:half].reshape(-1, p.shape[-1])
        mu = cells.mean(0)
        _, _, v = torch.pca_lowrank(cells - mu, q=CHANNELS, center=False, niter=4)
        x = ((p - mu) @ v).reshape(n, -1)
        row = {"feature_dim": x.shape[1]}
        for target, y in (("box", box[:, :2]), ("robot", robot)):
            er = (ridge(x[:half], y[:half], x[half:]) - y[half:]).norm(dim=-1)
            em = (mlp(x[:half], y[:half], x[half:]) - y[half:]).norm(dim=-1)
            row[target] = {"ridge_median_m": round(er.median().item(), 3), "mlp_median_m": round(em.median().item(), 3),
                           "mlp_p90_m": round(em.quantile(0.9).item(), 3)}
        sx = torch.sin(box[:, 2:3]); cx = torch.cos(box[:, 2:3])
        ang = mlp(x[:half], torch.cat((torch.sin(2 * box[:half, 2:3]), torch.cos(2 * box[:half, 2:3])), -1), x[half:])
        true2 = 2 * box[half:, 2]
        err = torch.atan2(torch.sin(torch.atan2(ang[:, 0], ang[:, 1]) - true2), torch.cos(torch.atan2(ang[:, 0], ang[:, 1]) - true2)).abs() / 2
        row["box_angle_mlp_median_rad"] = round(err.median().item(), 3)
        report["grids"][str(g)] = row
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
