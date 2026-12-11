"""Does a decision that reads a spread in metres gain from a calibrated spread? A scripted test, no training.

Usage: python jev/e0/explore/trust_margin.py <repository root> [--lag 4] [--out file.json]

The task and the wait rule are those of jev/e0/payload_risk.py: rule "moving", 4 fast movers, 3 m range.
A message about a mover is L steps old, and its velocity has noise. For each message the noise level s
is drawn from a range (log-uniform), and the velocity error is Gaussian with that level. The receiver
moves the position forward with the noisy velocity. The error of the moved position then has the
spread sqrt(q^2 + (L * dt * s)^2). q is the part from a change of motion (explore/forward_move_error.log).

The wait rule keeps a margin from each believed mover: margin = base + k * told spread. A mover that
the robot sees itself has the spread zero. The conditions differ only in the told spread of a message:

    none         no spread. One margin for each mover (the base alone).
    constant     the same spread for each message: the root mean square of the true spreads
    calibrated   the true spread of each message
    shuffled     the true spreads, permuted over the messages
    scaled c     the true spread times c

The base and k are selected on a tuning seed, apart for none, constant, and calibrated. The conditions
shuffled and scaled use the base and k of calibrated. The report seeds are others.
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import torch

ROOT = os.path.abspath(sys.argv[1])
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "jev", "e0"))
sys.path.insert(0, ROOT)
from common import write_json  # noqa: E402
from payload_risk import fold  # noqa: E402
from scripted_headroom import mover_belief  # noqa: E402

from qwm.env import EnvConfig, TransportEnv, rect_contact  # noqa: E402
from qwm.scripted import ScriptedController  # noqa: E402

Q = {1: 0.019, 2: 0.052, 4: 0.147, 8: 0.412}      # rms error of the exact forward move of a fast mover, metres
LOOK = 2


def touches(mover_pos, mover_vel, known, margin, payload, heading, travel, cfg: EnvConfig) -> torch.Tensor:
    """Return [E, K]: true where a believed mover comes within its margin of the payload in the next LOOK steps.

    margin [E, K, M] in metres. The payload moves by `travel` [E] along `heading` in the first step and rests then.
    """
    e, k, m, _ = mover_pos.shape
    when = (torch.arange(1, LOOK + 1, device=mover_pos.device) * cfg.dt)[:, None]
    mover = fold(mover_pos[:, :, :, None, :] + mover_vel[:, :, :, None, :] * when, cfg.arena_half - cfg.mover_radius)
    shift = (heading * travel[:, None])[:, None, None, None, :]
    gap = rect_contact((mover - shift).reshape(e, k * m * LOOK, 2), payload, cfg.payload_hx, cfg.payload_hy).sdist.reshape(e, k, m, LOOK)
    return ((gap < cfg.mover_radius + margin[..., None]) & known[..., None]).any(-1).any(-1)


@torch.no_grad()
def run(lag: int, envs: int, seed: int, noise: tuple[float, float], mode: str, base: float, k: float, scale: float = 1.0) -> dict:
    cfg = EnvConfig(num_movers=4, mover_speed=(0.9, 1.5))
    env = TransportEnv(envs, device="cpu", cfg=cfg, seed=seed)
    torch.manual_seed(seed)
    controller = ScriptedController(env, noise=0.2)
    done, success, touched, late = (torch.zeros(envs, dtype=torch.bool) for _ in range(4))
    lo, hi = noise
    mean_square = (hi * hi - lo * lo) / (2.0 * math.log(hi / lo))
    past: list = []
    last = env.payload.clone()
    waits = steps = 0
    for _ in range(cfg.horizon):
        actions = controller.act()
        pos, vel, known = mover_belief(env, "forward", lag, past)
        stale = known & ~env._seen_movers()
        level = torch.exp(torch.rand(stale.shape) * math.log(hi / lo) + math.log(lo))
        error = torch.randn(*stale.shape, 2) * level[..., None] * stale[..., None]
        pos, vel = pos + lag * cfg.dt * error, vel + error
        if mode == "none":
            told = torch.zeros_like(level)
        elif mode == "constant":
            told = torch.full_like(level, math.sqrt(Q[lag] ** 2 + (lag * cfg.dt) ** 2 * mean_square))
        else:
            if mode == "shuffled":
                level = level.flatten()[torch.randperm(level.numel())].view_as(level)
            told = scale * torch.sqrt(Q[lag] ** 2 + (lag * cfg.dt * level) ** 2)
        margin = base + k * told * stale

        moved = (env.payload[:, :2] - last[:, :2]) / cfg.dt
        pace = torch.linalg.vector_norm(moved, dim=-1)
        to_goal = env.goal[:, :2] - env.payload[:, :2]
        distance = torch.linalg.vector_norm(to_goal, dim=-1)
        real = ((pace > 0.1) & (pace < 3.0))[:, None]
        go_vel = torch.where(real, moved, to_goal / distance.clamp(min=1e-6)[:, None] * 0.6)
        speed = torch.linalg.vector_norm(go_vel, dim=-1)
        travel = torch.minimum(speed * cfg.dt, distance)
        wait = touches(pos, vel, known, margin, env.payload, go_vel / speed.clamp(min=1e-9)[:, None], travel, cfg)
        near = rect_contact(env.robot_pos, env.payload, cfg.payload_hx, cfg.payload_hy).sdist <= cfg.contact_dist
        actions = actions.clone()
        actions[..., 2] = torch.where(wait & env.is_pusher, -torch.ones_like(actions[..., 2]), actions[..., 2])
        still = wait & env.is_gripper & (env.latched | near)
        actions[..., :2] = torch.where(still[..., None], torch.zeros_like(actions[..., :2]), actions[..., :2])
        waits += int((wait & ~done[:, None]).sum())

        past.append((env.mover_pos.clone(), env.mover_vel.clone(), env._seen_movers().any(1)))
        past = past[-lag:]
        last = env.payload.clone()
        _, _, terminated, truncated, info = env.step(actions)
        live = ~done
        hit = info["payload_hit"] & info["payload_driven"] & live
        first = (terminated | truncated) & live
        success |= first & terminated & ~hit
        touched |= hit
        late |= first & truncated & ~hit
        steps += int(live.sum()) * env.num_robots
        done |= first | hit
    return {"success": success.float().mean().item(), "touched": touched.float().mean().item(),
            "timeout": late.float().mean().item(), "waits_per_100_robot_steps": 100.0 * waits / max(steps, 1)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("root")
    p.add_argument("--lag", type=int, default=4, choices=sorted(Q))
    p.add_argument("--envs", type=int, default=1024)
    p.add_argument("--seeds", type=int, nargs="+", default=[1000, 1001, 1002])
    p.add_argument("--tune-seed", type=int, default=2000)
    p.add_argument("--noise", type=float, nargs=2, default=[0.05, 1.0], help="range of the velocity noise level, m/s")
    p.add_argument("--out", default="")
    args = p.parse_args()
    if args.tune_seed in args.seeds:
        sys.exit("The tuning seed must not be a report seed.")
    torch.set_num_threads(6)
    noise = (args.noise[0], args.noise[1])

    def pooled(mode, base, k, scale=1.0):
        rows = [run(args.lag, args.envs, s, noise, mode, base, k, scale) for s in args.seeds]
        out = {key: sum(r[key] for r in rows) / len(rows) for key in rows[0]}
        out["se"] = math.sqrt(max(out["success"] * (1 - out["success"]), 1e-9) / (args.envs * len(rows)))
        return out

    grid = {"none": [(b, 0.0) for b in (0.1, 0.2, 0.3, 0.5, 0.8)],
            "constant": [(b, k) for b in (0.1, 0.2) for k in (0.5, 1.0, 2.0, 3.0)],
            "calibrated": [(b, k) for b in (0.1, 0.2) for k in (0.5, 1.0, 2.0, 3.0)]}
    result = {"args": vars(args) | {"root": "."}, "tuning": [], "rows": []}
    best = {}
    for mode, cells in grid.items():
        scored = []
        for base, k in cells:
            r = run(args.lag, args.envs, args.tune_seed, noise, mode, base, k)
            scored.append((r["success"], base, k))
            result["tuning"].append({"mode": mode, "base": base, "k": k, **r})
        _, base, k = max(scored)
        best[mode] = (base, k)
    cases = [("none", 1.0), ("constant", 1.0), ("calibrated", 1.0), ("shuffled", 1.0), ("scaled", 0.3), ("scaled", 3.0)]
    for mode, scale in cases:
        base, k = best[mode if mode in best else "calibrated"]
        r = pooled("calibrated" if mode == "scaled" else mode, base, k, scale)
        name = f"scaled {scale}" if mode == "scaled" else mode
        result["rows"].append({"mode": name, "base": base, "k": k, **r})
        print(f"lag {args.lag} {name:11s} base {base:.1f} k {k:.1f}: success {r['success']:.3f} (se {r['se']:.3f}), "
              f"touched {r['touched']:.3f}, timeout {r['timeout']:.3f}, waits {r['waits_per_100_robot_steps']:.1f}", flush=True)
    if args.out:
        write_json(args.out, result)


if __name__ == "__main__":
    main()
