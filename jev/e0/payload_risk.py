"""A test without training: does the scripted team need to know where a mover will be, if a touch fails the episode?

Usage: python jev/e0/payload_risk.py --out jev/e0/results/payload_risk_2d.json

This is not E0b. It tests option C of MOVERS.md section 4.1 with the scripted controller of
qwm/scripted.py.

The rule of the task has two forms. The env reports a touch in info["payload_hit"] and does not end
the episode. This script counts the failure.

    any      a mover that touches the payload ends the episode as a failure
    moving   the touch counts only in a step in which the team moves the payload (info["payload_driven"])

The rule of the team: each robot predicts the movers and the payload for `look` steps. The
prediction keeps the angle of the payload and the velocity of each mover. A robot that waits applies
no force to the payload.

    any      The robot compares three plans: go on, go one step and then wait, and wait now. It waits
             when the first two plans lead to a touch and the wait leads to no touch or to a later one.
    moving   The robot waits when one more step of the payload leads to a touch in the next `look` steps.

The beliefs are those of scripted_headroom.py, and "self": what the robot senses itself, with no
message. The simplifications of that file apply here too.

The margin and the look-ahead are selected for each belief on the tuning seeds. The table uses the
report seeds. The measure is the success of the first episode of each env.
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)
from common import write_json  # noqa: E402
from scripted_headroom import RANGES, SPEEDS, mover_belief  # noqa: E402

from qwm.env import EnvConfig, TransportEnv, rect_contact  # noqa: E402
from qwm.scripted import ScriptedController  # noqa: E402

# Candidates for the tuning. With the rule "moving" the payload stops in one step, so the look is short.
MARGINS = {"any": (0.1, 0.3, 0.6), "moving": (0.1, 0.3, 0.5, 0.7, 0.9)}
LOOKS = {"any": (10, 20, 30), "moving": (1, 3)}


def fold(pos: torch.Tensor, limit: float) -> torch.Tensor:
    """Reflect a predicted position at the arena limit, as a mover does."""
    span = 2.0 * limit
    x = torch.remainder(pos + limit, 2.0 * span)
    return torch.where(x > span, 2.0 * span - x, x) - limit


def first_touch(mover_pos, mover_vel, known, payload, heading, travel, cfg: EnvConfig, margin: float) -> torch.Tensor:
    """Return [E, K]: the first future step at which a believed mover touches the payload, or T + 1.

    mover_pos and mover_vel [E, K, M, 2], known [E, K, M], payload [E, 3], heading [E, 2] of unit
    length, and travel [E, T]: the path length of the payload center at each future step.
    """
    e, k, m, _ = mover_pos.shape
    t = travel.shape[1]
    step = torch.arange(1, t + 1, device=travel.device)
    when = (step * cfg.dt)[:, None]
    mover = fold(mover_pos[:, :, :, None, :] + mover_vel[:, :, :, None, :] * when, cfg.arena_half - cfg.mover_radius)
    shift = heading[:, None, :] * travel[..., None]
    # The payload moves by `shift`. The query keeps the payload and moves each mover the other way.
    points = (mover - shift[:, None, None]).reshape(e, k * m * t, 2)
    gap = rect_contact(points, payload, cfg.payload_hx, cfg.payload_hy).sdist.reshape(e, k, m, t)
    touch = (gap < cfg.mover_radius + margin) & known[..., None]
    return torch.where(touch, step.expand(e, k, m, t), torch.full_like(touch, t + 1, dtype=torch.long)).amin(dim=(2, 3))


def wait_for_gap(actions, env: TransportEnv, pos, vel, known, go_vel, margin: float, look: int, rule: str):
    """Return the actions with the force taken out for each robot that waits, and wait [E, K].

    go_vel [E, 2] is the velocity that the payload has if the team goes on.
    """
    cfg = env.cfg
    distance = torch.linalg.vector_norm(env.goal[:, :2] - env.payload[:, :2], dim=-1)
    pace = torch.linalg.vector_norm(go_vel, dim=-1)
    heading = go_vel / pace.clamp(min=1e-9)[:, None]
    when = torch.arange(1, look + 1, device=go_vel.device) * cfg.dt
    full = torch.minimum(pace[:, None] * when, distance[:, None])
    one = full[:, :1].expand(-1, look)
    free = look + 1
    creep = first_touch(pos, vel, known, env.payload, heading, one, cfg, margin)
    if rule == "moving":
        wait = creep < free
    else:
        go = first_touch(pos, vel, known, env.payload, heading, full, cfg, margin)
        stay = first_touch(pos, vel, known, env.payload, heading, torch.zeros_like(full), cfg, margin)
        wait = (go < free) & (creep < free) & ((stay == free) | (stay > go))

    near = rect_contact(env.robot_pos, env.payload, cfg.payload_hx, cfg.payload_hy).sdist <= cfg.contact_dist
    out = actions.clone()
    # A pusher that lets go applies no force. A gripper keeps its latch and pulls with zero force.
    out[..., 2] = torch.where(wait & env.is_pusher, -torch.ones_like(out[..., 2]), out[..., 2])
    still = wait & env.is_gripper & (env.latched | near)
    out[..., :2] = torch.where(still[..., None], torch.zeros_like(out[..., :2]), out[..., :2])
    return out, wait


@torch.no_grad()
def run(cfg: EnvConfig, belief: str, lag: int, envs: int, seed: int, noise: float, margin: float, look: int,
        nominal: float, dev: str, keep: int, rule: str) -> dict:
    env = TransportEnv(envs, device=dev, cfg=cfg, seed=seed)
    torch.manual_seed(seed)
    controller = ScriptedController(env, noise=noise)
    k, m = env.num_robots, env.num_movers
    done, success, touched, late = (torch.zeros(envs, dtype=torch.bool, device=dev) for _ in range(4))
    waits = steps = 0
    past: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    last = env.payload.clone()
    for _ in range(cfg.horizon):
        actions = controller.act()
        if belief != "none" and m:
            pos, vel, known = mover_belief(env, belief, lag, past)
            moved = (env.payload[:, :2] - last[:, :2]) / cfg.dt
            pace = torch.linalg.vector_norm(moved, dim=-1)
            to_goal = env.goal[:, :2] - env.payload[:, :2]
            toward = to_goal / torch.linalg.vector_norm(to_goal, dim=-1, keepdim=True).clamp(min=1e-6)
            # A payload that rests, or that a reset moved, gets the nominal velocity toward the goal.
            real = ((pace > 0.1) & (pace < 3.0))[:, None]
            go_vel = torch.where(real, moved, toward * nominal)
            actions, wait = wait_for_gap(actions, env, pos, vel, known, go_vel, margin, look, rule)
            waits += int((wait & ~done[:, None]).sum())
        if m:
            past.append((env.mover_pos.clone(), env.mover_vel.clone(), env._seen_movers().any(1)))
            past = past[-keep:]
        last = env.payload.clone()
        _, _, terminated, truncated, info = env.step(actions)
        live = ~done
        hit = info["payload_hit"] & live
        if rule == "moving":
            hit = hit & info["payload_driven"]
        first = (terminated | truncated) & live
        success |= first & terminated & ~hit
        touched |= hit
        late |= first & truncated & ~hit
        steps += int(live.sum()) * k
        done |= first | hit
    rate = success.float().mean().item()
    return {
        "success": rate, "se": math.sqrt(max(rate * (1.0 - rate), 1e-9) / envs), "episodes": envs,
        "touched": touched.float().mean().item(), "timeout": late.float().mean().item(),
        "waits_per_100_robot_steps": 100.0 * waits / max(steps, 1),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--envs", type=int, default=1024)
    p.add_argument("--seeds", type=int, nargs="+", default=[1000, 1001, 1002], help="report seeds")
    p.add_argument("--tune-seeds", type=int, nargs="+", default=[2000], help="seeds that select the margin and the look-ahead")
    p.add_argument("--rule", default="moving", choices=["any", "moving"], help="which touch fails the episode")
    p.add_argument("--margins", type=float, nargs="+", default=None, help="metres; candidates for the tuning")
    p.add_argument("--looks", type=int, nargs="+", default=None, help="steps; candidates for the tuning")
    p.add_argument("--limits", action="store_true", help="only the beliefs none and exact")
    p.add_argument("--late", action="store_true", help="the own view of a robot is L steps old too (beliefs late and late_forward)")
    p.add_argument("--movers", type=int, default=4)
    p.add_argument("--noise", type=float, default=0.2)
    p.add_argument("--nominal", type=float, default=0.6, help="m/s; the speed of a payload that starts to move (the measured median)")
    p.add_argument("--horizon", type=int, default=150, help="steps in one episode; the task uses 150")
    p.add_argument("--lags", type=int, nargs="+", default=[4, 8], help="message ages in steps; one step is 0.1 s")
    p.add_argument("--speeds", nargs="+", default=list(SPEEDS), choices=list(SPEEDS))
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="results/payload_risk.json")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        args.envs, args.seeds, args.tune_seeds = 32, [1000], [2000]
    if args.movers < 1:
        sys.exit("--movers must be at least 1. This test is about movers.")
    if min(args.lags) < 1:
        sys.exit(f"A lag must be at least 1, got {args.lags}.")
    if set(args.seeds) & set(args.tune_seeds):
        sys.exit("A report seed must not be a tuning seed. Change --seeds or --tune-seeds.")
    margins = tuple(args.margins or MARGINS[args.rule])
    looks = tuple(args.looks or LOOKS[args.rule])
    if args.smoke:
        margins, looks = margins[:1], looks[:1]
    if min(looks) < 1 or min(margins) < 0.0:
        sys.exit(f"A look-ahead must be at least 1 and a margin must not be negative, got {looks} and {margins}.")

    def pooled(cfg: EnvConfig, belief: str, lag: int, margin: float, look: int, seeds: list[int]) -> dict:
        rows = [run(cfg, belief, lag, args.envs, s, args.noise, margin, look, args.nominal, args.device, max(args.lags), args.rule) for s in seeds]
        n = sum(r["episodes"] for r in rows)
        mean = {key: sum(r[key] for r in rows) / len(rows) for key in ("success", "touched", "timeout", "waits_per_100_robot_steps")}
        return {**mean, "se": math.sqrt(max(mean["success"] * (1.0 - mean["success"]), 1e-9) / n), "episodes": n}

    result = {"args": {**vars(args), "out": os.path.relpath(os.path.abspath(args.out), ROOT)}, "rows": [], "tuning": []}
    reference = pooled(EnvConfig(horizon=args.horizon), "none", 0, 0.0, 1, args.seeds)
    result["rows"].append({"speed": "no movers", "range": "", "belief": "none", "lag": 0, "margin": 0.0, "look": 0, **reference})
    print(f"no movers: success {reference['success']:.3f} (se {reference['se']:.3f})")
    first_range = next(iter(RANGES))
    for speed_name in args.speeds:
        for range_name, mover_range in RANGES.items():
            cfg = EnvConfig(horizon=args.horizon, num_movers=args.movers, mover_speed=SPEEDS[speed_name], mover_range=mover_range)
            cases = [("self", 0)] + [(b, lag) for lag in args.lags for b in ("hold", "forward")]
            if args.late:
                cases = [(b, lag) for lag in args.lags for b in ("late", "late_forward")]
            if args.limits:
                cases = []
            if range_name == first_range:
                cases = [("none", 0), ("exact", 0)] + cases  # these two do not use the range
            for belief, lag in cases:
                margin, look = 0.0, 0
                if belief != "none":
                    tuned = []
                    for mg in margins:
                        for lk in looks:
                            cell = pooled(cfg, belief, lag, mg, lk, args.tune_seeds)
                            tuned.append((cell["success"], mg, lk))
                            result["tuning"].append({"speed": speed_name, "range": range_name, "belief": belief, "lag": lag, "margin": mg, "look": lk, **cell})
                    _, margin, look = max(tuned)
                row = pooled(cfg, belief, lag, margin, max(look, 1), args.seeds)
                shown = "" if belief in ("none", "exact") else range_name
                result["rows"].append({"speed": speed_name, "range": shown, "belief": belief, "lag": lag, "margin": margin, "look": look, **row})
                print(f"{speed_name:5s} {shown:9s} {belief:8s} lag {lag} margin {margin:.1f} look {look:2d}: success {row['success']:.3f} "
                      f"(se {row['se']:.3f}), touched {row['touched']:.3f}, timeout {row['timeout']:.3f}, waits {row['waits_per_100_robot_steps']:.1f}", flush=True)
    write_json(args.out, result)


if __name__ == "__main__":
    main()
