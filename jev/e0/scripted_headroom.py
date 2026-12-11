"""A test without training: does the scripted team need to know where a mover is now?

Usage: python jev/e0/scripted_headroom.py --out jev/e0/results/scripted_headroom.json

This is not E0b. E0b trains QWM. This test asks a smaller question first, with the scripted
controller of qwm/scripted.py and one added rule: a robot steps aside when it believes that a mover
comes within a margin in the next steps. The rule gets one of these beliefs about each mover:

    none      the robot does not step aside
    exact     the true position and velocity of each mover at this step (the upper limit)
    hold      a mover that the robot sees itself: exact. Another mover: the position and the
              velocity of L steps ago, as a teammate saw it then
    forward   as hold, and the old position is moved forward by L steps with the old velocity

With --late the delay enters the own view of a robot too (a perception that needs L steps):

    late          each robot knows a mover only as the team saw it L steps ago
    late_forward  as late, and the old position is moved forward by L steps with the old velocity

"hold" against "forward" is the gain from a forward move of a stale message with an exact velocity.
"none" against "exact" is the most that any knowledge of the movers can give this controller.

Simplifications, stated because they favour the messages: a message about a mover exists if any
teammate saw the mover L steps ago. The range and the occlusion of the message link are not applied.
The velocity in a message is exact.

The measure is the success of the first episode of each env, as in qwm/evaluate.py.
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

from qwm.env import EnvConfig, TransportEnv, rect_contact  # noqa: E402
from qwm.scripted import ScriptedController  # noqa: E402

LAGS = (1, 2, 4, 8)
SPEEDS = {"slow": (0.3, 0.6), "fast": (0.9, 1.5)}
RANGES = {"R1 (3 m)": (0.0, 0.0, 0.0), "R2 (1 m)": (1.0, 1.0, 15.0)}


def step_aside(actions, robot_pos, mover_pos, mover_vel, known, cfg: EnvConfig, margin: float, look: int,
               may=None, let_go: bool = True):
    """Replace the action of each robot that believes a mover comes within `margin` in `look` steps.

    actions [E, K, 3], robot_pos [E, K, 2], the belief mover_pos and mover_vel [E, K, M, 2], and
    known [E, K, M]. The robot moves at full speed across the path of the nearest such mover, away
    from that path. With `let_go` it also lets go of the payload. `may` [E, K] names the robots that
    the rule applies to; None means each robot.
    """
    own_vel = actions[..., :2] * cfg.v_max
    rel_pos = mover_pos - robot_pos[:, :, None, :]
    rel_vel = mover_vel - own_vel[:, :, None, :]
    speed2 = (rel_vel * rel_vel).sum(-1).clamp(min=1e-9)
    when = (-(rel_pos * rel_vel).sum(-1) / speed2).clamp(0.0, look * cfg.dt)
    nearest = torch.linalg.vector_norm(rel_pos + rel_vel * when[..., None], dim=-1)
    nearest = torch.where(known, nearest, torch.full_like(nearest, math.inf))
    pick = nearest.argmin(-1, keepdim=True)
    danger = nearest.gather(2, pick).squeeze(2) < margin

    index = pick[..., None].expand(-1, -1, 1, 2)
    to_robot = -rel_pos.gather(2, index).squeeze(2)
    vel = mover_vel.gather(2, index).squeeze(2)
    pace = torch.linalg.vector_norm(vel, dim=-1, keepdim=True)
    along = vel / pace.clamp(min=1e-9)
    across = torch.stack((-along[..., 1], along[..., 0]), dim=-1)
    side = (to_robot * across).sum(-1, keepdim=True)
    escape = across * torch.where(side >= 0.0, torch.ones_like(side), -torch.ones_like(side))
    # A mover that stands still has no path. The robot moves straight away from it.
    away = to_robot / torch.linalg.vector_norm(to_robot, dim=-1, keepdim=True).clamp(min=1e-9)
    escape = torch.where(pace > 1e-3, escape, away)
    control = -torch.ones_like(escape[..., :1]) if let_go else actions[..., 2:]
    aside = torch.cat((escape, control), dim=-1)
    if may is not None:
        danger = danger & may
    return torch.where(danger[..., None], aside, actions), danger


def mover_belief(env: TransportEnv, belief: str, lag: int, past: list):
    """Return what each robot believes about each mover: pos and vel [E, K, M, 2], known [E, K, M].

    `past` holds (mover_pos, mover_vel, seen by a robot or more) of the earlier steps, the newest
    last. The belief "self" is what the robot senses itself, with no message.
    """
    k = env.num_robots
    pos = env.mover_pos[:, None].expand(-1, k, -1, -1)
    vel = env.mover_vel[:, None].expand(-1, k, -1, -1)
    if belief == "exact":
        return pos, vel, torch.ones(pos.shape[:3], dtype=torch.bool, device=pos.device)
    sees = env._seen_movers()
    if belief in ("late", "late_forward"):
        # The own view is as old as a message: each robot knows only what the team saw L steps ago.
        if len(past) < lag:
            return pos, vel, torch.zeros_like(sees)
        old_pos, old_vel, old_seen = past[-lag]
        if belief == "late_forward":
            old_pos = old_pos + lag * env.cfg.dt * old_vel
        everyone = (-1, k, -1, -1)
        return old_pos[:, None].expand(everyone), old_vel[:, None].expand(everyone), old_seen[:, None, :].expand(-1, k, -1)
    if belief == "self" or len(past) < lag:
        return pos, vel, sees
    old_pos, old_vel, old_seen = past[-lag]
    if belief == "forward":
        old_pos = old_pos + lag * env.cfg.dt * old_vel
    told = old_seen[:, None, :].expand(-1, k, -1) & ~sees
    pos = torch.where(told[..., None], old_pos[:, None].expand(-1, k, -1, -1), pos)
    vel = torch.where(told[..., None], old_vel[:, None].expand(-1, k, -1, -1), vel)
    return pos, vel, sees | told


@torch.no_grad()
def run(cfg: EnvConfig, belief: str, lag: int, envs: int, seed: int, noise: float, margin: float, look: int, dev: str,
        who: str = "all", let_go: bool = True, keep: int = max(LAGS)) -> dict:
    env = TransportEnv(envs, device=dev, cfg=cfg, seed=seed)
    torch.manual_seed(seed)
    controller = ScriptedController(env, noise=noise)
    k, m = env.num_robots, env.num_movers
    done = torch.zeros(envs, dtype=torch.bool, device=dev)
    success = torch.zeros(envs, dtype=torch.bool, device=dev)
    hits = steps = asides = 0
    past: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for _ in range(cfg.horizon):
        actions = controller.act()
        if belief != "none" and m:
            pos, vel, known = mover_belief(env, belief, lag, past)
            may = None
            if who == "free":
                # A robot that works on the payload stays there and takes the hit.
                reach = rect_contact(env.robot_pos, env.payload, cfg.payload_hx, cfg.payload_hy).sdist
                may = ~env.latched & (reach > cfg.contact_dist)
            actions, danger = step_aside(actions, env.robot_pos, pos, vel, known, cfg, margin, look, may, let_go)
            asides += int((danger & ~done[:, None]).sum())
        if m:
            past.append((env.mover_pos.clone(), env.mover_vel.clone(), env._seen_movers().any(1)))
            past = past[-keep:]
        _, _, terminated, truncated, info = env.step(actions)
        live = ~done
        hits += int((info["mover_hit"] & live[:, None]).sum())
        steps += int(live.sum()) * k
        first = (terminated | truncated) & live
        success |= first & terminated
        done |= first
    rate = success.float().mean().item()
    return {
        "success": rate, "se": math.sqrt(max(rate * (1.0 - rate), 1e-9) / envs), "episodes": envs,
        "hits_per_100_robot_steps": 100.0 * hits / max(steps, 1),
        "asides_per_100_robot_steps": 100.0 * asides / max(steps, 1),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--envs", type=int, default=1024)
    p.add_argument("--seeds", type=int, nargs="+", default=[1000, 1001, 1002])
    p.add_argument("--movers", type=int, default=4)
    p.add_argument("--stun", type=int, default=10)
    p.add_argument("--noise", type=float, default=0.2)
    p.add_argument("--margin", type=float, default=0.65, help="metres; the reach of a mover is 0.5")
    p.add_argument("--look", type=int, default=6, help="steps that the rule looks ahead")
    p.add_argument("--who", default="all", choices=["all", "free"], help="free: only a robot that does not work on the payload steps aside")
    p.add_argument("--keep-control", action="store_true", help="a robot that steps aside does not let go")
    p.add_argument("--quick", action="store_true", help="fast movers and lags 4 and 8 only")
    p.add_argument("--late", action="store_true", help="the own view of a robot is L steps old too")
    p.add_argument("--lags", type=int, nargs="+", default=None, help="message ages in steps; one step is 0.1 s")
    p.add_argument("--dynamics", default="quasistatic", choices=["quasistatic", "momentum"])
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="results/scripted_headroom.json")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        args.envs, args.seeds = 32, [1000]
    if args.movers < 1:
        sys.exit("--movers must be at least 1. This test is about movers.")

    lags = tuple(args.lags) if args.lags else ((4, 8) if args.quick else LAGS)
    if min(lags) < 1:
        sys.exit(f"A lag must be at least 1, got {lags}.")

    def pooled(cfg: EnvConfig, belief: str, lag: int) -> dict:
        rows = [
            run(cfg, belief, lag, args.envs, s, args.noise, args.margin, args.look, args.device, args.who,
                not args.keep_control, max(lags))
            for s in args.seeds
        ]
        n = sum(r["episodes"] for r in rows)
        rate = sum(r["success"] * r["episodes"] for r in rows) / n
        return {
            "success": rate, "se": math.sqrt(max(rate * (1.0 - rate), 1e-9) / n), "episodes": n,
            "hits_per_100_robot_steps": sum(r["hits_per_100_robot_steps"] for r in rows) / len(rows),
            "asides_per_100_robot_steps": sum(r["asides_per_100_robot_steps"] for r in rows) / len(rows),
        }

    base = EnvConfig(dynamics=args.dynamics)
    result = {"args": {**vars(args), "out": os.path.relpath(os.path.abspath(args.out), ROOT)}, "rows": []}
    reference = pooled(base, "none", 0)
    result["rows"].append({"speed": "no movers", "range": "", "stun": 0, "belief": "none", "lag": 0, **reference})
    print(f"no movers: success {reference['success']:.3f} (se {reference['se']:.3f})")
    speeds = {"fast": SPEEDS["fast"]} if args.quick else SPEEDS
    for speed_name, speed in speeds.items():
        for stun in (0, args.stun):
            for range_name, mover_range in RANGES.items():
                cfg = EnvConfig(dynamics=args.dynamics, num_movers=args.movers, mover_speed=speed, mover_stun=stun, mover_range=mover_range)
                pair = ("late", "late_forward") if args.late else ("hold", "forward")
                cases = [("none", 0), ("exact", 0)] + [(b, lag) for lag in lags for b in pair]
                if stun == 0:
                    cases = [("none", 0)]
                    if range_name != next(iter(RANGES)):
                        continue  # without the rule the range has no effect
                for belief, lag in cases:
                    row = pooled(cfg, belief, lag)
                    result["rows"].append({"speed": speed_name, "range": range_name, "stun": stun, "belief": belief, "lag": lag, **row})
                    print(f"{speed_name:5s} stun {stun:2d} {range_name:9s} {belief:8s} lag {lag}: success {row['success']:.3f} "
                          f"(se {row['se']:.3f}), hits {row['hits_per_100_robot_steps']:.2f}, asides {row['asides_per_100_robot_steps']:.2f}")
    write_json(args.out, result)


if __name__ == "__main__":
    main()
