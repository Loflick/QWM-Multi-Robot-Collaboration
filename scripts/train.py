"""Train RLPD with beliefs or with the full state. docs/design.md section 6.

Usage: python scripts/train.py --obs belief --steps 12000 --out belief_seed0
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(__file__))
from common import make_env, setup, write_json  # noqa: E402

from qwm.belief import BeliefConfig  # noqa: E402
from qwm.buffer import GUARD, Buffer  # noqa: E402
from qwm.evaluate import evaluate, is_flat  # noqa: E402
from qwm.rlpd import Agent, RLPDConfig  # noqa: E402
from qwm.rollout import Runner  # noqa: E402
from qwm.search import SearchConfig  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--obs", choices=["belief", "full"], default="belief")
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--steps", type=int, default=12000, help="batched env steps")
    p.add_argument("--utd", type=int, default=4)
    p.add_argument("--lag", type=int, default=1)
    p.add_argument("--offline", default="data/offline.pt")
    p.add_argument("--no-offline", action="store_true")
    p.add_argument("--collect-depth", type=int, default=-1, help="search depth during collection, -1 for none")
    p.add_argument("--n-step", type=int, default=5, help="rows in the critic return window; 1 reproduces results.md sections 3 to 20")
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-envs", type=int, default=128)
    p.add_argument("--eval-seed", type=int, default=1000,
                   help="first seed of the scenes that pick the best checkpoint; keep it apart from the seeds of a report")
    p.add_argument("--eval-policy", choices=["mean", "sample"], default="mean",
                   help="the action of the evaluation during the training, which picks the best checkpoint and feeds the "
                        "stop rule: the mean action of the policy, or a sampled action")
    p.add_argument("--stop-window", type=int, default=0,
                   help="steps of one window of the stop rule: the training stops when the mean evaluation success of the "
                        "last window is less than --stop-gain above that of the window before; 0 is no stop rule")
    p.add_argument("--stop-gain", type=float, default=0.01)
    p.add_argument("--stop-min", type=float, default=0.0,
                   help="the stop rule does not end a training while the mean evaluation success of the last window "
                        "is this value or less; 0 means that the training needs some success before it can stop")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--team", default=None, help="team name or p<N>g<N>s<N>; default QWM_TEAM")
    p.add_argument("--out", default="belief")
    p.add_argument("--message-record", action="store_true",
                   help="the message carries the object record, moved forward by its age; needs QWM_ENV_OPTS=object_record=true")
    p.add_argument("--practice", choices=["none", "retry", "label", "always", "learn", "learnall", "end"], default="none",
                   help="a failed scene comes back to its row: with no change (retry), or with the penalties of its labels "
                        "(label). Without retries: the penalties are on in each scene (always), or the steps of a failed "
                        "episode get the value 0 from its label on (learn: stuck, learnall: each label) or at its last step "
                        "with no label (end). See jev/design/FASTER_TRAINING.md")
    p.add_argument("--retries", type=int, default=3, help="with --practice retry or label: the retries of one failed scene")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        args.envs, args.steps, args.eval_every, args.eval_envs = 16, 60, 30, 16
        args.offline = "data/offline_smoke.pt"
        args.out = args.out + "_smoke"
    if args.stop_window < 0 or args.stop_window % args.eval_every:
        p.error(f"--stop-window must be 0 or a multiple of --eval-every ({args.eval_every}), got {args.stop_window}.")
    if args.stop_window and args.steps % args.eval_every:
        p.error(f"with --stop-window, --steps ({args.steps}) must be a multiple of --eval-every ({args.eval_every}), "
                "so that each window of the stop rule holds evaluations at equal steps.")
    if not 0.0 <= args.stop_min < 1.0:
        p.error(f"--stop-min must be 0 or more and below 1, got {args.stop_min}.")
    if args.stop_gain <= 0:
        p.error(f"--stop-gain must be above 0, got {args.stop_gain}.")
    if args.practice != "none" and args.collect_depth >= 0:
        p.error("--practice works with sampled actions, not with --collect-depth. Nothing ran. Leave one out.")
    dev = setup(args.seed)
    practice = None
    if args.practice == "none":
        env = make_env(args.envs, args.seed, training=True, team=args.team, device=dev)
    else:
        from jev.workshop.practice import Practice, RetryWorld

        env = make_env(args.envs, args.seed, training=True, team=args.team, device=dev, world=RetryWorld)
        practice = Practice(args.practice, args.retries, env)
    types = env.types
    # The full observation is stored only for the centralized run. The ring holds at most 4096
    # rows per env, about one million transitions at 256 envs, as the design states.
    fd = env.full_dim if args.obs == "full" else 0
    cfg = RLPDConfig(utd=args.utd, obs_mode=args.obs, full_dim=fd, n_step=args.n_step, local_dim=env.local_dim)
    if args.message_record:
        if getattr(env, "record_col", -1) < 0:
            raise ValueError("--message-record needs the object record in the observation. Set QWM_ENV_OPTS=object_record=true "
                             "(with the other options of the run) and collect the offline data with the same options.")
        ec = env.cfg
        cfg = dataclasses.replace(cfg, message_record=True, mover_col=env.mover_col, record_col=env.record_col,
                                  record_step=ec.v_max * ec.dt / ec.arena_half)
    agent = Agent(types, cfg, dev)
    online = Buffer(env.num_envs, min(args.steps + 1, 4096), types, dev, fd, env.local_dim)
    offline = None if args.no_offline else Buffer.load(args.offline, dev)
    if offline is not None and offline.local_dim != env.local_dim:
        raise ValueError(f"offline data has {offline.local_dim} obs columns, the env {env.local_dim}; "
                         "collect it with the same QWM_ENV_OPTS")
    belief_cfg = BeliefConfig(lag=args.lag)
    runner = Runner(env, online, belief_cfg, agent.nets, args.obs)
    if practice is not None:
        practice.attach(agent.nets, online, belief_cfg, args.seed)
    collect_search = SearchConfig(depth=args.collect_depth) if args.collect_depth >= 0 else None
    log_path = f"results/train_{args.out}.jsonl"
    os.makedirs("results", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    log = open(log_path, "w")
    ep_success, ep_count = 0, 0
    best = -1.0
    curve: list[float] = []  # the evaluation success at each evaluation, for the stop rule
    stop = "steps"
    t0 = time.time()
    metrics: dict[str, float] = {}
    for step in range(args.steps):
        policy = "search" if collect_search is not None and step > GUARD else "sample"
        out = runner.step(policy, search_cfg=collect_search, hook=None if practice is None else practice.hook)
        ep_success += int(out["info"]["success"].sum())
        ep_count += int((out["terminated"] | out["truncated"]).sum())
        if step > GUARD:
            for _ in range(args.utd):
                metrics = agent.update(offline, online)
        if practice is not None:
            practice.after_step()
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            ev = evaluate(agent, lambda s: make_env(args.eval_envs, s, False, args.team, dev),
                          belief_cfg, args.eval_policy, None, batches=2, seed=args.eval_seed)
            row = {"step": step + 1, "transitions": (step + 1) * env.num_envs,
                   "train_success": ep_success / max(ep_count, 1), "eval_success": ev["success"],
                   "eval_length": ev["length_on_success"], "wall_min": (time.time() - t0) / 60, **metrics,
                   **({} if practice is None else practice.report())}
            ep_success, ep_count = 0, 0
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}))
            agent.save(f"checkpoints/{args.out}.pt", {"step": step + 1, "args": vars(args)})
            # The snapshot every sweep uses is the best checkpoint by evaluation success. The
            # critic has shown a late decline in every run, so the last checkpoint is not the
            # best one. Ties go to the later checkpoint.
            if ev["success"] >= best:
                best = ev["success"]
                agent.save(f"checkpoints/{args.out}_best.pt", {"step": step + 1, "args": vars(args), "eval_success": best})
            curve.append(ev["success"])
            if args.stop_window and is_flat(curve, args.stop_window // args.eval_every, args.stop_gain, args.stop_min):
                stop = "flat"
                break
    log.close()
    # "stop" tells why the training ended: "flat" by the stop rule, "steps" at the length of --steps.
    print(json.dumps({"stop": stop, "step": row["step"]}))
    write_json(f"results/train_{args.out}_final.json", {"args": vars(args), "last": row, "stop": stop})


if __name__ == "__main__":
    main()
