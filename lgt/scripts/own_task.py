"""Step 3: the own task of one run on the report seeds.

    python scripts/own_task.py --run runs/pusher_dinov2_on_s0 --seeds 3000 3001 3002 3003 3004 3005 --envs 256
It reports the mean action, the sampled policy, and the search. Rule G1: the search success is
at least 70 percent. Exit code 2 when that rule fails.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import torch

from lgt.evaluate import ACTION_SEED_OFFSET, MODES, evaluate
from lgt.record import ROOT, RULE_FAILED, base_record, pick_device, root_dir, same_lock, save, write_json
from lgt.runs import chosen, load_backbone_of, load_run, run_dir
from lgt.sim import SimConfig
from lgt.stats import mean_interval
from lgt.task import GoalTask

MIN_SEARCH_SUCCESS = 0.70


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--run", help="run directory; or give --form, --arm, and --seed")
    p.add_argument("--form")
    p.add_argument("--arm")
    p.add_argument("--seed", type=int)
    p.add_argument("--seeds", type=int, nargs="+", default=[3000, 3001, 3002, 3003, 3004, 3005])
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--root", default=str(ROOT / "runs"))
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    root, dev = root_dir(args.root, args.smoke), pick_device(args.smoke)
    if args.run is None:
        if args.form is None or args.arm is None or args.seed is None:
            p.error("give --run, or all of --form, --arm, and --seed.")
        args.run = str(run_dir(root, args.form, chosen(root, args.form)[0], args.arm, args.seed))
    nets, rec = load_run(args.run, dev)
    cfg = SimConfig(**rec["sim"])
    here = base_record(cfg)
    same_lock(here, rec, f"this script and run {args.run}")
    bb = load_backbone_of(root, rec, dev)
    seeds, envs = (args.seeds[:1], 4) if args.smoke else (args.seeds, args.envs)
    episodes, summary = {}, {}
    for mode in MODES:
        parts = []
        for env_seed in seeds:
            task = GoalTask(envs, rec["form"], bb, cfg, seed=env_seed, device=dev)
            gen = torch.Generator(device=dev).manual_seed(env_seed + ACTION_SEED_OFFSET)
            res = evaluate(nets, task, mode, gen)
            parts.append({k: v.cpu() for k, v in res.items()})
        episodes[mode] = {k: torch.cat([q[k] for q in parts]) for k in parts[0]}
        point, lo, hi = mean_interval(episodes[mode]["success"].float(), torch.Generator().manual_seed(0))
        summary[mode] = {"success": point, "low": lo, "high": hi, "episodes": int(episodes[mode]["success"].numel()),
                         "mean_length": float(episodes[mode]["length"].mean())}
        print(f"{mode}: success {point:.3f} [{lo:.3f}, {hi:.3f}] on {summary[mode]['episodes']} episodes", flush=True)
    ok = summary["search"]["success"] >= MIN_SEARCH_SUCCESS
    run = Path(args.run)
    save(run / "own_task.pt", {"episodes": episodes, "seeds": seeds, "envs": envs})
    write_json(run / "own_task.json", {"record": rec, "env": here["env"], "seeds": seeds, "envs": envs, "modes": summary,
                                       "min_search_success": MIN_SEARCH_SUCCESS, "pass": ok})
    print(f"rule G1 (search success at least {MIN_SEARCH_SUCCESS}): pass={ok}")
    return 0 if ok or args.smoke else RULE_FAILED


if __name__ == "__main__":
    sys.exit(main())
