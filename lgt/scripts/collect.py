"""Step 2, first part: fill the offline buffer with the scripted controller.

    python scripts/collect.py --form pusher --seed 0 --envs 256 --steps 800 --noise 0.2
The file is runs/offline/<form>_<bb>_s<seed>.pt. The three arms of one form and seed share it.
The env seed is 100 + seed, so the offline episodes differ from the online episodes of the run.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace

import torch

from lgt import backbone as B
from lgt.buffer import Buffer
from lgt.record import ROOT, base_record, pick_device, root_dir
from lgt.runs import chosen, offline_path
from lgt.sim import FORMS, Scripted, SimConfig
from lgt.task import Collector, GoalTask


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--form", choices=FORMS, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--noise", type=float, default=0.2)
    p.add_argument("--backbone")
    p.add_argument("--root", default=str(ROOT / "runs"))
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    root, dev = root_dir(args.root, args.smoke), pick_device(args.smoke)
    cfg = replace(SimConfig(), horizon=24) if args.smoke else SimConfig()
    envs, steps = (8, 40) if args.smoke else (args.envs, args.steps)
    record = base_record(cfg)
    short, g = chosen(root, args.form, args.backbone)
    bb = B.load(root, short, g, dev)
    task = GoalTask(envs, args.form, bb, cfg, seed=100 + args.seed, device=dev)
    ctrl = Scripted(task.sim, noise=args.noise, seed=args.seed)
    buf = Buffer(steps, envs, g, dev)
    col = Collector(task, buf)
    for step in range(steps):
        col.tick(lambda feat, prop: ctrl.act(), ctrl.reset)
        if (step + 1) % 100 == 0:
            print(f"tick {step + 1}/{steps}: {col.episodes} episodes, {col.successes} successes", flush=True)
    record.update(form=args.form, backbone=short, g=g, pca_sha256=bb.hash, seed=args.seed, env_seed=100 + args.seed,
                  noise=args.noise, envs=envs, ticks=steps, episodes=col.episodes, successes=col.successes,
                  rows=int(buf.valid.sum()), smoke=args.smoke)
    out = offline_path(root, args.form, short, args.seed)
    buf.save(out, record)
    rate = col.successes / max(col.episodes, 1)
    print(f"wrote {out}: {record['rows']} rows, {col.episodes} episodes, scripted success {rate:.3f}")
    if col.episodes == 0 or (rate < 0.5 and not args.smoke):
        print("the scripted controller succeeds in fewer than half of the episodes; the offline data is not usable.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
