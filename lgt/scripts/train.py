"""Step 2, second part: train one run.

    python scripts/train.py --form pusher --arm on --seed 0 --envs 256 --steps 12000
Every --eval-every steps it evaluates the mean action on 2 x 128 episodes with env seeds 1000
and 1001 and logs success, every loss, the spread of z_w, and the world model error. It saves
the best checkpoint on those seeds to runs/<form>_<bb>_<arm>_s<seed>/best.pt.
Pass for a run: it finishes, and the participation ratio of z_w at the saved checkpoint is at
least MIN_PARTICIPATION (lgt.verdict). Exit code 2 when that rule fails.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, replace

import torch

from lgt import backbone as B
from lgt.buffer import Buffer
from lgt.evaluate import evaluate
from lgt.learner import ARMS, Learner, LearnerConfig
from lgt.lock import BACKBONE_LOCK
from lgt.nets import Nets
from lgt.probe import participation_ratio
from lgt.record import ROOT, RULE_FAILED, base_record, pick_device, root_dir, same_lock, save, write_json
from lgt.runs import chosen, offline_path, run_dir
from lgt.sim import FORMS, SimConfig
from lgt.task import Collector, GoalTask
from lgt.verdict import MIN_PARTICIPATION

EVAL_SEEDS = (1000, 1001)
UPDATES_PER_STEP = 4
WARM_STEPS = 20
RING_ROWS = 1_000_000


@torch.no_grad()
def measures(nets: Nets, probe_feat: torch.Tensor, win: dict[str, torch.Tensor]) -> dict:
    """Spread of z_w on fixed offline scenes, and the open-loop world model error at 1, 2, 4 steps."""
    z = nets.e_w(probe_feat)
    out = {"participation": participation_ratio(z), "min_std": float(z.std(0).min())}
    ok = win["ok"]
    z_w, z_b = nets.e_w(win["feat"][ok, 0]), nets.e_b(win["proprio"][ok, 0])
    start = z_w
    for k in range(1, 5):
        z_w, z_b = nets.roll(z_w, z_b, win["action"][ok, k - 1])
        if k in (1, 2, 4):
            real = nets.e_w(win["feat"][ok, k])
            out[f"wm_err_{k}"] = float(((z_w - real) ** 2).mean())
            out[f"copy_err_{k}"] = float(((start - real) ** 2).mean())   # the error of "nothing moves"
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--form", choices=FORMS, required=True)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--backbone")
    p.add_argument("--tag", default="", help="prefix of the run directory, for a run outside the 18")
    p.add_argument("--root", default=str(ROOT / "runs"))
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    root, dev = root_dir(args.root, args.smoke), pick_device(args.smoke)
    cfg = replace(SimConfig(), horizon=24) if args.smoke else SimConfig()
    envs, steps, every, eval_envs = (8, 40, 20, 4) if args.smoke else (args.envs, args.steps, args.eval_every, 128)
    record = base_record(cfg)
    torch.manual_seed(args.seed)                    # the only call: it fixes the first weights
    short, g = chosen(root, args.form, args.backbone)
    bb = B.load(root, short, g, dev)
    weights = json.loads(BACKBONE_LOCK.read_text())[bb.name]["sha256"]     # load_backbone verified this value
    record.update(form=args.form, backbone=short, timm_name=bb.name, backbone_sha256=weights, g=g,
                  pca_sha256=bb.hash, arm=args.arm,
                  seed=args.seed, envs=envs, steps=steps, smoke=args.smoke)

    # Buffers go to the GPU when they fit next to the model, else to host memory.
    ticks = min(steps, RING_ROWS // envs)
    off_path = offline_path(root, args.form, short, args.seed)
    need = ticks * envs * (g * g * 64 * 2 + 64) * 1.1 + off_path.stat().st_size if off_path.exists() else 0
    buf_dev = dev
    if dev.type == "cuda" and torch.cuda.mem_get_info()[0] - 4 * 2 ** 30 < need:
        buf_dev = torch.device("cpu")
        print(f"buffers go to host memory: they need {need / 2 ** 30:.1f} GiB and the GPU has "
              f"{torch.cuda.mem_get_info()[0] / 2 ** 30:.1f} GiB free", flush=True)
    offline, off_rec = Buffer.load(off_path, buf_dev)
    same_lock(record, off_rec, f"run and offline file {off_path}")
    for key in ("form", "backbone", "g", "pca_sha256", "seed"):
        if off_rec[key] != record[key]:
            raise RuntimeError(f"{off_path} has {key}={off_rec[key]!r}, this run has {record[key]!r}. "
                               "Collect the offline file again for this run.")
    online = Buffer(ticks, envs, g, buf_dev)
    record.update(buffer_device=str(buf_dev), ring_ticks=ticks, learner=asdict(LearnerConfig(arm=args.arm)))

    nets = Nets(g).to(dev)
    lcfg = LearnerConfig(arm=args.arm)
    learner = Learner(nets, lcfg, args.seed)
    task = GoalTask(envs, args.form, bb, cfg, seed=args.seed, device=dev)
    col = Collector(task, online)
    gen = torch.Generator().manual_seed(args.seed)                       # buffer draws
    gen_dev = torch.Generator(device=dev).manual_seed(args.seed + 1)     # actions of the online policy
    gen_fix = torch.Generator().manual_seed(12345)                       # the same probe scenes in every arm
    probe_feat = offline.sample(min(4096, 8 * envs), gen_fix)["feat"].to(dev)
    win = {k: v.to(dev) for k, v in offline.windows(min(2048, 8 * envs), 4, gen_fix).items()}

    def policy(feat, prop):
        return nets.act_sample(nets.e_w(feat), nets.e_b(prop), nets.e_w(task.goal_feat), gen_dev)[0]

    out_dir = run_dir(root, args.form, short, args.arm, args.seed, args.tag)
    curve, best, losses, t0 = [], None, {}, time.time()
    half = lcfg.batch // 2
    for step in range(1, steps + 1):
        col.tick(policy)
        if step > WARM_STEPS or args.smoke and step > 8:
            for _ in range(UPDATES_PER_STEP):
                off = {k: v.to(dev) for k, v in offline.sample(half, gen, lcfg.nstep, lcfg.gamma).items()}
                on = {k: v.to(dev) for k, v in online.sample(half, gen, lcfg.nstep, lcfg.gamma).items()}
                losses = learner.update(off, on)
        if step % every == 0 or step == steps:
            row = {"step": step, "seconds": round(time.time() - t0, 1)}
            row.update({k: float(v) for k, v in losses.items()})
            if not all(math.isfinite(v) for v in row.values()):
                raise RuntimeError(f"a loss is not finite at step {step}: {row}. The run stops. "
                                   f"The best checkpoint so far stays in {out_dir}.")
            nets.eval()
            succ = []
            for env_seed in EVAL_SEEDS:
                eval_task = GoalTask(eval_envs, args.form, bb, cfg, seed=env_seed, device=dev)
                eval_gen = torch.Generator(device=dev).manual_seed(env_seed)
                succ.append(evaluate(nets, eval_task, "mean", eval_gen)["success"].float())
            nets.train()
            row["eval_success"] = float(torch.cat(succ).mean())
            row["online_success"] = col.successes / max(col.episodes, 1)
            col.episodes = col.successes = 0
            row.update(measures(nets, probe_feat, win))
            curve.append(row)
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
            if best is None or row["eval_success"] >= best["eval_success"]:
                best = row
                save(out_dir / "best.pt", {"nets": nets.state_dict(), "record": {**record, "checkpoint": row}})
            write_json(out_dir / "metrics.json", {"record": record, "curve": curve, "best": best, "finished": False})

    ok = best["participation"] >= MIN_PARTICIPATION
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else 0.0
    write_json(out_dir / "metrics.json", {
        "record": record, "curve": curve, "best": best, "final": curve[-1], "finished": True,
        "min_participation": MIN_PARTICIPATION, "pass": ok, "peak_gpu_gib": round(peak, 2),
        "seconds": round(time.time() - t0, 1), "steps_per_second": round(steps / (time.time() - t0), 2)})
    print(f"done: best eval success {best['eval_success']:.3f} at step {best['step']}, participation "
          f"{best['participation']:.2f}, peak GPU memory {peak:.2f} GiB, {time.time() - t0:.0f} s; pass={ok}", flush=True)
    return 0 if ok or args.smoke else RULE_FAILED


if __name__ == "__main__":
    sys.exit(main())
