"""Train one run with an unfrozen backbone. A test outside PLAN.md; it follows scripts/train.py.

    python explore/train_finetune.py --form pusher --arm on --seed 0

Differences from scripts/train.py:
  - The pretrained backbone trains with its own Adam optimizer (--bb-lr). The PCA stays fixed.
  - The backbone stays frozen for the first --bb-freeze updates, and its learning rate then rises
    linearly over --bb-warmup updates. Without this, the gradient of the untrained networks
    destroyed the pretrained features within 80 updates (participation ratio 8.0 to 1.4).
  - The buffers hold scene states. Each update renders and encodes its rows with the live weights,
    in two passes (explore/finetune.py).
  - The saved checkpoint is the best evaluation after the warm-up ends, so its backbone has trained.
  - The offline scenes come from the same scripted controller and the same seeds as
    scripts/collect.py. This script collects them when the file does not exist. Do not start two
    runs of one form and seed at the same time before that file exists.
  - best.pt also holds the backbone weights of the saved step.
Every file is below explore/runs_ft. Exit code 2 when the participation ratio rule fails.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import finetune as F  # noqa: E402
import train as T  # noqa: E402  (scripts/train.py: measures and the constants of the registered loop)
from run_scrambled import link_step0  # noqa: E402

from lgt.evaluate import evaluate  # noqa: E402
from lgt.learner import ARMS, Learner, LearnerConfig  # noqa: E402
from lgt.lock import BACKBONE_LOCK  # noqa: E402
from lgt.nets import Nets  # noqa: E402
from lgt.record import RULE_FAILED, base_record, pick_device, root_dir, same_lock, save, write_json  # noqa: E402
from lgt.runs import chosen, offline_path, run_dir  # noqa: E402
from lgt.sim import FORMS, Scripted, SimConfig  # noqa: E402
from lgt.task import GoalTask  # noqa: E402
from lgt.verdict import MIN_PARTICIPATION  # noqa: E402

OFFLINE_ENVS, OFFLINE_TICKS, OFFLINE_NOISE = 256, 800, 0.2     # the values of the gate for scripts/collect.py


def collect_offline(path: Path, bb: F.LiveBackbone, form: str, seed: int, cfg: SimConfig, envs: int, ticks: int,
                    record: dict) -> None:
    task = GoalTask(envs, form, bb, cfg, seed=100 + seed, device=bb.device)
    ctrl = Scripted(task.sim, noise=OFFLINE_NOISE, seed=seed)
    buf = F.SceneBuffer(ticks, envs, bb.g)
    col = F.SceneCollector(task, buf)
    for _ in range(ticks):
        col.tick(lambda scene, prop: ctrl.act(), ctrl.reset)
    rate = col.successes / max(col.episodes, 1)
    if col.episodes == 0 or (rate < 0.5 and not record["smoke"]):
        raise RuntimeError(f"the scripted controller succeeds in {rate:.2f} of {col.episodes} episodes; the offline "
                           f"data is not usable and {path} was not written. Check SimConfig and the form.")
    buf.save(path, {**record, "env_seed": 100 + seed, "noise": OFFLINE_NOISE, "envs": envs, "ticks": ticks,
                    "episodes": col.episodes, "successes": col.successes, "rows": int(buf.valid.sum())})
    print(f"wrote {path}: {col.episodes} episodes, scripted success {rate:.3f}", flush=True)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--form", choices=FORMS, required=True)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--updates", type=int, default=T.UPDATES_PER_STEP, help="gradient steps for each env step")
    p.add_argument("--bb-lr", type=float, default=1e-5, help="learning rate of the backbone")
    p.add_argument("--bb-freeze", type=int, default=2000, help="updates before the backbone starts to train")
    p.add_argument("--bb-warmup", type=int, default=2000, help="updates of the linear rise of the backbone rate")
    p.add_argument("--tag", default="", help="prefix of the run directory")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    root, dev = root_dir(str(F.DIR), args.smoke), pick_device(args.smoke)
    link_step0(root)
    cfg = replace(SimConfig(), horizon=24) if args.smoke else SimConfig()
    envs, steps, every, eval_envs = (8, 40, 20, 4) if args.smoke else (args.envs, args.steps, args.eval_every, 128)
    off_envs, off_ticks = (8, 40) if args.smoke else (OFFLINE_ENVS, OFFLINE_TICKS)
    lcfg = LearnerConfig(arm=args.arm, batch=16) if args.smoke else LearnerConfig(arm=args.arm)

    if (steps - T.WARM_STEPS) * args.updates <= args.bb_freeze + args.bb_warmup and not args.smoke:
        raise SystemExit(f"{steps} steps end before the warm-up of the backbone ends (--bb-freeze {args.bb_freeze}, "
                         f"--bb-warmup {args.bb_warmup}); no checkpoint would be saved. Give more steps.")
    if args.smoke:
        args.bb_freeze, args.bb_warmup = 8, 8
    torch.manual_seed(args.seed)       # as scripts/train.py: before the backbone loads, so the first weights match
    short, g = chosen(root, args.form)
    bb = F.load_live(root, short, g, dev)
    bb.model.requires_grad_(True)      # the model stays in eval mode; these transformers have no dropout in use
    out_dir = run_dir(root, args.form, short, args.arm, args.seed, args.tag)
    record = base_record(cfg)
    record.update(form=args.form, backbone=short, timm_name=bb.name, g=g, arm=args.arm, seed=args.seed, envs=envs,
                  backbone_sha256=json.loads(BACKBONE_LOCK.read_text())[bb.name]["sha256"],
                  pca_sha256=F.record_hash(bb.hash, out_dir.name), steps=steps, smoke=args.smoke, learner=asdict(lcfg),
                  finetune={"bb_lr": args.bb_lr, "updates_per_step": args.updates, "autocast": "float16, gradient scaling",
                            "bb_freeze": args.bb_freeze, "bb_warmup": args.bb_warmup})

    off_path = offline_path(root, args.form, short, args.seed)
    off_key = {"form": args.form, "backbone": short, "g": g, "pca_sha256": bb.hash, "seed": args.seed}
    if not off_path.exists():
        collect_offline(off_path, bb, args.form, args.seed, cfg, off_envs, off_ticks,
                        {**base_record(cfg), **off_key, "smoke": args.smoke})
    offline, off_rec = F.SceneBuffer.load(off_path, "cpu")
    same_lock(record, off_rec, f"run and offline file {off_path}")
    for key, value in off_key.items():
        if off_rec[key] != value:
            raise RuntimeError(f"{off_path} has {key}={off_rec[key]!r}, this run has {value!r}. "
                               "Delete the file; this script collects it again.")
    ticks = min(steps, T.RING_ROWS // envs)
    online = F.SceneBuffer(ticks, envs, g)

    nets = Nets(g).to(dev)
    learner = Learner(nets, lcfg, args.seed)
    bb_opt = torch.optim.Adam(bb.model.parameters(), args.bb_lr)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    task = GoalTask(envs, args.form, bb, cfg, seed=args.seed, device=dev)
    col = F.SceneCollector(task, online)
    gen = torch.Generator().manual_seed(args.seed)                       # buffer draws
    gen_dev = torch.Generator(device=dev).manual_seed(args.seed + 1)     # actions of the online policy
    gen_fix = torch.Generator().manual_seed(12345)                       # the same probe scenes in every arm
    probe = offline.sample(min(2048, 8 * envs), gen_fix)["feat"]
    win = {k: v.to(dev) for k, v in offline.windows(min(2048, 8 * envs), 4, gen_fix).items()}
    win_scenes = win["feat"]

    def feats(scenes: torch.Tensor) -> torch.Tensor:
        return F.encode(bb, scenes, args.form, cfg)

    first_probe = feats(probe)

    def policy(scene, prop):
        # The goal is encoded again in each tick: the features of the reset step are from older weights.
        goal = feats(F.scene_of(task.goal_box, task.goal_robot))
        return nets.act_sample(nets.e_w(feats(scene)), nets.e_b(prop), nets.e_w(goal), gen_dev)[0]

    curve, best, losses, t0, updates = [], None, {}, time.time(), 0
    half = lcfg.batch // 2
    for step in range(1, steps + 1):
        col.tick(policy)
        if step > T.WARM_STEPS or args.smoke and step > 8:
            for _ in range(args.updates):
                off = {k: v.to(dev) for k, v in offline.sample(half, gen, lcfg.nstep, lcfg.gamma).items()}
                on = {k: v.to(dev) for k, v in online.sample(half, gen, lcfg.nstep, lcfg.gamma).items()}
                scale = min(1.0, max(0.0, (updates - args.bb_freeze + 1) / max(args.bb_warmup, 1)))
                pending = F.encode_batches(bb, off, on, args.form, cfg, grad=scale > 0)
                losses = learner.update(off, on)
                if pending is not None:
                    for group in bb_opt.param_groups:
                        group["lr"] = args.bb_lr * scale
                    F.backbone_step(bb, *pending, args.form, cfg, bb_opt, scaler)
                updates += 1
        if step % every == 0 or step == steps:
            row = {"step": step, "seconds": round(time.time() - t0, 1)}
            row.update({k: float(v) for k, v in losses.items()})
            now_probe = feats(probe)
            row["bb_drift"] = float((now_probe - first_probe).norm() / first_probe.norm())
            if not all(math.isfinite(v) for v in row.values()):
                raise RuntimeError(f"a loss or the backbone drift is not finite at step {step}: {row}. The run stops. "
                                   f"The best checkpoint so far stays in {out_dir}.")
            nets.eval()
            succ = []
            for env_seed in T.EVAL_SEEDS:
                eval_task = GoalTask(eval_envs, args.form, bb, cfg, seed=env_seed, device=dev)
                eval_gen = torch.Generator(device=dev).manual_seed(env_seed)
                succ.append(evaluate(nets, eval_task, "mean", eval_gen)["success"].float())
            nets.train()
            row["eval_success"] = float(torch.cat(succ).mean())
            row["online_success"] = col.successes / max(col.episodes, 1)
            col.episodes = col.successes = 0
            win_feat = feats(win_scenes.flatten(0, 1)).reshape(*win_scenes.shape[:2], g, g, -1)
            row.update(T.measures(nets, now_probe, {**win, "feat": win_feat}))
            curve.append(row)
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
            trained = updates >= args.bb_freeze + args.bb_warmup      # a checkpoint before this has an untrained backbone
            if trained and (best is None or row["eval_success"] >= best["eval_success"]):
                best = row
                save(out_dir / "best.pt", {"nets": nets.state_dict(), "backbone": bb.model.state_dict(),
                                           "record": {**record, "checkpoint": row}})
            write_json(out_dir / "metrics.json", {"record": record, "curve": curve, "best": best, "finished": False})

    ok = best["participation"] >= MIN_PARTICIPATION
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else 0.0
    write_json(out_dir / "metrics.json", {
        "record": record, "curve": curve, "best": best, "final": curve[-1], "finished": True,
        "min_participation": MIN_PARTICIPATION, "pass": ok, "peak_gpu_gib": round(peak, 2),
        "seconds": round(time.time() - t0, 1), "steps_per_second": round(steps / (time.time() - t0), 3)})
    print(f"done: best eval success {best['eval_success']:.3f} at step {best['step']}, participation "
          f"{best['participation']:.2f}, backbone drift {best['bb_drift']:.3f}, peak GPU memory {peak:.2f} GiB, "
          f"{time.time() - t0:.0f} s; pass={ok}", flush=True)
    return 0 if ok or args.smoke else RULE_FAILED


if __name__ == "__main__":
    sys.exit(main())
