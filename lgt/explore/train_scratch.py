"""Train one run with an image encoder from random weights. A test outside PLAN.md (decision of Munish, 2026-12-08).

    python explore/train_scratch.py --form gripper --arm on --seed 0 [--view side] [--smoke]

The loop follows explore/train_finetune.py, and so scripts/train.py: same networks, learner,
update ratio, evaluation seeds, and checkpoint rule (best evaluation). The differences:
  - A small convolution network from random weights replaces the pretrained backbone and its PCA
    (explore/scratch.py). It trains from the first update with its own Adam optimizer (--enc-lr).
  - --view side gives the robot a camera of its own. The run directory then starts with "side_".
  - The buffers hold scene states, and each update renders and encodes its rows again (finetune.py).
  - The run writes a second directory "<run>_first" with the first weights of the encoder and of
    the networks. It is the control for "what does the architecture hand over without training".

Every file goes below explore/runs_scratch/.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import finetune as F  # noqa: E402  (scene buffers and the two-pass update)
import scratch as S  # noqa: E402
import train as T  # noqa: E402  (scripts/train.py: measures and the constants of the registered loop)
from train_finetune import collect_offline  # noqa: E402

from lgt.evaluate import evaluate  # noqa: E402
from lgt.learner import ARMS, Learner, LearnerConfig  # noqa: E402
from lgt.nets import Nets  # noqa: E402
from lgt.record import RULE_FAILED, base_record, pick_device, root_dir, same_lock, save, write_json  # noqa: E402
from lgt.runs import offline_path, run_dir  # noqa: E402
from lgt.sim import FORMS, SimConfig  # noqa: E402
from lgt.task import GoalTask  # noqa: E402
from lgt.verdict import MIN_PARTICIPATION  # noqa: E402

OFFLINE_ENVS, OFFLINE_TICKS = 256, 800      # the values of the gate for scripts/collect.py


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--form", choices=FORMS, required=True)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--view", choices=sorted(S.VIEWS), default="top", help="top: the camera of the gate; side: a camera of its own")
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--updates", type=int, default=T.UPDATES_PER_STEP, help="gradient steps for each env step")
    p.add_argument("--enc-lr", type=float, default=3e-4, help="learning rate of the encoder; the default is that of the learner")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    root, dev = root_dir(str(S.DIR), args.smoke), pick_device(args.smoke)
    cfg = replace(SimConfig(), horizon=24) if args.smoke else SimConfig()
    envs, steps, every, eval_envs = (8, 40, 20, 4) if args.smoke else (args.envs, args.steps, args.eval_every, 128)
    off_envs, off_ticks = (8, 40) if args.smoke else (OFFLINE_ENVS, OFFLINE_TICKS)
    lcfg = LearnerConfig(arm=args.arm, batch=16) if args.smoke else LearnerConfig(arm=args.arm)

    torch.manual_seed(args.seed)       # as scripts/train.py; the encoder draws its first weights from its own stream
    g = S.G
    bb = S.ScratchBackbone(args.form, args.seed, g, dev, args.view)
    out_dir = run_dir(root, args.form, S.SHORT, args.arm, args.seed, "" if args.view == "top" else f"{args.view}_")
    record = base_record(cfg)
    record.update(form=args.form, backbone=bb.short, encoder=S.NAME, view=args.view, camera=S.VIEWS[args.view], g=g,
                  arm=args.arm, seed=args.seed, envs=envs, pca_sha256=S.record_hash(out_dir.name), steps=steps,
                  smoke=args.smoke, learner=asdict(lcfg),
                  scratch={"enc_lr": args.enc_lr, "updates_per_step": args.updates, "init_seed": S.init_seed(args.form, args.seed),
                           "autocast": "float16, gradient scaling"})

    # The offline file holds scene states only, so both views of a form read the same file.
    off_path = offline_path(root, args.form, S.SHORT, args.seed)
    off_key = {"form": args.form, "backbone": S.SHORT, "g": g, "seed": args.seed}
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
    first_dir = out_dir.with_name(out_dir.name + "_first")
    save(first_dir / "best.pt", {"nets": nets.state_dict(), "backbone": bb.model.state_dict(),
                                 "record": {**record, "pca_sha256": S.record_hash(first_dir.name), "steps": 0,
                                            "checkpoint": {"step": 0}}})
    learner = Learner(nets, lcfg, args.seed)
    enc_opt = torch.optim.Adam(bb.model.parameters(), args.enc_lr)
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

    curve, best, losses, t0 = [], None, {}, time.time()
    half = lcfg.batch // 2
    for step in range(1, steps + 1):
        col.tick(policy)
        if step > T.WARM_STEPS or args.smoke and step > 8:
            for _ in range(args.updates):
                off = {k: v.to(dev) for k, v in offline.sample(half, gen, lcfg.nstep, lcfg.gamma).items()}
                on = {k: v.to(dev) for k, v in online.sample(half, gen, lcfg.nstep, lcfg.gamma).items()}
                pending = F.encode_batches(bb, off, on, args.form, cfg, grad=True)
                losses = learner.update(off, on)
                F.backbone_step(bb, *pending, args.form, cfg, enc_opt, scaler)
        if step % every == 0 or step == steps:
            row = {"step": step, "seconds": round(time.time() - t0, 1)}
            row.update({k: float(v) for k, v in losses.items()})
            now_probe = feats(probe)
            row["enc_drift"] = float((now_probe - first_probe).norm() / first_probe.norm())
            if not all(math.isfinite(v) for v in row.values()):
                raise RuntimeError(f"a loss or the encoder drift is not finite at step {step}: {row}. The run stops. "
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
            if best is None or row["eval_success"] >= best["eval_success"]:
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
          f"{best['participation']:.2f}, encoder drift {best['enc_drift']:.3f}, peak GPU memory {peak:.2f} GiB, "
          f"{time.time() - t0:.0f} s; pass={ok}", flush=True)
    return 0 if ok or args.smoke else RULE_FAILED


if __name__ == "__main__":
    sys.exit(main())
