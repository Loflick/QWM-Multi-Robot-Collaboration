"""Closed-loop test of "hand over an imagined goal". Exploration only; it is not a registered step.

Robot A (donor) rolls its world model H steps ahead over a known action sequence. A ridge map carries
the predicted world latent into the space of robot B (recipient). B then acts with its own policy and
must bring its box to the position where A's box truly is after H steps.
Paired scenes: generator seed 4242. Donor: GoalSim seed s, Scripted noise 0.2, snapshot at t0.
"""
import argparse
import copy
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import Tensor

from lgt import align as M
from lgt import backbone as B
from lgt.evaluate import ACTION_SEED_OFFSET, MODES, evaluate
from lgt.runs import chosen, load_run
from lgt.sim import GoalSim, Scripted, SimConfig
from lgt.stats import mean_interval
from lgt.task import GoalTask, draw_box, encode_scenes, free_robot, mixed_robot

ROOT = Path("runs")
STEMS = {"pusher": "pusher_dinov2", "gripper": "gripper_siglip"}
DIRECTIONS = (("pusher", "gripper"), ("gripper", "pusher"))
VARIANTS = ("imagined", "encoded", "copy", "mean", "native")
# Selection and report seeds of the registered swap test, and seeds of training, offline data and checkpoint choice.
RESERVED = set(range(2000, 2006)) | set(range(3000, 3006)) | {0, 1, 2, 100, 101, 102, 777, 1000, 1001, 4242}
PAIR_SEED, NOISE, TASK_OFFSET, ROBOT_OFFSET, NATIVE_OFFSET = 4242, 0.2, 500_000, 17, 31


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arms", nargs="+", choices=("on", "off"), default=["on", "off"])
    p.add_argument("--run-seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--env-seeds", type=int, nargs="+", default=[5000, 5001])
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--horizons", type=int, nargs="+", default=[20, 40])
    p.add_argument("--t0", type=int, default=10)
    p.add_argument("--pairs", type=int, default=2000)
    p.add_argument("--mode", choices=MODES, default="search")
    p.add_argument("--out", type=Path, default=Path("explore/out/imagined_closed_loop.json"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--smoke", action="store_true", help="CPU, arm on, run seed 0, pusher to gripper, 8 envs")
    a = p.parse_args()
    a.directions = DIRECTIONS
    if a.smoke:
        a.device, a.arms, a.run_seeds, a.directions = "cpu", ["on"], [0], DIRECTIONS[:1]
        a.envs, a.pairs, a.horizons, a.env_seeds = 8, 200, [5], a.env_seeds[:1]
        a.out = Path("explore/out/smoke") / a.out.name
    bad = sorted(RESERVED & set(a.env_seeds))
    if bad:
        p.error(f"env seeds {bad} are reserved: the swap test selects and reports on 2000-2005 and 3000-3005, "
                "and training, offline data, checkpoint choice and the paired scenes use the others. Give fresh seeds.")
    if a.envs < 2 or a.pairs < 2 or a.t0 < 0 or min(a.horizons) < 1:
        p.error("--envs and --pairs must be at least 2, --t0 at least 0, and every horizon at least 1.")
    if a.out.resolve().is_relative_to(ROOT.resolve()):
        p.error(f"--out {a.out} lies below runs/; this exploration writes nothing there.")
    return a


def check_files(a: argparse.Namespace) -> None:
    """Fail before any model loads, with the step that makes each missing file."""
    missing = [str(ROOT / f"{STEMS[f]}_{arm}_s{i}" / "best.pt") for arm in a.arms for i in a.run_seeds
               for d in a.directions for f in d if not (ROOT / f"{STEMS[f]}_{arm}_s{i}" / "best.pt").exists()]
    if missing:
        raise SystemExit(f"missing checkpoints: {sorted(set(missing))}. Train them with scripts/train.py "
                         "(see scripts/run_gate.sh), or drop those arms and run seeds.")
    for form in STEMS:
        short, g = chosen(ROOT, form)
        if not B.pca_path(ROOT, short, g).exists():
            raise SystemExit(f"{B.pca_path(ROOT, short, g)} does not exist. Run scripts/step0_probe.py for "
                             f"backbone {short} first.")


@torch.no_grad()
def donor_rollout(form: str, bb: B.Backbone, cfg: SimConfig, s: int, envs: int, t0: int, hs: list[int],
                  dev: torch.device) -> dict:
    """Snapshots keyed by k = t - t0 for k in {0} and hs: box pose, features, and the mask of ended envs."""
    sim = GoalSim(envs, form, cfg, s, str(dev))
    ctrl = Scripted(sim, NOISE, s)
    ended = torch.zeros(envs, dtype=torch.bool, device=dev)
    out = {"box": {}, "feat": {}, "ended": {}, "acts": []}
    for t in range(t0 + max(hs) + 1):
        k = t - t0
        if k == 0 or k in hs:
            out["box"][k], out["ended"][k] = sim.box.clone(), ended.clone()
            out["feat"][k] = encode_scenes(bb, sim.box, sim.robot, form, cfg)
        if k == 0:
            out["prop"] = sim.proprio()
        if k == max(hs):
            return out
        a = ctrl.act()
        if k >= 0:
            out["acts"].append(a)
        _, term, trunc = sim.step(a)
        ended |= term | trunc
    raise AssertionError("the rollout loop ends at t0 + max(horizons)")


@torch.no_grad()
def goal_latents(na, nb, ridge: dict, mean_map: dict, roll: dict, native: Tensor, h: int) -> dict[str, Tensor]:
    """Each goal [E, 32] in B's space. e_w of B ends in norm_w, so a mapped goal goes through norm_w too."""
    zw, zb = na.e_w(roll["feat"][0]), na.e_b(roll["prop"])
    z0 = zw
    for k in range(h):
        zw, zb = na.roll(zw, zb, roll["acts"][k])
    put = lambda m, z: M.apply(m, nb.norm_w, z=z.float())
    return {"imagined": put(ridge, zw), "encoded": put(ridge, na.e_w(roll["feat"][h])), "copy": put(ridge, z0),
            "mean": put(mean_map, z0), "native": nb.e_w(native)}


def recipient_task(form: str, bb: B.Backbone, cfg: SimConfig, s: int, start: Tensor, goal_xy: Tensor,
                   dev: torch.device) -> GoalTask:
    """A fresh task with A's box at t0 and the goal at A's true box position at t0 + H.
    The fresh sim has latched, touch, last_action and t at zero; free_robot keeps start_clear, so touch stays false.
    task.goal_feat and task.goal_box still hold the sim's own goal; evaluate never reads them with a goal_latent."""
    task = GoalTask(start.shape[0], form, bb, cfg, seed=s + TASK_OFFSET, device=dev)
    task.sim.box = start.clone()
    task.sim.robot = free_robot(start, cfg, torch.Generator().manual_seed(s + ROBOT_OFFSET)).to(dev)
    task.sim.goal = goal_xy.clone()
    return task


def fresh(task: GoalTask) -> GoalTask:
    out = copy.copy(task)
    out.sim = copy.deepcopy(task.sim)
    return out


def summary(ep: dict[str, Tensor], mask: Tensor, cfg: SimConfig) -> dict:
    n = int(mask.sum())
    if n == 0:
        return {"count": 0, "success": None, "interval": None, "final_dist_median": None,
                "first_dist_median": None, "displacement_median": None, "first_dist_in_train_range": None}
    succ, first = ep["success"][mask].float(), ep["first_dist"][mask]
    iv = list(mean_interval(succ, torch.Generator().manual_seed(0))[1:]) if n >= 2 else None
    in_range = (first >= cfg.goal_dist_min) & (first <= cfg.goal_dist_max)
    return {"count": n, "success": float(succ.mean()), "interval": iv,
            "final_dist_median": float(ep["final_dist"][mask].median()), "first_dist_median": float(first.median()),
            "displacement_median": float(ep["disp"][mask].median()), "first_dist_in_train_range": float(in_range.float().mean())}


def main() -> None:
    a = parse()
    check_files(a)
    dev, t_start = torch.device(a.device), time.time()
    hs = sorted(set(a.horizons))
    bbs, cfg, pairs, rolls, natives, tasks, eps, secs = {}, None, {}, {}, {}, {}, {}, []
    for arm in a.arms:
        for i in a.run_seeds:
            nets, recs = {}, {}
            for form in STEMS:                  # every direction needs both forms
                nets[form], recs[form] = load_run(ROOT / f"{STEMS[form]}_{arm}_s{i}", dev)
                cfg = cfg or SimConfig(**recs[form]["sim"])
                if SimConfig(**recs[form]["sim"]) != cfg:
                    raise SystemExit(f"{STEMS[form]}_{arm}_s{i} trained on another sim config; the runs do not pair.")
                if form not in bbs:
                    bbs[form] = B.load(ROOT, recs[form]["backbone"], recs[form]["g"], dev)
                if bbs[form].hash != recs[form]["pca_sha256"]:
                    raise SystemExit(f"the PCA of {recs[form]['backbone']} differs from the one that "
                                     f"{STEMS[form]}_{arm}_s{i} trained on. Restore the PCA file or train again.")
            if a.t0 + max(hs) >= cfg.horizon:
                raise SystemExit(f"t0 + max(horizons) = {a.t0 + max(hs)} reaches the episode horizon {cfg.horizon}.")
            if not pairs:
                gen = torch.Generator().manual_seed(PAIR_SEED)
                box = draw_box(a.pairs, cfg, gen)
                with torch.no_grad():
                    for form in STEMS:          # fixed order, so the robot draws match the scratch script
                        pairs[form] = encode_scenes(bbs[form], box, free_robot(box, cfg, gen), form, cfg)
            for fa, fb in a.directions:
                na, nb = nets[fa], nets[fb]
                with torch.no_grad():
                    za, zb = na.e_w(pairs[fa]).float(), nb.e_w(pairs[fb]).float()
                ridge, mean_map = M.fit_ridge(za, zb, 1.0), M.mean(zb)
                for s in a.env_seeds:
                    if (fa, s) not in rolls:
                        rolls[fa, s] = donor_rollout(fa, bbs[fa], cfg, s, a.envs, a.t0, hs, dev)
                    r, line = rolls[fa, s], []
                    for h in hs:
                        if (fa, fb, s, h) not in tasks:
                            true_h = r["box"][h]
                            robot = mixed_robot(true_h, cfg, torch.Generator().manual_seed(s + NATIVE_OFFSET))
                            with torch.no_grad():
                                natives[fa, fb, s, h] = encode_scenes(bbs[fb], true_h, robot, fb, cfg)
                            tasks[fa, fb, s, h] = recipient_task(fb, bbs[fb], cfg, s, r["box"][0], true_h[:, :2], dev)
                        goals = goal_latents(na, nb, ridge, mean_map, r, natives[fa, fb, s, h], h)
                        keep = ~r["ended"][h]
                        disp = (r["box"][h][:, :2] - r["box"][0][:, :2]).norm(dim=-1)
                        for v in VARIANTS:
                            gen = torch.Generator(device=dev).manual_seed(s + ACTION_SEED_OFFSET)
                            t1 = time.time()
                            ep = {k: x.cpu() for k, x in evaluate(nb, fresh(tasks[fa, fb, s, h]), a.mode, gen,
                                                                  goal_latent=goals[v]).items()}
                            secs.append(time.time() - t1)
                            ep["disp"], ep["keep"] = disp.cpu(), keep.cpu()
                            eps.setdefault((arm, i, f"{fa}->{fb}", h, v), []).append(ep)
                            line.append(f"H{h} {v} {float(ep['success'][ep['keep']].float().mean()):.2f}")
                    print(f"arm {arm} s{i} {fa}->{fb} env {s}: " + ", ".join(line)
                          + f" | {secs[-1]:.1f} s per evaluate", flush=True)
    write(a, cfg, eps, secs, t_start)


def write(a: argparse.Namespace, cfg: SimConfig, eps: dict, secs: list[float], t_start: float) -> None:
    per_seed, pooled = [], {}
    for (arm, i, d, h, v), parts in eps.items():
        ep = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
        moved = ep["keep"] & (ep["disp"] > cfg.pos_tol)
        row = {"arm": arm, "run_seed": i, "direction": d, "horizon": h, "variant": v,
               "all": summary(ep, ep["keep"], cfg), "moved": summary(ep, moved, cfg)}
        per_seed.append(row)
        pooled.setdefault((arm, d, h, v), []).append(row)
    mean = lambda rows, sub: (None if any(r[sub]["success"] is None for r in rows)
                              else sum(r[sub]["success"] for r in rows) / len(rows))
    over_seeds = [{"arm": arm, "direction": d, "horizon": h, "variant": v, "run_seeds": len(rows),
                   "success_all": mean(rows, "all"), "success_moved": mean(rows, "moved"),
                   "count_all": sum(r["all"]["count"] for r in rows), "count_moved": sum(r["moved"]["count"] for r in rows)}
                  for (arm, d, h, v), rows in pooled.items()]
    out = {"args": {k: (str(x) if isinstance(x, Path) else x) for k, x in vars(a).items()}, "sim": vars(cfg),
           "runs": sorted({f"{STEMS[f]}_{arm}_s{i}" for arm in a.arms for i in a.run_seeds for d in a.directions for f in d}),
           "time": datetime.now(timezone.utc).isoformat(), "seconds": time.time() - t_start,
           "seconds_per_evaluate": sum(secs) / len(secs), "per_run_seed": per_seed, "mean_over_run_seeds": over_seeds}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    part = a.out.with_name(a.out.name + ".part")
    part.write_text(json.dumps(out, indent=1))
    os.replace(part, a.out)
    fmt = lambda x: "  null" if x is None else f"{x:6.3f}"
    print(f"\nsuccess, mean over run seeds ({a.mode}); moved = kept envs with displacement above pos_tol {cfg.pos_tol}")
    print(f"{'arm':4s} {'direction':17s} {'H':>3s} {'variant':9s} {'all':>6s} {'n':>5s} {'moved':>6s} {'n':>5s}")
    for r in over_seeds:
        print(f"{r['arm']:4s} {r['direction']:17s} {r['horizon']:3d} {r['variant']:9s} {fmt(r['success_all'])} "
              f"{r['count_all']:5d} {fmt(r['success_moved'])} {r['count_moved']:5d}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
