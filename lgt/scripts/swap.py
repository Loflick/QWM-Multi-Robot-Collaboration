"""Step 5: the swap test of PLAN.md section 9 for one directed pair.

    python scripts/swap.py --donor runs/pusher_dinov2_on_s0 --recipient runs/gripper_siglip_on_s0 \
        --align runs/align/pusher_dinov2_on_s0__gripper_siglip_on_s0.pt \
        --select-seeds 2000 2001 2002 2003 2004 2005 --report-seeds 3000 3001 3002 3003 3004 3005 --envs 256

The align file of a pair serves both directions; the donor and the recipient choose one.

For each env seed: the env of the recipient draws the start and the goal. The goal scene
(task.goal_box) is rendered with the body of the donor at a donor pose (mixed_robot, from a
generator of its own), and encoded with the donor backbone and the donor E_w, one time. Each map
turns that latent into a goal latent of the recipient, and the recipient runs evaluate() with it.
Every map runs on the same episodes: each run starts from a copy of one fresh task, with one
search generator seed for each env seed.

- Selection seeds: rotation_k for every k with the search. k is the k of the best success; a tie
  goes to the smaller k. Nothing is chosen on the report seeds.
- Report seeds: every map with the search and with the mean action, and rotation_k at every k
  with the search (detail table 7).
- Second variant (report only): the donor runs the episode in its own body from the same box
  start, goal, and robot start. The last frame of the donor episode gives the goal latent of
  rotation_k. Episodes where the donor fails stay in the file with the mask `kept` = false.

Output: runs/swap/<donor>__to__<recipient>.pt (per-episode values) and .json (summary).
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import torch
from torch import Tensor

from lgt import align as M
from lgt.evaluate import ACTION_SEED_OFFSET, evaluate
from lgt.nets import Nets
from lgt.record import ROOT, base_record, pick_device, root_dir, same_lock, save, write_json
from lgt.runs import load_backbone_of, load_run
from lgt.sim import SimConfig
from lgt.task import GoalTask, encode_scenes, mixed_robot

MAPS = ("rotation_k", "rotation", "ridge", "whitened", "identity", "random", "shuffled", "mean", "oracle", "native")
MODES = ("search", "mean")
SMOKE_KS, SMOKE_ENVS = (M.FIXED_K, M.FULL_RANK), 2
DONOR_POSE_OFFSET = 5_555_555        # the donor pose generator differs from the env and goal generators


def fresh(task: GoalTask) -> GoalTask:
    """A task at the same start that shares the backbone and the goal features. Nothing is encoded again."""
    out = copy.copy(task)
    out.sim = copy.deepcopy(task.sim)
    return out


def run(nets: Nets, task: GoalTask, goal: Tensor, mode: str, seed: int) -> dict[str, Tensor]:
    gen = torch.Generator(device=task.device).manual_seed(seed + ACTION_SEED_OFFSET)
    return {k: v.cpu() for k, v in evaluate(nets, fresh(task), mode, gen, goal_latent=goal).items()}


def cat(parts: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def summary(ep: dict[str, Tensor], mask: Tensor | None = None) -> dict[str, float]:
    ep = ep if mask is None else {k: v[mask] for k, v in ep.items()}
    if ep["success"].numel() == 0:
        return {"success": None, "episodes": 0}
    return {"success": float(ep["success"].float().mean()), "episodes": int(ep["success"].numel()),
            "final_dist_median": float(ep["final_dist"].median()), "first_dist_median": float(ep["first_dist"].median())}


def retention(table: dict[str, dict], key: str) -> float | None:
    """(success(map) - success(mean)) / (success(native) - success(mean)), PLAN.md step 5."""
    if not {"mean", "native", key} <= table.keys() or table[key]["success"] is None:
        return None
    den = table["native"]["success"] - table["mean"]["success"]
    return None if den == 0 else (table[key]["success"] - table["mean"]["success"]) / den


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--donor", required=True, help="run directory of the donor, or its name below --root")
    p.add_argument("--recipient", required=True, help="run directory of the recipient, or its name below --root")
    p.add_argument("--align", required=True, help="runs/align/<A>__<B>.pt of this pair, in either order")
    p.add_argument("--select-seeds", type=int, nargs="+", default=[2000, 2001, 2002, 2003, 2004, 2005])
    p.add_argument("--report-seeds", type=int, nargs="+", default=[3000, 3001, 3002, 3003, 3004, 3005])
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--maps", nargs="+", choices=MAPS, default=list(MAPS), help="maps on the report seeds")
    p.add_argument("--skip-variant", action="store_true", help="leave out the second variant")
    p.add_argument("--root", default=str(ROOT / "runs"))
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)
    here = base_record(SimConfig())                  # the environment check comes first
    root, dev = root_dir(args.root, args.smoke), pick_device(args.smoke)
    if set(args.select_seeds) & set(args.report_seeds):
        raise ValueError(f"seeds {sorted(set(args.select_seeds) & set(args.report_seeds))} are both selection and "
                         "report seeds. Nothing is chosen on the report seeds; give two disjoint lists.")
    used = {0, 1, 2, 100, 101, 102, 1000, 1001} & (set(args.select_seeds) | set(args.report_seeds))
    if used and not args.smoke:
        raise ValueError(f"seeds {sorted(used)} already serve training, the offline data, or the checkpoint choice. "
                         "Give selection and report seeds that no earlier step used.")
    if not {"mean", "native"} <= set(args.maps):
        raise ValueError("--maps must hold mean and native; retention needs both.")
    donor, recipient = M.run_path(args.donor, root), M.run_path(args.recipient, root)
    al_path = Path(args.align)
    if not al_path.exists() and (root / "align" / al_path.name).exists():
        al_path = root / "align" / al_path.name
    if not al_path.exists():
        raise FileNotFoundError(f"{args.align} does not exist. Run scripts/pairs.py and scripts/align.py first.")
    al = torch.load(al_path, map_location="cpu", weights_only=False)
    prec = al["record"]["pairs_record"]
    pair = {(prec["a"], prec["b"]): ("a_to_b", "a", "b"), (prec["b"], prec["a"]): ("b_to_a", "b", "a")}
    if (donor.name, recipient.name) not in pair:
        raise RuntimeError(f"{al_path} holds runs {prec['a']} and {prec['b']}, not donor {donor.name} and recipient "
                           f"{recipient.name}. Give the align file of this pair.")
    direction, src, dst = pair[(donor.name, recipient.name)]
    M.check_checkpoint(donor, prec[f"sha_{src}"], f"align file {al_path}")
    M.check_checkpoint(recipient, prec[f"sha_{dst}"], f"align file {al_path}")
    nets_d, rec_d = load_run(donor, dev)
    nets_r, rec_r = load_run(recipient, dev)
    here["sim"] = rec_r["sim"]
    same_lock(here, rec_r, f"this script and run {recipient.name}")
    same_lock(here, al["record"], f"this script and align file {al_path}")
    M.check_pair(rec_d, rec_r, donor.name, recipient.name)
    cfg = SimConfig(**rec_r["sim"])
    bb_d = load_backbone_of(root, rec_d, dev)
    same_bb = all(rec_d[k] == rec_r[k] for k in ("backbone", "g", "pca_sha256"))    # else load_backbone_of checks
    bb_r = bb_d if same_bb else load_backbone_of(root, rec_r, dev)
    maps, norm = al["maps"][direction], nets_r.norm_w
    ks = SMOKE_KS if args.smoke else tuple(al["record"]["ks"])
    sel_seeds, rep_seeds, envs = ((args.select_seeds[:1], args.report_seeds[:1], SMOKE_ENVS) if args.smoke
                                  else (args.select_seeds, args.report_seeds, args.envs))

    @torch.no_grad()
    def prepare(seed: int) -> tuple[GoalTask, Tensor]:
        """The recipient task of an env seed, and the donor latent of its goal scene."""
        task = GoalTask(envs, rec_r["form"], bb_r, cfg, seed=seed, device=dev)
        pose_gen = torch.Generator().manual_seed(seed + DONOR_POSE_OFFSET)
        robot = mixed_robot(task.goal_box, cfg, pose_gen)
        return task, nets_d.e_w(encode_scenes(bb_d, task.goal_box, robot, rec_d["form"], cfg))

    @torch.no_grad()
    def goal_of(key: str, task: GoalTask, z_goal: Tensor) -> Tensor:
        if key == "native":                          # e_w ends in norm_w, the LayerNorm of the recipient
            return nets_r.e_w(task.goal_feat)
        return M.apply(maps[key], norm, z=z_goal, pose=task.goal_box)

    select = {f"rotation_k{k}": [] for k in ks}
    for seed in sel_seeds:
        task, z_goal = prepare(seed)
        for key in select:
            select[key].append(run(nets_r, task, goal_of(key, task, z_goal), "search", seed))
        print(f"selection seed {seed} done", flush=True)
    select = {key: cat(parts) for key, parts in select.items()}
    by_k = {k: float(select[f"rotation_k{k}"]["success"].float().mean()) for k in ks}
    chosen = max(ks, key=lambda k: (by_k[k], -k))
    print("selection success by k: " + ", ".join(f"{k}: {v:.3f}" for k, v in by_k.items()) + f"; chosen k = {chosen}",
          flush=True)

    alias = {"rotation_k": f"rotation_k{chosen}", "rotation": f"rotation_k{M.FULL_RANK}",
             "shuffled": f"shuffled_k{chosen}"}
    keys = list(dict.fromkeys(alias.get(name, name) for name in args.maps))
    plan = {"search": list(dict.fromkeys(keys + [f"rotation_k{k}" for k in ks])), "mean": keys}
    report = {mode: {key: [] for key in plan[mode]} for mode in MODES}
    variant = {"donor": [], **{mode: [] for mode in MODES}}
    for seed in rep_seeds:
        task, z_goal = prepare(seed)
        goals = {key: goal_of(key, task, z_goal) for key in plan["search"]}
        for mode in MODES:
            for key in plan[mode]:
                report[mode][key].append(run(nets_r, task, goals[key], mode, seed))
        if not args.skip_variant:
            with torch.no_grad():
                dtask = GoalTask(envs, rec_d["form"], bb_d, cfg, seed=seed, device=dev)
                for attr in ("box", "goal", "robot"):            # same box start, goal, and robot start
                    setattr(dtask.sim, attr, getattr(task.sim, attr).clone())
                gen = torch.Generator(device=dev).manual_seed(seed)
                variant["donor"].append({k: v.cpu() for k, v in
                                         evaluate(nets_d, dtask, "search", gen, goal_latent=z_goal).items()})
                last = nets_d.e_w(encode_scenes(bb_d, dtask.sim.box, dtask.sim.robot, rec_d["form"], cfg))
                g_last = M.apply(maps[alias["rotation_k"]], norm, z=last, pose=dtask.sim.box)
            for mode in MODES:
                variant[mode].append(run(nets_r, task, g_last, mode, seed))
        print(f"report seed {seed} done", flush=True)
    report = {mode: {key: cat(parts) for key, parts in report[mode].items()} for mode in MODES}

    table = {mode: {key: summary(ep) for key, ep in report[mode].items()} for mode in MODES}
    reten = {mode: {key: retention(table[mode], key) for key in table[mode]} for mode in MODES}
    var_out, var_json = None, None
    if not args.skip_variant:
        var_out = {"donor": cat(variant["donor"]), **{mode: cat(variant[mode]) for mode in MODES}}
        kept = var_out["donor"]["success"]
        var_out["kept"] = kept
        var_json = {"episodes": int(kept.numel()), "kept": int(kept.sum()), "left_out": int((~kept).sum()),
                    "map": alias["rotation_k"]}
        for mode in MODES:
            sub = {"variant": summary(var_out[mode], kept),
                   **{key: summary(report[mode][key], kept) for key in ("mean", "native") if key in report[mode]}}
            var_json[mode] = {**sub, "retention": retention(sub, "variant")}
        print(f"second variant: donor succeeds in {var_json['kept']} of {var_json['episodes']} episodes", flush=True)
    for mode in MODES:
        print(f"{mode}: " + ", ".join(f"{k} {v['success']:.3f}" for k, v in table[mode].items()), flush=True)

    out = root / "swap" / f"{donor.name}__to__{recipient.name}.pt"
    record = {**here, "donor": donor.name, "recipient": recipient.name, "direction": direction,
              "align": str(al_path.resolve()), "record_donor": rec_d, "record_recipient": rec_r,
              "select_seeds": sel_seeds, "report_seeds": rep_seeds, "envs": envs, "ks": list(ks), "maps": args.maps,
              "donor_pose_offset": DONOR_POSE_OFFSET, "smoke": args.smoke}
    save(out, {"record": record, "chosen_k": chosen, "alias": alias, "select": select, "report": report,
               "variant": var_out})
    write_json(out.with_suffix(".json"), {
        "record": {k: v for k, v in record.items() if not k.startswith("record_")},
        "chosen_k": chosen, "alias": alias, "select_success_by_k": {str(k): v for k, v in by_k.items()},
        "scale": maps[alias["rotation_k"]]["scale"], "report": table, "retention": reten, "variant": var_json})
    print(f"wrote {out} and {out.with_suffix('.json')}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
