"""Step 4, second part: fit every map in both directions, and measure the offline reads and the body.

    python scripts/align.py --pairs runs/pairs/<A>__<B>.pt

It reads one pairs file and loads no backbone: every image was encoded in pairs.py.

- Maps, for A to B and for B to A, on the fit scenes: rotation_k and shuffled_k for every k of
  PLAN.md 5.7, ridge with the weight chosen on the selection scenes, identity, random, mean, and
  oracle.
- Position read on the report scenes: an MLP probe from the native z_w of the recipient to the
  box position, applied to the mapped latents. Median and 90th percentile error in metres.
- Value read: the recipient critic score (mean minus 2.0 standard deviations over the heads, as
  in the search) of 9 candidate actions (8 actor samples and the actor mean, under the native
  goal) for the report-half states of the recipient. State i gets report scene i as its goal.
- Body measures, the reverse check, the spectrum, and the two backbone controls of step 4.

Output: runs/align/<A>__<B>.pt (the maps) and runs/align/<A>__<B>.json (every number).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import Tensor

from lgt import align as M
from lgt.probe import canonical_correlations, fit_mlp, participation_ratio, r_squared
from lgt.record import ROOT, base_record, pick_device, root_dir, same_lock, save, write_json
from lgt.runs import load_run
from lgt.search import SearchConfig, candidates
from lgt.sim import SimConfig

SHARED = 0.9                       # a canonical correlation above this value is a shared direction
PROBE_STEPS, SMOKE_PROBE_STEPS = 3000, 200
SEARCH = SearchConfig()
DIRECTIONS = {"a_to_b": ("a", "b"), "b_to_a": ("b", "a")}


def rows(x: Tensor, part: list[int]) -> Tensor:
    return x[part[0]:part[1]]


def error_m(pred: Tensor, xy: Tensor) -> dict[str, float]:
    d = (pred - xy).norm(dim=-1)
    return {"median_m": float(d.median()), "p90_m": float(d.quantile(0.9))}


def fit_maps(z_src: Tensor, z_dst: Tensor, pose: Tensor, parts: dict, norm, gen: torch.Generator,
             steps: int) -> tuple[dict, dict, dict]:
    fa, fb = rows(z_src, parts["fit"]), rows(z_dst, parts["fit"])
    maps = {f"rotation_k{k}": M.fit_rotation(fa, fb, k) for k in M.KS}
    perm = torch.randperm(fa.shape[0], generator=gen)               # one order for every k
    maps.update({f"shuffled_k{k}": M.shuffled(fa, fb, k, perm) for k in M.KS})
    maps["ridge"], ridge_err = M.select_ridge(fa, fb, rows(z_src, parts["select"]), rows(z_dst, parts["select"]), norm)
    maps["whitened"], white_err = M.select_whitened(fa, fb, rows(z_src, parts["select"]), rows(z_dst, parts["select"]), norm)
    maps["identity"] = M.identity(z_src.shape[1])
    maps["random"] = M.random(fa, fb, gen)
    maps["mean"] = M.mean(fb)
    maps["oracle"] = M.oracle(rows(pose, parts["fit"]), fb, gen, steps)
    return maps, {str(w): e for w, e in ridge_err.items()}, white_err


def ranks(x: Tensor) -> Tensor:
    return x.argsort(-1).argsort(-1).float()


@torch.no_grad()
def value_read(nets, z_w: Tensor, z_b: Tensor, native: Tensor, goals: dict[str, Tensor],
               gen: torch.Generator) -> dict[str, dict[str, float]]:
    c = SEARCH.samples + 1
    acts = candidates(nets, z_w, z_b, native, gen, SEARCH.samples)        # [M, 9, 3]
    ex = lambda x: x.unsqueeze(1).expand(-1, c, -1)
    w, b = ex(z_w), ex(z_b)
    base = nets.q(w, b, ex(native), acts).mean(-1)            # the plain critic, PLAN.md step 4
    out = {}
    for name, g in goals.items():
        score = nets.q(w, b, ex(g), acts).mean(-1)
        rho = 1 - 6 * ((ranks(score) - ranks(base)) ** 2).sum(-1) / (c * (c * c - 1))   # Spearman, no ties
        out[name] = {"rank_corr": float(rho.mean()),
                     "best_agree": float((score.argmax(-1) == base.argmax(-1)).float().mean())}
    return out


def body_of(z: Tensor, robot: Tensor, xy: Tensor, st: dict, half: int, parts: dict, steps: int, dev):
    """Probe R squared from z_w (paired scenes) and from z_b (states) to the box and the robot position.
    Returns the measures and the z_w box probe, which is also the position-read probe."""
    fit, rep = parts["fit"], parts["report"]
    box_probe = fit_mlp(rows(z, fit), rows(xy, fit), steps)
    robot_probe = fit_mlp(rows(z, fit), rows(robot, fit), steps)
    sf, sr = (st["env"] < half).to(dev), (st["env"] >= half).to(dev)
    zb, sbox, srob = st["z_b"].to(dev), st["box"][:, :2].to(dev), st["robot"].to(dev)
    zb_box = fit_mlp(zb[sf], sbox[sf], steps)
    zb_robot = fit_mlp(zb[sf], srob[sf], steps)
    out = {"zw_box_r2": r_squared(box_probe(rows(z, rep)), rows(xy, rep)),
           "zw_robot_r2": r_squared(robot_probe(rows(z, rep)), rows(robot, rep)),
           "zb_box_r2": r_squared(zb_box(zb[sr]), sbox[sr]),
           "zb_robot_r2": r_squared(zb_robot(zb[sr]), srob[sr]),
           "zw_box_error": error_m(box_probe(rows(z, rep)), rows(xy, rep)),
           "participation": participation_ratio(z)}
    return out, box_probe


def control(src: Tensor, dst: Tensor, xy: Tensor, parts: dict, k: int | None, norm, steps: int) -> dict:
    """Position read of `rotation` between two control spaces, and of the native control latent."""
    fit, rep = parts["fit"], parts["report"]
    m = M.fit_rotation(rows(src, fit), rows(dst, fit), k)
    probe = fit_mlp(rows(dst, fit), rows(xy, fit), steps)
    return {"rotation": error_m(probe(M.apply(m, norm, z=rows(src, rep))), rows(xy, rep)),
            "native": error_m(probe(rows(dst, rep)), rows(xy, rep)), "scale": m["scale"], "k": m["k"]}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--pairs", required=True, help="runs/pairs/<A>__<B>.pt")
    p.add_argument("--seed", type=int, default=0, help="seed of the random map, the shuffle, the probes, the oracle")
    p.add_argument("--root", default=str(ROOT / "runs"))
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)
    here = base_record(SimConfig())                  # the environment check comes first
    root, dev = root_dir(args.root, args.smoke), pick_device(args.smoke)
    path = Path(args.pairs)
    if not path.exists() and (root / "pairs" / path.name).exists():
        path = root / "pairs" / path.name
    if not path.exists():
        raise FileNotFoundError(f"{args.pairs} does not exist. Run scripts/pairs.py for this pair first.")
    data = torch.load(path, map_location="cpu", weights_only=False)
    rec = data["record"]
    here["sim"] = rec["sim"]
    same_lock(here, rec, f"this script and pairs file {path}")
    nets, runs = {}, {"a": Path(rec["run_a"]), "b": Path(rec["run_b"])}
    for r in ("a", "b"):
        M.check_checkpoint(runs[r], rec[f"sha_{r}"], f"pairs file {path}")
        nets[r], _ = load_run(runs[r], dev)
    steps = SMOKE_PROBE_STEPS if args.smoke else PROBE_STEPS
    parts, half = rec["split"], rec["state_envs"] // 2
    box, xy = data["box"].to(dev), data["box"][:, :2].to(dev)
    z = {r: data[f"z_{r}"].to(dev) for r in ("a", "b")}

    body, probes = {}, {}
    for r in ("a", "b"):
        body[r], probes[r] = body_of(z[r], data[f"robot_{r}"].to(dev), xy, data[f"states_{r}"], half, parts, steps, dev)
    cca = canonical_correlations(rows(z["a"], parts["fit"]), rows(z["b"], parts["fit"]),
                                 rows(z["a"], parts["report"]), rows(z["b"], parts["report"]))
    rev_a, rev_b = data["rev_z_a"].to(dev), data["rev_z_b"].to(dev)
    rev = canonical_correlations(rows(rev_a, parts["fit"]), rows(rev_b, parts["fit"]),
                                 rows(rev_a, parts["report"]), rows(rev_b, parts["report"]))
    spec = M.spectrum(rows(z["a"], parts["fit"]), rows(z["b"], parts["fit"]))
    body["pair"] = {"cca_paired": cca.tolist(), "shared_paired": int((cca > SHARED).sum()),
                    "cca_reverse": rev.tolist(), "shared_reverse": int((rev > SHARED).sum()),
                    "shared_threshold": SHARED, "spectrum": spec[3].tolist()}
    print(f"body: shared directions {body['pair']['shared_paired']} paired, {body['pair']['shared_reverse']} reverse",
          flush=True)

    all_maps, result = {}, {"position_read": {}, "value_read": {}, "ridge_select_mse": {}, "scale": {},
                            "controls": {"raw": {}, "untrained": {}}}
    for d, (src, dst) in DIRECTIONS.items():
        norm = nets[dst].norm_w
        gen = torch.Generator().manual_seed(args.seed)
        maps, ridge_err, white_err = fit_maps(z[src], z[dst], box, parts, norm, gen, steps)
        all_maps[d] = maps
        rep_src, rep_dst, rep_pose = (rows(t, parts["report"]) for t in (z[src], z[dst], box))
        result["position_read"][d] = {
            **{name: error_m(probes[dst](M.apply(m, norm, z=rep_src, pose=rep_pose)), rep_pose[:, :2])
               for name, m in maps.items()},
            "native": error_m(probes[dst](rep_dst), rep_pose[:, :2])}
        st = data[f"states_{dst}"]
        keep = st["env"] >= half
        n = min(int(keep.sum()), rep_src.shape[0])
        goals = {name: M.apply(m, norm, z=rep_src[:n], pose=rep_pose[:n]) for name, m in maps.items()}
        vgen = torch.Generator(device=dev).manual_seed(args.seed)
        result["value_read"][d] = value_read(nets[dst], st["z_w"][keep][:n].to(dev), st["z_b"][keep][:n].to(dev),
                                             rep_dst[:n], {**goals, "native": rep_dst[:n]}, vgen)
        result["value_read"][d]["states"] = n
        result["ridge_select_mse"][d] = {"by_weight": ridge_err, "chosen": maps["ridge"]["weight"]}
        result.setdefault("whitened_select_mse", {})[d] = {
            "by_choice": white_err, "dims": maps["whitened"]["dims"], "k": maps["whitened"]["k"],
            "first_correlation": maps["whitened"]["first_correlation"],
            "second_correlation": maps["whitened"]["second_correlation"]}
        result["scale"][d] = maps[f"rotation_k{M.FULL_RANK}"]["scale"]
        result["controls"]["raw"][d] = control(data[f"raw_{src}"].to(dev), data[f"raw_{dst}"].to(dev), xy, parts,
                                               None, lambda x: x, steps)
        result["controls"]["untrained"][d] = control(data[f"untrained_{src}"].to(dev), data[f"untrained_{dst}"].to(dev),
                                                     xy, parts, M.FULL_RANK, norm, steps)
        pr = result["position_read"][d]
        print(f"{d}: position read median (m): rotation_k4 {pr['rotation_k4']['median_m']:.3f}, rotation "
              f"{pr['rotation_k31']['median_m']:.3f}, ridge {pr['ridge']['median_m']:.3f}, mean "
              f"{pr['mean']['median_m']:.3f}, native {pr['native']['median_m']:.3f}", flush=True)

    out = root / "align" / path.name
    record = {**here, "pairs": str(path.resolve()), "pairs_record": rec, "seed": args.seed, "probe_steps": steps,
              "ks": list(M.KS), "full_rank": M.FULL_RANK, "ridge_weights": list(M.RIDGE_WEIGHTS),
              "value_read_lcb": SEARCH.lcb, "smoke": args.smoke}
    save(out, {"record": record, "maps": all_maps})
    write_json(out.with_suffix(".json"), {"record": {k: v for k, v in record.items() if k != "pairs_record"},
                                          "a": rec["a"], "b": rec["b"], "body": body, **result})
    print(f"wrote {out} and {out.with_suffix('.json')}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
