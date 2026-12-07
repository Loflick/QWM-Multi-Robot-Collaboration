"""Step 0 of PLAN.md section 9: do the frozen features hold the scene?

One call tests one backbone with the body of one form:
    python scripts/step0_probe.py --backbone dinov2 --form pusher --scenes 20000 --grids 4 8
It fits the PCA of every G on the first half of the scenes, saves it, fits probes on the same
half, and reports the error on the second half. Half of the scenes show the robot at a free pose
and half show it in touch with the box.

    python scripts/step0_probe.py --choose
reads every report under runs/step0 and writes runs/step0/choice.json: for each form the first
backbone that passes (primary, then the fallbacks), with the smallest G that passes. The two
forms never get the same backbone. Exit code 2 when a form has no passing backbone.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import torch

from lgt import backbone as B
from lgt.probe import fit_mlp, fit_ridge
from lgt.record import ROOT, RULE_FAILED, base_record, pick_device, read_json, root_dir, save, write_json
from lgt.render import render
from lgt.sim import FORMS, SimConfig
from lgt.task import CHUNK, draw_box, mixed_robot

MAX_BOX_ERROR = 0.10      # metres, median, MLP probe (PLAN.md step 0)


def probe_one(args: argparse.Namespace, root: Path) -> int:
    short = B.short_name(args.backbone)
    dev = pick_device(args.smoke)
    cfg, gen = SimConfig(), torch.Generator().manual_seed(args.seed)
    n = 256 if args.smoke else args.scenes
    steps = 200 if args.smoke else 3000
    if n % 2 or n < 256:
        raise ValueError(f"--scenes must be even and at least 256, got {n}.")
    record = base_record(cfg)
    bb = B.Backbone(short, max(args.grids), None, dev)
    box = draw_box(n, cfg, gen)
    robot = mixed_robot(box, cfg, gen)
    parts, native, t0 = {g: [] for g in args.grids}, None, time.time()
    for i in range(0, n, CHUNK):
        tok = bb.tokens(render(box[i:i + CHUNK].to(dev), robot[i:i + CHUNK].to(dev), args.form, cfg))
        native = list(tok.shape[1:])
        for g in args.grids:
            pooled = torch.nn.functional.adaptive_avg_pool2d(tok.permute(0, 3, 1, 2), g).permute(0, 2, 3, 1)
            parts[g].append(pooled.half().cpu())
    rate = n / (time.time() - t0)
    report = {**record, "backbone": bb.name, "short": short, "form": args.form, "scenes": n, "smoke": args.smoke,
              "token_grid": native[:2], "token_width": native[2], "prefix_tokens": bb.prefix,
              "images_per_second": round(rate, 1), "max_box_error_m": MAX_BOX_ERROR, "grids": {}}
    half = n // 2
    box, robot = box.to(dev), robot.to(dev)
    for g in args.grids:
        pooled = torch.cat(parts[g]).float().to(dev)
        pca = B.fit_pca(pooled[:half])
        x16 = ((pooled - pca["mean"].to(dev)) @ pca["basis"].to(dev) / pca["scale"]).half()
        if not torch.isfinite(x16).all():
            raise RuntimeError(f"features of {short} at G={g} leave the range of float16.")
        x = x16.float().reshape(n, -1)
        row = {"feature_dim": x.shape[1], "max_abs_feature": round(x.abs().max().item(), 2),
               "pca_scale": pca["scale"], "pca_sha256": B.pca_hash(pca)}
        for target, y in (("box", box[:, :2]), ("robot", robot)):
            er = (fit_ridge(x[:half], y[:half])(x[half:]) - y[half:]).norm(dim=-1)
            em = (fit_mlp(x[:half], y[:half], steps)(x[half:]) - y[half:]).norm(dim=-1)
            row[target] = {"ridge_median_m": round(er.median().item(), 4), "ridge_p90_m": round(er.quantile(0.9).item(), 4),
                           "mlp_median_m": round(em.median().item(), 4), "mlp_p90_m": round(em.quantile(0.9).item(), 4)}
        ang2 = 2 * box[:, 2:3]                              # the box looks the same after half a turn only with its stripe
        pred = fit_mlp(x[:half], torch.cat((torch.sin(ang2[:half]), torch.cos(ang2[:half])), -1), steps)(x[half:])
        err = torch.atan2(pred[:, 0], pred[:, 1]) - ang2[half:, 0]
        row["box_angle_mlp_median_rad"] = round((torch.atan2(torch.sin(err), torch.cos(err)).abs() / 2).median().item(), 4)
        row["pass"] = row["box"]["mlp_median_m"] <= MAX_BOX_ERROR
        report["grids"][str(g)] = row
        save(B.pca_path(root, short, g), {**pca, "backbone": bb.name, "g": g, "form": args.form})
        print(f"{short} {args.form} G={g}: box {row['box']['mlp_median_m']} m, robot {row['robot']['mlp_median_m']} m, "
              f"pass={row['pass']}", flush=True)
    report["pass"] = any(r["pass"] for r in report["grids"].values())
    out = root / "step0" / f"{args.form}_{short}.json"
    write_json(out, report)
    print(f"wrote {out}; {rate:.0f} images per second on {dev}", flush=True)
    return 0 if report["pass"] or args.smoke else RULE_FAILED


def choose(root: Path, smoke: bool) -> int:
    """Pick one backbone and one G for each form. The two forms never share a backbone. Smoke
    mode has too few scenes to pass the rule, so it takes the smallest G."""
    choice, taken, missing = {}, set(), []
    for form in FORMS:
        for short in (B.PRIMARY[form], *B.FALLBACKS):
            path = root / "step0" / f"{form}_{short}.json"
            if short in taken or not path.exists():
                continue
            rep = read_json(path)
            good = sorted(int(g) for g, r in rep["grids"].items() if r["pass"] or smoke)
            if good:
                g = good[0]
                choice[form] = {"backbone": short, "timm_name": rep["backbone"], "g": g,
                                "pca_sha256": rep["grids"][str(g)]["pca_sha256"],
                                "box_mlp_median_m": rep["grids"][str(g)]["box"]["mlp_median_m"],
                                "fallback": short != B.PRIMARY[form]}
                taken.add(short)
                break
        else:
            missing.append(form)
    if missing:
        print(f"step 0: no passing backbone for {missing}. Reports present: "
              f"{sorted(p.name for p in (root / 'step0').glob('*.json'))}. Run the next fallback of PLAN.md step 0.")
        return RULE_FAILED
    write_json(root / "step0" / "choice.json", choice)
    print(f"wrote {root / 'step0' / 'choice.json'}: {choice}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--backbone")
    p.add_argument("--form", choices=FORMS)
    p.add_argument("--scenes", type=int, default=20000)
    p.add_argument("--grids", type=int, nargs="+", default=[4, 8])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--root", default=str(ROOT / "runs"))
    p.add_argument("--choose", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    root = root_dir(args.root, args.smoke)
    if args.choose:
        return choose(root, args.smoke)
    if not args.backbone or not args.form:
        p.error("--backbone and --form are required unless --choose is given.")
    return probe_one(args, root)


if __name__ == "__main__":
    sys.exit(main())
