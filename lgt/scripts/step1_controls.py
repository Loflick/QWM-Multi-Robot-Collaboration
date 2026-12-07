"""Step 1 of PLAN.md section 9: do the scripted controllers work?

    python scripts/step1_controls.py --envs 256 --seeds 0 1 2 3 --noise 0.0 0.2
Pass: each form succeeds in at least 90 percent for every seed and both noise values.
The simulator runs on CPU here; it needs no GPU.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from lgt.record import ROOT, RULE_FAILED, base_record, root_dir, write_json
from lgt.sim import FORMS, SimConfig, scripted_success

MIN_SUCCESS = 0.90


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--noise", type=float, nargs="+", default=[0.0, 0.2])
    p.add_argument("--root", default=str(ROOT / "runs"))
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    envs, seeds = (16, args.seeds[:1]) if args.smoke else (args.envs, args.seeds)
    rows = []
    for form in FORMS:
        for seed in seeds:
            for noise in args.noise:
                r = scripted_success(form, envs, seed, noise)
                r.update(seed=seed, envs=envs, **{"pass": r["success"] >= MIN_SUCCESS})
                rows.append(r)
                print(f"{form} seed {seed} noise {noise}: {r['success']:.3f}", flush=True)
    ok = all(r["pass"] for r in rows)
    out = root_dir(args.root, args.smoke) / "step1" / "result.json"
    write_json(out, {**base_record(SimConfig()), "min_success": MIN_SUCCESS, "rows": rows, "pass": ok, "smoke": args.smoke})
    print(f"wrote {out}; pass={ok}")
    return 0 if ok or args.smoke else RULE_FAILED


if __name__ == "__main__":
    sys.exit(main())
