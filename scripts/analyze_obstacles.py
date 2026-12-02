"""Decide O1 to O4 of docs/obstacles.md from the obstacle runs.

Usage: python scripts/analyze_obstacles.py --root runs --sim 2d --out runs/obst_2d_analysis.md

Reads <root>/obst_<sim>_<setting>_s<seed>/results/obst.json and, when present,
<root>/obst_<sim>_zeroshot/results/obst_<setting>.json.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from analyze_final import boot, outcomes

REF_LAG, STALE_LAG = 1, 4


def runs_by_setting(root: Path, sim: str) -> dict[str, list[Path]]:
    out: dict[str, list[Path]] = {}
    for d in sorted(root.glob(f"obst_{sim}_*_s*")):
        m = re.fullmatch(rf"obst_{re.escape(sim)}_(.+)_s(\d+)", d.name)
        if m and (d / "results" / "obst.json").exists():
            out.setdefault(m.group(1), []).append(d)
    return out


def rows_of(run: Path) -> list[dict]:
    return json.loads((run / "results" / "obst.json").read_text())["rows"]


def arm(rows, lag, name) -> np.ndarray | None:
    if name in ("mean", "sample"):
        return outcomes(rows, lag=lag, depth=-1, policy=name)
    return outcomes(rows, lag=lag, depth=int(name))


def boot_unpaired(a: list[np.ndarray], b: list[np.ndarray], n_boot: int, rng) -> tuple[float, float, float]:
    """Mean of a minus mean of b, each resampled on its own (settings are not paired)."""
    def draws(vs):
        out = np.zeros(n_boot)
        for v in vs:
            out += v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
        return out / len(vs)
    est = np.mean([v.mean() for v in a]) - np.mean([v.mean() for v in b])
    lo, hi = np.percentile(draws(a) - draws(b), [2.5, 97.5])
    return 100 * est, 100 * lo, 100 * hi


def fmt(t) -> str:
    return f"{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="runs")
    p.add_argument("--sim", default="2d")
    p.add_argument("--out", default=None)
    p.add_argument("--boot", type=int, default=10000)
    args = p.parse_args()
    root = Path(args.root)
    rng = np.random.default_rng(0)
    sets = runs_by_setting(root, args.sim)
    if not sets:
        raise SystemExit(f"no obst_{args.sim}_*_s* runs with results/obst.json under {root}")
    rows = {k: [rows_of(r) for r in v] for k, v in sets.items()}
    lines = [f"# Obstacle analysis ({args.sim})", "",
             "Paired bootstrap within a setting, unpaired across settings; 95 percent intervals in points.", ""]

    lines += ["## Success by arm, lag 1 (percent, mean over seeds)", "",
              "| Setting | Seeds | Mean | Sampled | Depth 0 | Depth 2 |", "|---|---|---|---|---|---|"]
    for k, rs in rows.items():
        vals = []
        for a in ("mean", "sample", "0", "2"):
            got = [arm(r, REF_LAG, a) for r in rs]
            vals.append("-" if any(g is None for g in got) else f"{100 * np.mean([g.mean() for g in got]):.1f}")
        lines.append(f"| {k} | {len(rs)} | " + " | ".join(vals) + " |")

    lines += ["", "## Contrasts", "", "| Contrast | Setting | Estimate [95% CI] | Seeds > 0 |", "|---|---|---|---|"]
    verdict: dict[str, list[str]] = {"O1": [], "O2": [], "O3": [], "O4": []}
    gains: dict[str, list[np.ndarray]] = {}
    for k, rs in rows.items():
        if k.endswith("_blind"):
            continue
        o1 = [arm(r, REF_LAG, "2") - arm(r, REF_LAG, "sample") for r in rs]
        t = boot(o1, args.boot, rng)
        per_seed = sum(boot([v], args.boot, rng)[1] > 0 for v in o1)
        lines.append(f"| O1 depth 2 - sampled, lag 1 | {k} | {fmt(t)} | {per_seed}/{len(rs)} |")
        if k != "none":
            verdict["O1"].append(f"{k}: {'confirmed' if per_seed == len(rs) else 'not confirmed'} ({per_seed}/{len(rs)} seeds)")
        gains[k] = [arm(r, REF_LAG, "2") - arm(r, REF_LAG, "0") for r in rs]
        stale = [arm(r, REF_LAG, "2") - arm(r, REF_LAG, "0") - (arm(r, STALE_LAG, "2") - arm(r, STALE_LAG, "0")) for r in rs]
        lines.append(f"| g(1) - g(4), staleness | {k} | {fmt(boot(stale, args.boot, rng))} | |")
    if "none" in gains:
        for k, g in gains.items():
            if k == "none":
                continue
            t = boot_unpaired(g, gains["none"], args.boot, rng)
            lines.append(f"| O2 g(1) here - g(1) no obstacles | {k} | {fmt(t)} | |")
            word = "confirmed" if t[1] > 0 else "refuted" if t[2] < 0 else "not resolved"
            verdict["O2"].append(f"{k}: {word} ({fmt(t)})")
    for k in rows:
        if not k.endswith("_blind") or k[: -len("_blind")] not in rows:
            continue
        base = k[: -len("_blind")]
        n = min(len(rows[base]), len(rows[k]))
        d = [arm(rows[base][i], REF_LAG, "2") - arm(rows[k][i], REF_LAG, "2") for i in range(n)]
        t = boot(d, args.boot, rng)
        lines.append(f"| O3 sensing - blind, depth 2, lag 1 | {base} | {fmt(t)} | |")
        verdict["O3"].append(f"{base}: {'confirmed' if t[1] > 0 else 'refuted' if t[2] < 0 else 'not resolved'} ({fmt(t)})")

    zs = root / f"obst_{args.sim}_zeroshot" / "results"
    if zs.exists():
        lines += ["", "## O4 zero shot (no obstacle training, blind), lag 1", "", "| Setting | Depth 2 | Sampled |", "|---|---|---|"]
        for f in sorted(zs.glob("obst_*.json")):
            r = json.loads(f.read_text())["rows"]
            d2, sm = arm(r, REF_LAG, "2"), arm(r, REF_LAG, "sample")
            lines.append(f"| {f.stem[5:]} | {100 * d2.mean():.1f} | {100 * sm.mean():.1f} |")
        verdict["O4"].append("descriptive, see table")

    lines += ["", "## Verdicts (docs/obstacles.md section 4)", ""]
    lines += [f"- **{h}**: " + ("; ".join(v) if v else "no data") for h, v in verdict.items()]
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        Path(args.out).write_text(text)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
