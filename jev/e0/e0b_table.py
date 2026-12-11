"""E0b: the table of team success for each variant, condition, and lag, with paired contrasts.

Usage: python jev/e0/e0b_table.py [--runs runs/e0b] [--seed 0] [--out jev/e0/results/e0b_s0.json]

It reads the files that jev/e0/e0b_queue.sh writes: <runs>/<variant>/<condition>_s<seed>/results/e0b/
depth2_lag<L>_<roll|hold>.json. Each evaluation uses the same env seeds, so episode i starts from the
same state in every cell of one variant. A contrast is a mean of differences over episodes, with a
paired bootstrap 95 percent interval (docs/methodology.md section 7b).

Rows of a variant:
    hold        the base checkpoint, the stale message as it is
    roll        the base checkpoint, the present forward correction of QWM
    roll@lag    a checkpoint trained at the lag of the test, with the forward correction
    p1, p12     the oracle path of jev/e0/ORACLE.md, with the forward correction

A missing file gives an empty cell. The script does not fail, because a queue fills the files in order.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LAGS = (1, 2, 4, 8)
ROWS = ("hold", "roll", "roll@lag", "p1", "p12")


def load(run: str, lag: int, move: str) -> np.ndarray | None:
    """Return the outcome of each episode (0 or 1), or None if the evaluation does not exist."""
    path = os.path.join(run, "results", "e0b", f"depth2_lag{lag}_{move}.json")
    if not os.path.exists(path):
        return None
    with open(path) as handle:
        data = json.load(handle)
    if "per_batch_success" not in data:
        sys.exit(f"{path} has no per_batch_success. Run the evaluation again with scripts/evaluate.py of this branch.")
    return np.asarray([x for batch in data["per_batch_success"] for x in batch], dtype=np.float64)


def cells(variant_dir: str, seed: int) -> dict[tuple[str, int], np.ndarray]:
    """Return the episodes of each (row, lag) that exists for one variant."""
    out: dict[tuple[str, int], np.ndarray] = {}

    def put(row: str, lag: int, condition: str, move: str) -> None:
        episodes = load(os.path.join(variant_dir, f"{condition}_s{seed}"), lag, move)
        if episodes is not None:
            out[(row, lag)] = episodes

    for lag in LAGS:
        put("hold", lag, "base", "hold")
        put("roll", lag, "base", "roll")
        put("roll@lag", lag, "base" if lag == 1 else f"lag{lag}", "roll")
        put("p1", lag, "p1", "roll")
        put("p12", lag, "p12", "roll")
    return out


def contrast(a: np.ndarray, b: np.ndarray, draws: int, rng: np.random.Generator) -> dict | None:
    """Mean of b minus a in points, with a paired bootstrap 95 percent interval over episodes."""
    if a.shape != b.shape:
        return None
    diff = (b - a) * 100.0
    index = rng.integers(0, diff.size, size=(draws, diff.size))
    means = diff[index].mean(axis=1)
    low, high = np.quantile(means, (0.025, 0.975))
    return {"diff": float(diff.mean()), "low": float(low), "high": float(high), "episodes": int(diff.size)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs", default=os.path.join(ROOT, "runs", "e0b"))
    p.add_argument("--seed", type=int, default=0, help="training seed")
    p.add_argument("--draws", type=int, default=10000)
    p.add_argument("--out", default="")
    args = p.parse_args()
    variants = sorted(d for d in glob.glob(os.path.join(args.runs, "*")) if os.path.isdir(d) and os.path.basename(d) != "smoke")
    if not variants:
        sys.exit(f"No variant folder in {args.runs}. Run jev/e0/e0b_queue.sh first, or set --runs.")
    rng = np.random.default_rng(0)
    result = {"seed": args.seed, "draws": args.draws, "variants": {}}
    for variant_dir in variants:
        name = os.path.basename(variant_dir)
        got = cells(variant_dir, args.seed)
        if not got:
            continue
        print(f"\n### {name} (training seed {args.seed}, search depth 2)\n")
        print("| Row | " + " | ".join(f"lag {lag}" for lag in LAGS) + " |")
        print("|---|" + "---|" * len(LAGS))
        table = {}
        for row in ROWS:
            if not any((row, lag) in got for lag in LAGS):
                continue
            means = {lag: float(got[(row, lag)].mean()) for lag in LAGS if (row, lag) in got}
            table[row] = means
            print(f"| {row} | " + " | ".join(f"{means[lag]:.3f}" if lag in means else "" for lag in LAGS) + " |")
        pairs = []
        for lag in LAGS:
            for a, b in (("hold", "roll"), ("roll", "roll@lag"), ("roll", "p1"), ("roll", "p12"), ("roll@lag", "p12"), ("p1", "p12")):
                if lag == 1 and "roll@lag" in (a, b):
                    continue  # at lag 1 the two rolls are one checkpoint
                if (a, lag) in got and (b, lag) in got:
                    c = contrast(got[(a, lag)], got[(b, lag)], args.draws, rng)
                    if c is not None:
                        pairs.append({"lag": lag, "from": a, "to": b, **c})
        if pairs:
            print("\n| Lag | Contrast | Points | 95 percent interval |")
            print("|---|---|---|---|")
            for c in pairs:
                print(f"| {c['lag']} | {c['to']} minus {c['from']} | {c['diff']:+.1f} | {c['low']:+.1f} to {c['high']:+.1f} |")
        n = next(iter(got.values())).size
        print(f"\nEpisodes in each cell: {n}.")
        result["variants"][name] = {"success": table, "contrasts": pairs, "episodes": int(n)}
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as handle:
            json.dump(result, handle, indent=1)
        print(f"\nwrote {os.path.relpath(os.path.abspath(args.out), ROOT)}")


if __name__ == "__main__":
    main()
