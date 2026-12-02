from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

LAGS = [0, 1, 2, 4]
REF_LAG, STALE_LAG = 1, 4
DEEP, SHALLOW = 2, 0
BETA_HIGH, BETA_LOW = (0.7, 0.9, 1.0), (0.1, 0.3)


def load(run: Path, name: str) -> list[dict] | None:
    f = run / "results" / f"{name}.json"
    return json.loads(f.read_text())["rows"] if f.exists() else None


def outcomes(rows: list[dict] | None, **sel) -> np.ndarray | None:
    if rows is None:
        return None
    for r in rows:
        if all(r.get(k) == v for k, v in sel.items()):
            return np.concatenate([np.asarray(b, float) for b in r["per_batch_success"]])
    return None


def contrasts(run: Path, names: dict) -> dict[str, np.ndarray]:
    h2, h3, h4 = (load(run, names[k]) for k in ("h2", "h3", "h4"))
    out: dict[str, np.ndarray] = {}

    def put(key, v):
        if v is not None:
            out[key] = v

    def diff(a, b):
        return None if a is None or b is None else a - b

    for L in LAGS:
        d2, d0 = outcomes(h2, lag=L, depth=DEEP), outcomes(h2, lag=L, depth=SHALLOW)
        put(f"H1 depth {DEEP} - sampled, lag {L}", diff(d2, outcomes(h2, lag=L, depth=-1, policy="sample")))
        put(f"H1 depth {DEEP} - mean action, lag {L}", diff(d2, outcomes(h2, lag=L, depth=-1, policy="mean")))
        put(f"H2 g(L) = depth {DEEP} - depth {SHALLOW}, lag {L}", diff(d2, d0))
        hi = [outcomes(h3, lag=L, depth=DEEP, beta=b) for b in BETA_HIGH]
        lo = [outcomes(h3, lag=L, depth=DEEP, beta=b) for b in BETA_LOW]
        if all(x is not None for x in hi + lo):
            put(f"H3 h(L) = high beta - low beta, lag {L}", np.mean(hi, 0) - np.mean(lo, 0))
    for name, a, b in (("H2", "g", None), ("H3", "h", None)):
        ref = next((v for k, v in out.items() if k.startswith(f"{name} {a}(L)") and k.endswith(f"lag {REF_LAG}")), None)
        stale = next((v for k, v in out.items() if k.startswith(f"{name} {a}(L)") and k.endswith(f"lag {STALE_LAG}")), None)
        put(f"{name} trend {a}({REF_LAG}) - {a}({STALE_LAG})", diff(ref, stale))
    for L in (1, 4):
        ind = outcomes(h4, lag=L, mode="independent")
        put(f"H4 leader - independent, lag {L}", diff(outcomes(h4, lag=L, mode="leader"), ind))
        put(f"H4 round robin - independent, lag {L}", diff(outcomes(h4, lag=L, mode="round_robin"), ind))
    return out


def boot(vectors: list[np.ndarray], n_boot: int, rng) -> tuple[float, float, float]:
    est = np.mean([v.mean() for v in vectors])
    draws = np.zeros(n_boot)
    for v in vectors:
        idx = rng.integers(0, len(v), (n_boot, len(v)))
        draws += v[idx].mean(1)
    draws /= len(vectors)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return 100 * est, 100 * lo, 100 * hi


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True, help="one run directory per training seed")
    p.add_argument("--h2", default="h2")
    p.add_argument("--h3", default="h3")
    p.add_argument("--h4", default="h4")
    p.add_argument("--boot", type=int, default=10000)
    p.add_argument("--out", help="also write the report as Markdown")
    args = p.parse_args()
    rng = np.random.default_rng(0)
    names = {"h2": args.h2, "h3": args.h3, "h4": args.h4}
    runs = [Path(r) for r in args.runs]
    per_run = [contrasts(r, names) for r in runs]
    keys = [k for k in per_run[0] if all(k in c for c in per_run)]

    res: dict[str, dict] = {}
    lines = ["# Final analysis", "", f"Runs: {', '.join(str(r) for r in runs)}. Paired bootstrap, "
             f"{args.boot} draws, 95 percent intervals, in percentage points.", "",
             "| Contrast | " + " | ".join(r.name for r in runs) + " | Pooled | Seeds > 0 |",
             "|---|" + "---|" * (len(runs) + 2)]
    for k in keys:
        cells, signs = [], 0
        for c in per_run:
            e, lo, hi = boot([c[k]], args.boot, rng)
            cells.append(f"{e:+.1f} [{lo:+.1f}, {hi:+.1f}]")
            signs += lo > 0
        e, lo, hi = boot([c[k] for c in per_run], args.boot, rng)
        res[k] = {"est": float(e), "lo": float(lo), "hi": float(hi), "seeds_ci_above_0": int(signs)}
        lines.append(f"| {k} | " + " | ".join(cells) + f" | **{e:+.1f} [{lo:+.1f}, {hi:+.1f}]** | {signs}/{len(runs)} |")

    def get(k):
        return res.get(k)

    n = len(runs)
    verdicts = []
    h1 = get(f"H1 depth {DEEP} - sampled, lag {REF_LAG}")
    verdicts.append(("H1", "n/a (no sampled baseline in these files)" if h1 is None else
                     ("confirmed" if h1["seeds_ci_above_0"] == n else "not confirmed") +
                     f": depth {DEEP} beats the sampled policy at lag {REF_LAG} with the interval above 0 in "
                     f"{h1['seeds_ci_above_0']}/{n} seeds (rule: all seeds)"))
    for name, a in (("H2", "g"), ("H3", "h")):
        lvl = get(f"H2 g(L) = depth {DEEP} - depth {SHALLOW}, lag {REF_LAG}") if name == "H2" else None
        tr = get(f"{name} trend {a}({REF_LAG}) - {a}({STALE_LAG})")
        if tr is None:
            verdicts.append((name, "n/a (cells missing)"))
            continue
        ok = tr["lo"] > 0 and (lvl is None or lvl["lo"] > 0)
        extra = "" if lvl is None else f", and g({REF_LAG}) = {lvl['est']:+.1f} [{lvl['lo']:+.1f}, {lvl['hi']:+.1f}]"
        verdicts.append((name, ("confirmed" if ok else "refuted" if tr["hi"] < 0 else "not resolved") +
                         f": pooled {a}({REF_LAG}) - {a}({STALE_LAG}) = {tr['est']:+.1f} "
                         f"[{tr['lo']:+.1f}, {tr['hi']:+.1f}]{extra}"))
    h4 = [get(f"H4 leader - independent, lag {L}") for L in (1, 4)]
    if all(x is not None for x in h4):
        if any(x["lo"] > 0 for x in h4):
            v = "confirmed"
        elif all(x["hi"] < 0 for x in h4):
            v = "refuted"
        else:
            v = "not resolved"
        verdicts.append(("H4", v + ": leader - independent = " + ", ".join(
            f"{x['est']:+.1f} [{x['lo']:+.1f}, {x['hi']:+.1f}] at lag {L}" for x, L in zip(h4, (1, 4)))))
    lines += ["", "## Verdicts (methodology.md section 7b)", ""] + [f"- **{h}**: {v}" for h, v in verdicts]
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        Path(args.out).write_text(text)
        Path(args.out).with_suffix(".json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
