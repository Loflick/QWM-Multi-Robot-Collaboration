import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "paper" / "figures"
LAGS = [0, 1, 2, 4]
DEPTHS = [0, 1, 2, 4, 6]

DATA = {
    "run1": {
        "runs": ["mjlab_nstep5", "mjlab_nstep5_seed1", "mjlab_nstep5_seed2"],
        "base": "run1", "analysis": "nstep5_analysis.json",
        "prefix": "",
        "arms": [
            ("Mean action", "gate", dict(depth=-1, policy="mean")),
            ("Sampled action", "gate", dict(depth=-1, policy="sample")),
            ("Search, depth 0", "lcb", dict(depth=0, lcb=2.0, gate=0.0)),
            ("Search, depth 2", "lcb", dict(depth=2, lcb=2.0, gate=0.0)),
        ],
    },
    "run0": {
        "runs": ["final_mjlab_s0", "final_mjlab_s1", "final_mjlab_s2"],
        "base": "run0", "analysis": "analysis.json",
        "prefix": "rerun_",
        "arms": [
            ("Mean action", "h2", dict(depth=-1, policy="mean")),
            ("Sampled action", "h2", dict(depth=-1, policy="sample")),
            ("Search, depth 0", "h2", dict(depth=0)),
            ("Search, depth 2", "h2", dict(depth=2)),
        ],
    },
}

BLUE, AQUA, YELLOW, RED = "#2a78d6", "#1baf7a", "#eda100", "#d64541"
INK, MUTED, GRID, ZERO = "#1f1f1e", "#6b6a64", "#e4e3de", "#b5b4ad"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.5, "axes.grid.axis": "y",
    "savefig.dpi": 300, "pdf.fonttype": 42,
})


def success(run: str, name: str, **kw) -> float:
    rows = json.loads((ROOT / "results" / run / "results" / f"{name}.json").read_text())["rows"]
    return 100 * next(r for r in rows if r.get("lag") == 1 and all(r.get(k) == v for k, v in kw.items()))["success"]


def save(fig, stem: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{stem}.{ext}", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", choices=list(DATA), default="run1")
    cfg = DATA[p.parse_args().data]
    runs, pre = [f"{cfg['base']}/{r}" for r in cfg["runs"]], cfg["prefix"]
    res = json.loads((ROOT / "results" / cfg["base"] / cfg["analysis"]).read_text())

    fig, ax = plt.subplots(figsize=(3.5, 2.1))
    colors = [MUTED, YELLOW, AQUA, BLUE]
    w, x = 0.2, np.arange(len(runs))
    for i, (label, name, sel) in enumerate(cfg["arms"]):
        vals = [success(run, name, **sel) for run in runs]
        xs = x + (i - 1.5) * (w + 0.02)
        ax.bar(xs, vals, w, color=colors[i], label=label)
        for xi, v in zip(xs, vals):
            ax.text(xi, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(x, [f"Seed {s}" for s in range(len(runs))])
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(0, 105)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.32), frameon=False, handlelength=1.4,
              columnspacing=1.0)
    save(fig, f"{pre}fig_h1")

    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.3))
    ax = axes[0]
    depth_file = "h2_lcb2" if cfg["prefix"] == "" else "h2"
    for L, color in zip(LAGS, [AQUA, BLUE, YELLOW, RED]):
        vals = []
        for d in DEPTHS:
            rows = [r for run in runs for r in json.loads(
                (ROOT / "results" / run / "results" / f"{depth_file}.json").read_text())["rows"]
                if r.get("lag") == L and r.get("depth") == d]
            vals.append(100 * np.mean([r["success"] for r in rows]))
        ax.plot(DEPTHS, vals, color=color, lw=1.5, marker="o", ms=3.5, label=f"$L$ = {L}")
    ax.set_xticks(DEPTHS)
    ax.set_xlabel("Search depth $D$\n(a)", linespacing=1.6)
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(74, 89.5)
    ax.legend(title="Message age", title_fontsize=7.5, loc="lower right", ncol=2, frameon=False, fontsize=7.5,
              handlelength=1.2, labelspacing=0.2, columnspacing=0.6, handletextpad=0.4)

    ax = axes[1]
    key = "H3 h(L) = high beta - low beta, lag {}"
    est = np.array([res[key.format(L)]["est"] for L in LAGS])
    lo = np.array([res[key.format(L)]["lo"] for L in LAGS])
    hi = np.array([res[key.format(L)]["hi"] for L in LAGS])
    ax.axhline(0, color=ZERO, lw=0.7, ls="--")
    ax.errorbar(LAGS, est, yerr=[est - lo, hi - est], color=MUTED, lw=1.5, marker="o", ms=3.5,
                elinewidth=0.8, capsize=2)
    ax.set_xticks(LAGS)
    ax.set_xlim(-0.4, 4.4)
    ax.set_ylim(-5.5, 3.2)
    ax.text(4.3, 0.35, r"high $\lambda$ better", ha="right", va="bottom", fontsize=7.5, color=MUTED)
    ax.text(4.3, -0.35, r"low $\lambda$ better", ha="right", va="top", fontsize=7.5, color=MUTED)
    ax.set_xlabel("Message age $L$\n(b)", linespacing=1.6)
    ax.set_ylabel(r"High $-$ low $\lambda$ success (points)")
    fig.tight_layout(w_pad=0.8)
    save(fig, f"{pre}fig_h2_h3")
    print(f"wrote {pre}fig_h1 and {pre}fig_h2_h3 in {FIG}")


if __name__ == "__main__":
    main()
