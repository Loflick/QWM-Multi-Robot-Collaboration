import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "run1" / "figures" / "final"
TAB = ROOT / "paper" / "tables"
SEEDS = {0: "", 1: "_seed1", 2: "_seed2"}
LAGS = [0, 1, 2, 4]

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"

plt.rcParams.update({
    "font.family": "serif", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.5, "axes.grid.axis": "y", "hatch.linewidth": 0.6,
    "savefig.dpi": 300, "pdf.fonttype": 42,
})


def rows(run: str, name: str) -> list[dict]:
    return json.loads((ROOT / "results" / "run1" / run / "results" / f"{name}.json").read_text())["rows"]


def pick(rs: list[dict], **kw) -> dict:
    hits = [r for r in rs if all(r.get(k) == v for k, v in kw.items())]
    if not hits:
        raise KeyError(kw)
    return hits[0]


def pct(r: dict) -> tuple[float, float]:
    return 100 * r["success"], 100 * r["success_se"]


ARMS = [
    ("Mean action (no search)", "gate", dict(policy="mean", depth=-1)),
    ("Sampled policy (no search)", "gate", dict(policy="sample", depth=-1)),
    ("Search depth 0", "lcb", dict(depth=0, gate=0.0, lcb=2.0)),
    ("Search depth 2", "lcb", dict(depth=2, gate=0.0, lcb=2.0)),
]


def h1(run_prefix: str) -> dict:
    out = {}
    for s, suf in SEEDS.items():
        run = f"{run_prefix}{suf}"
        out[s] = [pct(pick(rows(run, f), lag=1, **sel)) for _, f, sel in ARMS]
    return out


h1_n5, h1_n1 = h1("mjlab_nstep5"), h1("mjlab")

fig, ax = plt.subplots(figsize=(3.45, 1.95))
colors, hatches = [MUTED, YELLOW, AQUA, BLUE], ["", "////", "\\\\\\\\", ""]
w, x = 0.2, np.arange(3)
for i, (label, _, _) in enumerate(ARMS):
    m = [h1_n5[s][i][0] for s in SEEDS]
    e = [h1_n5[s][i][1] for s in SEEDS]
    xs = x + (i - 1.5) * (w + 0.02)
    ax.bar(xs, m, w, yerr=e, color=colors[i], hatch=hatches[i], edgecolor="white", linewidth=0.4,
           error_kw=dict(elinewidth=0.6, ecolor=INK, capsize=1.2), label=label)
    for xi, mi in zip(xs, m):
        ax.text(xi, mi + 2.2, f"{mi:.0f}", ha="center", va="bottom", fontsize=5.5, color=INK)
ax.set_xticks(x, [f"Seed {s}" for s in SEEDS])
ax.set_ylabel("Success rate (%)")
ax.set_ylim(0, 105)
ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.3), frameon=False, handlelength=1.6,
          columnspacing=1.0)
FIG.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(FIG / f"h1_arms.{ext}", bbox_inches="tight")
plt.close(fig)

DEPTHS_DEEP = [1, 2, 4, 6]
H3_HIGH, H3_LOW = [0.7, 0.9, 1.0], [0.1, 0.3]
h2_gain, h3_gap, h4 = {}, {}, {}
for s, suf in SEEDS.items():
    run = f"mjlab_nstep5{suf}"
    r2, r3, r4 = rows(run, "h2_lcb2"), rows(run, "h3_lcb2"), rows(run, "h4_lcb2")
    h2_gain[s] = [max(pct(pick(r2, lag=l, depth=d))[0] for d in DEPTHS_DEEP) - pct(pick(r2, lag=l, depth=0))[0]
                  for l in LAGS]
    h3_gap[s] = [np.mean([pct(pick(r3, lag=l, beta=b))[0] for b in H3_HIGH])
                 - np.mean([pct(pick(r3, lag=l, beta=b))[0] for b in H3_LOW]) for l in LAGS]
    h4[s] = {(l, m): pct(pick(r4, lag=l, mode=m)) for l in (1, 4) for m in ("independent", "leader", "round_robin")}

fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.7), sharex=True)
panels = [(h2_gain, "(a) H2: best depth $-$ depth 0", "Gain (points)"),
          (h3_gap, r"(b) H3: high $\beta$ $-$ low $\beta$", "Difference (points)")]
seed_marks = ["o", "s", "^"]
for ax, (data, title, ylab) in zip(axes, panels):
    arr = np.array([data[s] for s in SEEDS])
    for k, s in enumerate(SEEDS):
        ax.plot(LAGS, arr[k], color=MUTED, lw=0.8, marker=seed_marks[k], ms=3, mfc="white", mew=0.7,
                alpha=0.9, label=f"Seed {s}")
    mean, se = arr.mean(0), arr.std(0, ddof=1) / np.sqrt(len(arr))
    ax.fill_between(LAGS, mean - se, mean + se, color=BLUE, alpha=0.15, lw=0)
    ax.plot(LAGS, mean, color=BLUE, lw=2, marker="o", ms=4, label="Mean of 3 seeds")
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_title(title, loc="left")
    ax.set_xticks(LAGS)
    ax.set_xlabel("Teammate staleness (frames)")
    ax.set_ylabel(ylab)
fig.tight_layout(w_pad=1.0)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles[::-1], labels[::-1], ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.98),
           frameon=False, handlelength=1.8, columnspacing=1.0)
for ext in ("pdf", "png"):
    fig.savefig(FIG / f"staleness.{ext}", bbox_inches="tight")
plt.close(fig)

TAB.mkdir(parents=True, exist_ok=True)
f1 = lambda v: f"{v:.1f}"
lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
         r" & \multicolumn{2}{c}{Seed 0} & \multicolumn{2}{c}{Seed 1} & \multicolumn{2}{c}{Seed 2} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"Arm (lag 1) & $n{=}1$ & $n{=}5$ & $n{=}1$ & $n{=}5$ & $n{=}1$ & $n{=}5$ \\", r"\midrule"]
for i, (label, _, _) in enumerate(ARMS):
    cells = " & ".join(f"{f1(h1_n1[s][i][0])} & \\textbf{{{f1(h1_n5[s][i][0])}}}" if i == 3
                       else f"{f1(h1_n1[s][i][0])} & {f1(h1_n5[s][i][0])}" for s in SEEDS)
    lines.append(f"{label} & {cells} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(TAB / "h1_recipe.tex").write_text("\n".join(lines) + "\n")

lines = [r"\begin{tabular}{lcccc}", r"\toprule", r"Seed, lag & Independent & Leader & Round robin & Gap \\",
         r"\midrule"]
for s in SEEDS:
    for l in (1, 4):
        ind, lead, rr = (h4[s][(l, m)] for m in ("independent", "leader", "round_robin"))
        lines.append(f"{s}, {l} & {f1(ind[0])} $\\pm$ {f1(ind[1])} & {f1(lead[0])} $\\pm$ {f1(lead[1])} & "
                     f"{f1(rr[0])} $\\pm$ {f1(rr[1])} & +{f1(ind[0] - max(lead[0], rr[0]))} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(TAB / "h4.tex").write_text("\n".join(lines) + "\n")

names = [a[0] for a in ARMS]
print("H1 arms, lag 1, success % (n=1 -> n=5):")
for i, n in enumerate(names):
    print(f"  {n:28s}", "  ".join(f"s{s}: {h1_n1[s][i][0]:5.1f} -> {h1_n5[s][i][0]:5.1f}" for s in SEEDS))
for label, d in (("H2 best depth - depth 0", h2_gain), ("H3 high beta - low beta", h3_gap)):
    a = np.array([d[s] for s in SEEDS])
    print(f"{label} at lags {LAGS}:")
    for s in SEEDS:
        print(f"  seed {s}: " + ", ".join(f"{v:+.1f}" for v in a[s]))
    print("  mean:   " + ", ".join(f"{v:+.1f}" for v in a.mean(0)))
print("H4 (independent / leader / round robin):")
for s in SEEDS:
    for l in (1, 4):
        print(f"  seed {s} lag {l}: " + " / ".join(f"{h4[s][(l, m)][0]:.1f}" for m in ("independent", "leader", "round_robin")))
print(f"wrote {FIG} and {TAB}")
