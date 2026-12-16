"""Score a failure label round of jev_probe.py (--set failure) against the written tests.

Usage: failure_score.py <probe folder> <run folder> [<second probe folder>]

<probe folder> holds <body>/<setting>/clip*.json: the saved answers of jev_probe.py for each body.
<run folder> holds <body>_s0/results/scenes_development.npz: the records that the clips come from.
The truth is computed again from the records with the present deliver_labels.py, so a change of a
written test needs no new request. With a second probe folder the script also prints the
differences, second minus first, on the clips that both rounds hold. The script reads files only.
It sends nothing.
"""
import json
import sys
from pathlib import Path

import numpy as np

import deliver_labels as dl

BODIES = ("omni", "diff", "car", "reach", "fork")
RESAMPLES = 1000


def auc(p: np.ndarray, y: np.ndarray) -> float:
    """Return the chance that a clip with the label gets a higher probability than a clip without it."""
    pos, neg = p[y], p[~y]
    if not len(pos) or not len(neg):
        return float("nan")
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


def balanced(pick: np.ndarray, truth: np.ndarray) -> float:
    """Return the mean over the true answers of the accuracy on the clips with that answer."""
    return float(np.mean([np.mean(pick[truth == t] == t) for t in sorted(set(truth))]))


def interval(fn, n: int, rng: np.random.Generator) -> tuple[float, float]:
    """Return the 95 percent interval of fn over resamples of the n clips; not a number when fn has no value."""
    vals = [fn(rng.integers(0, n, n)) for _ in range(RESAMPLES)]
    vals = [v for v in vals if v == v]
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def fitted_cut_balanced(p: np.ndarray, y: np.ndarray) -> float:
    """Return the balanced accuracy when the cut for each clip is the best cut on the other clips."""
    if y.sum() < 2 or (~y).sum() < 2:  # the other clips must hold both answers
        return float("nan")
    n = len(p)
    cuts = np.unique(np.concatenate(([0.0], np.sort(p), [1.0])))
    ok = np.zeros(n, dtype=bool)
    for j in range(n):
        rest = np.ones(n, dtype=bool)
        rest[j] = False
        best = max(cuts, key=lambda c: 0.5 * (np.mean(p[rest][y[rest]] >= c) + np.mean(p[rest][~y[rest]] < c)))
        ok[j] = (p[j] >= best) == y[j]
    return float(0.5 * (np.mean(ok[y]) + np.mean(ok[~y])))


def load_rows(probe: Path, run: Path) -> tuple[dict[str, list[dict]], list[str]]:
    """Return the scored rows of each setting, and the files with no usable answer."""
    rows: dict[str, list[dict]] = {}
    bad = []
    for body in BODIES:
        files = sorted((probe / body).glob("*/clip*.json"))
        if not files:
            continue
        record = dl.load_record(str(run / f"{body}_s0" / "results" / "scenes_development.npz"))
        for path in files:
            saved = json.loads(path.read_text(encoding="utf-8"))
            answers = saved["response"].get("answers") if isinstance(saved.get("response"), dict) else None
            try:
                row = {"pick": answers["label"]["choice"], "probs": answers["label"]["probabilities"]}
                row.update({f"p_{name}": float(answers[f"is_{name}"]["noul"]) for name in dl.TESTS})
            except (KeyError, TypeError, ValueError):
                bad.append(str(path))
                continue
            labels = dl.label_scene(record, saved["scene"])
            row.update({"body": body, "scene": saved["scene"], "truth": dl.first_label(labels), "labels": labels})
            rows.setdefault(saved["setting_name"], []).append(row)
    return rows, bad


def score_setting(setting: str, rs: list[dict], rng: np.random.Generator) -> list[str]:
    """Return the lines of the report for one setting."""
    truth, pick, n = np.array([r["truth"] for r in rs]), np.array([r["pick"] for r in rs]), len(rs)
    low, high = interval(lambda i: balanced(pick[i], truth[i]), n, rng)
    out = ["", f"=== {setting}: {n} clips",
           f"label: accuracy {np.mean(pick == truth):.3f}, balanced {balanced(pick, truth):.3f} [{low:.3f}, {high:.3f}], "
           f"chance {1 / len(set(truth)):.3f}, majority {max(np.mean(truth == t) for t in set(truth)):.3f}, "
           f"mean p(truth) {np.mean([r['probs'].get(r['truth'], 0) for r in rs]):.3f}",
           "  truth \\ pick   " + "  ".join(f"{p:>10}" for p in dl.LABELS) + "     n"]
    for t in dl.LABELS:
        out.append(f"  {t:<13} " + "  ".join(f"{int(np.sum((truth == t) & (pick == p))):>10}" for p in dl.LABELS) + f"  {int(np.sum(truth == t)):>4}")
    by_body = []
    for body in BODIES:
        mask = np.array([r["body"] == body for r in rs])
        if mask.any():
            by_body.append(f"{body} {np.mean(pick[mask] == truth[mask]):.2f} {balanced(pick[mask], truth[mask]):.2f}")
    out.append("  by body (accuracy, balanced): " + "  ".join(by_body))
    for name in dl.TESTS:
        y, p = np.array([name in r["labels"] for r in rs]), np.array([r[f"p_{name}"] for r in rs])
        yes = p >= 0.5
        at_half = 0.5 * (np.mean(yes[y]) + np.mean(~yes[~y])) if y.any() and (~y).any() else float("nan")
        low, high = interval(lambda i: auc(p[i], y[i]), n, rng)
        out.append(f"is_{name}: yes in {int(y.sum())} of {n}; model says yes in {int(yes.sum())}; accuracy {np.mean(yes == y):.3f}, "
                   f"balanced {at_half:.3f}, AUC {auc(p, y):.3f} [{low:.3f}, {high:.3f}], balanced with a fitted cut {fitted_cut_balanced(p, y):.3f}")
    names = list(dl.TESTS)
    top = np.array([names[i] for i in np.array([[r[f"p_{name}"] for name in names] for r in rs]).argmax(1)])
    has_label = np.array([bool(r["labels"]) for r in rs])
    top_holds = np.array([top[j] in rs[j]["labels"] for j in range(n)])
    pick_holds = np.array([rs[j]["pick"] in rs[j]["labels"] for j in range(n)])
    if has_label.any():
        out.append(f"the label with the highest yes probability holds in the scene: {np.mean(top_holds[has_label]):.3f} "
                   f"of the {int(has_label.sum())} scenes with a label")
        out.append(f"the choice names a label that holds in the scene: {np.mean(pick_holds[has_label]):.3f}")
    out.append(f"the choice is none in {int(np.sum(pick == 'none'))} scenes, {int(np.sum((pick == 'none') & ~has_label))} of them with no label")
    return out


def paired_lines(setting: str, first: list[dict], second: list[dict], rng: np.random.Generator) -> list[str]:
    """Return the differences, second minus first, on the clips of one setting that both rounds hold."""
    a, b = ({(r["body"], r["scene"]): r for r in rs} for rs in (first, second))
    keys = sorted(set(a) & set(b))
    n = len(keys)
    out = ["", f"=== {setting}: second minus first on {n} clips of both rounds"]
    if n == 0:
        return out
    truth = np.array([a[k]["truth"] for k in keys])
    picks = [np.array([rows[k]["pick"] for k in keys]) for rows in (a, b)]

    def line(name: str, fn) -> str:
        low, high = interval(fn, n, rng)
        return f"{name}: {fn(np.arange(n)):+.3f} [{low:+.3f}, {high:+.3f}]"

    out.append(line("label accuracy", lambda i: float(np.mean(picks[1][i] == truth[i]) - np.mean(picks[0][i] == truth[i]))))
    for name in dl.TESTS:
        y = np.array([name in a[k]["labels"] for k in keys])
        ps = [np.array([rows[k][f"p_{name}"] for k in keys]) for rows in (a, b)]
        out.append(line(f"AUC of is_{name}", lambda i: auc(ps[1][i], y[i]) - auc(ps[0][i], y[i])))
    return out


def load_or_stop(probe: Path, run: Path) -> dict[str, list[dict]] | None:
    """Return the rows of one round, or None after a message when the folder gives none."""
    try:
        rows, bad = load_rows(probe, run)
    except dl.LabelError as err:
        print(f"failure_score.py: {err}", file=sys.stderr)
        return None
    if not rows:
        print(f"failure_score.py: no answer file is in {probe}/<body>/<setting>/. Nothing was scored. "
              "Pass the output folder of jev_probe.py --set failure.", file=sys.stderr)
        return None
    for path in bad:
        print(f"no usable answer, not scored: {path}")
    return rows


def main(argv: list[str]) -> int:
    if len(argv) not in (2, 3):
        print(__doc__)
        return 2
    run = Path(argv[1])
    rounds = [load_or_stop(Path(folder), run) for folder in [argv[0], *argv[2:]]]
    if any(rows is None for rows in rounds):
        return 2
    rng = np.random.default_rng(0)
    if len(rounds) == 1:
        for setting, rs in sorted(rounds[0].items()):
            print("\n".join(score_setting(setting, rs, rng)))
        return 0
    for setting in sorted(set(rounds[0]) & set(rounds[1])):
        print("\n".join(paired_lines(setting, rounds[0][setting], rounds[1][setting], rng)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
