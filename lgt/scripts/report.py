"""Step 6 of PLAN.md section 9: the report of section 11.

    python scripts/report.py --root runs --out runs/report.md
    python scripts/report.py --smoke            # reads runs/smoke and uses 200 resamples

The rules of section 10 live in lgt/verdict.py. This script reads the files, computes the
intervals, and writes the markdown report and a JSON file with every verdict and criterion value
next to it. A missing file gives "not measured (<reason>)" and never stops the script. A file
that exists and lacks an expected key stops it, because that is a bug in a writer or here.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import torch

from lgt import verdict as V
from lgt.verdict import MIN_PARTICIPATION
from lgt.align import FIXED_K, FULL_RANK, KS
from lgt.lock import check_environment
from lgt.record import ROOT, root_dir, same_lock
from lgt.stats import RESAMPLES

FORMS, ARMS, SEEDS = ("pusher", "gripper"), ("on", "off", "on_nc"), (0, 1, 2)
SAME = ((0, 1), (1, 2), (0, 2))                      # same-form seed pairs, donor first (run_gate.sh)
# The named maps of PLAN.md 5.7. `whitened` is a reported map like `ridge`: no rule of section 10
# reads it. A file written before it existed lacks it, so it is optional; other names are required.
MAPS = ("rotation_k", "rotation", "ridge", "whitened", "identity", "random", "shuffled", "mean", "oracle", "native")
OPTIONAL_MAPS = ("whitened",)
RANK_KEY = re.compile(r"^(rotation|shuffled)_k\d+$")    # the per-k keys; table 7 reads them
MODES = ("search", "mean")
CONTROLS = ("random", "shuffled", "mean")
LOSSES = ("q", "wm_b", "wm_w", "clone", "pi", "alpha")
SMOKE_RESAMPLES = 200
NEAR_M = 0.6                                         # detail table 8: "the share within 0.6 m"
GOAL_MIN, GOAL_BIN = 1.0, 0.5                        # goal distance 1.0 to 2.5 m in three bins
# Readings of the vague signs of section 11.4. PLAN.md gives no number for these; see the case text.
CASE = {"robot_r2": 0.5, "reverse_shared": 1, "small_k": 8, "k_rise": 0.2}


@dataclass(frozen=True)
class Missing:
    reason: str

    def __str__(self) -> str:
        return f"not measured ({self.reason})"


@dataclass
class Ctx:
    root: Path
    resamples: int
    feeds: dict[str, dict[Path, dict]] = field(default_factory=dict)   # kind -> file -> record
    pairs: dict[tuple[str, str], dict] = field(default_factory=dict)

    def note(self, kind: str, path: Path, rec: dict) -> None:
        need(rec, path, "env"), need(rec, path, "sim"), need(rec, path, "source")
        self.feeds.setdefault(kind, {})[path] = rec


def show(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def need(d, path: Path, *keys):
    """d[k0][k1]...; a missing key is a bug, so the script stops."""
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            raise RuntimeError(f"{show(path)} lacks the key {'.'.join(map(str, keys))}. The file exists, so its writer "
                               "and scripts/report.py disagree. This is a bug: fix it before you read any number.")
        d = d[k]
    return d


def read_json(path: Path) -> dict | Missing:
    return json.loads(path.read_text()) if path.exists() else Missing(f"{show(path)} does not exist")


def read_pt(path: Path) -> dict | Missing:
    return torch.load(path, map_location="cpu", weights_only=False) if path.exists() else Missing(f"{show(path)} does not exist")


def gone(*xs) -> Missing | None:
    """The first Missing among the values, else None."""
    return next((x for x in xs if isinstance(x, Missing)), None)


def val(x):
    return None if isinstance(x, Missing) else x


def fmt(x, nd: int = 3) -> str:
    if isinstance(x, Missing):
        return str(x)
    if x is None or isinstance(x, float) and math.isnan(x):
        return "undefined"
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    if isinstance(x, tuple) and len(x) == 3:
        return f"{fmt(x[0], nd)} [{fmt(x[1], nd)}, {fmt(x[2], nd)}]"
    return str(x)


def md_table(head: list[str], rows: list[list], empty: str = "not measured (no input file exists)") -> str:
    if not rows:
        return empty + "\n"
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(fmt(c) for c in r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def one_lock(table: str, feeds: list[tuple[Path, dict]], with_sim: bool = True) -> None:
    """PLAN.md 7.2: the files of one table share the package versions; same_lock stops otherwise."""
    for path, rec in feeds[1:]:
        a, b = feeds[0][1], rec
        if not with_sim:
            a, b = {"env": a["env"], "sim": None}, {"env": b["env"], "sim": None}
        same_lock(a, b, f"table {table}: {show(feeds[0][0])} and {show(path)}")


# ---- Loading ------------------------------------------------------------------------------------

def run_names(choice: dict | Missing, path: Path) -> dict:
    if isinstance(choice, Missing):
        return {(f, a, s): choice for f in FORMS for a in ARMS for s in SEEDS}
    bb = {f: need(choice, path, f, "backbone") for f in FORMS}
    return {(f, a, s): f"{f}_{bb[f]}_{a}_s{s}" for f in FORMS for a in ARMS for s in SEEDS}


def load_run(ctx: Ctx, name: str | Missing) -> dict:
    if isinstance(name, Missing):
        return {"name": name, "metrics": name, "own": name}
    mp, op = ctx.root / name / "metrics.json", ctx.root / name / "own_task.json"
    m, o = read_json(mp), read_json(op)
    if not isinstance(m, Missing):
        ctx.note("train", mp, need(m, mp, "record"))
        if need(m, mp, "finished"):
            for k in ("pass", "best", "final"):
                need(m, mp, k)
    if not isinstance(o, Missing):
        ctx.note("own", op, {"env": need(o, op, "env"), "sim": need(o, op, "record", "sim"),
                             "source": need(o, op, "record", "source")})
        for mode in ("mean", "sample", "search"):
            for k in ("success", "low", "high", "episodes"):
                need(o, op, "modes", mode, k)
        need(o, op, "pass")
    return {"name": name, "metrics": m, "own": o, "mpath": mp, "opath": op}


def load_swap(ctx: Ctx, donor: str, recipient: str) -> dict | Missing:
    pt = ctx.root / "swap" / f"{donor}__to__{recipient}.pt"
    js = pt.with_suffix(".json")
    data, meta = read_pt(pt), read_json(js)
    if gone(data, meta):
        return gone(data, meta)
    rec = need(meta, js, "record")
    ctx.note("swap", js, rec)
    alias, rep, R = need(data, pt, "alias"), need(data, pt, "report"), ctx.resamples
    ran = set(need(rec, js, "maps"))
    stored = {k for m in MODES for k in need(rep, pt, m)}
    extra = sorted(k for k in stored if k not in MAPS and k not in alias.values() and not RANK_KEY.match(k))
    names = (*MAPS, *extra)

    def ep(mode: str, name: str, key: str = "success") -> torch.Tensor | Missing:
        """Per-episode values. A map left out with --maps is not measured; rotation_k<k> always runs.
        A map that this script does not know is reported where the file holds it."""
        if name in MAPS and name not in ran:
            return Missing(f"{show(pt)} ran without map {name} (swap.py --maps)")
        if name in extra and name not in rep[mode]:
            return Missing(f"{show(pt)} holds map {name} for another mode only")
        return need(rep, pt, mode, alias.get(name, name), key).float().cpu()

    def iv(stat, *series) -> tuple | Missing:
        return gone(*series) or V.interval(torch.stack(series), stat, R)

    ks = need(rec, js, "ks")
    variant = need(meta, js, "variant")
    rk = ep("search", "rotation_k")
    return {
        "path": pt, "json": js, "chosen_k": need(data, pt, "chosen_k"), "scale": need(meta, js, "scale"), "maps": names,
        "episodes": ep("search", "mean").numel() if "mean" in ran else Missing(f"{show(pt)} ran without map mean"),
        "succ": {m: {n: iv(V.first, ep(m, n)) for n in names} for m in MODES},
        "ret": {m: {n: iv(V.retention_stat, ep(m, n), ep(m, "mean"), ep(m, "native")) for n in names} for m in MODES},
        "ret_k": {int(k): iv(V.retention_stat, ep("search", f"rotation_k{k}"), ep("search", "mean"), ep("search", "native"))
                  for k in ks},
        "d": {n: iv(V.d_stat, ep("search", n), *(ep("search", c) for c in CONTROLS)) for n in ("rotation_k", "identity", "ridge")},
        "split": rk if isinstance(rk, Missing) else
        failure_split(rk.bool(), ep("search", "rotation_k", "final_dist"), ep("search", "rotation_k", "first_dist"), pt),
        "variant": variant if variant is not None else Missing(f"{show(js)} has variant = null; swap.py ran with --skip-variant"),
        "ep": {n: ep("search", n) for n in ("rotation_k", "mean", "native")},
    }


def failure_split(ok: torch.Tensor, final: torch.Tensor, goal: torch.Tensor, pt: Path) -> dict:
    """Detail table 8: final distance of the failed episodes, and success in three goal-distance bins."""
    failed = final[~ok]
    bin_of = ((goal - GOAL_MIN) / GOAL_BIN).floor().clamp(0, 2).long()
    return {"failed": int((~ok).sum()), "episodes": ok.numel(),
            "median_m": float(failed.median()) if failed.numel() else None,
            "near": float((failed <= NEAR_M).float().mean()) if failed.numel() else None,
            "bins": [(float(ok[bin_of == b].float().mean()) if (bin_of == b).any() else None, int((bin_of == b).sum()))
                     for b in range(3)]}


def load_align(ctx: Ctx, donor: str, recipient: str) -> dict | Missing:
    for a, b in ((donor, recipient), (recipient, donor)):
        path = ctx.root / "align" / f"{a}__{b}.json"
        if path.exists():
            js = json.loads(path.read_text())
            ctx.note("align", path, need(js, path, "record"))
            return {"path": path, "json": js, "dir": "a_to_b" if need(js, path, "a") == donor else "b_to_a"}
    return Missing(f"{show(ctx.root / 'align' / f'{donor}__{recipient}.json')} does not exist, nor the reverse order")


def load_pair(ctx: Ctx, donor, recipient) -> dict:
    if gone(donor, recipient):
        m = gone(donor, recipient)
        return {"donor": donor, "recipient": recipient, "swap": m, "align": m}
    if (donor, recipient) not in ctx.pairs:
        ctx.pairs[(donor, recipient)] = {"donor": donor, "recipient": recipient,
                                         "swap": load_swap(ctx, donor, recipient), "align": load_align(ctx, donor, recipient)}
    return ctx.pairs[(donor, recipient)]


def sw(p: dict, *keys):
    """A value of the swap numbers of a pair, or the Missing of its swap file."""
    x = p["swap"]
    if isinstance(x, Missing):
        return x
    for k in keys:
        if k not in x:
            what = f"rotation_k{keys[1]}; swap.py ran without this k" if keys[0] == "ret_k" else ".".join(map(str, keys))
            return Missing(f"{show(p['swap']['path'])} holds no {what}")
        x = x[k]
    return x


def align_key(p: dict, name: str) -> str | Missing:
    k = sw(p, "chosen_k")
    names = {"rotation": f"rotation_k{FULL_RANK}", "rotation_k": f"rotation_k{k}", "shuffled": f"shuffled_k{k}"}
    if name in ("rotation_k", "shuffled") and isinstance(k, Missing):
        return Missing(f"the chosen k comes from the swap file; {k.reason}")
    return names.get(name, name)


def align_extra(p: dict) -> list[str]:
    """Map keys of the position read that this script does not know; they get rows of their own."""
    if isinstance(p["align"], Missing):
        return []
    return sorted(k for k in align_get(p, "position_read") if k not in MAPS and not RANK_KEY.match(k))


def align_get(p: dict, section: str, *keys):
    a = p["align"]
    return a if isinstance(a, Missing) else need(a["json"], a["path"], section, a["dir"], *keys)


def pos_read(p: dict, name: str) -> float | Missing:
    key = align_key(p, name)
    return key if isinstance(key, Missing) else align_get(p, "position_read", key, "median_m")


def pos_ratio(p: dict, name: str) -> float | Missing:
    x, n = pos_read(p, name), pos_read(p, "native")
    return gone(x, n) or x / n


def cross_pairs(ctx: Ctx, names: dict, arm: str) -> list[dict]:
    out = []
    for i in SEEDS:
        a, b = names[("pusher", arm, i)], names[("gripper", arm, i)]
        out += [load_pair(ctx, a, b), load_pair(ctx, b, a)]
    return out


def same_pairs(ctx: Ctx, names: dict, arm: str) -> list[dict]:
    out = []
    for form in FORMS:
        for i, j in SAME:
            a, b = names[(form, arm, i)], names[(form, arm, j)]
            if not gone(a, b) and not (ctx.root / "swap" / f"{a}__to__{b}.pt").exists() \
                    and (ctx.root / "swap" / f"{b}__to__{a}.pt").exists():
                a, b = b, a
            out.append(load_pair(ctx, a, b))
    return out


# ---- Section 10 ---------------------------------------------------------------------------------

def p0(ctx: Ctx, choice, cpath: Path) -> tuple:
    if isinstance(choice, Missing):
        return choice, choice
    parts, oks, bbs = [], [], []
    for form in FORMS:
        bb, g = need(choice, cpath, form, "backbone"), need(choice, cpath, form, "g")
        path = ctx.root / "step0" / f"{form}_{bb}.json"
        rep = read_json(path)
        if isinstance(rep, Missing):
            return rep, rep
        oks.append(need(rep, path, "grids", str(g), "pass"))
        bbs.append(bb)
        parts.append(f"{form} {bb} G={g}: box {need(rep, path, 'grids', str(g), 'box', 'mlp_median_m')} m")
    return all(oks) and len(set(bbs)) == 2, "; ".join(parts)


def p1(step1, path: Path) -> tuple:
    if isinstance(step1, Missing):
        return step1, step1
    rows = need(step1, path, "rows")
    return need(step1, path, "pass"), f"smallest success {min(need(r, path, 'success') for r in rows):.3f}"


def all_pass(runs: list[dict], ok, failed_text, incomplete) -> tuple:
    """A rule that every run must meet. One failed run fails the rule, also while other runs are
    missing, because a conjunction with one false part is false. Returns (holds, value text)."""
    bad = [failed_text(r) for r in runs if ok(r) is False]
    if bad:
        return False, f"{len(bad)} of {len(runs)} runs fail: " + "; ".join(bad)
    miss = next((m for m in map(incomplete, runs) if m is not None), None)
    return (miss, miss) if miss else (True, f"{len(runs)} of {len(runs)} runs pass")


def p2(runs: list[dict]) -> tuple:
    """All runs finish, and the participation ratio at the saved checkpoint is at least MIN_PARTICIPATION (metrics.json)."""
    def ok(r):
        m = r["metrics"]
        return None if isinstance(m, Missing) or not m["finished"] else bool(m["pass"])

    def incomplete(r):
        m = r["metrics"]
        if isinstance(m, Missing):
            return m
        return None if m["finished"] else Missing(f"run {r['name']} has not finished: metrics.json has finished = false")

    return all_pass(runs, ok, lambda r: f"{r['name']} participation ratio {r['metrics']['best']['participation']:.2f}",
                    incomplete)


def p3(runs: list[dict]) -> tuple:
    """Rule G1 in every run (own_task.json)."""
    return all_pass(runs, lambda r: None if isinstance(r["own"], Missing) else bool(r["own"]["pass"]),
                    lambda r: f"{r['name']} search success {r['own']['modes']['search']['success']:.3f}",
                    lambda r: r["own"] if isinstance(r["own"], Missing) else None)


def match(runs: dict, form: str) -> tuple:
    """The match rule of step 3 for one form: (holds, value text)."""
    on, off = [runs[(form, "on", s)] for s in SEEDS], [runs[(form, "off", s)] for s in SEEDS]
    miss = gone(*(r[k] for r in on + off for k in ("own", "metrics")))
    if miss:
        return miss, miss
    succ = {a: [r["own"]["modes"]["search"]["success"] for r in rs] for a, rs in (("on", on), ("off", off))}
    part = {a: [r["metrics"]["best"]["participation"] for r in rs] for a, rs in (("on", on), ("off", off))}
    ok = V.match_rule(succ["on"], succ["off"], part["on"], part["off"])
    mean = statistics.fmean
    return ok, (f"search success on {mean(succ['on']):.3f}, off {mean(succ['off']):.3f}; participation ratio "
                f"on {mean(part['on']):.2f}, off {mean(part['off']):.2f}")


def h1_inputs(pairs: list[dict], name: str) -> dict:
    return {"d": [sw(p, "d", name) for p in pairs], "ret": [sw(p, "ret", "search", name) for p in pairs],
            "pos": [pos_ratio(p, name) for p in pairs]}


def part(xs: list, i: int) -> list:
    """Element i of each interval tuple; None for a Missing."""
    return [None if isinstance(x, Missing) else x[i] for x in xs]


def points(xs: list) -> list:
    """The point value of each interval tuple; a Missing stays."""
    return [x if isinstance(x, Missing) else x[0] for x in xs]


def h1_of(inp: dict) -> str:
    return V.h1(part(inp["d"], 1), part(inp["ret"], 0), [val(x) for x in inp["pos"]])


def median_of(xs: list) -> float | Missing | None:
    return gone(*xs) or V.median(xs)


def check(x, cond) -> bool | Missing | None:
    """cond(x), or the Missing of x, or None when x is undefined."""
    if isinstance(x, Missing):
        return x
    return None if not V.known(x) else cond(x)


def align_json(p: dict, *keys):
    a = p["align"]
    return a if isinstance(a, Missing) else need(a["json"], a["path"], *keys)


def compute(ctx: Ctx) -> dict:
    root = ctx.root
    cpath, spath = root / "step0" / "choice.json", root / "step1" / "result.json"
    choice, step1 = read_json(cpath), read_json(spath)
    for path, x, kind in ((spath, step1, "step1"),):
        if not isinstance(x, Missing):
            ctx.note(kind, path, x)
    for path in sorted((root / "step0").glob("*_*.json")):
        ctx.note("step0", path, json.loads(path.read_text()))
    names = run_names(choice, cpath)
    runs = {key: load_run(ctx, n) for key, n in names.items()}
    pre = {"P0": p0(ctx, choice, cpath), "P1": p1(step1, spath)}
    for arm in ARMS:
        rs = [runs[(f, arm, s)] for f in FORMS for s in SEEDS]
        pre[f"P2 {arm}"], pre[f"P3 {arm}"] = p2(rs), p3(rs)
    matches = {form: match(runs, form) for form in FORMS}
    cross = {arm: cross_pairs(ctx, names, arm) for arm in ARMS}
    same = {arm: same_pairs(ctx, names, arm) for arm in ARMS}

    h1, inputs, gate, quals = {}, {}, {}, {}
    for arm in ARMS:
        gate[arm] = all(pre[k][0] is True for k in ("P0", "P1", f"P2 {arm}", f"P3 {arm}"))
        inputs[arm] = {n: h1_inputs(cross[arm], n) for n in ("rotation_k", "identity", "ridge")}
        h1[arm] = h1_of(inputs[arm]["rotation_k"]) if gate[arm] else V.NO_VERDICT
        q1 = h1_of(inputs[arm]["identity"])
        raw = [p["align"] if isinstance(p["align"], Missing) else
               align_json(p, "controls", "raw", p["align"]["dir"], "rotation", "median_m") for p in cross[arm]]
        zw = [pos_read(p, "rotation") for p in cross[arm]]
        ret_x = [sw(p, "ret", "search", "rotation_k") for p in cross[arm]]
        ret_s = [sw(p, "ret", "search", "rotation_k") for p in same[arm]]
        orc = [sw(p, "succ", "search", "oracle") for p in cross[arm]]
        rk = [sw(p, "succ", "search", "rotation_k") for p in cross[arm]]
        m_raw, m_zw = median_of(raw), median_of(zw)
        m_s, m_x = median_of(points(ret_s)), median_of(points(ret_x))
        m_o, m_r = median_of(points(orc)), median_of(points(rk))
        quals[arm] = {
            "Q1": (None if q1 == V.NO_VERDICT else V.is_pass(q1), f"identity under the H1 rule: {q1}"),
            "Q2": (V.within(val(m_raw), val(m_zw), V.Q2_SHARE, relative=True),
                   f"median over pairs: raw features {fmt(m_raw)} m, z_w rotation {fmt(m_zw)} m"),
            "Q3": (V.within(val(m_s), val(m_x), V.Q3_RETENTION),
                   f"median retention: same-form {fmt(m_s)}, cross-form {fmt(m_x)}"),
            "Q4": (V.within(val(m_o), val(m_r), V.Q4_POINTS),
                   f"median search success: oracle {fmt(m_o)}, rotation_k {fmt(m_r)}"),
        }

    # H2: r for each directed pair, on minus off, at the same pair index.
    r = {"search": [], "mean": [], "k4": []}
    groups = []
    for p_on, p_off in zip(cross["on"], cross["off"]):
        for key, keys in (("search", ("ret", "search", "rotation_k")), ("mean", ("ret", "mean", "rotation_k")),
                          ("k4", ("ret_k", FIXED_K))):
            a, b = sw(p_on, *keys), sw(p_off, *keys)
            r[key].append(gone(a, b) or a[0] - b[0])
        series = [sw(q, "ep", n) for q in (p_on, p_off) for n in ("rotation_k", "mean", "native")]
        if not gone(*series):
            if series[0].numel() != series[3].numel():
                raise RuntimeError(f"{show(p_on['swap']['path'])} has {series[0].numel()} episodes and "
                                   f"{show(p_off['swap']['path'])} has {series[3].numel()}. The H2 interval needs "
                                   "the same episodes in arms on and off; run both swaps with the same seeds and envs.")
            groups.append(torch.stack(series))
    mean_r = V.stratified_interval(groups, V.r_stat, ctx.resamples) if len(groups) == V.PAIRS else \
        Missing(f"{V.PAIRS - len(groups)} of the 6 directed pairs lack the swap episodes of arm on or off")
    pre_h2 = all(pre[f"{p} {a}"][0] is True for p in ("P2", "P3") for a in ("on", "off"))
    both = [matches[f][0] for f in FORMS]
    match_ok = None if any(isinstance(x, Missing) or x is None for x in both) else all(both)
    h2 = V.h2(pre_h2, match_ok, *[[val(x) for x in r[k]] for k in ("search", "mean", "k4")],
              *(val(mean_r)[1:] if val(mean_r) else (None, None)))
    nc_g1 = pre["P3 on_nc"][0] is False
    return {"choice": choice, "cpath": cpath, "step1": step1, "spath": spath, "names": names, "runs": runs,
            "pre": pre, "matches": matches, "cross": cross, "same": same, "h1": h1, "inputs": inputs, "gate": gate,
            "quals": quals, "r": r, "mean_r": mean_r, "h2": h2, "decision": V.decision(h1["on"], h1["off"], h2),
            "third": V.third_arm(h1["on"], h1["on_nc"], nc_g1)}


# ---- Section 11 ---------------------------------------------------------------------------------

def pf(x) -> str:
    return fmt(x) if isinstance(x, Missing) or x is None else ("pass" if x else "fail")


def tf(x) -> str:
    return "not measured" if x is None or isinstance(x, Missing) else fmt(bool(x))


def deviations(root: Path) -> list[str]:
    out = []
    dev = root / "deviations.md"
    if dev.exists():
        out += [ln.strip().lstrip("-* ").strip() for ln in dev.read_text().splitlines() if ln.strip()]
    for unit in sorted((root / "gate" / "rule_failed").glob("*")):
        out.append(f"unit {unit.name} ran and failed its pass rule; log {show(root / 'gate' / 'logs' / (unit.name + '.log'))}")
    return out


def machines(ctx: Ctx) -> tuple[list[str], list[str]]:
    envs, commits = {}, set()
    for feeds in ctx.feeds.values():
        for path, rec in feeds.items():
            e = rec["env"]
            key = (e.get("gpu", "no GPU visible"), need(e, path, "platform"))
            line = ", ".join(f"{k} {need(e, path, k)}" for k in ("python", "torch_build", "torchvision", "timm", "numpy", "cuda_build"))
            envs.setdefault(key, [line, 0])[1] += 1
            src = rec["source"]
            commits.add(f"{need(src, path, 'commit')[:12]}{' (dirty tree)' if need(src, path, 'dirty') else ''}")
    lines = [f"{gpu} on {plat}: {line} ({n} files)" for (gpu, plat), (line, n) in sorted(envs.items())]
    return lines or ["not measured (no record was read)"], sorted(commits) or ["not measured (no record was read)"]


def verdict_block(ctx: Ctx, c: dict, devs: list[str]) -> str:
    env_lines, commits = machines(ctx)
    pre = ", ".join(f"{k} {pf(v[0]).split(' (')[0]}" for k, v in c["pre"].items())
    quals = "; ".join(f"{q} " + ", ".join(f"{a} {tf(c['quals'][a][q][0])}" for a in ARMS) for q in ("Q1", "Q2", "Q3", "Q4"))
    lines = [f"Gate verdict:        {c['decision']}"]
    lines += [f"H1, arm {a}:{' ' * (12 - len(a))}{c['h1'][a]}" for a in ARMS]
    lines += [f"Third arm reading:   {c['third']}", f"H2:                  {c['h2']}",
              f"Preconditions:       {pre}", f"Qualifiers:          {quals}",
              f"Commit, date, and the check_environment() record of each machine: commit {', '.join(commits)}; "
              f"date {date.today().isoformat()}; " + " | ".join(env_lines),
              "Deviations from PLAN.md: " + ("none" if not devs else "")]
    lines += [f"  - {d}" for d in devs]
    return "```\n" + "\n".join(lines) + "\n```\n"


def criteria(c: dict) -> list[dict]:
    rows = []

    def add(cid, value, threshold, ok, files):
        rows.append({"id": cid, "value": value, "threshold": threshold, "result": ok, "files": files})

    root = "runs/<form>_<bb>"
    add("P0", c["pre"]["P0"][1], "step 0 passes (MLP box median <= 0.10 m) for two different backbones",
        c["pre"]["P0"][0], "step0/choice.json, step0/<form>_<bb>.json")
    add("P1", c["pre"]["P1"][1], "every form, seed, and noise value succeeds in at least 0.90", c["pre"]["P1"][0],
        "step1/result.json")
    for arm in ARMS:
        add(f"P2 {arm}", c["pre"][f"P2 {arm}"][1], f"all 6 runs finish, participation ratio >= {MIN_PARTICIPATION:g}",
            c["pre"][f"P2 {arm}"][0], f"{root}_{arm}_s<seed>/metrics.json")
        add(f"P3 {arm}", c["pre"][f"P3 {arm}"][1], "rule G1: search success >= 0.70 in all 6 runs",
            c["pre"][f"P3 {arm}"][0], f"{root}_{arm}_s<seed>/own_task.json")
    for form in FORMS:
        add(f"match {form}", c["matches"][form][1], "search success of on and off within 0.05, participation ratio "
            "within a factor of 2", c["matches"][form][0], f"{root}_{{on,off}}_s<seed>/own_task.json, metrics.json")
    for arm in ARMS:
        inp, files = c["inputs"][arm]["rotation_k"], "swap/<donor>__to__<recipient>.pt, align/<A>__<B>.json"
        lows = part(inp["d"], 1)
        n_above = gone(*inp["d"]) or (None if not V.known(*lows) else sum(x > 0 for x in lows))
        med = median_of(points(inp["ret"]))
        worst = gone(*inp["pos"]) or (max(inp["pos"]) if V.known(*inp["pos"]) else None)
        add(f"H1 {arm} d", n_above, "interval of d above zero in 6 of 6 pairs (pass rule)",
            check(n_above, lambda n: n == V.PAIRS), files)
        add(f"H1 {arm} d, fail rule", n_above, "interval of d above zero in at least 4 of 6 pairs (else fail)",
            check(n_above, lambda n: n >= V.FAIL_MIN_PAIRS), files)
        for thr, text in ((V.PASS_RETENTION, "pass rule"), (V.STRONG_RETENTION, "strong pass rule"),
                          (V.FAIL_RETENTION, "else fail")):
            add(f"H1 {arm} retention", med, f"median retention over the 6 pairs >= {thr} ({text})",
                check(med, lambda m: m >= thr), files)
        add(f"H1 {arm} position read", worst, "position read of rotation_k <= 2 x native in all 6 pairs (pass rule)",
            check(worst, lambda w: w <= V.POSITION_FACTOR), files)
        for q in ("Q1", "Q2", "Q3", "Q4"):
            add(f"{q} {arm}", c["quals"][arm][q][1], {"Q1": "identity meets the H1 pass rule",
                "Q2": "raw-feature rotation within 20 percent of the z_w rotation", "Q3": "within 0.05",
                "Q4": "within 0.03"}[q], tf(c["quals"][arm][q][0]), files)
    for key, text in (("search", "with the search"), ("mean", "with the mean action"), ("k4", f"at k = {FIXED_K}")):
        rs = c["r"][key]
        miss = gone(*rs) or (None if V.known(*rs) else Missing("a retention is undefined"))
        add(f"H2 r {key}", miss or ", ".join(f"{x:.3f}" for x in rs), f"r above zero in all 6 pairs {text}",
            miss or all(x > 0 for x in rs), "swap/<donor>__to__<recipient>.pt of arms on and off")
    mr = c["mean_r"]
    add("H2 interval", mr, "interval of the mean of r over the 6 pairs above zero",
        mr if isinstance(mr, Missing) else (mr[1] > 0 if V.known(*mr) else None), "swap/*.pt of arms on and off")
    return rows


def criterion_table(rows: list[dict]) -> str:
    def res(x):
        return "not measured" if isinstance(x, Missing) else x if isinstance(x, str) else pf(x)
    return md_table(["Criterion", "Value", "Threshold", "Pass or fail", "File"],
                    [[r["id"], r["value"], r["threshold"], res(r["result"]), r["files"]] for r in rows])


def detail_tables(ctx: Ctx, c: dict) -> list[tuple[str, str]]:
    out, root = [], ctx.root
    feeds = lambda *kinds: [(p, r) for k in kinds for p, r in ctx.feeds.get(k, {}).items()]

    one_lock("1", feeds("step0"))
    chosen = {} if isinstance(c["choice"], Missing) else {(f, c["choice"][f]["backbone"]): c["choice"][f]["g"] for f in FORMS}
    rows = []
    for path, rep in sorted(ctx.feeds.get("step0", {}).items()):
        form, bb = need(rep, path, "form"), need(rep, path, "short")
        for g, row in sorted(need(rep, path, "grids").items(), key=lambda t: int(t[0])):
            rows.append([form, bb, g] + [need(row, path, t, k) for t in ("box", "robot")
                                         for k in ("ridge_median_m", "ridge_p90_m", "mlp_median_m", "mlp_p90_m")]
                        + [need(row, path, "pass"), "chosen" if chosen.get((form, bb)) == int(g) else ""])
    head = ["Form", "Backbone", "G"] + [f"{t} {k}" for t in ("box", "robot") for k in ("ridge median", "ridge p90", "MLP median", "MLP p90")]
    out.append(("1. Step 0", md_table(head + ["Pass", "Chosen G"], rows, str(c["choice"]) if isinstance(c["choice"], Missing) else "")))

    s1 = c["step1"]
    rows = [] if isinstance(s1, Missing) else [[need(r, c["spath"], k) for k in ("form", "seed", "noise", "success", "pass")]
                                               for r in need(s1, c["spath"], "rows")]
    out.append(("2. Step 1", md_table(["Form", "Seed", "Noise", "Success", "Pass"], rows, str(s1))))

    one_lock("3", feeds("train"))
    rows = []
    for (f, a, s), r in c["runs"].items():
        m = r["metrics"]
        if isinstance(m, Missing):
            rows.append([f, a, s, m] + [""] * (11 + len(LOSSES)))
            continue
        best, fin = m["best"], m.get("final", Missing("the run has not finished"))
        get = lambda row, k: row if isinstance(row, Missing) else need(row, r["mpath"], k) if isinstance(row, dict) else row
        rows.append([f, a, s, m["finished"], get(fin, "eval_success"), get(best, "eval_success"), get(best, "step"),
                     get(best, "participation"), get(best, "min_std")] + [get(fin, k) for k in LOSSES]
                    + [get(best, f"wm_err_{k}") for k in (1, 2, 4)] + [m.get("pass", "")])
    head = ["Form", "Arm", "Seed", "Finished", "Final eval success", "Best eval success", "Best step", "Participation",
            "Smallest z_w std"] + [f"final {k}" for k in LOSSES] + ["wm err 1", "wm err 2", "wm err 4", "P2 rule"]
    out.append(("3. Training (participation, std, and world model error at the saved checkpoint)", md_table(head, rows)))

    one_lock("4", feeds("own"))
    rows = [[f, a, s] + ([r["own"]] * 3 if isinstance(r["own"], Missing) else
                         [(r["own"]["modes"][m]["success"], r["own"]["modes"][m]["low"], r["own"]["modes"][m]["high"])
                          for m in ("mean", "sample", "search")] + [r["own"]["modes"]["search"]["episodes"], r["own"]["pass"]])
            for (f, a, s), r in c["runs"].items()]
    out.append(("4. Own task (success [95 percent interval])",
                md_table(["Form", "Arm", "Seed", "Mean action", "Sampled policy", "Search", "Episodes", "G1"], rows)))

    one_lock("5", feeds("align", "swap"))
    rows = []
    for arm in ARMS:
        for p in c["cross"][arm]:
            for n in (*MAPS, *align_extra(p)):
                key = align_key(p, n)
                if n in OPTIONAL_MAPS and not isinstance(p["align"], Missing) and \
                        key not in align_get(p, "position_read"):
                    key = Missing(f"{show(p['align']['path'])} does not hold map {n}")
                if isinstance(key, Missing):
                    rows.append([arm, p["donor"], p["recipient"], n, "", key, key, key])
                    continue
                med, p90 = (align_get(p, "position_read", key, k) for k in ("median_m", "p90_m"))
                rows.append([arm, p["donor"], p["recipient"], n, key,
                             med if isinstance(med, Missing) else f"{med:.3f} ({p90:.3f})",
                             align_get(p, "value_read", key, "rank_corr"), align_get(p, "value_read", key, "best_agree")])
    out.append(("5. Maps, offline (cross-form)", md_table(["Arm", "Donor", "Recipient", "Map", "Key", "Position read median (p90), m",
                                                            "Value read rank correlation", "Best-candidate agreement"], rows)))

    one_lock("6-8, 10, 11", feeds("swap"))
    out.append(("6. Swap (cross-form; success [95 percent interval])", swap_table(c["cross"])))
    rows = [[arm, p["donor"], p["recipient"]] + [sw(p, "ret_k", k) for k in KS] for arm in ARMS for p in c["cross"][arm]]
    out.append(("7. Retention against k (search)", md_table(["Arm", "Donor", "Recipient"] + [f"k={k}" for k in KS], rows)))
    rows = []
    for arm in ARMS:
        for p in c["cross"][arm]:
            s = sw(p, "split")
            rows.append([arm, p["donor"], p["recipient"]] + ([s] * 6 if isinstance(s, Missing) else
                        [f"{s['failed']} of {s['episodes']}", s["median_m"], s["near"]]
                        + [f"{fmt(x)} (n={n})" for x, n in s["bins"]]))
    out.append(("8. Failure split of the swap (rotation_k, search)", md_table(
        ["Arm", "Donor", "Recipient", "Failed", "Final distance of failures, median m", f"Share of failures within {NEAR_M} m",
         "Success, goal 1.0-1.5 m", "Success, goal 1.5-2.0 m", "Success, goal 2.0-2.5 m"], rows)))

    one_lock("9", feeds("align"))
    out.append(("9. Body measures", body_tables(c)))
    out.append(("10. Same-form pairs (success [95 percent interval])", swap_table(c["same"])))
    rows = []
    for arm in ARMS:
        for p in c["cross"][arm] + c["same"][arm]:
            v = sw(p, "variant")
            if isinstance(v, Missing):
                rows.append([arm, p["donor"], p["recipient"], v] + [""] * 6)
                continue
            rows.append([arm, p["donor"], p["recipient"], f"{v['kept']} of {v['episodes']}", v["left_out"]]
                        + [v[m]["variant"]["success"] for m in MODES] + [v[m]["native"]["success"] for m in MODES]
                        + [v["search"]["retention"]])
    out.append(("11. Second variant (goals from completed donor episodes)", md_table(
        ["Arm", "Donor", "Recipient", "Donor succeeds", "Left out", "Variant success, search", "Variant success, mean",
         "Native, search (kept)", "Native, mean (kept)", "Retention, search"], rows)))
    out.append(("12. Failed runs and repairs", failures_table(ctx, c)))
    return out


def swap_table(pairs: dict) -> str:
    rows = []
    for arm in ARMS:
        for p in pairs[arm]:
            for n in val(sw(p, "maps")) or MAPS:
                rows.append([arm, p["donor"], p["recipient"], n] + [sw(p, "succ", m, n) for m in MODES]
                            + [sw(p, "ret", m, n) for m in MODES] + [sw(p, "chosen_k"), sw(p, "scale")])
    return md_table(["Arm", "Donor", "Recipient", "Map", "Search", "Mean action", "Retention, search",
                     "Retention, mean action", "Chosen k", "Scale s"], rows)


def body_tables(c: dict) -> str:
    seen, run_rows, pair_rows, white_rows = set(), [], [], []
    for arm in ARMS:
        for p in c["cross"][arm] + c["same"][arm]:
            a = p["align"]
            if isinstance(a, Missing) or a["path"] in seen:
                continue
            seen.add(a["path"])
            js, path = a["json"], a["path"]
            for side in ("a", "b"):
                b = need(js, path, "body", side)
                run_rows.append([arm, need(js, path, side)] + [need(b, path, k) for k in
                                ("zw_box_r2", "zw_robot_r2", "zb_box_r2", "zb_robot_r2", "participation")]
                                + [need(b, path, "zw_box_error", "median_m"), show(path)])
            pr = need(js, path, "body", "pair")
            ctrl = [need(js, path, "controls", t, d, "rotation", "median_m") for t in ("raw", "untrained") for d in ("a_to_b", "b_to_a")]
            pair_rows.append([arm, js["a"], js["b"], need(pr, path, "shared_paired"), need(pr, path, "shared_reverse"),
                              " ".join(f"{x:.2f}" for x in need(pr, path, "spectrum"))] + ctrl
                             + [need(js, path, "scale", d) for d in ("a_to_b", "b_to_a")] + [robot_pose(path)])
            for d in ("a_to_b", "b_to_a"):
                w = js.get("whitened_select_mse", {}).get(d, Missing(f"{show(path)} does not hold whitened_select_mse"))
                white_rows.append([arm, js["a"], js["b"], d] + ([w] * 4 if isinstance(w, Missing) else
                                  [need(w, path, k) for k in ("dims", "k", "first_correlation", "second_correlation")]))
    return ("Each run inside each pair file (probes on the report scenes):\n\n"
            + md_table(["Arm", "Run", "z_w to box R2", "z_w to robot R2", "z_b to box R2", "z_b to robot R2",
                        "Participation ratio", "z_w box probe median m", "File"], run_rows)
            + "\nEach pair (shared directions are canonical correlations above 0.9 on the report scenes):\n\n"
            + md_table(["Arm", "A", "B", "Shared, paired", "Shared, reverse check", "Spectrum of Z_B Z_A^T",
                        "Raw features rotation A to B, m", "Raw B to A, m", "Untrained z_w rotation A to B, m",
                        "Untrained B to A, m", "Scale s A to B", "Scale s B to A", "Robot pose of the paired scenes"],
                       pair_rows)
            + "\nChoice of the whitened map on the selection scenes (no labels):\n\n"
            + md_table(["Arm", "A", "B", "Direction", "Whitened dims", "k", "First correlation", "Second correlation"],
                       white_rows))


def robot_pose(align_json_path: Path) -> str | Missing:
    """The robot pose of the paired scenes. Only the align .pt keeps the pairs record."""
    pt = align_json_path.with_suffix(".pt")
    data = read_pt(pt)
    if isinstance(data, Missing):
        return data
    pose = need(data, pt, "record", "pairs_record").get("robot_pose")
    return pose if pose is not None else Missing(f"{show(pt)} does not hold pairs_record.robot_pose")


def failures_table(ctx: Ctx, c: dict) -> str:
    gate, rows = ctx.root / "gate", []
    pat = re.compile(r"^(train|own)_(pusher|gripper)_(on|off|on_nc)_s(\d)$")
    for unit in sorted((gate / "rule_failed").glob("*")):
        cause = "exit code 2 (its pass rule failed); read the log"
        m = pat.match(unit.name)
        if m:
            r = c["runs"][(m[2], m[3], int(m[4]))]
            if m[1] == "train" and not isinstance(r["metrics"], Missing):
                cause = f"participation ratio {r['metrics']['best']['participation']:.2f} at the saved checkpoint, below {MIN_PARTICIPATION:g}"
            if m[1] == "own" and not isinstance(r["own"], Missing):
                cause = f"search success {r['own']['modes']['search']['success']:.3f}, below 0.70 (rule G1)"
        rows.append([unit.name, show(gate / "logs" / f"{unit.name}.log"), cause])
    if (gate / "STOPPED").exists():
        text = (gate / "STOPPED").read_text()
        unit = re.search(r"unit: (\S+)", text)
        rows.append([unit[1] if unit else "unknown", show(gate / "logs" / f"{unit[1]}.log") if unit else "",
                     "the gate stopped: " + " ".join(text.split())])
    if (gate / "skipped").exists():
        rows += [["(pair left out)", "", ln.strip()] for ln in (gate / "skipped").read_text().splitlines() if ln.strip()]
    for (form, arm, seed), r in c["runs"].items():
        if not isinstance(r["metrics"], Missing) and not r["metrics"]["finished"]:
            rows.append([r["name"], show(gate / "logs" / f"train_{form}_{arm}_s{seed}.log"),
                         f"not finished: {show(r['mpath'])} has finished = false"])
    return md_table(["Unit or run", "Log", "Cause"], rows, "none") + "\nRepairs: each repair is a line under Deviations.\n"


def holds(values: tuple, cond) -> bool | Missing:
    """cond(*values); the first Missing, or a Missing when a value is undefined."""
    if gone(*values):
        return gone(*values)
    return cond(*values) if V.known(*values) else Missing("a value is undefined")


def k_rise(p: dict) -> float | Missing:
    """Best retention at a small k minus retention at full rank, for case G."""
    small, full = [sw(p, "ret_k", k) for k in KS if k <= CASE["small_k"]], sw(p, "ret_k", FULL_RANK)
    return gone(*small, full) or max(x[0] for x in small) - full[0]


def cases(c: dict) -> list[tuple[str, object, str]]:
    """Section 11.4: (case, signs hold, supporting numbers). True or False, or a Missing."""
    out, runs = [], list(c["runs"].values())
    # A: step 0 fails, every option above 0.10 m.
    p0 = c["pre"]["P0"][0]
    out.append(("A. Features", p0 if isinstance(p0, Missing) else not p0,
                f"P0 {pf(p0)}; {c['pre']['P0'][1]}"))
    # B: participation below the P2 threshold, mostly in arm on. C: search success below 0.70.
    have = [r for r in runs if not isinstance(r["metrics"], Missing)]
    low = {a: [r["name"] for (_, arm, _), r in c["runs"].items() if arm == a and not isinstance(r["metrics"], Missing)
               and r["metrics"]["best"]["participation"] < MIN_PARTICIPATION] for a in ARMS}
    total = sum(map(len, low.values()))
    b = (total > 0 and len(low["on"]) > total / 2) if total or len(have) == len(runs) else Missing(
        f"{len(runs) - len(have)} of {len(runs)} runs have no metrics.json")
    out.append(("B. Collapse", b, f"runs with participation ratio below {MIN_PARTICIPATION:g} at the best checkpoint: "
                f"{ {a: len(v) for a, v in low.items()} } of {len(have)} measured"))
    own = [r for r in runs if not isinstance(r["own"], Missing)]
    bad = [f"{r['name']} {r['own']['modes']['search']['success']:.3f}" for r in own
           if r["own"]["modes"]["search"]["success"] < 0.70]
    out.append(("C. Own task", True if bad else (False if len(own) == len(runs) else Missing(
        f"{len(runs) - len(own)} of {len(runs)} runs have no own_task.json")),
                f"search success below 0.70: {bad or 'none'} ({len(own)} of {len(runs)} runs measured)"))
    for arm in ARMS:
        pairs, inp = c["cross"][arm], c["inputs"][arm]
        rk, ridge = median_of([pos_ratio(p, "rotation_k") for p in pairs]), median_of([pos_ratio(p, "ridge") for p in pairs])
        ret = median_of(points(inp["rotation_k"]["ret"]))
        out.append((f"D. Map fails offline, arm {arm}", holds((rk, ridge), lambda a, b: a > 2 and b > 2),
                    f"median position read over native: rotation_k {fmt(rk)}, ridge {fmt(ridge)} (reading: above 2)"))
        h_rk, h_ridge = c["h1"][arm], h1_of(inp["ridge"])
        out.append((f"E. Rotation fails, ridge works, arm {arm}",
                    Missing("H1 has no verdict") if V.NO_VERDICT in (h_rk, h_ridge) else V.is_pass(h_ridge) and not V.is_pass(h_rk),
                    f"H1 rule with rotation_k: {h_rk}; with ridge: {h_ridge}"))
        near = median_of([sw(p, "split", "median_m") for p in pairs])
        out.append((f"F. Offline works, closed loop fails, arm {arm}",
                    holds((rk, ret, near), lambda a, b, n: a <= 2 and b < V.PASS_RETENTION and n <= NEAR_M),
                    f"median position read over native {fmt(rk)} (reading: <= 2); median retention {fmt(ret)} "
                    f"(reading: below 0.5); median final distance of failures {fmt(near)} m (reading: <= {NEAR_M})"))
        r2 = median_of([p["align"] if isinstance(p["align"], Missing) else
                        align_json(p, "body", "b" if p["align"]["dir"] == "a_to_b" else "a", "zw_robot_r2") for p in pairs])
        rev = median_of([align_json(p, "body", "pair", "shared_reverse") for p in pairs])
        rise = median_of([k_rise(p) for p in pairs])
        out.append((f"G. Body leak, arm {arm}", holds((r2, rev, rise), lambda a, b, d: a >= CASE["robot_r2"]
                                                     and b >= CASE["reverse_shared"] and d >= CASE["k_rise"]),
                    f"median recipient z_w to robot R2 {fmt(r2)} (reading: >= {CASE['robot_r2']}); median shared directions "
                    f"in the reverse check {fmt(rev)} (reading: >= 1); median rise of retention from k={FULL_RANK} to the best "
                    f"k <= {CASE['small_k']}: {fmt(rise)} (reading: >= {CASE['k_rise']})"))
        same = median_of(points([sw(p, "ret", "search", "rotation_k") for p in c["same"][arm]]))
        out.append((f"H. Only same-form works, arm {arm}",
                    holds((same, ret), lambda s, x: s >= V.PASS_RETENTION and x < V.FAIL_RETENTION),
                    f"median retention same-form {fmt(same)} (reading: >= 0.5), cross-form {fmt(ret)} (reading: below 0.25)"))
    on, off = c["h1"]["on"], c["h1"]["off"]
    out.append(("I. Both arms pass", Missing("H1 has no verdict in arm on or off") if V.NO_VERDICT in (on, off)
                else V.is_pass(on) and V.is_pass(off), f"H1 arm on {on}, arm off {off}"))
    return out


def jsonable(x):
    if isinstance(x, Missing):
        return {"not_measured": x.reason}
    if isinstance(x, float) and math.isnan(x):
        return None
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, Path):
        return show(x)
    return x


def main(argv: list[str] | None = None) -> int:
    report_env = check_environment()
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=str(ROOT / "runs"))
    p.add_argument("--out", help="markdown file; default <root>/report.md")
    p.add_argument("--smoke", action="store_true", help="read <root>/smoke and use 200 resamples")
    args = p.parse_args(argv)
    # The bootstrap works on small tensors, where thread start-up costs more than it saves, and the
    # report runs next to a GPU job that needs the other cores.
    torch.set_num_threads(1)
    root = root_dir(args.root, args.smoke)
    out = Path(args.out) if args.out else root / "report.md"
    ctx = Ctx(root, SMOKE_RESAMPLES if args.smoke else RESAMPLES)
    c = compute(ctx)
    crit = criteria(c)
    one_lock("11.2", [(p, r) for feeds in ctx.feeds.values() for p, r in feeds.items()], with_sim=False)
    devs = deviations(root)
    tables = detail_tables(ctx, c)
    case_rows = cases(c)
    parts = ["# Gate report\n", f"Root: `{show(root)}`. Intervals: paired bootstrap, 95 percent, {ctx.resamples} "
             "resamples over episodes. A missing value is written as \"not measured\" with the reason.\n",
             "## 11.1 Verdict\n", verdict_block(ctx, c, devs), "## 11.2 Criteria\n", criterion_table(crit),
             "## 11.3 Detail tables\n"]
    parts += [f"### {title}\n\n{body}" for title, body in tables]
    parts += ["## 11.4 What a failure tells us\n",
              "The signs of cases D to H have no number in PLAN.md. Each reading is in the numbers column.\n",
              md_table(["Case", "Signs hold", "Numbers"], [[n, tf(h) if not isinstance(h, Missing) else h, t]
                                                            for n, h, t in case_rows])]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts))
    summary = {"verdict": {"gate": c["decision"], **{f"h1_{a}": c["h1"][a] for a in ARMS}, "third_arm": c["third"],
                           "h2": c["h2"]},
               "preconditions": {k: {"pass": v[0], "value": v[1]} for k, v in c["pre"].items()},
               "match": {f: {"pass": v[0], "value": v[1]} for f, v in c["matches"].items()},
               "qualifiers": {a: {q: {"true": v[0], "value": v[1]} for q, v in c["quals"][a].items()} for a in ARMS},
               "criteria": crit, "h2_r": c["r"], "h2_mean_r": c["mean_r"],
               "pairs": {a: [{"donor": p["donor"], "recipient": p["recipient"], "d": sw(p, "d", "rotation_k"),
                              "retention_search": sw(p, "ret", "search", "rotation_k"),
                              "retention_mean": sw(p, "ret", "mean", "rotation_k"), "chosen_k": sw(p, "chosen_k"),
                              "position_ratio": pos_ratio(p, "rotation_k")} for p in c["cross"][a] + c["same"][a]]
                         for a in ARMS},
               "cases": {n: {"holds": h, "numbers": t} for n, h, t in case_rows}, "deviations": devs,
               "resamples": ctx.resamples, "report_env": report_env}
    out.with_suffix(".json").write_text(json.dumps(jsonable(summary), indent=1))
    print(f"wrote {out} and {out.with_suffix('.json')}; gate verdict {c['decision']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
