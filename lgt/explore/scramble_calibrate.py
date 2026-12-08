"""Calibrate the scramble on the CPU: what each robot and the pair can still read after it.

    python explore/scramble_calibrate.py [--n 4000]           # the grid; table + explore/out/scramble_calibration.json
    python explore/scramble_calibrate.py --write --m M --gain G   # the two scramble files and scramble.json

Paired scenes: one box pose per scene for both forms, the robot pose drawn per form (mixed_robot).
Rows [0, fit) fit, [fit, train) select a ridge weight, [train, n) test. An MLP probe and the
scramble statistics use all train rows. The cross-form read follows the controls_linear procedure:
32 principal components of each robot, a ridge map A to B selected on the select rows, and the MLP
reader of B on B's own components.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch import Tensor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scramble as S  # noqa: E402
from lgt import align as M  # noqa: E402
from lgt import backbone as B  # noqa: E402
from lgt.probe import fit_mlp, fit_ridge, r_squared  # noqa: E402
from lgt.record import ROOT, write_json  # noqa: E402
from lgt.runs import chosen  # noqa: E402
from lgt.sim import SimConfig  # noqa: E402
from lgt.task import CHUNK, draw_box, encode_scenes, mixed_robot  # noqa: E402

RUNS = ROOT / "runs"
CACHE = S.DIR / "calib_features.pt"
OUT = ROOT / "explore" / "out" / "scramble_calibration.json"
FORMS = ("pusher", "gripper")
MS, GAINS = (16, 64), (0.5, 1.0, 2.0, 4.0, 8.0)
LAMS = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
PAIR_DIM = 32
SEED = 5151


def splits(n: int) -> tuple[int, int]:
    """End of the fit rows and end of the train rows (fit + select)."""
    train = n - n // 4
    return train - n // 8, train


def encode(n: int) -> dict:
    if CACHE.exists():
        d = torch.load(CACHE, map_location="cpu", weights_only=True)
        if d["n"] != n or d["seed"] != SEED:
            raise RuntimeError(f"{CACHE} holds n={d['n']} seed={d['seed']}, asked n={n} seed={SEED}. "
                               "Delete the cache or ask for its n.")
        return d
    cfg, gen = SimConfig(), torch.Generator().manual_seed(SEED)
    box = draw_box(n, cfg, gen)
    d = {"n": n, "seed": SEED, "box": box}
    for form in FORMS:
        robot = mixed_robot(box, cfg, gen)
        short, g = chosen(RUNS, form)
        bb = B.load(RUNS, short, g, "cpu")
        parts, t0 = [], time.time()
        for i in range(0, n, CHUNK):
            parts.append(encode_scenes(bb, box[i:i + CHUNK], robot[i:i + CHUNK], form, cfg))
            print(f"encode {form}/{short}: {i + len(parts[-1])}/{n} in {time.time() - t0:.0f} s", flush=True)
        d[form] = {"short": short, "g": g, "hash": bb.hash, "robot": robot, "feat": torch.cat(parts)}
    S.DIR.mkdir(parents=True, exist_ok=True)
    torch.save(d, CACHE)
    return d


def score(pred: Tensor, y: Tensor) -> dict:
    return {"r2": round(r_squared(pred, y), 3), "med_m": round(float((pred - y).norm(dim=-1).median()), 4)}


def ridge_probe(x: Tensor, y: Tensor, fit: int, train: int) -> dict:
    preds = {lam: fit_ridge(x[:fit], y[:fit], lam) for lam in LAMS}
    lam = min(LAMS, key=lambda k: float(((preds[k](x[fit:train]) - y[fit:train]) ** 2).mean()))
    return {**score(preds[lam](x[train:]), y[train:]), "lam": lam}


def mlp_probe(x: Tensor, y: Tensor, train: int) -> dict:
    return score(fit_mlp(x[:train], y[:train])(x[train:]), y[train:])


def pca(x: Tensor, train: int, dim: int = PAIR_DIM) -> Tensor:
    mu = x[:train].mean(0)
    _, _, vt = torch.linalg.svd(x[:train] - mu, full_matrices=False)
    return (x - mu) @ vt[:dim].T


def cross(a: Tensor, b: Tensor, xy: Tensor, fit: int, train: int) -> float:
    """Median box error in metres when B's reader reads A's components mapped into B's."""
    ident = lambda z: z  # noqa: E731
    m, _ = M.select_ridge(a[:fit], b[:fit], a[fit:train], b[fit:train], ident)
    reader = fit_mlp(b[:train], xy[:train])
    return round(float((reader(M.apply(m, ident, z=a[train:])) - xy[train:]).norm(dim=-1).median()), 4)


def row(d: dict, states: dict | None, fit: int, train: int) -> dict:
    xy, out, flat = d["box"][:, :2].float(), {}, {}
    for form in FORMS:
        f = d[form]
        flat[form] = S.apply(f["feat"], None if states is None else states[form]).reshape(d["n"], -1).float()
        rob = f["robot"].float()
        out[form] = {"box_ridge": ridge_probe(flat[form], xy, fit, train), "box_mlp": mlp_probe(flat[form], xy, train),
                     "robot_ridge": ridge_probe(flat[form], rob, fit, train), "robot_mlp": mlp_probe(flat[form], rob, train)}
    pc = {form: pca(flat[form], train) for form in FORMS}
    out["cross_p_to_g_m"] = cross(pc["pusher"], pc["gripper"], xy, fit, train)
    out["cross_g_to_p_m"] = cross(pc["gripper"], pc["pusher"], xy, fit, train)
    return out


def fit_states(d: dict, m: int, gain: float, train: int) -> dict:
    return {form: S.fit(d[form]["feat"][:train], m, gain, d[form]["short"], d[form]["hash"]) for form in FORMS}


def line(name: str, r: dict) -> str:
    cells = []
    for form in FORMS:
        p = r[form]
        cells += [f"{p['box_ridge']['r2']:6.3f} {p['box_ridge']['med_m']:.3f}", f"{p['box_mlp']['r2']:6.3f} {p['box_mlp']['med_m']:.3f}",
                  f"{p['robot_ridge']['r2']:6.3f}", f"{p['robot_mlp']['r2']:6.3f}"]
    return f"{name:14s} " + " | ".join(cells) + f" | {r['cross_p_to_g_m']:.3f} {r['cross_g_to_p_m']:.3f}"


def grid(d: dict, fit: int, train: int) -> dict:
    rows, xy = {}, d["box"][:, :2].float()
    rows["none"] = row(d, None, fit, train)
    rows["none"]["z_box_mlp"] = {}
    print(line("none", rows["none"]), flush=True)
    for m in MS:
        base = fit_states(d, m, 1.0, train)
        rows["none"]["z_box_mlp"][str(m)] = {form: mlp_probe(S.whiten(d[form]["feat"], base[form]), xy, train)
                                            for form in FORMS}
        for gain in GAINS:
            name = f"m={m} gain={gain:g}"
            rows[name] = row(d, fit_states(d, m, gain, train), fit, train)
            print(line(name, rows[name]), flush=True)
    return rows


def write(d: dict, m: int, gain: float, train: int) -> None:
    states = fit_states(d, m, gain, train)
    for form, s in states.items():
        torch.save(s, S.path(s["short"]))
        print(f"wrote {S.path(s['short'])} ({form}, m={m}, gain={gain}, pca {s['pca_sha256'][:12]})", flush=True)
    note = {"m": m, "gain": gain, "fit_rows": train, "scene_seed": SEED,
            "backbones": {s["short"]: {"form": form, "seed": s["seed"], "pca_sha256": s["pca_sha256"]}
                          for form, s in states.items()}}
    write_json(S.DIR / "scramble.json", note)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=4000)
    p.add_argument("--write", action="store_true")
    p.add_argument("--m", type=int)
    p.add_argument("--gain", type=float)
    args = p.parse_args()
    if args.write and (args.m is None or args.gain is None):
        p.error("--write needs --m and --gain; the main session chooses them from the table.")
    torch.set_num_threads(12)
    d = encode(args.n)
    fit, train = splits(args.n)
    if args.write:
        write(d, args.m, args.gain, train)
        return 0
    print(f"rows: fit {fit}, select {train - fit}, test {args.n - train}", flush=True)
    print("row            | per form (pusher, gripper): box ridge R2 med_m | box MLP R2 med_m | robot ridge R2 | "
          "robot MLP R2 | cross P->G G->P med_m", flush=True)
    rows = grid(d, fit, train)
    write_json(OUT, {"n": args.n, "fit": fit, "train": train, "scene_seed": SEED, "rows": rows})
    print("z box MLP (none):", json.dumps(rows["none"]["z_box_mlp"]), flush=True)
    print(f"wrote {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
