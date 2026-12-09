"""Experiment B of NEXT.md section 4.4: the Gaussian anchor after training. CPU only, offline.

    python explore/noise_key.py --pairs runs/pairs/<A>__<B>.pt
    python explore/noise_key.py --self-test

For each robot, a flow model learns the map between its latent and Gaussian noise, from the
unpaired scenes of that robot alone (rev_z_a or rev_z_b). One rotation between the two noise
spaces is then fit on paired scenes. A goal goes: latent of A, whiten, noise of A, rotation,
noise of B, decode, colour, LayerNorm. The position read uses the registered probe of
scripts/align.py (control): an MLP from the recipient latents to the box position.

Rows for each k: ceiling (the recipient latent cut to its k directions), ridge_white, whitened
(no flow), whitened_shared and noise_shared (rotation on the top --shared canonical directions),
noise_key, and the controls of the PCA frame: noise_identity, white_identity, white_signs,
white_random. Rows on all 32 dimensions: rotation_full, ridge, ridge_select1000, the registered
reg_whitened and reg_rotation_k of lgt/src/lgt/align.py, native, mean. Then the read for 8 to
4,000 pairs, on 5 random subsets at each count, for k = --curve-dim.
Output: <out-dir>/<stem>.json (every number) and <out-dir>/<stem>.txt (the tables).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import textwrap
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from lgt import align as M
from lgt.probe import fit_mlp

PROBE_STEPS, SMOKE_PROBE_STEPS = 3000, 200         # as scripts/align.py
SMOKE_FLOW_STEPS = 300
BATCH, LR, HIDDEN, FREQS = 512, 1e-3, 256, 3
DIRECTIONS = {"a_to_b": ("a", "b"), "b_to_a": ("b", "a")}
KEYS = ("z_a", "z_b", "box", "rev_z_a", "rev_z_b", "record")
SUBSETS, FOLDS = 5, 4              # pair curve: random subsets per count; ridge: cross-validation folds
TRUE_DIM = 2                       # the synthetic robots of the self-test share one 2-D position
PER_K = ("ceiling", "ridge_white", "whitened", "whitened_shared", "noise_key", "noise_shared",
         "noise_identity", "white_identity", "white_signs", "white_random")


# rows and error_m repeat scripts/align.py. That module imports the simulator and the search.
def rows(x: Tensor, part: list[int]) -> Tensor:
    return x[part[0]:part[1]]


def error_m(pred: Tensor, xy: Tensor) -> dict[str, float]:
    d = (pred - xy).norm(dim=-1)
    return {"median_m": float(d.median()), "p90_m": float(d.quantile(0.9))}


def time_features(t: Tensor) -> Tensor:
    w = 2 * math.pi * torch.arange(1, FREQS + 1, dtype=t.dtype)
    return torch.cat((t, torch.sin(t * w), torch.cos(t * w)), -1)


def velocity_net(k: int, gen: torch.Generator) -> torch.nn.Sequential:
    sizes = (k + 1 + 2 * FREQS, HIDDEN, HIDDEN, HIDDEN, k)
    layers: list[torch.nn.Module] = []
    for i, o in zip(sizes[:-1], sizes[1:]):
        lin = torch.nn.utils.skip_init(torch.nn.Linear, i, o)   # the default init would use the global stream
        with torch.no_grad():
            bound = 1.0 / i ** 0.5
            lin.weight.copy_((torch.rand(o, i, generator=gen) * 2 - 1) * bound)
            lin.bias.copy_((torch.rand(o, generator=gen) * 2 - 1) * bound)
        layers += [lin, torch.nn.SiLU()]
    return torch.nn.Sequential(*layers[:-1])


@dataclass
class Space:
    """The PCA-k whitening and the flow of one robot. Fit on unpaired scenes of that robot only."""
    mean: Tensor
    basis: Tensor      # [D, k]
    sd: Tensor         # [k]
    net: torch.nn.Sequential
    loss: float

    def whiten(self, z: Tensor) -> Tensor:
        return (z.float() - self.mean) @ self.basis / self.sd

    def colour(self, x: Tensor) -> Tensor:
        out = (x * self.sd) @ self.basis.T + self.mean
        return F.layer_norm(out, (out.shape[1],))

    @torch.no_grad()
    def flow(self, x: Tensor, t0: float, t1: float, steps: int) -> Tensor:
        """RK4 on dx/dt = v(x, t). t = 1 is data, t = 0 is noise."""
        h = (t1 - t0) / steps
        v = lambda x, t: self.net(torch.cat((x, time_features(torch.full((x.shape[0], 1), t))), -1))
        for i in range(steps):
            t = t0 + i * h
            k1 = v(x, t)
            k2 = v(x + h / 2 * k1, t + h / 2)
            k3 = v(x + h / 2 * k2, t + h / 2)
            k4 = v(x + h * k3, t + h)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return x

    def encode(self, x: Tensor, steps: int) -> Tensor:
        return self.flow(x, 1.0, 0.0, steps)

    def decode(self, x: Tensor, steps: int) -> Tensor:
        return self.flow(x, 0.0, 1.0, steps)


def fit_space(z: Tensor, k: int, steps: int, seed: int, name: str) -> Space:
    z = z.double()
    mean = z.mean(0)
    lam, vec = torch.linalg.eigh(torch.cov((z - mean).T))
    basis = vec.flip(1)[:, :k]
    sd = lam.flip(0)[:k].clamp(min=1e-12).sqrt()
    if float(lam.flip(0)[k - 1]) < 1e-9 * float(lam.max()):
        print(f"warning: {name}: PCA direction {k} has almost no variance; the whitening amplifies noise.",
              flush=True)
    gen = torch.Generator().manual_seed(seed)
    net = velocity_net(k, gen)
    space = Space(mean.float(), basis.float(), sd.float(), net, float("nan"))
    data = space.whiten(z)
    opt = torch.optim.Adam(net.parameters(), LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    tail = []
    for step in range(steps):
        x1 = data[torch.randint(0, data.shape[0], (BATCH,), generator=gen)]
        x0 = torch.randn(BATCH, k, generator=gen)
        t = torch.rand(BATCH, 1, generator=gen)
        pred = net(torch.cat(((1 - t) * x0 + t * x1, time_features(t)), -1))
        loss = F.mse_loss(pred, x1 - x0)
        if not torch.isfinite(loss):
            raise RuntimeError(f"flow {name} has a non-finite loss at step {step}. The script stops. "
                               "Lower the learning rate LR or check the latents for outliers.")
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step >= steps - 500:
            tail.append(loss.item())
    net.requires_grad_(False)
    space.loss = sum(tail) / len(tail)
    return space


def gauss_stats(x: Tensor) -> dict[str, float]:
    """Distance of a sample from the unit Gaussian: mean norm, covariance error, mean |excess kurtosis|."""
    x = x.double()
    k = x.shape[1]
    cov = torch.cov(x.T).reshape(k, k)
    s = (x - x.mean(0)) / x.std(0).clamp(min=1e-12)
    return {"mean_norm": float(x.mean(0).norm()),
            "cov_err": float((cov - torch.eye(k, dtype=x.dtype)).norm() / math.sqrt(k)),
            "kurtosis": float(((s ** 4).mean(0) - 3).abs().mean())}


def quality(space: Space, held: Tensor, paired: Tensor, ode: int) -> dict:
    w = space.whiten(held)
    code = space.encode(w, ode)
    back = space.decode(code, ode)
    return {"train_loss": space.loss, "whitened_heldout": gauss_stats(w), "code_heldout": gauss_stats(code),
            "code_paired": gauss_stats(paired),
            "round_trip": float((back - w).norm() / w.norm().clamp(min=1e-12))}


def procrustes(x: Tensor, y: Tensor) -> Tensor:
    """The orthogonal R (reflections allowed, no scale, no centering) that minimizes |x R - y|."""
    u, _, vt = torch.linalg.svd(x.double().T @ y.double())
    return (u @ vt).float()


def shared_rotation(x: Tensor, y: Tensor, m: int) -> Tensor:
    """The rotation on the top m canonical directions of x and y, gain 1. The other directions go to 0.
    With m = k it is procrustes(x, y)."""
    u, _, vt = torch.linalg.svd(y.double().T @ x.double())
    return (vt[:m].T @ u[:, :m].T).float()


def cv_ridge(x: Tensor, y: Tensor, norm) -> dict:
    """Ridge with the weight of the smallest FOLDS-fold cross-validation error inside the given pairs."""
    fold = torch.arange(x.shape[0]) % FOLDS
    err = lambda w: sum(float(((M.apply(M.fit_ridge(x[fold != f], y[fold != f], w), norm, z=x[fold == f])
                                - y[fold == f]) ** 2).mean()) for f in range(FOLDS))
    return M.fit_ridge(x, y, min(M.RIDGE_WEIGHTS, key=err))


def check_input(data: object, path: str) -> dict:
    if not isinstance(data, dict):
        raise SystemExit(f"{path} holds a {type(data).__name__}, not a dict. Give a pairs file of scripts/pairs.py.")
    missing = [k for k in KEYS if k not in data]
    if missing:
        raise SystemExit(f"{path} has no key {missing}. Give a pairs file of scripts/pairs.py.")
    za, zb, box, ra, rb = (data[k] for k in KEYS[:5])
    if za.dim() != 2 or za.shape != zb.shape or box.shape[0] != za.shape[0] or box.dim() != 2 or box.shape[1] < 2:
        raise SystemExit(f"{path}: need z_a, z_b [N, D] of one shape and box [N, >=2]; got {tuple(za.shape)}, "
                         f"{tuple(zb.shape)}, {tuple(box.shape)}.")
    if ra.dim() != 2 or rb.dim() != 2 or ra.shape[1] != za.shape[1] or rb.shape[1] != za.shape[1]:
        raise SystemExit(f"{path}: rev_z_a {tuple(ra.shape)} and rev_z_b {tuple(rb.shape)} must be [M, {za.shape[1]}].")
    split = data["record"].get("split")
    if not split or split["report"][1] != za.shape[0] or split["fit"][0] != 0:
        raise SystemExit(f"{path}: record['split'] {split} does not cover the {za.shape[0]} paired rows.")
    if split["report"][0] >= min(ra.shape[0], rb.shape[0]):
        raise SystemExit(f"{path}: the unpaired rows are fewer than {split['report'][0]}; the flow has no hold-out.")
    for k in KEYS[:5]:
        if not torch.isfinite(data[k]).all():
            raise SystemExit(f"{path}: {k} holds a NaN or an infinite value.")
    return {k: data[k].float().cpu() for k in KEYS[:5]} | {"record": data["record"]}


def run(data: dict, dims: list[int], counts: list[int], flow_steps: int, ode: int, probe_steps: int,
        seed: int, shared: int, curve_dim: int) -> dict:
    parts, dim = data["record"]["split"], data["z_a"].shape[1]
    nfit = parts["fit"][1]
    bad = [k for k in dims if not 1 <= k <= dim - 1] + [n for n in counts if not FOLDS <= n <= nfit]
    if bad or shared < 1 or curve_dim not in dims:
        raise SystemExit(f"--dims must lie in [1, {dim - 1}], --pairs-counts in [{FOLDS}, {nfit}], --shared at least 1, "
                         f"--curve-dim in --dims; bad values {bad}, --shared {shared}, --curve-dim {curve_dim}.")
    norm = lambda x: F.layer_norm(x, (dim,))
    z = {r: data[f"z_{r}"] for r in "ab"}
    xy = data["box"][:, :2]
    xy_rep = rows(xy, parts["report"])
    cut = parts["report"][0]           # unpaired rows below cut train the flow; the rest are held out
    spaces, codes, flows = {}, {}, {}
    for k in dims:
        for i, r in enumerate("ab"):
            t0 = time.time()
            rev = data[f"rev_z_{r}"]
            sp = fit_space(rev[:cut], k, flow_steps, seed * 1000 + 10 * k + i, f"{r}_k{k}")
            spaces[r, k], codes[r, k] = sp, sp.encode(sp.whiten(z[r]), ode)
            flows[f"{r}_k{k}"] = quality(sp, rev[cut:parts["report"][1]], codes[r, k], ode)
            print(f"flow {r} k{k}: loss {sp.loss:.3f}, round trip {flows[f'{r}_k{k}']['round_trip']:.4f}, "
                  f"{time.time() - t0:.0f} s", flush=True)

    rep, fit, sel = (rows(torch.arange(len(xy)), parts[p]) for p in ("report", "fit", "select"))
    plain = lambda x: x
    reads, curve, ridge_weights, residual, corr, reg_choice = {}, {}, {}, {}, {}, {}
    for d, (s, t) in DIRECTIONS.items():
        probe = fit_mlp(z[t][fit], xy[fit], probe_steps, seed)
        dst_rep = z[t][rep]
        spread = (dst_rep - dst_rep.mean(0)).norm().clamp(min=1e-12)
        read = lambda g: {**error_m(probe(g), xy_rep), "rel_err": float((g - dst_rep).norm() / spread)}
        src_rep = z[s][rep]
        white = {k: (spaces[s, k].whiten(z[s]), spaces[t, k].whiten(z[t])) for k in dims}

        def maps(idx: Tensor, ks: list[int]) -> tuple[dict[str, Tensor], float]:
            fa, fb = z[s][idx], z[t][idx]
            ridge = cv_ridge(fa, fb, norm)
            out = {"rotation_full": M.apply(M.fit_rotation(fa, fb, None), norm, z=src_rep),
                   "ridge": M.apply(ridge, norm, z=src_rep),
                   "ridge_select1000": M.apply(M.select_ridge(fa, fb, z[s][sel], z[t][sel], norm)[0], norm, z=src_rep)}
            for k in ks:
                (ws, wt), (cs, ct), sp, m = white[k], (codes[s, k], codes[t, k]), spaces[t, k], min(shared, k)
                out[f"ridge_white_k{k}"] = sp.colour(M.apply(cv_ridge(ws[idx], wt[idx], plain), plain, z=ws[rep]))
                out[f"whitened_k{k}"] = sp.colour(ws[rep] @ procrustes(ws[idx], wt[idx]))
                out[f"whitened_shared_k{k}"] = sp.colour(ws[rep] @ shared_rotation(ws[idx], wt[idx], m))
                out[f"noise_key_k{k}"] = sp.colour(sp.decode(cs[rep] @ procrustes(cs[idx], ct[idx]), ode))
                out[f"noise_shared_k{k}"] = sp.colour(sp.decode(cs[rep] @ shared_rotation(cs[idx], ct[idx], m), ode))
            return out, ridge["weight"]

        full, weight = maps(fit, dims)
        ridge_weights[d] = {"all_fit": weight}
        for k in dims:
            (ws, wt), sp = white[k], spaces[t, k]
            frame = torch.linalg.qr(torch.randn(k, k, generator=torch.Generator().manual_seed(seed * 1000 + k)))[0]
            full[f"ceiling_k{k}"] = sp.colour(wt[rep])
            full[f"white_identity_k{k}"] = sp.colour(ws[rep])
            full[f"white_signs_k{k}"] = sp.colour(ws[rep] * torch.sign((ws[fit] * wt[fit]).sum(0)))
            full[f"white_random_k{k}"] = sp.colour(ws[rep] @ frame)
            full[f"noise_identity_k{k}"] = sp.colour(sp.decode(codes[s, k][rep], ode))
            corr.setdefault(d, {})[f"k{k}"] = torch.linalg.svdvals(wt[fit].double().T @ ws[fit].double() / len(fit)).tolist()
        reg, _ = M.select_whitened(z[s][fit], z[t][fit], z[s][sel], z[t][sel], norm)
        reg_choice[d] = f"dims{reg['dims']}_k{reg['k']}"
        full["reg_whitened"] = M.apply(reg, norm, z=src_rep)
        for k in M.KS:
            full[f"reg_rotation_k{k}"] = M.apply(M.fit_rotation(z[s][fit], z[t][fit], k), norm, z=src_rep)
        full["native"] = dst_rep
        full["mean"] = M.apply(M.mean(z[t][fit]), norm, z=src_rep)
        order = (["rotation_full", "ridge", "ridge_select1000", "reg_whitened"] + [f"reg_rotation_k{k}" for k in M.KS]
                 + [f"{r}_k{k}" for k in dims for r in PER_K] + ["native", "mean"])
        reads[d] = {name: read(full[name]) for name in order}
        residual[d] = {f"k{k}": {"whitened": rot_residual(*white[k], parts),
                                 "code": rot_residual(codes[s, k], codes[t, k], parts),
                                 "expected": math.sqrt(2 * (k - min(shared, k)) / k)} for k in dims}
        gen, curve[d] = torch.Generator().manual_seed(seed), {}
        for n in counts:
            per = [maps(torch.randperm(nfit, generator=gen)[:n], [curve_dim]) for _ in range(SUBSETS)]
            meds = {name: [read(o[name])["median_m"] for o, _ in per] for name in per[0][0]}
            curve[d][str(n)] = {name: {"mean": sum(v) / len(v), "min": min(v), "max": max(v)} for name, v in meds.items()}
            ridge_weights[d][str(n)] = [w for _, w in per]
        print(f"{d}: done", flush=True)
    notes = [f"ceiling_k cuts the true recipient latent to its k principal directions and rebuilds it. It bounds the "
             "latent error (rel_err) of a map through the k space, not the position read: the probe is nonlinear, "
             "so a mapped latent can read better. Every *_k row rebuilds its output from k directions only. rotation_full, "
             f"ridge, ridge_select1000, and reg_* map all {dim} dimensions.",
             f"whitened_shared_k and noise_shared_k rotate only the top m = min({shared}, k) canonical directions. "
             "The other directions map to 0.",
             "noise_identity_k, white_identity_k, white_signs_k, and white_random_k are controls of the PCA frame. "
             "The two PCA frames differ in sign and in the mix inside directions of equal variance, so a whitening "
             "without a fitted rotation also fails. white_signs_k fits only k signs from the pairs. white_random_k "
             "uses a random orthogonal matrix: the chance level.",
             "whitened_k is not the registered whitened map of lgt/src/lgt/align.py: it has no canonical gain and no "
             f"selection of dimensions. reg_whitened is the registered map; its choice on the select rows is {reg_choice}. "
             "reg_rotation_k is the registered rotation_k.",
             f"ridge chooses its weight by {FOLDS}-fold cross-validation inside the pairs. ridge_select1000 keeps the "
             f"registered choice on the {len(sel)} select rows, so it also sees those pairs. Every ridge weight is above "
             f"0, so the solve works with fewer pairs than the latent size {dim}.",
             f"The pair curve uses {SUBSETS} random subsets of the fit rows at each count (seed {seed}). At the count "
             f"{nfit} all subsets hold the same rows."]
    return {"split": parts, "flows": flows, "position_read": reads, "cross_cov_singular_values": corr,
            "rotation_residual": residual, "pair_efficiency": curve, "ridge_weight_chosen": ridge_weights,
            "registered_whitened_choice": reg_choice, "curve_dim": curve_dim, "shared": shared, "notes": notes}


def rot_residual(x: Tensor, y: Tensor, parts: dict) -> float:
    """|x R - y| / |y| on the report rows, with R fit on all fit rows. 0 means the two are one rotation apart."""
    r = procrustes(rows(x, parts["fit"]), rows(y, parts["fit"]))
    y_rep = rows(y, parts["report"])
    return float((rows(x, parts["report"]) @ r - y_rep).norm() / y_rep.norm().clamp(min=1e-12))


def table(res: dict, dims: list[int]) -> str:
    out = ["flow quality on the held-out unpaired rows (pair_*: codes of the paired rows).",
           "Only the fall from white_kurt to code_kurt and a code_mean near 0 show that a flow learned.",
           "An untrained field also gives round_trip and code_cov near 0.",
           f"{'flow':8}{'loss':>7}{'white_cov':>10}{'white_kurt':>11}{'code_mean':>10}{'code_cov':>9}"
           f"{'code_kurt':>10}{'round_trip':>11}{'pair_mean':>10}{'pair_cov':>9}"]
    for name, q in res["flows"].items():
        w, c, p = q["whitened_heldout"], q["code_heldout"], q["code_paired"]
        out.append(f"{name:8}{q['train_loss']:7.3f}{w['cov_err']:10.3f}{w['kurtosis']:11.3f}{c['mean_norm']:10.3f}"
                   f"{c['cov_err']:9.3f}{c['kurtosis']:10.3f}{q['round_trip']:11.1e}{p['mean_norm']:10.3f}"
                   f"{p['cov_err']:9.3f}")
    for d, rd in res["position_read"].items():
        out += ["", f"{d}: position read on the report rows, all fit rows paired"]
        out += ["singular values of the whitened cross covariance on the fit rows (about the canonical correlations;",
                "a value above 1 shows more variance on the fit rows than on the unpaired rows of the whitening):"]
        out += [f"  {k}: " + " ".join(f"{c:.2f}" for c in v) for k, v in res["cross_cov_singular_values"][d].items()]
        out.append(f"{'method':20}{'median_m':>10}{'p90_m':>10}{'rel_err':>10}")
        out += [f"{name:20}{v['median_m']:10.4f}{v['p90_m']:10.4f}{v['rel_err']:10.3f}" for name, v in rd.items()]
        out += [f"ridge weight (cross-validation inside the pairs): {res['ridge_weight_chosen'][d]['all_fit']:g}",
                "rotation residual |xR-y|/|y| on all k directions (whitened / code / expected sqrt(2 (k - m) / k)):",
                "  " + ", ".join(f"{k} {v['whitened']:.3f} / {v['code']:.3f} / {v['expected']:.3f}"
                                 for k, v in res["rotation_residual"][d].items()),
                f"  It measures the content that one robot has alone (m = min({res['shared']}, k) directions shared)."]
    for d, cv in res["pair_efficiency"].items():
        ns, w = list(cv), res["ridge_weight_chosen"][d]
        out += ["", f"{d}: median position error (m) against the number of paired fit rows, k = {res['curve_dim']}: "
                f"mean of {SUBSETS} random subsets, then the min-max range",
                f"{'method':20}" + "".join(f"{n:>12}" for n in ns)]
        for name in cv[ns[0]]:
            out.append(f"{name:20}" + "".join(f"{cv[n][name]['mean']:12.4f}" for n in ns))
            out.append(f"{'  min-max':20}" + "".join(f"{cv[n][name]['min']:6.3f}-{cv[n][name]['max']:.3f}" for n in ns))
        out.append(f"{'ridge weight':20}" + "".join(f"{f'{min(w[n]):g}-{max(w[n]):g}':>12}" for n in ns))
    notes = [textwrap.fill(n, 138, initial_indent="note: ", subsequent_indent="  ") for n in res["notes"]]
    return "\n".join(out + [""] + notes) + "\n"


def synthetic(seed: int, n: int = 6000) -> dict:
    """Two robots from one hidden 2-D position: own anisotropic linear map, mild nonlinearity, noise, LayerNorm."""
    gen = torch.Generator().manual_seed(seed + 12345)

    def robot(scales: tuple[float, float]) -> callable:
        w = torch.diag(torch.tensor(scales)) @ torch.randn(2, 32, generator=gen) / math.sqrt(2)
        offset = 2 * torch.randn(32, generator=gen)    # without it the LayerNorm removes the radius of p

        def latent(p: Tensor) -> Tensor:
            h = offset + (p / 0.25) @ w
            h = h + 0.1 * torch.tanh(h) + 0.03 * h ** 2 + 0.05 * torch.randn(h.shape, generator=gen)
            return F.layer_norm(h, (32,))
        return latent

    a, b = robot((3.0, 1.0)), robot((1.0, 2.5))
    pos = lambda: (torch.rand(n, 2, generator=gen) * 2 - 1) * 0.25
    p, pa, pb = pos(), pos(), pos()
    fit, sel = n * 4 // 6, n // 6
    split = {"fit": [0, fit], "select": [fit, fit + sel], "report": [fit + sel, n]}
    return {"z_a": a(p), "z_b": b(p), "box": torch.cat((p, torch.zeros(n, 1)), 1), "rev_z_a": a(pa),
            "rev_z_b": b(pb), "record": {"split": split}}


def self_test_checks(res: dict, dims: list[int]) -> list[str]:
    """The verdict uses k = TRUE_DIM only. A larger k holds directions with no shared content, so the
    rotation of the method fits noise there by design. Those lines are information. The reference is
    ridge_white_k, the least-squares map between the same two k spaces: ceiling_k omits the loss of
    the donor space, and ridge maps all 32 dimensions."""
    lines = [f"self-test: PASS or FAIL at k = {TRUE_DIM} only; need noise_key < 0.5 x noise_identity "
             "and <= 1.5 x ridge_white_k. 'info' does not count."]
    for d, rd in res["position_read"].items():
        for k in dims:
            key, ident, rw, ceil = (rd[f"{r}_k{k}"]["median_m"]
                                    for r in ("noise_key", "noise_identity", "ridge_white", "ceiling"))
            ok = key < 0.5 * ident and key <= 1.5 * rw
            verdict = ("PASS" if ok else "FAIL") if k == TRUE_DIM else "info"
            lines.append(f"{verdict} {d} k{k}: noise_key {key:.4f} m, noise_identity {ident:.4f} m, "
                         f"ridge_white {rw:.4f} m, ceiling {ceil:.4f} m, ridge {rd['ridge']['median_m']:.4f} m")
    return lines


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--pairs", help="runs/pairs/<A>__<B>.pt")
    p.add_argument("--dims", type=int, nargs="+", default=[4, 6, 8])
    p.add_argument("--pairs-counts", type=int, nargs="+", default=[8, 16, 32, 64, 256, 1000, 4000])
    p.add_argument("--flow-steps", type=int, default=20000)
    p.add_argument("--ode-steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default="explore/out/noise_key")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--shared", type=int, default=3, help="canonical directions of the *_shared_k rows")
    p.add_argument("--curve-dim", type=int, default=6, help="the k of the pair curve; must be in --dims")
    p.add_argument("--smoke", action="store_true", help=f"{SMOKE_FLOW_STEPS} flow steps, the first k only")
    p.add_argument("--self-test", action="store_true",
                   help=f"synthetic robots; checks noise_key against its controls at k = {TRUE_DIM}, which it adds to --dims")
    args = p.parse_args(argv)
    if bool(args.pairs) == args.self_test:
        p.error("give --pairs or --self-test, not both and not neither.")
    if args.flow_steps < 1 or args.ode_steps < 1 or args.threads < 1:
        p.error("--flow-steps, --ode-steps, and --threads must be at least 1.")
    torch.set_num_threads(args.threads)
    dims = [TRUE_DIM] + [k for k in args.dims if k != TRUE_DIM] if args.self_test else args.dims
    dims = dims[:1] if args.smoke else dims
    curve_dim = dims[0] if args.smoke else args.curve_dim
    flow_steps = SMOKE_FLOW_STEPS if args.smoke else args.flow_steps
    probe_steps = SMOKE_PROBE_STEPS if args.smoke else PROBE_STEPS
    start = time.time()
    if args.self_test:
        stem, source, data = "self_test", "synthetic", synthetic(args.seed)
    else:
        path = Path(args.pairs)
        if not path.is_file():
            p.error(f"{path} does not exist. Run scripts/pairs.py for this pair first.")
        stem, source = path.stem, str(path.resolve())
        data = check_input(torch.load(path, map_location="cpu", weights_only=False), str(path))
    stem += "_smoke" if args.smoke else ""
    res = run(data, dims, args.pairs_counts, flow_steps, args.ode_steps, probe_steps, args.seed, args.shared, curve_dim)
    text = table(res, dims)
    checks = self_test_checks(res, dims) if args.self_test else []
    text += "".join(f"{c}\n" for c in checks)
    seconds = time.time() - start
    text += f"wall time {seconds:.0f} s, flow steps {flow_steps}, ode steps {args.ode_steps}, threads {args.threads}\n"
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rec = data["record"]
    record = {"args": vars(args), "pairs": source, "flow_steps": flow_steps, "probe_steps": probe_steps,
              "dims": dims, "wall_seconds": seconds, "pair_names": {k: rec[k] for k in ("a", "b") if k in rec},
              "method": {"batch": BATCH, "lr": LR, "hidden": [HIDDEN] * 3, "time_freqs": FREQS, "ode": "rk4",
                         "curve_subsets": SUBSETS, "ridge_cv_folds": FOLDS,
                         "flow_rows": f"unpaired rows [0, {res['split']['report'][0]}); the rest are held out"}}
    (out / f"{stem}.json").write_text(json.dumps({"record": record, **res, "self_test": checks}, indent=1,
                                                 default=str))
    (out / f"{stem}.txt").write_text(text)
    print(text + f"wrote {out / stem}.json and .txt", flush=True)
    return 1 if any(c.startswith("FAIL") for c in checks) else 0


if __name__ == "__main__":
    sys.exit(main())
