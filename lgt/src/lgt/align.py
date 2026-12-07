"""Maps between the z_w spaces of two robots, and their controls. PLAN.md section 5.7.

Rows are scenes: a batch of latents is [N, 32]. A map is a plain dict of CPU tensors, so a map
file loads without code. Two kinds exist:

- "affine": out = mu_out + (z - mu_in) @ w. rotation, rotation_k, ridge, identity, random,
  shuffled, and mean are of this kind.
- "oracle": an MLP from the true goal pose (x, y, cos angle, sin angle) to the z_w of B.

apply() is the one path for every map and control. It ends in the LayerNorm of the recipient
(PLAN.md section 5.4, the normalization rule). Every random draw takes a torch.Generator.

The last part holds the run checks that pairs.py, align.py, and swap.py share: the pair rules of
PLAN.md sections 5.3 and 7.2, and a hash of best.pt that shows that a run did not change.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable

import torch
from torch import Tensor

from lgt.record import same_lock

KS = (2, 3, 4, 6, 8, 16, 31)
FULL_RANK = 31            # `rotation`: the LayerNorm removes one of the 32 dimensions
FIXED_K = 4               # the fixed rank of the H2 rule, PLAN.md section 10.3
RIDGE_WEIGHTS = (0.01, 0.1, 1.0, 10.0, 100.0)
ORACLE_STEPS = 3000


def _check_pairs(z_a: Tensor, z_b: Tensor) -> None:
    if z_a.dim() != 2 or z_a.shape != z_b.shape:
        raise ValueError(f"paired latents must be two [N, D] tensors of one shape, got {tuple(z_a.shape)} "
                         f"and {tuple(z_b.shape)}.")
    if z_a.shape[0] < 2:
        raise ValueError(f"a fit needs at least 2 pairs, got {z_a.shape[0]}.")


def affine(mu_in: Tensor, mu_out: Tensor, w: Tensor, **info: float) -> dict:
    return {"kind": "affine", "mu_in": mu_in.float().cpu(), "mu_out": mu_out.float().cpu(),
            "w": w.float().cpu(), **info}


def spectrum(z_a: Tensor, z_b: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, float]:
    """Means, the SVD of Z_B @ Z_A.T of PLAN.md (scenes in rows here), and the scale s."""
    _check_pairs(z_a, z_b)
    a, b = z_a.detach().double(), z_b.detach().double()
    mu_a, mu_b = a.mean(0), b.mean(0)
    a, b = a - mu_a, b - mu_b
    u, sv, vt = torch.linalg.svd(b.T @ a)
    return mu_a, mu_b, u, sv, vt, float(b.norm() / a.norm().clamp(min=1e-12))


def fit_rotation(z_a: Tensor, z_b: Tensor, k: int | None = None) -> dict:
    """g_hat = mu_B + s * R_k @ (g_A - mu_A). k = None keeps every singular direction."""
    mu_a, mu_b, u, sv, vt, s = spectrum(z_a, z_b)
    k = sv.numel() if k is None else int(k)
    if not 1 <= k <= sv.numel():
        raise ValueError(f"k must be in [1, {sv.numel()}], got {k}.")
    r = u[:, :k] @ vt[:k]
    return affine(mu_a, mu_b, s * r.T, scale=s, k=k)


def fit_ridge(z_a: Tensor, z_b: Tensor, weight: float) -> dict:
    """Ridge regression on centered latents: W = (A'A + weight I)^-1 A'B."""
    _check_pairs(z_a, z_b)
    a, b = z_a.detach().double(), z_b.detach().double()
    mu_a, mu_b = a.mean(0), b.mean(0)
    a, b = a - mu_a, b - mu_b
    w = torch.linalg.solve(a.T @ a + weight * torch.eye(a.shape[1], dtype=a.dtype, device=a.device), a.T @ b)
    return affine(mu_a, mu_b, w, weight=float(weight))


def select_ridge(fit_a: Tensor, fit_b: Tensor, sel_a: Tensor, sel_b: Tensor,
                 norm: Callable[[Tensor], Tensor]) -> tuple[dict, dict[float, float]]:
    """The ridge map whose normalized output has the smallest squared error on the selection scenes."""
    errors, maps = {}, {}
    for weight in RIDGE_WEIGHTS:
        maps[weight] = fit_ridge(fit_a, fit_b, weight)
        errors[weight] = float(((apply(maps[weight], norm, z=sel_a) - sel_b.float()) ** 2).mean())
    best = min(RIDGE_WEIGHTS, key=lambda w: errors[w])
    return maps[best], errors


WHITEN_DIMS = (8, 16, 31)


def fit_whitened(z_a: Tensor, z_b: Tensor, dims: int, k: int) -> dict:
    """A rotation between whitened latents. Reported next to `rotation_k`; it is not the primary map.

    Each robot's latent is whitened with its own covariance, on its first `dims` principal
    directions. The rotation between the two whitened spaces comes from the same SVD as in
    fit_rotation. Its first k directions are kept, each with its canonical correlation as the
    gain, which is the least-squares gain. The result is coloured with the covariance of B.
    """
    _check_pairs(z_a, z_b)
    a, b = z_a.detach().double(), z_b.detach().double()
    if not 1 <= k <= dims <= a.shape[1] - 1:
        raise ValueError(f"need 1 <= k <= dims <= {a.shape[1] - 1}, got k={k} and dims={dims}.")

    def parts(z: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        mu = z.mean(0)
        lam, vec = torch.linalg.eigh(torch.cov((z - mu).T))
        lam, vec = lam.flip(0)[:dims].clamp(min=1e-12), vec.flip(1)[:, :dims]
        return mu, vec / lam.sqrt(), vec * lam.sqrt()        # mean, whitening [D, dims], colouring [D, dims]

    mu_a, white_a, _ = parts(a)
    mu_b, white_b, colour_b = parts(b)
    u, corr, vt = torch.linalg.svd(((b - mu_b) @ white_b).T @ ((a - mu_a) @ white_a) / (a.shape[0] - 1))
    w = white_a @ vt[:k].T @ torch.diag(corr[:k]) @ u[:, :k].T @ colour_b.T
    return affine(mu_a, mu_b, w, dims=dims, k=k, first_correlation=float(corr[0]),
                  second_correlation=float(corr[1]) if corr.numel() > 1 else 0.0)


def select_whitened(fit_a: Tensor, fit_b: Tensor, sel_a: Tensor, sel_b: Tensor,
                    norm: Callable[[Tensor], Tensor]) -> tuple[dict, dict[str, float]]:
    """The whitened map whose normalized output has the smallest squared error on the selection
    scenes, over WHITEN_DIMS and the ranks of KS. It uses no label, as select_ridge."""
    errors, maps = {}, {}
    for dims in WHITEN_DIMS:
        for k in (k for k in KS if k <= dims):
            key = f"dims{dims}_k{k}"
            maps[key] = fit_whitened(fit_a, fit_b, dims, k)
            errors[key] = float(((apply(maps[key], norm, z=sel_a) - sel_b.float()) ** 2).mean())
    best = min(errors, key=errors.get)
    return maps[best], errors


def identity(dim: int) -> dict:
    return affine(torch.zeros(dim), torch.zeros(dim), torch.eye(dim))


def mean(z_b: Tensor) -> dict:
    """Always mu_B: no goal information."""
    dim = z_b.shape[1]
    return affine(torch.zeros(dim), z_b.detach().double().mean(0), torch.zeros(dim, dim))


def zero_mean_basis(dim: int) -> Tensor:
    """[dim, dim - 1] orthonormal columns orthogonal to the all-ones vector."""
    q, _ = torch.linalg.qr(torch.cat((torch.ones(dim, 1), torch.eye(dim)[:, :dim - 1]), 1).double())
    return q[:, 1:]


def random(z_a: Tensor, z_b: Tensor, gen: torch.Generator) -> dict:
    """A Haar-random rotation inside the zero-mean subspace, with the means and the scale of the fit."""
    mu_a, mu_b, _, _, _, s = spectrum(z_a, z_b)
    dim = z_a.shape[1]
    q, r = torch.linalg.qr(torch.randn(dim - 1, dim - 1, generator=gen, dtype=torch.float64))
    q = q * torch.sign(torch.diagonal(r))
    basis = zero_mean_basis(dim).to(q.device)
    return affine(mu_a, mu_b, s * (basis @ q @ basis.T).T, scale=s)


def shuffled(z_a: Tensor, z_b: Tensor, k: int, perm: Tensor) -> dict:
    """rotation_k fit on pairs in random order. `perm` comes from torch.randperm with a generator."""
    return fit_rotation(z_a[perm.to(z_a.device)], z_b, k)


def pose_code(pose: Tensor) -> Tensor:
    """Goal pose [N, 3] -> [N, 4]: x, y, cos, sin. The box has a stripe on its +x face, so the
    angle has a full turn of period and cos, sin keep it continuous."""
    return torch.stack((pose[:, 0], pose[:, 1], torch.cos(pose[:, 2]), torch.sin(pose[:, 2])), -1).float()


def _forward(layers: list[tuple[Tensor, Tensor]], x: Tensor) -> Tensor:
    for j, (w, b) in enumerate(layers):
        x = x @ w.T + b
        if j < len(layers) - 1:
            x = torch.relu(x)
    return x


def oracle(pose: Tensor, z_b: Tensor, gen: torch.Generator, steps: int = ORACLE_STEPS) -> dict:
    """MLP 256-256 from the true goal pose to z_w of B. Adam, rate 1e-3, batch 256, as the probes."""
    x, y = pose_code(pose), z_b.detach().float()
    mu, sd = x.mean(0), x.std(0).clamp(min=1e-6)
    x = (x - mu) / sd
    layers = []
    for i, o in zip((4, 256, 256), (256, 256, y.shape[1])):
        bound = i ** -0.5
        w = ((torch.rand(o, i, generator=gen) * 2 - 1) * bound).to(x.device).requires_grad_()
        b = ((torch.rand(o, generator=gen) * 2 - 1) * bound).to(x.device).requires_grad_()
        layers.append((w, b))
    opt = torch.optim.Adam([p for layer in layers for p in layer], 1e-3, weight_decay=1e-4)
    with torch.enable_grad():
        for _ in range(steps):
            idx = torch.randint(0, x.shape[0], (256,), generator=gen).to(x.device)
            loss = torch.nn.functional.mse_loss(_forward(layers, x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return {"kind": "oracle", "mu": mu.cpu(), "sd": sd.cpu(),
            "layers": [(w.detach().cpu(), b.detach().cpu()) for w, b in layers]}


def apply(m: dict, norm: Callable[[Tensor], Tensor], z: Tensor | None = None, pose: Tensor | None = None) -> Tensor:
    """The one path of every map and control: the map, then the LayerNorm `norm` of the recipient.

    An affine map reads the donor latent `z` [N, 32]. The oracle reads the true goal pose [N, 3].
    """
    if m["kind"] == "affine":
        if z is None:
            raise ValueError("an affine map needs the donor latent z.")
        dev = z.device
        out = m["mu_out"].to(dev) + (z.float() - m["mu_in"].to(dev)) @ m["w"].to(dev)
    elif m["kind"] == "oracle":
        if pose is None:
            raise ValueError("the oracle map needs the true goal pose.")
        dev = pose.device
        layers = [(w.to(dev), b.to(dev)) for w, b in m["layers"]]
        out = _forward(layers, (pose_code(pose) - m["mu"].to(dev)) / m["sd"].to(dev))
    else:
        raise ValueError(f"map kind must be 'affine' or 'oracle', got {m['kind']!r}.")
    return norm(out)


def run_path(arg: str, root: Path) -> Path:
    """A run given as a path, or as a directory name below `root`."""
    path = Path(arg)
    if not (path / "best.pt").exists() and (root / arg / "best.pt").exists():
        path = root / arg
    if not (path / "best.pt").exists():
        raise FileNotFoundError(f"run {arg} has no best.pt (looked in {path} and {root / arg}). "
                                "Give the run directory, or train the run first.")
    return path.resolve()


def checkpoint_sha(run: Path) -> str:
    """The SHA-256 of best.pt. A later step uses it to see that the networks did not change."""
    return hashlib.sha256((run / "best.pt").read_bytes()).hexdigest()


def check_checkpoint(run: Path, expected: str, made_by: str) -> None:
    got = checkpoint_sha(run)
    if got != expected:
        raise RuntimeError(f"{run / 'best.pt'} has SHA-256 {got[:16]}, but {made_by} used {expected[:16]}. "
                           "The run changed after that file was made. Run pairs.py and align.py again.")


def check_pair(rec_a: dict, rec_b: dict, name_a: str, name_b: str) -> None:
    """Stop when two run records cannot form a pair. PLAN.md sections 5.3, 7.2, and step 4."""
    same_lock(rec_a, rec_b, f"runs {name_a} and {name_b}")
    if rec_a["arm"] != rec_b["arm"]:
        raise RuntimeError(f"run {name_a} has arm {rec_a['arm']!r} and run {name_b} has arm {rec_b['arm']!r}. "
                           "A pair holds two runs of one arm (PLAN.md step 4). Give two runs of the same arm.")
    if rec_a["form"] != rec_b["form"] and rec_a["backbone"] == rec_b["backbone"]:
        raise RuntimeError(f"runs {name_a} ({rec_a['form']}) and {name_b} ({rec_b['form']}) both use backbone "
                           f"{rec_a['backbone']!r}. Two forms must not share a backbone (PLAN.md section 5.3). "
                           "Train one form with a different backbone.")
    if rec_a["form"] == rec_b["form"] and rec_a["seed"] == rec_b["seed"]:
        raise RuntimeError(f"runs {name_a} and {name_b} have the same form {rec_a['form']!r} and seed "
                           f"{rec_a['seed']}. A same-form pair needs two different seeds.")
