"""Probes and measures on detached features. No function here gives a gradient to an encoder.

fit_ridge and fit_mlp return a function that maps new inputs to predictions. Both standardize
the input with the statistics of the fit set.
"""
from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor


def _standardize(x: Tensor) -> tuple[Tensor, Tensor]:
    return x.mean(0), x.std(0).clamp(min=1e-6)


def fit_ridge(x: Tensor, y: Tensor, lam: float = 10.0) -> Callable[[Tensor], Tensor]:
    x, y = x.detach().float(), y.detach().float()
    mu, sd = _standardize(x)
    xs, ym = (x - mu) / sd, y.mean(0)
    w = torch.linalg.solve(xs.T @ xs + lam * torch.eye(xs.shape[1], device=x.device), xs.T @ (y - ym))
    return lambda q: ((q.detach().float() - mu) / sd) @ w + ym


def fit_mlp(x: Tensor, y: Tensor, steps: int = 3000, seed: int = 0) -> Callable[[Tensor], Tensor]:
    """Two layers of 256, Adam, rate 1e-3, batch 256. The weights start from a local generator."""
    x, y = x.detach().float(), y.detach().float()
    dev = x.device
    mu, sd = _standardize(x)
    xs = (x - mu) / sd
    gen = torch.Generator().manual_seed(seed)
    sizes = (x.shape[1], 256, 256, y.shape[1])
    layers = []
    for i, o in zip(sizes[:-1], sizes[1:]):
        lin = torch.nn.utils.skip_init(torch.nn.Linear, i, o)   # the default init would use the global stream
        with torch.no_grad():                              # init from the local generator, not the global stream
            bound = 1.0 / i ** 0.5
            lin.weight.copy_((torch.rand(o, i, generator=gen) * 2 - 1) * bound)
            lin.bias.copy_((torch.rand(o, generator=gen) * 2 - 1) * bound)
        layers += [lin, torch.nn.ReLU()]
    net = torch.nn.Sequential(*layers[:-1]).to(dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    for _ in range(steps):
        idx = torch.randint(0, xs.shape[0], (256,), generator=gen).to(dev)
        loss = torch.nn.functional.mse_loss(net(xs[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.requires_grad_(False)

    def predict(q: Tensor) -> Tensor:
        with torch.no_grad():
            return net((q.detach().float() - mu) / sd)

    return predict


def r_squared(pred: Tensor, y: Tensor) -> float:
    res = ((pred - y) ** 2).sum()
    tot = ((y - y.mean(0)) ** 2).sum().clamp(min=1e-12)
    return float(1.0 - res / tot)


def participation_ratio(z: Tensor) -> float:
    """(sum of covariance eigenvalues) squared over the sum of their squares. 1 = one direction."""
    z = z.detach().float()
    lam = torch.linalg.eigvalsh(torch.cov(z.T)).clamp(min=0.0)
    return float(lam.sum() ** 2 / (lam ** 2).sum().clamp(min=1e-20))


def _whitener(x: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    mu = x.mean(0)
    cov = torch.cov((x - mu).T)
    lam, vec = torch.linalg.eigh(cov)
    keep = lam > eps * lam.max()                           # drop directions that the LayerNorm removes
    return mu, vec[:, keep] / lam[keep].sqrt()


def canonical_correlations(a_fit: Tensor, b_fit: Tensor, a_rep: Tensor, b_rep: Tensor, eps: float = 1e-8) -> Tensor:
    """Fit canonical directions on the fit set. Return their correlations on the report set."""
    a_fit, b_fit, a_rep, b_rep = (t.detach().double() for t in (a_fit, b_fit, a_rep, b_rep))
    mu_a, wa = _whitener(a_fit, eps)
    mu_b, wb = _whitener(b_fit, eps)
    u, _, vt = torch.linalg.svd(((a_fit - mu_a) @ wa).T @ ((b_fit - mu_b) @ wb) / (a_fit.shape[0] - 1))
    k = min(wa.shape[1], wb.shape[1])
    pa = (a_rep - mu_a) @ wa @ u[:, :k]
    pb = (b_rep - mu_b) @ wb @ vt.T[:, :k]
    pa, pb = pa - pa.mean(0), pb - pb.mean(0)
    return ((pa * pb).sum(0) / (pa.norm(dim=0) * pb.norm(dim=0)).clamp(min=1e-12)).float()
