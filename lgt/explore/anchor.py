"""Experiment A of NEXT.md section 4.3: the learner of the gate with one more loss term, an
isotropic Gaussian regularizer ("anchor") on the world latent z_w.

The base learner (lgt/learner.py) does not change. AnchorLearner adds the term in `losses` and
in the total of `update`. With anchor_weight 0 it gives the same weights as the base learner.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from lgt.learner import Learner, LearnerConfig
from lgt.nets import Nets

T_GRID = torch.linspace(-5.0, 5.0, 17)       # integration points of the Epps-Pulley statistic
ANCHOR_SEED_OFFSET = 50_000                   # the direction stream differs from the actor stream of the same seed


def sigreg(z: Tensor, gen: torch.Generator, directions: int = 64) -> Tensor:
    """Sketched isotropic Gaussian regularizer of LeJEPA, for the shape of latents with a LayerNorm.

    z [N, D] has mean 0 over its D entries, so it lies in the subspace orthogonal to the
    all-ones vector. The batch is first centered and scaled:
        c_n = z_n - mean_n(z),    u_n = c_n / sqrt(mean_n |c_n|^2 / (D - 1))
    so an isotropic batch has unit variance in every direction of the subspace. Then, for each of
    M random unit directions a in that subspace:
        x_n  = <a, u_n>
        EP_a = N * integral of |phi_N(t) - exp(-t^2 / 2)|^2 * exp(-t^2 / 2) dt
    with phi_N(t) = mean_n exp(i t x_n), and the integral by the trapezoid rule on T_GRID.
    Return the mean of EP_a over the M directions. An isotropic batch of 512 rows gives about 0.63.

    Why centered and scaled: the latents of the gate hold a large constant part (the mean latent
    has about 83 percent of the squared norm). A term without the centering would first remove
    that mean and would be about 400 at the start, 1,000 times the other loss terms. The centered
    and scaled term leaves the mean and the size free and fixes only the shape. What stays free
    between two robots is then a rotation, one scale, and a shift: the registered map.
    """
    if z.dim() != 2 or z.shape[0] < 2 or z.shape[1] < 2:
        raise ValueError(f"z must have the shape [N, D] with N >= 2 and D >= 2, got {tuple(z.shape)}.")
    if directions < 1:
        raise ValueError(f"directions must be at least 1, got {directions}.")
    n, d = z.shape
    a = torch.randn(d, directions, generator=gen, device=gen.device).to(z.device, z.dtype)
    a = a - a.mean(0, keepdim=True)                                   # orthogonal to the all-ones vector
    a = a / a.norm(dim=0, keepdim=True)
    c = z - z.mean(0, keepdim=True)
    u = c / (c.pow(2).sum(1).mean() / (d - 1) + 1e-12).sqrt()         # the small term keeps a constant batch finite
    x = u @ a                                                         # [N, M]
    t = T_GRID.to(z.device, z.dtype)
    tx = x.unsqueeze(-1) * t                                          # [N, M, T]
    err = (tx.cos().mean(0) - torch.exp(-t ** 2 / 2)) ** 2 + tx.sin().mean(0) ** 2   # [M, T]
    return n * torch.trapezoid(err * torch.exp(-t ** 2 / 2), t, dim=-1).mean()


@dataclass
class AnchorConfig(LearnerConfig):
    anchor_weight: float = 0.0
    anchor_directions: int = 64


class AnchorLearner(Learner):
    def __init__(self, nets: Nets, cfg: AnchorConfig, seed: int = 0) -> None:
        if not isinstance(cfg, AnchorConfig):
            raise TypeError(f"AnchorLearner needs an AnchorConfig, got {type(cfg).__name__}.")
        if not (math.isfinite(cfg.anchor_weight) and cfg.anchor_weight >= 0):
            raise ValueError(f"anchor_weight must be finite and at least 0, got {cfg.anchor_weight}.")
        super().__init__(nets, cfg, seed)
        dev = next(nets.parameters()).device
        # A generator of its own, so the random streams of the base learner stay those of the gate.
        self.gen_anchor = torch.Generator(device=dev).manual_seed(int(seed) + ANCHOR_SEED_OFFSET)

    def losses(self, batch: dict[str, Tensor], offline: Tensor) -> dict[str, Tensor]:
        out = super().losses(batch, offline)
        # The base method does not return its latents, so E_w runs again here, with a gradient.
        z = torch.cat((self.nets.e_w(batch["feat"]), self.nets.e_w(batch["goal"])))
        out["anchor"] = sigreg(z, self.gen_anchor, self.cfg.anchor_directions)
        return out

    def update(self, off: dict[str, Tensor], on: dict[str, Tensor]) -> dict[str, Tensor]:
        # A copy of Learner.update (lgt/learner.py lines 108-121). The only change is the anchor term in the total.
        batch = {k: torch.cat((off[k], on[k])) for k in off}
        offline = torch.zeros(batch["ret"].shape[0], dtype=torch.bool, device=batch["ret"].device)
        offline[: off["ret"].shape[0]] = True
        out = self.losses(batch, offline)
        total = out["q"] + out["wm_b"] + out["wm_w"] + self.cfg.clone_weight * out["clone"] + out["pi"]
        total = total + self.cfg.anchor_weight * out["anchor"]
        self.opt.zero_grad(set_to_none=True)
        self.opt_alpha.zero_grad(set_to_none=True)
        (total + out["alpha"]).backward()
        self.opt.step()
        self.opt_alpha.step()
        with torch.no_grad():
            for p, q in zip(self.nets.parameters(), self.target.parameters()):
                q.lerp_(p, self.cfg.tau)
        return {k: v.detach() for k, v in out.items()}
