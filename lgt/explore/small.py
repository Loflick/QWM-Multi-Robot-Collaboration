"""A world latent with few free directions, for the test of NEXT.md section 4.8: the Gaussian
anchor on a latent that has no room for content that only one robot holds.

SmallNets is Nets with one change. The encoder E_w and the world model f_w end in `rank` outputs,
and a fixed matrix places these outputs in a subspace of the 32 dimensions of z_w. So z_w keeps
its size and its LayerNorm, and every later script (own_task, pairs, align, swap) runs unchanged.
The content of z_w has `rank` free directions and not 31.

The subspace is the same fixed one for every run: rows of a cosine basis, each orthogonal to the
all-ones vector. It holds no information about a robot. A map between two robots still has to
find how each robot arranges its content inside the subspace.

SmallLearner is the anchor learner of explore/anchor.py. Its anchor term reads the `rank`
coordinates of z_w, so "isotropic" means isotropic inside the subspace.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

import anchor as A
from lgt.learner import Learner
from lgt.nets import CHANNELS, Z_B, Z_W, Nets, mlp

MIN_RANK, MAX_RANK = 2, Z_W - 1


def cosine_rows(count: int, size: int) -> Tensor:
    """`count` orthonormal rows of length `size`, each orthogonal to the all-ones vector.

    Row k (k = 1 .. count) is sqrt(2 / size) * cos(pi * k * (j + 0.5) / size) for j = 0 .. size - 1.
    """
    if not 1 <= count <= size - 1:
        raise ValueError(f"count must be in [1, {size - 1}], got {count}.")
    j = torch.arange(size, dtype=torch.float64) + 0.5
    k = torch.arange(1, count + 1, dtype=torch.float64)
    return (math.sqrt(2.0 / size) * torch.cos(math.pi * k[:, None] * j[None, :] / size)).float()


class Place(nn.Module):
    """x [..., rank] -> gain * x @ basis [..., 32]. The basis is a buffer: a checkpoint holds it, and it does not train.

    gain = sqrt(32 / rank) gives the 32 entries the mean square of the `rank` outputs. Without it the
    entries are smaller than in Nets by this factor, and the epsilon of the LayerNorm then shortens
    z_w at the first weights (squared norm down to 31.0, against 31.9 in Nets).
    """

    def __init__(self, basis: Tensor) -> None:
        super().__init__()
        self.register_buffer("basis", basis)
        self.gain = math.sqrt(basis.shape[1] / basis.shape[0])

    def forward(self, x: Tensor) -> Tensor:
        return self.gain * (x @ self.basis)


class SmallNets(Nets):
    rank: int | None = None                   # the launcher sets it before the first construction

    def __init__(self, g: int) -> None:
        if self.rank is None or not MIN_RANK <= self.rank <= MAX_RANK:
            raise RuntimeError(f"SmallNets.rank must be in [{MIN_RANK}, {MAX_RANK}] before the first construction, "
                               f"got {self.rank}. Start the script through explore/run_small.py.")
        super().__init__(g)
        basis = cosine_rows(self.rank, Z_W)
        # The two parts that write z_w. The base methods e_w and f_w call them and then norm_w, unchanged.
        self.enc_w = nn.Sequential(mlp((g * g * (CHANNELS + 2), 256, 256, self.rank)), Place(basis))
        self.world = nn.Sequential(mlp((Z_W + 2 * Z_B, 256, 256, self.rank)), Place(basis.clone()))

    def coords(self, z_w: Tensor) -> Tensor:
        """z_w [..., 32] -> its coordinates in the subspace [..., rank]."""
        return z_w @ self.enc_w[1].basis.T


@dataclass
class SmallConfig(A.AnchorConfig):
    latent_rank: int = 0                      # for the run record; SmallLearner checks it against the networks


class SmallLearner(A.AnchorLearner):
    def __init__(self, nets: Nets, cfg: SmallConfig, seed: int = 0) -> None:
        if not isinstance(nets, SmallNets):
            raise TypeError(f"SmallLearner needs SmallNets, got {type(nets).__name__}.")
        if not isinstance(cfg, SmallConfig) or cfg.latent_rank != nets.rank:
            raise ValueError(f"the config must be a SmallConfig with latent_rank {nets.rank}, got {cfg!r}.")
        super().__init__(nets, cfg, seed)
        # sigreg reads a latent with mean 0 over its entries and counts one free direction less than
        # its size. `lift` writes the rank coordinates as such a latent of size rank + 1.
        self.lift = cosine_rows(nets.rank, nets.rank + 1).to(next(nets.parameters()).device)

    def losses(self, batch: dict[str, Tensor], offline: Tensor) -> dict[str, Tensor]:
        # Not AnchorLearner.losses: its term counts 31 free directions, and this latent has `rank`.
        out = Learner.losses(self, batch, offline)
        z = torch.cat((self.nets.e_w(batch["feat"]), self.nets.e_w(batch["goal"])))
        out["anchor"] = A.sigreg(self.nets.coords(z) @ self.lift, self.gen_anchor, self.cfg.anchor_directions)
        return out
