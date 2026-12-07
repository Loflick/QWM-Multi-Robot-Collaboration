"""Search over imagined futures at decision time. PLAN.md section 5.6. Depth 2, beam 4.

score(state, action) = critic mean minus `lcb` standard deviations over the heads.
Root: 8 samples of the actor plus its mean. Each candidate gets its score at the root. Roll one
step with f_b and f_w and add `beta` times the score at the actor mean of the new state. Keep the
best 4. Expand each with 9 candidates, roll, and add `beta` squared times the score at the actor
mean. Act with the root action of the best leaf.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from lgt.nets import Nets


@dataclass
class SearchConfig:
    samples: int = 8
    beam: int = 4
    beta: float = 0.5
    lcb: float = 2.0


def candidates(nets: Nets, z_w: Tensor, z_b: Tensor, g: Tensor, gen: torch.Generator, samples: int) -> Tensor:
    """[..., samples + 1, 3]: actor samples, then the actor mean."""
    a, _ = nets.act_sample(z_w, z_b, g, gen, count=samples)
    return torch.cat((a, nets.act_mean(z_w, z_b, g).unsqueeze(-2)), -2)


def _expand(x: Tensor, count: int) -> Tensor:
    return x.unsqueeze(-2).expand(*x.shape[:-1], count, x.shape[-1])


@torch.no_grad()
def search(nets: Nets, z_w: Tensor, z_b: Tensor, g: Tensor, gen: torch.Generator,
           cfg: SearchConfig = SearchConfig()) -> Tensor:
    """Latents [E, .] -> action [E, 3]."""
    c = cfg.samples + 1
    a0 = candidates(nets, z_w, z_b, g, gen, cfg.samples)                       # [E, C, 3]
    w0, b0, g0 = _expand(z_w, c), _expand(z_b, c), _expand(g, c)
    total = nets.score(w0, b0, g0, a0, cfg.lcb)
    w1, b1 = nets.roll(w0, b0, a0)
    total = total + cfg.beta * nets.score(w1, b1, g0, nets.act_mean(w1, b1, g0), cfg.lcb)
    top, keep = total.topk(cfg.beam, dim=-1)                                   # [E, K]
    pick = lambda x: x.gather(1, keep[..., None].expand(-1, -1, x.shape[-1]))
    w1, b1, g1, root = pick(w1), pick(b1), pick(g0), pick(a0)                  # [E, K, .]
    a1 = candidates(nets, w1, b1, g1, gen, cfg.samples)                        # [E, K, C, 3]
    w1e, b1e, g1e = _expand(w1, c), _expand(b1, c), _expand(g1, c)
    w2, b2 = nets.roll(w1e, b1e, a1)
    leaf = top[..., None] + cfg.beta ** 2 * nets.score(w2, b2, g1e, nets.act_mean(w2, b2, g1e), cfg.lcb)
    best = leaf.max(-1).values.argmax(-1)                                      # the beam entry of the best leaf
    return root[torch.arange(root.shape[0], device=root.device), best]
