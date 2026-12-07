"""Bootstrap intervals over episodes. PLAN.md step 6: 95 percent, 10,000 resamples.

Every function takes per-episode values and a torch.Generator. For a paired comparison pass
arrays that hold the same episodes in the same order; one index draw serves all of them.
"""
from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor

RESAMPLES = 10_000


def bootstrap(values: Tensor, stat: Callable[[Tensor], Tensor], gen: torch.Generator,
              resamples: int = RESAMPLES) -> tuple[float, float, float]:
    """values [M, N]: M quantities on the same N episodes. `stat` maps the resampled means
    [R, M] to one number for each resample [R]. Returns (point, low, high)."""
    values = values.float().cpu()
    if values.dim() != 2 or values.shape[1] < 2:
        raise ValueError(f"values must be [M, N] with N of at least 2, got {tuple(values.shape)}.")
    n = values.shape[1]
    point = stat(values.mean(1)[None])[0]
    out = []
    for start in range(0, resamples, 500):                # in chunks, to bound the memory
        idx = torch.randint(0, n, (min(500, resamples - start), n), generator=gen)
        out.append(stat(values[:, idx].mean(-1).T))        # [chunk, M] -> [chunk]
    draws = torch.cat(out)
    return float(point), float(draws.quantile(0.025)), float(draws.quantile(0.975))


def mean_interval(x: Tensor, gen: torch.Generator, resamples: int = RESAMPLES) -> tuple[float, float, float]:
    return bootstrap(x[None], lambda m: m[:, 0], gen, resamples)
