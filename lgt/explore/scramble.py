"""A fixed, robot-specific nonlinear scramble of the frozen features.

x = flat features [B, 1024]; z = whitened first m principal components of x;
y = sqrt(2) sin(gain (z W) / sqrt(m) + b); W [m, 1024] standard normal, b uniform in [0, 2 pi).
W and b come from a CPU generator with a fixed seed per backbone, so they are not stored.
The scramble removes the linear alignment that the two backbones share before training.
"""
from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path

import torch
from torch import Tensor

from lgt import backbone as B

DIR = Path(__file__).resolve().parent / "runs"
SEEDS = {"dinov2": 11, "siglip": 22}


def path(short: str) -> Path:
    return DIR / f"scramble_{short}.pt"


def fit(x: Tensor, m: int, gain: float, short: str, pca_sha256: str) -> dict:
    """Mean, basis, and scales of the first m principal components of x [N, D]."""
    x = x.reshape(x.shape[0], -1).float()
    if x.shape[0] < 2 * m:
        raise ValueError(f"the scramble needs at least {2 * m} fit rows for m={m}, got {x.shape[0]}.")
    mean = x.mean(0)
    _, _, vt = torch.linalg.svd(x - mean, full_matrices=False)
    basis = vt[:m].T.contiguous()
    scales = ((x - mean) @ basis).std(0).clamp(min=1e-6)
    return {"mean": mean, "basis": basis, "scales": scales, "m": int(m), "gain": float(gain),
            "seed": SEEDS[short], "short": short, "pca_sha256": pca_sha256}


def draws(state: dict) -> tuple[Tensor, Tensor]:
    gen = torch.Generator().manual_seed(state["seed"])
    w = torch.randn(state["m"], state["mean"].numel(), generator=gen)
    b = torch.rand(state["mean"].numel(), generator=gen) * (2 * math.pi)
    return w, b


def whiten(feat: Tensor, state: dict) -> Tensor:
    x = feat.reshape(feat.shape[0], -1).float()
    if x.shape[1] != state["mean"].numel():
        raise ValueError(f"the scramble of {state['short']} was fitted on {state['mean'].numel()} features, "
                         f"got {x.shape[1]}. Fit it again for this G.")
    return (x - state["mean"].to(x.device)) @ state["basis"].to(x.device) / state["scales"].to(x.device)


def apply(feat: Tensor, state: dict | None) -> Tensor:
    """Features [B, G, G, 64] -> scrambled features of the same shape, float16. state None = mode "none"."""
    if state is None:
        return feat
    w, b = (t.to(feat.device) for t in draws(state))
    y = math.sqrt(2.0) * torch.sin(state["gain"] * (whiten(feat, state) @ w) / math.sqrt(state["m"]) + b)
    return y.reshape(feat.shape).half()


def load(short: str, pca_sha256: str) -> dict:
    p = path(short)
    if not p.exists():
        raise FileNotFoundError(f"{p} does not exist. Run explore/scramble_calibrate.py --write --m M --gain G first.")
    state = torch.load(p, map_location="cpu", weights_only=True)
    if state["pca_sha256"] != pca_sha256:
        raise RuntimeError(f"{p} was fitted on the PCA with hash {state['pca_sha256']}, but the backbone {short} "
                           f"has the PCA hash {pca_sha256}. Fit the scramble again on this PCA.")
    return state


def install() -> None:
    """Make every Backbone.features call return scrambled features."""
    original = B.Backbone.features
    if getattr(original, "scrambled", False):
        raise RuntimeError("the scramble is already installed in this process.")
    states: dict[tuple[str, str], dict] = {}

    def features(self: B.Backbone, img: Tensor) -> Tensor:
        out = original(self, img)
        key = (self.short, self.hash)
        if key not in states:
            states[key] = load(self.short, self.hash)
            s = states[key]
            print(f"scramble installed: {path(self.short)} m={s['m']} gain={s['gain']} seed={s['seed']} "
                  f"pca_sha256={s['pca_sha256'][:12]}", flush=True)
        return apply(out, states[key])

    features.scrambled = True
    B.Backbone.features = features


def fingerprint(short: str) -> str:
    """sha256 of the scramble of a fixed input. Two processes must print the same value."""
    state = torch.load(path(short), map_location="cpu", weights_only=True)
    feat = torch.randn(8, 4, 4, 64, generator=torch.Generator().manual_seed(0)).half()
    return hashlib.sha256(apply(feat, state).numpy().tobytes()).hexdigest()


if __name__ == "__main__":
    for short in sys.argv[1:] or sorted(SEEDS):
        print(short, fingerprint(short))
