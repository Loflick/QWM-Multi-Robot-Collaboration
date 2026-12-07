"""Frozen backbone features. PLAN.md section 5.3.

Image [B, 3, 224, 224] in [0, 1] -> patch tokens of the last block -> adaptive average pool to
G x G cells -> PCA to 64 channels -> float16 [B, G, G, 64]. The backbone never trains. On a GPU it
runs in half precision. Step 0 fits the PCA on the same path, so every later script sees the same
features.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import timm
import torch
from torch import Tensor

from lgt.lock import load_backbone

CHANNELS = 64
NAMES = {
    "dinov2": "vit_small_patch14_dinov2.lvd142m",
    "siglip": "vit_base_patch16_siglip_224.webli",
    "augreg": "vit_small_patch16_224.augreg_in21k_ft_in1k",
    "resnet18": "resnet18.a1_in1k",
}
PRIMARY = {"pusher": "dinov2", "gripper": "siglip"}
FALLBACKS = ("augreg", "resnet18")


def short_name(name: str) -> str:
    """Accept a short name or a timm name. Return the short name."""
    if name in NAMES:
        return name
    for short, full in NAMES.items():
        if full == name:
            return short
    raise ValueError(f"backbone {name!r} is not known; use one of {sorted(NAMES)} or {sorted(NAMES.values())}.")


def pca_path(root: str | Path, short: str, g: int) -> Path:
    return Path(root) / "step0" / f"pca_{short}_g{g}.pt"


def fit_pca(pooled: Tensor) -> dict:
    """Pooled tokens [N, G, G, D] -> {"mean": [D], "basis": [D, 64], "scale": float}.

    `scale` is the standard deviation of the projected fit set. Features are divided by it, so
    they have unit size and stay far inside the range of float16.
    """
    cells = pooled.reshape(-1, pooled.shape[-1]).float()
    if cells.shape[0] < 4 * CHANNELS:
        raise ValueError(f"the PCA needs at least {4 * CHANNELS} cells, got {cells.shape[0]}.")
    mean = cells.mean(0)
    q = min(CHANNELS, cells.shape[1])
    _, _, v = torch.pca_lowrank(cells - mean, q=q, center=False, niter=4)
    if q < CHANNELS:                                   # a backbone narrower than 64: pad with zeros
        v = torch.cat((v, torch.zeros(v.shape[0], CHANNELS - q, device=v.device)), 1)
    scale = ((cells - mean) @ v).std().item()
    return {"mean": mean.cpu(), "basis": v.cpu(), "scale": scale}


def pca_hash(pca: dict) -> str:
    h = hashlib.sha256()
    h.update(pca["mean"].numpy().tobytes())
    h.update(pca["basis"].numpy().tobytes())
    h.update(repr(float(pca["scale"])).encode())
    return h.hexdigest()


class Backbone:
    """A frozen timm model with its pooling and, when given, its PCA."""

    def __init__(self, name: str, g: int, pca: dict | None = None, device: str | torch.device = "cpu") -> None:
        self.short, self.g, self.device = short_name(name), int(g), torch.device(device)
        self.name = NAMES[self.short]
        self.model = load_backbone(self.name).to(self.device)
        data = timm.data.resolve_model_data_config(self.model)
        self.mean = torch.tensor(data["mean"], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(data["std"], device=self.device).view(1, 3, 1, 1)
        self.prefix = int(getattr(self.model, "num_prefix_tokens", 0))
        self.pca = None
        if pca is not None:
            self.pca = {"mean": pca["mean"].to(self.device), "basis": pca["basis"].to(self.device),
                        "scale": float(pca["scale"])}
            self.hash = pca_hash(pca)

    @torch.no_grad()
    def tokens(self, img: Tensor) -> Tensor:
        """Images [B, 3, P, P] in [0, 1] -> token grid [B, H, W, D], float32."""
        x = (img.to(self.device) - self.mean) / self.std
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.device.type == "cuda"):
            f = self.model.forward_features(x)
        f = f.float()
        if f.dim() == 4:                                   # convolution: [B, D, H, W]
            return f.permute(0, 2, 3, 1)
        f = f[:, self.prefix:]                             # transformer: drop class and register tokens
        side = math.isqrt(f.shape[1])
        if side * side != f.shape[1]:
            raise ValueError(f"{f.shape[1]} patch tokens of {self.name} do not form a square grid.")
        return f.reshape(f.shape[0], side, side, f.shape[-1])

    def pooled(self, img: Tensor, g: int | None = None) -> Tensor:
        """Token grid pooled to G x G cells, [B, G, G, D], float32."""
        f = self.tokens(img).permute(0, 3, 1, 2)
        return torch.nn.functional.adaptive_avg_pool2d(f, g or self.g).permute(0, 2, 3, 1)

    def features(self, img: Tensor) -> Tensor:
        """Images -> [B, G, G, 64] float16. Needs the PCA of step 0."""
        if self.pca is None:
            raise RuntimeError("this Backbone has no PCA; run scripts/step0_probe.py first and load its PCA file.")
        x = (self.pooled(img) - self.pca["mean"]) @ self.pca["basis"] / self.pca["scale"]
        return x.half()


def load(root: str | Path, short: str, g: int, device: str | torch.device) -> Backbone:
    """The backbone with the PCA that step 0 saved under `root`."""
    path = pca_path(root, short, g)
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist. Run scripts/step0_probe.py for backbone {short} first.")
    return Backbone(short, g, torch.load(path, map_location="cpu"), device)
