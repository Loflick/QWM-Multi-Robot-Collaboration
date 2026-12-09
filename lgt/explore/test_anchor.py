"""CPU checks of explore/anchor.py. Run: PYTHONPATH=src python explore/test_anchor.py"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anchor import AnchorConfig, AnchorLearner, sigreg  # noqa: E402

from lgt.learner import Learner, LearnerConfig  # noqa: E402
from lgt.nets import ACT, CHANNELS, PROPRIO, Nets  # noqa: E402

D, N = 32, 4096


def on_sphere(x: torch.Tensor) -> torch.Tensor:
    x = x - x.mean(1, keepdim=True)                                   # as the LayerNorm of E_w: mean 0, squared norm D
    return x / x.norm(dim=1, keepdim=True) * D ** 0.5


def batch(g: int, rows: int, gen: torch.Generator) -> dict[str, torch.Tensor]:
    r = lambda *s: torch.randn(*s, generator=gen)  # noqa: E731
    return {"feat": r(rows, g, g, CHANNELS), "next_feat": r(rows, g, g, CHANNELS), "boot_feat": r(rows, g, g, CHANNELS),
            "goal": r(rows, g, g, CHANNELS), "proprio": r(rows, PROPRIO), "next_proprio": r(rows, PROPRIO),
            "boot_proprio": r(rows, PROPRIO), "action": r(rows, ACT).tanh(), "boot_action": r(rows, ACT).tanh(),
            "ret": torch.rand(rows, generator=gen), "disc": torch.full((rows,), 0.95), "has_target": torch.ones(rows, dtype=torch.bool)}


def main() -> None:
    gen = torch.Generator().manual_seed(0)
    iso = float(sigreg(on_sphere(torch.randn(N, D, generator=gen)), torch.Generator().manual_seed(1)))
    scale = torch.tensor([10.0, 10.0] + [1.0] * (D - 2))              # two dominant directions
    aniso = float(sigreg(on_sphere(torch.randn(N, D, generator=gen) * scale), torch.Generator().manual_seed(1)))
    print(f"(a) isotropic sigreg {iso:.3f} (null mean of a Gaussian: 1.06)\n(b) anisotropic sigreg {aniso:.3f}")
    assert iso < 3.0 and aniso > 30 * iso
    base_z = on_sphere(torch.randn(512, D, generator=gen))
    shift = torch.randn(D, generator=gen)
    moved = (shift - shift.mean()) * 3.0 + 0.2 * (base_z - base_z.mean(0))        # a large constant part, small spread
    same_shape = [float(sigreg(x, torch.Generator().manual_seed(4))) for x in (base_z, moved)]
    print(f"(e) a shift and a scale of the batch do not change the value: {same_shape[0]:.4f} and {same_shape[1]:.4f}")
    assert abs(same_shape[0] - same_shape[1]) < 1e-3 * same_shape[0]
    z = on_sphere(torch.randn(512, D, generator=gen)).requires_grad_(True)
    sigreg(z, torch.Generator().manual_seed(2)).backward()
    assert torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0
    print(f"(c) gradient finite, mean |grad| {float(z.grad.abs().mean()):.3e}")
    for arm in ("on", "off", "on_nc"):
        torch.manual_seed(0)
        base = Learner(Nets(4), LearnerConfig(arm=arm), seed=3)
        torch.manual_seed(0)
        anch = AnchorLearner(Nets(4), AnchorConfig(arm=arm, anchor_weight=0.0), seed=3)
        bg = torch.Generator().manual_seed(5)
        for _ in range(3):
            off, on = batch(4, 16, bg), batch(4, 16, bg)
            base.update(off, on)
            out = anch.update(off, on)
        same = all(torch.equal(p, q) for p, q in zip(base.nets.state_dict().values(), anch.nets.state_dict().values()))
        print(f"(d) arm {arm}: weight 0 gives the same weights as the base learner: {same}; anchor {float(out['anchor']):.3f}")
        assert same
    print("all checks pass")


if __name__ == "__main__":
    main()
