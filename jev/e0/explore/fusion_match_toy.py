"""Toy test 2: does the fusion find the same object in the reports of several senders? Exploration for P3.

4 objects. Each of 5 senders reports its 2 nearest objects, in its own order, each with a spread. The
task: the position of the reported object that is nearest to the receiver (the origin), as a Gaussian.
Two forms of the same module: one token for each sender (both reports in its features, as P2 has it),
and one token for each report. The reference knows which report is which object and fuses them by
1 / spread^2.

Usage: python fusion_match_toy.py <repository root> sender report sender+enc report+enc
"+enc" adds a small network that turns the features of a token into its latent, before the attention.
"""
import math
import sys

import torch

sys.path.insert(0, sys.argv[1])
from qwm.nets import LATENT, Fusion  # noqa: E402

torch.set_num_threads(2)
S, O, R, LO, HI = 5, 4, 2, 0.02, 0.3


def batch(b, gen):
    x = torch.rand(b, O, 2, generator=gen) * 2 - 1
    sender = torch.rand(b, S, 2, generator=gen) * 2 - 1
    order = torch.cdist(sender, x).argsort(-1)[..., :R]                       # [B, S, R] object index
    truth = x[:, None].expand(b, S, O, 2).gather(2, order[..., None].expand(b, S, R, 2))
    sigma = torch.exp(torch.rand(b, S, R, generator=gen) * math.log(HI / LO) + math.log(LO))
    seen = torch.rand(b, S, R, generator=gen) < 0.8
    seen[:, 0, 0] = True
    y = truth + sigma[..., None] * torch.randn(b, S, R, 2, generator=gen)
    # Target: the reported object nearest to the origin.
    # An object counts as reported if one sender or more saw it.
    reported = (torch.nn.functional.one_hot(order, O).bool() & seen[..., None]).flatten(1, 2).any(1)
    dist = torch.where(reported, x.norm(dim=-1), torch.full((b, O), 9.0))
    pick = dist.argmin(-1)
    target = x[torch.arange(b), pick]
    same = (order == pick[:, None, None]) & seen
    lam = same.float() / sigma**2
    ref_mean = (lam[..., None] * y).sum((1, 2)) / lam.sum((1, 2))[..., None]
    ref_var = 1.0 / lam.sum((1, 2))
    feat = torch.cat([seen[..., None].float(), y * seen[..., None], torch.log(sigma)[..., None] * seen[..., None]], -1)   # [B, S, R, 4]
    return target, feat, seen, ref_mean, ref_var


class Model(torch.nn.Module):
    def __init__(self, form):
        super().__init__()
        self.form = form
        self.fuse = Fusion(feat_dim=4 * R if form.startswith("sender") else 4)
        self.head = torch.nn.Linear(LATENT, 3)
        # "+enc": a small network turns the features of a token into its latent, before the attention.
        width = 4 * R if form.startswith("sender") else 4
        self.enc = torch.nn.Sequential(torch.nn.Linear(width, 128), torch.nn.ReLU(), torch.nn.Linear(128, LATENT)) if form.endswith("+enc") else None

    def forward(self, feat, seen):
        b = feat.shape[0]
        if self.form.startswith("sender"):
            f, mask = feat.flatten(2), torch.ones(b, S, dtype=torch.bool)
        else:
            f, mask = feat.flatten(1, 2), seen.flatten(1)
        n = f.shape[1]
        tokens = self.enc(f) if self.enc is not None else torch.zeros(b, n, LATENT)
        out = self.head(self.fuse(torch.zeros(b, LATENT), torch.zeros(b, f.shape[-1]), tokens, f, mask))
        return out[:, :2], torch.exp(out[:, 2].clamp(-12, 6))


for form in sys.argv[2:]:
    gen = torch.Generator().manual_seed(0)
    model = Model(form)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for step in range(12000):
        target, feat, seen, _, _ = batch(512, gen)
        mean, var = model(feat, seen)
        loss = (0.5 * ((target - mean) ** 2).sum(-1) / var + torch.log(var)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        target, feat, seen, ref_mean, ref_var = batch(20000, torch.Generator().manual_seed(1))
        mean, var = model(feat, seen)
        err, ref = (target - mean).norm(dim=-1), (target - ref_mean).norm(dim=-1)
        z2 = ((target - mean) ** 2).sum(-1) / var
        print(f"tokens by {form:10s}: rmse {err.pow(2).mean().sqrt():.3f} (reference {ref.pow(2).mean().sqrt():.3f})  median error {err.median():.3f} "
              f"(reference {ref.median():.3f})  cover90 {(z2 < 4.605).float().mean():.2f}  share with error over 0.2: {(err > 0.2).float().mean():.2f} "
              f"(reference {(ref > 0.2).float().mean():.2f})", flush=True)
