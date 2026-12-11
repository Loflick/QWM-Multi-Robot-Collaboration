"""Toy test of the QWM fusion module with a spread feature. Exploration for P3. Usage: python fusion_spread_toy.py <repository root>

Task: up to 5 senders report the position of each of `objects` objects, each report with its own
spread. The fusion must give the position and its uncertainty (Gaussian log score). The own token
has no report. The reference is the exact fusion in information form: weights 1 / spread^2, summed.
"""
import math
import sys

import torch

sys.path.insert(0, sys.argv[1])
from qwm.nets import LATENT, Fusion  # noqa: E402

torch.set_num_threads(2)
N, LO, HI = 5, 0.02, 0.5


def batch(b, objects, gen, scale=1.0):
    x = torch.rand(b, objects, 2, generator=gen) * 2 - 1
    sigma = torch.exp(torch.rand(b, N, objects, generator=gen) * math.log(HI / LO) + math.log(LO))
    seen = torch.rand(b, N, objects, generator=gen) < 0.6
    seen[:, 0] = True      # one report or more for each object
    y = x[:, None] + sigma[..., None] * torch.randn(b, N, objects, 2, generator=gen)
    return x, y, sigma, seen, sigma * scale      # the last value is the spread that the fusion is told


def feats(y, told, seen, form):
    s = seen[..., None].float()
    parts = [s, y * s]
    if form == "raw":
        parts.append(told[..., None] * s)
    elif form == "log":
        parts.append(torch.log(told)[..., None] * s)
    return torch.cat(parts, -1).flatten(2)      # [B, N, objects * F]


def exact(y, told, seen):
    lam = seen.float() / told**2
    total = lam.sum(1)
    return (lam[..., None] * y).sum(1) / total[..., None], 1.0 / total      # mean [B, O, 2], variance [B, O]


def nll(mean, var, x):
    return (0.5 * ((x - mean) ** 2).sum(-1) / var + math.log(2 * math.pi) + torch.log(var)).mean().item()


class Model(torch.nn.Module):
    def __init__(self, feat_dim, objects):
        super().__init__()
        self.fuse = Fusion(feat_dim=feat_dim)
        self.head = torch.nn.Linear(LATENT, objects * 3)
        self.objects = objects

    def forward(self, f):
        b = f.shape[0]
        own = torch.zeros(b, LATENT)
        out = self.head(self.fuse(own, torch.zeros(b, f.shape[-1]), torch.zeros(b, N, LATENT), f, torch.ones(b, N, dtype=torch.bool)))
        out = out.view(b, self.objects, 3)
        return out[..., :2], torch.exp(out[..., 2].clamp(-12, 6))


def run(objects, form, steps=6000):
    gen = torch.Generator().manual_seed(0)
    per = 3 + (form != "none")
    model = Model(objects * per, objects)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for step in range(steps):
        x, y, sigma, seen, told = batch(512, objects, gen)
        mean, var = model(feats(y, told, seen, form))
        loss = (0.5 * ((x - mean) ** 2).sum(-1) / var + torch.log(var)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    rows = {}
    with torch.no_grad():
        test = torch.Generator().manual_seed(1)
        for scale in (0.3, 1.0, 3.0):
            x, y, sigma, seen, told = batch(20000, objects, test, scale)
            mean, var = model(feats(y, told, seen, form))
            ref_mean, ref_var = exact(y, told, seen)
            count = seen.sum(1)
            z2 = ((x - mean) ** 2).sum(-1) / var      # 2 degrees of freedom: 90 percent below 4.605
            rows[scale] = {
                "rmse": ((x - mean) ** 2).sum(-1).mean().sqrt().item(), "ref_rmse": ((x - ref_mean) ** 2).sum(-1).mean().sqrt().item(),
                "nll": nll(mean, var, x), "ref_nll": nll(ref_mean, ref_var, x),
                "cover90": (z2 < 4.605).float().mean().item(),
                "ref_cover90": (((x - ref_mean) ** 2).sum(-1) / ref_var < 4.605).float().mean().item(),
                "cover90_one": (z2[count == 1] < 4.605).float().mean().item(), "cover90_four_up": (z2[count >= 4] < 4.605).float().mean().item(),
            }
    return rows


if __name__ == "__main__":
    for objects in (1, 3):
        for form in ("none", "raw", "log"):
            rows = run(objects, form)
            for scale, r in rows.items():
                print(f"objects {objects} spread {form:4s} told x{scale:3.1f}: rmse {r['rmse']:.3f} (exact {r['ref_rmse']:.3f})  "
                      f"log score {r['nll']:+.2f} (exact {r['ref_nll']:+.2f})  cover90 {r['cover90']:.2f} (exact {r['ref_cover90']:.2f})  "
                      f"cover90 with 1 report {r['cover90_one']:.2f}, with 4 or 5 {r['cover90_four_up']:.2f}", flush=True)
