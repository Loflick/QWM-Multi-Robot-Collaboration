"""Toy test 5: a head that gives the offset from the moved position, not the position. Exploration for P3.

Usage: python head_offset_toy.py <repository root>

The data and the inputs are those of head_form_toy.py. The target here is the true position minus the
moved position, so the head does not have to copy a position from its input. Heads: a Gaussian, and
bins that are fine near zero (41 bins, uniform in sign(x) * log(1 + |x| / 0.02 m), over 3 m each way).
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from head_form_toy import Head, collect  # noqa: E402

torch.set_num_threads(4)
S0, SPAN = 0.02, 3.0
top = math.log(1 + SPAN / S0)
u = torch.linspace(-top, top, 42)
EDGES = torch.sign(u) * S0 * (torch.exp(u.abs()) - 1)
N = EDGES.numel() - 1


def bucket(r):
    return (torch.bucketize(r.clamp(-SPAN + 1e-5, SPAN - 1e-5), EDGES) - 1).clamp(0, N - 1)


x, y, envs = collect()
r = y - x[:, :2] * 5.0
train, test = envs < 200, envs >= 200
lag = (x[test][:, 6] * 8).round()
near = y[test].norm(dim=-1) < 2.0
for form in ("gauss", "bins"):
    gen = torch.Generator().manual_seed(0)
    head = Head(4 if form == "gauss" else 2 * N)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    xt, rt = x[train], r[train]
    for _ in range(8000):
        i = torch.randint(0, xt.shape[0], (1024,), generator=gen)
        out = head(xt[i])
        if form == "gauss":
            loss = (0.5 * (rt[i] - out[:, :2]) ** 2 / out[:, 2:].clamp(-16, 6).exp() + 0.5 * out[:, 2:].clamp(-16, 6)).mean()
        else:
            loss = torch.nn.functional.cross_entropy(out.view(-1, N), bucket(rt[i]).flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        out, rr = head(x[test]), r[test]
        if form == "gauss":
            logvar = out[:, 2:].clamp(-16, 6)
            nll = 0.5 * (rr - out[:, :2]) ** 2 / logvar.exp() + 0.5 * logvar + 0.5 * math.log(2 * math.pi)
            half = 1.645 * (0.5 * logvar).exp()
            inside, width = ((rr - out[:, :2]).abs() < half).float(), 2 * half
        else:
            p = out.view(-1, 2, N).softmax(-1)
            t = bucket(rr)
            nll = -(torch.log(p.gather(-1, t[..., None]).squeeze(-1) + 1e-12) - torch.log((EDGES[1:] - EDGES[:-1])[t]))
            cdf = p.cumsum(-1)
            lo, hi = (cdf < 0.05).sum(-1).clamp(max=N - 1), (cdf < 0.95).sum(-1).clamp(max=N - 1)
            inside, width = ((t >= lo) & (t <= hi)).float(), EDGES[hi + 1] - EDGES[lo]
        big = rr.abs().amax(-1) > 0.1      # a turn or a reflection
        for name, pick in (("all", torch.ones_like(near)), ("within 2 m, lag 4", near & (lag == 4)), ("within 2 m, lag 8", near & (lag == 8))):
            w = width[pick]
            print(f"{form:5s} {name:18s}: log score {nll[pick].mean():+.2f}  cover90 {inside[pick].mean():.3f}  width of the 90 percent interval: "
                  f"median {w.median():.3f} m, where the motion changed {width[pick & big].median():.3f} m, where it did not {width[pick & ~big].median():.3f} m", flush=True)
