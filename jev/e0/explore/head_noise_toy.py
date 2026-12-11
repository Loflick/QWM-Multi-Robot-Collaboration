"""Toy test 6: does the offset head use a spread of the velocity, and is the spread more than the age? Exploration for P3.

Usage: python head_noise_toy.py <repository root>

The data are those of head_form_toy.py. Here the velocity of each sample has noise. The noise level s of
a sample is drawn log-uniform from 0.05 to 1.0 m/s, and the moved position uses the noisy velocity. The
head gives the offset of the true position from the moved position, in bins. It gets one more input,
the told spread of the moved position, L * dt * s:

    true       the spread of each sample
    age only   no spread (the lag is still an input)
    shuffled   the spreads, permuted over the samples (in the training and in the test)

The head that trained with the true spread is also tested with a spread 0.3 and 3 times the true one.
The cover of the 90 percent interval is given for the third of the test samples with the lowest spread,
the middle third, and the highest third.
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from head_form_toy import collect  # noqa: E402

torch.set_num_threads(4)
S0, SPAN, DT = 0.02, 3.0, 0.1
top = math.log(1 + SPAN / S0)
u = torch.linspace(-top, top, 42)
EDGES = torch.sign(u) * S0 * (torch.exp(u.abs()) - 1)
N = EDGES.numel() - 1


def bucket(r):
    return (torch.bucketize(r.clamp(-SPAN + 1e-5, SPAN - 1e-5), EDGES) - 1).clamp(0, N - 1)


def head():
    return torch.nn.Sequential(torch.nn.Linear(9, 256), torch.nn.ReLU(), torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Linear(256, 2 * N))


def inputs(x, told):
    # The spread goes in as metres and as a logarithm. Zero means "no spread".
    return torch.cat((x, told[:, None], torch.where(told > 0, torch.log10(told.clamp(min=1e-4)), torch.zeros_like(told))[:, None]), -1)


x0, y, envs = collect()
gen = torch.Generator().manual_seed(5)
lag = (x0[:, 6] * 8).round()
level = torch.exp(torch.rand(x0.shape[0], generator=gen) * math.log(1.0 / 0.05) + math.log(0.05))
error = torch.randn(x0.shape[0], 2, generator=gen) * level[:, None]
shift = error * (lag * DT)[:, None]
x = torch.cat((x0[:, :2] + shift / 5.0, x0[:, 2:4] + shift / 5.0, x0[:, 4:6] + error / 1.5, x0[:, 6:7]), -1)
offset = y - x[:, :2] * 5.0
spread = lag * DT * level
train, test = envs < 200, envs >= 200
perm = torch.randperm(x.shape[0], generator=gen)


def score(net, told, pick):
    with torch.no_grad():
        p = net(inputs(x[pick], told[pick])).view(-1, 2, N).softmax(-1)
        t = bucket(offset[pick])
        nll = -(torch.log(p.gather(-1, t[..., None]).squeeze(-1) + 1e-12) - torch.log((EDGES[1:] - EDGES[:-1])[t]))
        cdf = p.cumsum(-1)
        lo, hi = (cdf < 0.05).sum(-1).clamp(max=N - 1), (cdf < 0.95).sum(-1).clamp(max=N - 1)
        inside = ((t >= lo) & (t <= hi)).float().mean(-1)
        s = spread[pick]
        cut = torch.quantile(s[:100000], torch.tensor([1 / 3, 2 / 3]))
        thirds = [inside[s < cut[0]].mean().item(), inside[(s >= cut[0]) & (s < cut[1])].mean().item(), inside[s >= cut[1]].mean().item()]
        return nll.mean().item(), inside.mean().item(), thirds, (EDGES[hi + 1] - EDGES[lo]).median().item()


told_by = {"true": spread, "age only": torch.zeros_like(spread), "shuffled": spread[perm]}
for name, told in told_by.items():
    g = torch.Generator().manual_seed(0)
    net = head()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    idx = train.nonzero().squeeze(1)
    for _ in range(8000):
        i = idx[torch.randint(0, idx.numel(), (1024,), generator=g)]
        loss = torch.nn.functional.cross_entropy(net(inputs(x[i], told[i])).view(-1, N), bucket(offset[i]).flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    cases = [(name, told)] + ([("true, told x0.3", spread * 0.3), ("true, told x3", spread * 3.0)] if name == "true" else [])
    for label, t in cases:
        nll, cover, thirds, width = score(net, t, test)
        print(f"{label:16s}: log score {nll:+.2f}  cover90 {cover:.3f}  by third of the spread (low, middle, high): "
              f"{thirds[0]:.2f} {thirds[1]:.2f} {thirds[2]:.2f}  median width {width:.3f} m", flush=True)
