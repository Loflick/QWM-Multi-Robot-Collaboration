"""Toy test 4: which form of a confidence head describes the error of a forward move? Exploration for P3.

Usage: python head_form_toy.py <repository root>

Data: 4 fast movers and the scripted controller in the `2d` env. A sample is one mover at one step, as
it was L steps ago (L is 1, 2, 4, or 8), moved forward with the exact velocity. The input of the head
is the moved position relative to the payload, the position in the arena, the velocity, and L. The
target is the true position relative to the payload now. Each axis gets one distribution.

Heads: a Gaussian; bins of equal width (0.1 m over 20 m); bins that are fine near zero and coarse far
away (61 bins, uniform in sign(x) * log(1 + |x| / 0.25 m)). The measures use held-out envs: the log
score as a density (lower is better), the cover of the central 90 percent interval, and its width.
"""
import math
import sys

import torch

sys.path.insert(0, sys.argv[1])
from qwm.env import EnvConfig, TransportEnv  # noqa: E402
from qwm.scripted import ScriptedController  # noqa: E402

torch.set_num_threads(4)
LAGS, E, S0, SPAN = (1, 2, 4, 8), 256, 0.25, 10.0


def collect():
    cfg = EnvConfig(num_movers=4, mover_speed=(0.9, 1.5))
    env = TransportEnv(E, device="cpu", cfg=cfg, seed=11)
    torch.manual_seed(11)
    controller = ScriptedController(env, noise=0.2)
    hist = []
    for _ in range(cfg.horizon):
        _, _, term, trunc, info = env.step(controller.act())
        hist.append((info["final_payload"][:, :2].clone(), env.mover_pos.clone(), env.mover_vel.clone(), (term | trunc).clone()))
    xs, ys, envs = [], [], []
    for lag in LAGS:
        for t in range(lag, len(hist)):
            _, m0, v0, _ = hist[t - lag]
            p1, m1, _, _ = hist[t]
            ok = ~torch.stack([h[3] for h in hist[t - lag : t + 1]]).any(0)
            moved = m0 + v0 * lag * cfg.dt
            x = torch.cat(((moved - p1[:, None]) / 5.0, moved / 5.0, v0 / 1.5, torch.full((E, 4, 1), lag / 8.0)), -1)
            xs.append(x[ok].flatten(0, 1))
            ys.append((m1 - p1[:, None])[ok].flatten(0, 1))
            envs.append(torch.arange(E)[ok].repeat_interleave(4))
    return torch.cat(xs), torch.cat(ys), torch.cat(envs)


def edges(form):
    if form == "equal":
        return torch.linspace(-SPAN, SPAN, 201)
    top = math.log(1 + SPAN / S0)
    u = torch.linspace(-top, top, 62)
    return torch.sign(u) * S0 * (torch.exp(u.abs()) - 1)


class Head(torch.nn.Module):
    def __init__(self, out):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(7, 256), torch.nn.ReLU(), torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Linear(256, out))

    def forward(self, x):
        return self.net(x)


def fit(form, x, y, steps=8000):
    gen = torch.Generator().manual_seed(0)
    if form == "gauss":
        head = Head(4)
    else:
        e = edges(form)
        head = Head(2 * (e.numel() - 1))
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    for _ in range(steps):
        i = torch.randint(0, x.shape[0], (1024,), generator=gen)
        out = head(x[i])
        if form == "gauss":
            mean, logvar = out[:, :2], out[:, 2:].clamp(-14, 6)
            loss = (0.5 * (y[i] - mean) ** 2 / logvar.exp() + 0.5 * logvar).mean()
        else:
            target = (torch.bucketize(y[i].clamp(-SPAN + 1e-4, SPAN - 1e-4), e) - 1).clamp(0, e.numel() - 2)
            loss = torch.nn.functional.cross_entropy(out.view(-1, e.numel() - 1), target.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return head


@torch.no_grad()
def score(form, head, x, y):
    out = head(x)
    if form == "gauss":
        mean, logvar = out[:, :2], out[:, 2:].clamp(-14, 6)
        nll = 0.5 * (y - mean) ** 2 / logvar.exp() + 0.5 * logvar + 0.5 * math.log(2 * math.pi)
        half = 1.645 * (0.5 * logvar).exp()
        inside, width = (y - mean).abs() < half, 2 * half
    else:
        e = edges(form)
        n = e.numel() - 1
        p = out.view(-1, 2, n).softmax(-1)
        target = (torch.bucketize(y.clamp(-SPAN + 1e-4, SPAN - 1e-4), e) - 1).clamp(0, n - 1)
        widths = e[1:] - e[:-1]
        nll = -(torch.log(p.gather(-1, target[..., None]).squeeze(-1) + 1e-12) - torch.log(widths[target]))
        cdf = p.cumsum(-1)
        lo = (cdf < 0.05).sum(-1).clamp(max=n - 1)
        hi = (cdf < 0.95).sum(-1).clamp(max=n - 1)
        inside, width = (target >= lo) & (target <= hi), e[hi + 1] - e[lo]
    return nll, inside.float(), width


if __name__ == "__main__":
    x, y, envs = collect()
    train, test = envs < 200, envs >= 200
    near = y[test].norm(dim=-1) < 2.0
    lag = (x[test][:, 6] * 8).round()
    print(f"samples: {int(train.sum())} for training, {int(test.sum())} for the test, {int(near.sum())} of them within 2 m of the payload center")
    for form in ("gauss", "equal", "fine"):
        head = fit(form, x[train], y[train])
        nll, inside, width = score(form, head, x[test], y[test])
        for name, pick in (("all", torch.ones_like(near)), ("within 2 m", near), ("within 2 m, lag 4", near & (lag == 4)), ("within 2 m, lag 8", near & (lag == 8))):
            print(f"{form:5s} {name:18s}: log score {nll[pick].mean():+.2f}  cover90 {inside[pick].mean():.3f}  median width of the 90 percent interval {width[pick].median():.3f} m", flush=True)
