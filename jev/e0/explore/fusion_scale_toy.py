"""Toy test 3: does a fusion that trains with a wrong scale of the spread undo the scale? Exploration for P3.

Usage: python fusion_scale_toy.py <repository root>

The task is that of fusion_spread_toy.py with one object. Here the told spread is 3 times too large, or
0.3 times too small, in the training too. The test uses the scale of the training and the true scale.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fusion_spread_toy import Model, batch, feats  # noqa: E402

torch.set_num_threads(2)
for train_scale in (0.3, 3.0):
    gen = torch.Generator().manual_seed(0)
    model = Model(4, 1)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(6000):
        x, y, sigma, seen, told = batch(512, 1, gen, train_scale)
        mean, var = model(feats(y, told, seen, "raw"))
        loss = (0.5 * ((x - mean) ** 2).sum(-1) / var + torch.log(var)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        for test_scale in (train_scale, 1.0):
            x, y, sigma, seen, told = batch(20000, 1, torch.Generator().manual_seed(1), test_scale)
            mean, var = model(feats(y, told, seen, "raw"))
            cover = (((x - mean) ** 2).sum(-1) / var < 4.605).float().mean().item()
            rmse = ((x - mean) ** 2).sum(-1).mean().sqrt().item()
            print(f"trained with the spread x{train_scale}, tested with x{test_scale}: rmse {rmse:.3f}, the 90 percent interval covers {cover:.2f}", flush=True)
