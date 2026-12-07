"""Networks of PLAN.md section 5.4. The sizes are the same for both robots and all arms.

z_w (32) comes from the image features. z_b (16) comes from proprioception only. The world model
f_w has no action argument: the action changes z_b through f_b, and z_b changes z_w through f_w.
Every latent passes a LayerNorm without affine, so `norm_w` also normalizes a mapped goal latent.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn

Z_W, Z_B, ACT, PROPRIO, HEADS, CHANNELS = 32, 16, 3, 7, 10, 64
LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0


def mlp(sizes: tuple[int, ...]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i, o in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(i, o), nn.ReLU()]
    return nn.Sequential(*layers[:-1])


class Ensemble(nn.Module):
    """HEADS independent MLPs 256-256 in one batched call. Input [N, D] -> output [N, HEADS]."""

    def __init__(self, in_dim: int, heads: int = HEADS, hidden: int = 256) -> None:
        super().__init__()
        self.w, self.b = nn.ParameterList(), nn.ParameterList()
        for i, o in ((in_dim, hidden), (hidden, hidden), (hidden, 1)):
            bound = 1.0 / math.sqrt(i)
            self.w.append(nn.Parameter((torch.rand(heads, i, o) * 2 - 1) * bound))
            self.b.append(nn.Parameter((torch.rand(heads, 1, o) * 2 - 1) * bound))

    def forward(self, x: Tensor) -> Tensor:
        h = x.unsqueeze(0).expand(self.w[0].shape[0], -1, -1)
        for k, (w, b) in enumerate(zip(self.w, self.b)):
            h = torch.baddbmm(b, h, w)
            if k < 2:
                h = torch.relu(h)
        return h.squeeze(-1).T


class Nets(nn.Module):
    def __init__(self, g: int) -> None:
        super().__init__()
        self.g = int(g)
        axis = (torch.arange(g) + 0.5) / g * 2 - 1
        gy, gx = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer("pos", torch.stack((gx, gy), -1))           # fixed 2D position code [G, G, 2]
        self.enc_w = mlp((g * g * (CHANNELS + 2), 256, 256, Z_W))
        self.enc_b = mlp((PROPRIO, 128, 128, Z_B))
        self.body = mlp((Z_B + ACT, 256, 256, Z_B))                      # f_b
        self.world = mlp((Z_W + 2 * Z_B, 256, 256, Z_W))                 # f_w: no action argument
        self.actor = mlp((Z_W + Z_B + Z_W, 256, 256, 2 * ACT))
        self.critic = Ensemble(Z_W + Z_B + Z_W + ACT)
        self.norm_w = nn.LayerNorm(Z_W, elementwise_affine=False)
        self.norm_b = nn.LayerNorm(Z_B, elementwise_affine=False)

    def e_w(self, feat: Tensor) -> Tensor:
        """Features [..., G, G, 64] (float16 or float32) -> z_w [..., 32]."""
        if feat.shape[-3:] != (self.g, self.g, CHANNELS):
            raise ValueError(f"features must end in {(self.g, self.g, CHANNELS)}, got {tuple(feat.shape)}.")
        x = torch.cat((feat.float(), self.pos.expand(*feat.shape[:-3], -1, -1, -1)), -1)
        return self.norm_w(self.enc_w(x.flatten(-3)))

    def e_b(self, proprio: Tensor) -> Tensor:
        return self.norm_b(self.enc_b(proprio))

    def f_b(self, z_b: Tensor, action: Tensor) -> Tensor:
        return self.norm_b(z_b + self.body(torch.cat((z_b, action), -1)))

    def f_w(self, z_w: Tensor, z_b: Tensor, z_b_next: Tensor) -> Tensor:
        return self.norm_w(z_w + self.world(torch.cat((z_w, z_b, z_b_next), -1)))

    def roll(self, z_w: Tensor, z_b: Tensor, action: Tensor) -> tuple[Tensor, Tensor]:
        """One imagined step: (next z_w, next z_b)."""
        z_b_next = self.f_b(z_b, action)
        return self.f_w(z_w, z_b, z_b_next), z_b_next

    def pi(self, z_w: Tensor, z_b: Tensor, g: Tensor) -> tuple[Tensor, Tensor]:
        """Mean before the tanh, and the log standard deviation."""
        mu, log_std = self.actor(torch.cat((z_w, z_b, g), -1)).chunk(2, -1)
        return mu, log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)

    def act_mean(self, z_w: Tensor, z_b: Tensor, g: Tensor) -> Tensor:
        return torch.tanh(self.pi(z_w, z_b, g)[0])

    def act_sample(self, z_w: Tensor, z_b: Tensor, g: Tensor, gen: torch.Generator,
                   count: int | None = None) -> tuple[Tensor, Tensor]:
        """A tanh Gaussian sample and its log probability. With `count`, the output gets a new
        axis of that size before the last one."""
        mu, log_std = self.pi(z_w, z_b, g)
        if count is not None:
            mu = mu.unsqueeze(-2).expand(*mu.shape[:-1], count, ACT)
            log_std = log_std.unsqueeze(-2).expand_as(mu)
        eps = torch.randn(mu.shape, generator=gen, device=mu.device)
        pre = mu + log_std.exp() * eps
        a = torch.tanh(pre)
        logp = (-0.5 * eps ** 2 - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
        logp = logp - (2 * (math.log(2.0) - pre - torch.nn.functional.softplus(-2 * pre))).sum(-1)
        return a, logp

    def q(self, z_w: Tensor, z_b: Tensor, g: Tensor, action: Tensor) -> Tensor:
        """All heads, [..., HEADS]."""
        x = torch.cat((z_w, z_b, g, action), -1)
        return self.critic(x.reshape(-1, x.shape[-1])).reshape(*x.shape[:-1], HEADS)

    def score(self, z_w: Tensor, z_b: Tensor, g: Tensor, action: Tensor, lcb: float) -> Tensor:
        """Critic mean minus `lcb` standard deviations over the heads."""
        q = self.q(z_w, z_b, g, action)
        return q.mean(-1) - lcb * q.std(-1)
