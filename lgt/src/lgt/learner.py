"""The learner of PLAN.md section 5.5. One learner for each robot. Real transitions only.

The three arms differ in two detach calls and in nothing else:
  on    : the world model loss L_w shapes E_w; the cloning gradient reaches the encoders.
  off   : z_w is detached in L_w; the cloning gradient reaches the encoders.
  on_nc : as `on`, and the latents are detached in the cloning loss.
In every arm the critic gradient reaches the encoders, z_b is detached in both world model
terms, and the world model itself trains. The world model target is the live encoder on the
next observation, with a stop-gradient. The Polyak copies serve the critic bootstrap only.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.functional import mse_loss

from lgt.nets import ACT, HEADS, Nets

ARMS = ("on", "off", "on_nc")


@dataclass
class LearnerConfig:
    arm: str = "on"
    gamma: float = 0.99
    nstep: int = 5
    tau: float = 0.005
    lr: float = 3e-4
    batch: int = 256             # half offline, half online
    clone_weight: float = 1.0
    alpha_start: float = 0.1
    target_entropy: float = -float(ACT)


def masked_mean(x: Tensor, mask: Tensor) -> Tensor:
    mask = mask.float()
    while mask.dim() < x.dim():
        mask = mask.unsqueeze(-1)
    return (x * mask).sum() / (mask.expand_as(x).sum()).clamp(min=1.0)


class Learner:
    def __init__(self, nets: Nets, cfg: LearnerConfig, seed: int = 0) -> None:
        if cfg.arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}, got {cfg.arm!r}.")
        self.nets, self.cfg = nets, cfg
        self.target = copy.deepcopy(nets).requires_grad_(False)       # Polyak copies for the critic bootstrap
        dev = next(nets.parameters()).device
        self.log_alpha = torch.tensor(math.log(cfg.alpha_start), device=dev, requires_grad=True)
        self.gen = torch.Generator().manual_seed(int(seed))                     # bootstrap heads
        self.gen_dev = torch.Generator(device=dev).manual_seed(int(seed))       # actor samples
        self.opt = torch.optim.Adam(nets.parameters(), cfg.lr)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], cfg.lr)

    def losses(self, batch: dict[str, Tensor], offline: Tensor) -> dict[str, Tensor]:
        """Every loss term for one batch. `offline` [B] marks the rows of the offline buffer."""
        n, t, cfg = self.nets, self.target, self.cfg
        z_w, z_b, g = n.e_w(batch["feat"]), n.e_b(batch["proprio"]), n.e_w(batch["goal"])

        # Critic: n-step return on the recorded actions, bootstrap on two random target heads.
        with torch.no_grad():
            heads = torch.randperm(HEADS, generator=self.gen)[:2].to(z_w.device)
            q_boot = t.q(t.e_w(batch["boot_feat"]), t.e_b(batch["boot_proprio"]), t.e_w(batch["goal"]),
                         batch["boot_action"])[:, heads].mean(-1)
            q_target = (batch["ret"] + batch["disc"] * q_boot).clamp(0.0, 1.0)
        q = n.q(z_w, z_b, g, batch["action"])
        loss_q = masked_mean((q - q_target[:, None]) ** 2, batch["has_target"])

        # World model. z_b is detached in both terms in every arm. The arm decides for z_w.
        # The target comes from the live encoders, with a stop-gradient. The slow copies lag the live
        # encoders by more than one step of scene motion; with them the model was worse than "nothing
        # moves" (decision of 2026-12-07, PLAN.md section 15).
        with torch.no_grad():
            next_b, next_w = n.e_b(batch["next_proprio"]), n.e_w(batch["next_feat"])
        z_b_sg = z_b.detach()
        pred_b = n.f_b(z_b_sg, batch["action"])
        z_w_in = z_w.detach() if cfg.arm == "off" else z_w
        pred_w = n.f_w(z_w_in, z_b_sg, pred_b)
        loss_b, loss_w = mse_loss(pred_b, next_b), mse_loss(pred_w, next_w)

        # Cloning on the offline rows. In arm on_nc it trains the actor only.
        if cfg.arm == "on_nc":
            mean = n.act_mean(z_w.detach(), z_b.detach(), g.detach())
        else:
            mean = n.act_mean(z_w, z_b, g)
        loss_clone = masked_mean((mean - batch["action"]) ** 2, offline)

        # Actor: soft actor-critic term on detached latents. The critic gets no gradient from it.
        d_w, d_b, d_g = z_w.detach(), z_b.detach(), g.detach()
        a_pi, logp = n.act_sample(d_w, d_b, d_g, self.gen_dev)
        n.critic.requires_grad_(False)
        q_pi = n.q(d_w, d_b, d_g, a_pi).mean(-1)
        n.critic.requires_grad_(True)
        alpha = self.log_alpha.exp()
        loss_pi = (alpha.detach() * logp - q_pi).mean()
        loss_alpha = -(self.log_alpha * (logp.detach() + cfg.target_entropy)).mean()
        return {"q": loss_q, "wm_b": loss_b, "wm_w": loss_w, "clone": loss_clone, "pi": loss_pi, "alpha": loss_alpha,
                "q_mean": q.mean().detach(), "q_target": q_target.mean(), "alpha_value": alpha.detach(),
                "logp": logp.mean().detach()}

    def update(self, off: dict[str, Tensor], on: dict[str, Tensor]) -> dict[str, Tensor]:
        """One gradient step on an offline half and an online half. Returns detached scalars; the
        caller checks that they are finite when it logs them."""
        batch = {k: torch.cat((off[k], on[k])) for k in off}
        offline = torch.zeros(batch["ret"].shape[0], dtype=torch.bool, device=batch["ret"].device)
        offline[: off["ret"].shape[0]] = True
        out = self.losses(batch, offline)
        total = out["q"] + out["wm_b"] + out["wm_w"] + self.cfg.clone_weight * out["clone"] + out["pi"]
        self.opt.zero_grad(set_to_none=True)
        self.opt_alpha.zero_grad(set_to_none=True)
        (total + out["alpha"]).backward()
        self.opt.step()
        self.opt_alpha.step()
        with torch.no_grad():
            for p, q in zip(self.nets.parameters(), self.target.parameters()):
                q.lerp_(p, self.cfg.tau)
        return {k: v.detach() for k, v in out.items()}
