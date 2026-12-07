"""Reference renderer for the gate. CPU tested. A pure function of the state tensors.

render(box, robot, form, cfg) -> [N, 3, 224, 224] float32 in [0, 1]. Top-down, fixed camera, the
full arena. Each shape is drawn from its signed distance with a soft edge of one pixel, so a
motion below one pixel still changes the image. The goal is never drawn.
"""
from __future__ import annotations

import torch
from torch import Tensor

from lgt.sim import FORMS, SimConfig

PIXELS = 224
BACKGROUND, BOX, STRIPE = 0.92, 0.20, 0.75
BODY = {"pusher": (0.85, 0.15, 0.15), "gripper": (0.15, 0.25, 0.85)}


def render(box: Tensor, robot: Tensor, form: str, cfg: SimConfig = SimConfig(), pixels: int = PIXELS) -> Tensor:
    if form not in FORMS:
        raise ValueError(f"form must be one of {FORMS}, got {form!r}.")
    if box.dim() != 2 or box.shape[1] != 3 or robot.shape != (box.shape[0], 2):
        raise ValueError(f"box must be [N, 3] and robot [N, 2], got {tuple(box.shape)} and {tuple(robot.shape)}.")
    n, dev = box.shape[0], box.device
    axis = (torch.arange(pixels, device=dev) + 0.5) / pixels * 2 * cfg.arena_half - cfg.arena_half
    gx, gy = torch.meshgrid(axis, axis, indexing="xy")
    p = torch.stack((gx, gy), -1)[None]                      # [1, P, P, 2]
    soft = 2 * cfg.arena_half / pixels                        # one pixel in metres
    d = p - box[:, None, None, :2]
    c, s = torch.cos(box[:, 2])[:, None, None], torch.sin(box[:, 2])[:, None, None]
    lx, ly = d[..., 0] * c + d[..., 1] * s, -d[..., 0] * s + d[..., 1] * c
    m_box = (0.5 - torch.maximum(lx.abs() - cfg.box_hx, ly.abs() - cfg.box_hy) / soft).clamp(0, 1)
    m_stripe = m_box * ((lx - (cfg.box_hx - 0.2)) / soft + 0.5).clamp(0, 1)   # marks the +x face
    dr = p - robot[:, None, None, :]
    if form == "pusher":
        sd = dr.norm(dim=-1) - cfg.robot_radius
    else:
        sd = torch.maximum(dr[..., 0].abs(), dr[..., 1].abs()) - cfg.robot_radius
    m_robot = (0.5 - sd / soft).clamp(0, 1)
    img = torch.full((n, pixels, pixels, 3), BACKGROUND, device=dev)
    img = img * (1 - m_box[..., None]) + BOX * m_box[..., None]
    img = img * (1 - m_stripe[..., None]) + STRIPE * m_stripe[..., None]
    img = img * (1 - m_robot[..., None]) + torch.tensor(BODY[form], device=dev) * m_robot[..., None]
    return img.permute(0, 3, 1, 2).contiguous()
