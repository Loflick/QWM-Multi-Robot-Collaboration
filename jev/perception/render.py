"""Renderer for team scenes (jev/DESIGN.md section 6.4, jev/LOGAN.md section 3.2).

render_crop(scene, k) -> [E, 3, 224, 224] float32 in [0, 1].

A scene is a dict of plain tensors (the keys of env.state(), LOGAN.md section 3.1). Each shape is
drawn from its signed distance with a soft edge of one pixel, as in lgt/reference/render.py, so a
motion below one pixel still changes the image. The goal is never drawn.

Image axes: column = +x, row = +y (row 0 is the lowest y), as in lgt/reference/render.py.
"""
from __future__ import annotations

import torch
from torch import Tensor

# Geometry of the task (qwm/env.py EnvConfig)
ARENA_HALF = 5.0
PAYLOAD_HX, PAYLOAD_HY = 0.8, 0.4
ROBOT_RADIUS = 0.2
DT = 0.1

# Camera
PIXELS = 224
SCALE_LOCAL = 37.0  # pixels per metre, pusher and gripper
SCALE_SCOUT = 22.4  # pixels per metre, full arena
TYPE_PUSHER, TYPE_GRIPPER, TYPE_SCOUT = 0, 1, 2

# Look (the shift set "look" changes these)
STRIPE_DEPTH = 0.2  # metres, marks the +x face
BACKGROUND = (0.92, 0.92, 0.92)
OUTSIDE = (0.10, 0.10, 0.12)
PAYLOAD = (0.20, 0.20, 0.20)
STRIPE = (0.75, 0.75, 0.75)
TYPE_COLOUR = {
    TYPE_PUSHER: (0.85, 0.15, 0.15),
    TYPE_GRIPPER: (0.15, 0.25, 0.85),
    TYPE_SCOUT: (0.15, 0.65, 0.25),
}
MOVER = (0.95, 0.60, 0.05)
SQUARE_TYPES = (TYPE_GRIPPER,)  # drawn as a square; the others as a disc


def scale_of(robot_type: int) -> float:
    return SCALE_SCOUT if robot_type == TYPE_SCOUT else SCALE_LOCAL


def pixel_points(scene: dict, k: int, coords: Tensor) -> Tensor:
    """World points [E, N, 2] for image coordinates coords [N, 2] (column, row) in pixels."""
    rtype = int(scene["robot_type"][k])
    s = scale_of(rtype)
    off = (coords - PIXELS / 2) / s  # metres from the image centre
    if rtype == TYPE_SCOUT:
        centre = torch.zeros_like(scene["robot_pos"][:, k])  # fixed camera on the arena centre
    else:
        centre = scene["robot_pos"][:, k]
    return centre[:, None, :] + off[None]


def pixel_grid(device) -> Tensor:
    """Centres of all pixels, [P*P, 2] as (column, row)."""
    a = torch.arange(PIXELS, device=device, dtype=torch.float32) + 0.5
    col, row = torch.meshgrid(a, a, indexing="xy")
    return torch.stack((col, row), -1).reshape(-1, 2)


def payload_sdf(scene: dict, p: Tensor) -> tuple[Tensor, Tensor]:
    """Signed distance to the payload, and the local x of each point. p: [E, N, 2]."""
    pay = scene["payload"]
    d = p - pay[:, None, :2]
    c, s = torch.cos(pay[:, 2])[:, None], torch.sin(pay[:, 2])[:, None]
    lx, ly = d[..., 0] * c + d[..., 1] * s, -d[..., 0] * s + d[..., 1] * c
    return torch.maximum(lx.abs() - PAYLOAD_HX, ly.abs() - PAYLOAD_HY), lx


def robot_sdf(scene: dict, p: Tensor, j: int) -> Tensor:
    d = p - scene["robot_pos"][:, j][:, None, :]
    if int(scene["robot_type"][j]) in SQUARE_TYPES:
        return torch.maximum(d[..., 0].abs(), d[..., 1].abs()) - ROBOT_RADIUS
    return d.norm(dim=-1) - ROBOT_RADIUS


def mover_sdf(scene: dict, p: Tensor, m: int) -> Tensor:
    d = p - scene["mover_pos"][:, m][:, None, :]
    return d.norm(dim=-1) - scene["mover_radius"][:, m][:, None]


def layers(scene: dict, k: int, p: Tensor) -> list[tuple[str, int, Tensor, Tensor]]:
    """Objects in draw order (bottom first): (kind, index, signed distance [E, N], drawn [E])."""
    out = [("payload", 0, payload_sdf(scene, p)[0], scene["seen_payload"][:, k])]
    for m in range(scene["mover_pos"].shape[1]):
        out.append(("mover", m, mover_sdf(scene, p, m), scene["seen_mover"][:, k, m]))
    for j in range(scene["robot_pos"].shape[1]):
        if j != k:
            out.append(("teammate", j, robot_sdf(scene, p, j), scene["seen_robot"][:, k, j]))
    every = torch.ones_like(scene["seen_payload"][:, k])
    out.append(("self", k, robot_sdf(scene, p, k), every))
    return out


def _paint(img: Tensor, mask: Tensor, colour) -> Tensor:
    c = torch.tensor(colour, device=img.device, dtype=img.dtype)
    return img * (1 - mask[..., None]) + c * mask[..., None]


def render_crop(scene: dict, k: int) -> Tensor:
    """The image of robot k for each scene, [E, 3, 224, 224]."""
    e, dev = scene["payload"].shape[0], scene["payload"].device
    p = pixel_points(scene, k, pixel_grid(dev))  # [E, P*P, 2]
    soft = 1.0 / scale_of(int(scene["robot_type"][k]))  # one pixel in metres

    def mask(sd: Tensor) -> Tensor:
        return (0.5 - sd / soft).clamp(0, 1)

    img = torch.empty(e, PIXELS * PIXELS, 3, device=dev).copy_(torch.tensor(BACKGROUND, device=dev))
    out_sd = ARENA_HALF - p.abs().amax(-1)  # inside is positive
    img = _paint(img, mask(out_sd), OUTSIDE)
    for kind, j, sd, drawn in layers(scene, k, p):
        m = mask(sd) * drawn[:, None].float()
        if kind == "payload":
            img = _paint(img, m, PAYLOAD)
            lx = payload_sdf(scene, p)[1]
            img = _paint(img, m * ((lx - (PAYLOAD_HX - STRIPE_DEPTH)) / soft + 0.5).clamp(0, 1), STRIPE)
        elif kind == "mover":
            img = _paint(img, m, MOVER)
        else:
            img = _paint(img, m, TYPE_COLOUR[int(scene["robot_type"][j])])
    return img.reshape(e, PIXELS, PIXELS, 3).permute(0, 3, 1, 2).contiguous()
