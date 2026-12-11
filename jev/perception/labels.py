"""Labels for team scenes (jev/DESIGN.md section 6.5, jev/LOGAN.md section 3.3).

labels(scene, scene_prev, k, grid) -> dict. scene_prev is the scene one step (0.1 s) before.
grid is 16 (DINOv2 ViT-S/14) or 14 (SigLIP B/16).

Objects are ordered: payload, robots, movers. Positions and velocities are relative to robot k.
The patch type comes from the same signed distances as the image (render.layers), at the centre
of each patch; the object on top wins. A patch whose centre lies on robot k itself is type 0.
"""
from __future__ import annotations

import torch
from torch import Tensor

from render import DT, PIXELS, layers, pixel_points

NONE, PAYLOAD, TEAMMATE, MOVER = 0, 1, 2, 3
MAX_STEP = 0.5  # metres; more in one step means an episode reset
KIND_TYPE = {"payload": PAYLOAD, "teammate": TEAMMATE, "mover": MOVER, "self": NONE}


def positions(scene: dict) -> Tensor:
    """Object positions [E, 1 + K + M, 2]: payload centre, robots, movers."""
    return torch.cat((scene["payload"][:, None, :2], scene["robot_pos"], scene["mover_pos"]), 1)


def labels(scene: dict, scene_prev: dict, k: int, grid: int) -> dict[str, Tensor]:
    pos, prev = positions(scene), positions(scene_prev)
    step = (pos - prev).norm(dim=-1)
    if (step > MAX_STEP).any():
        raise ValueError(f"an object moved {step.max():.2f} m in one step (limit {MAX_STEP} m); "
                         "an episode reset lies between the two scenes.")
    n_rob = scene["robot_pos"].shape[1]
    vel = (pos - prev) / DT
    own_vel = vel[:, 1 + k]
    obj_pos = pos - pos[:, 1 + k : 2 + k]
    obj_vel = vel - own_vel[:, None]
    seen_rob = scene["seen_robot"][:, k].clone()
    seen_rob[:, k] = False
    obj_visible = torch.cat((scene["seen_payload"][:, k : k + 1], seen_rob, scene["seen_mover"][:, k]), 1)

    # Patch centres, then the top drawn object at each
    e, dev = pos.shape[0], pos.device
    a = (torch.arange(grid, device=dev, dtype=torch.float32) + 0.5) * PIXELS / grid
    col, row = torch.meshgrid(a, a, indexing="xy")
    p = pixel_points(scene, k, torch.stack((col, row), -1).reshape(-1, 2))
    ptype = torch.zeros(e, grid * grid, dtype=torch.long, device=dev)
    owner = torch.zeros(e, grid * grid, dtype=torch.long, device=dev)
    for kind, j, sd, drawn in layers(scene, k, p):
        hit = (sd < 0) & drawn[:, None]
        idx = {"payload": 0, "mover": 1 + n_rob + j}.get(kind, 1 + j)
        ptype = torch.where(hit, KIND_TYPE[kind], ptype)
        owner = torch.where(hit, idx, owner)
    pvel = torch.gather(obj_vel, 1, owner[..., None].expand(-1, -1, 2))
    pvel = pvel * (ptype > 0)[..., None]
    return {
        "own_vel": own_vel,
        "patch_type": ptype.reshape(e, grid, grid),
        "patch_vel": pvel.reshape(e, grid, grid, 2),
        "obj_visible": obj_visible,
        "obj_pos": obj_pos,
        "obj_vel": obj_vel,
    }
