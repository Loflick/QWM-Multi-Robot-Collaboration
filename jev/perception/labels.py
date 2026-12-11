"""Labels for team scenes (jev/DESIGN.md section 6.5, jev/LOGAN.md section 3.3).

labels(scene, scene_prev, k, grid) -> dict. scene_prev is the scene one step (0.1 s) before.
grid is 16 (DINOv2 ViT-S/14) or 14 (SigLIP B/16).

Objects are ordered: payload, robots, movers. Positions and velocities are relative to robot k.
The patch type comes from the same signed distances as the image (render.layers). Rule "cover"
(the default): the object that covers the most of the patch. Rule "centre" (the first spec): the
object on top at the patch centre. Robot k itself counts as none (type 0).
"""
from __future__ import annotations

import torch
from torch import Tensor

from render import DT, PIXELS, layers, pixel_points

NONE, PAYLOAD, TEAMMATE, MOVER = 0, 1, 2, 3
MAX_STEP = 0.5  # metres; more in one step means an episode reset
COVER_SAMPLES = 4  # points per patch side for the rule "cover"


def positions(scene: dict) -> Tensor:
    """Object positions [E, 1 + K + M, 2]: payload centre, robots, movers."""
    return torch.cat((scene["payload"][:, None, :2], scene["robot_pos"], scene["mover_pos"]), 1)


def top_owner(scene: dict, k: int, coords: Tensor, n_rob: int) -> Tensor:
    """Object index of the top drawn object at each image point [E, N]; -1 for none or robot k."""
    p = pixel_points(scene, k, coords)
    owner = torch.full(p.shape[:2], -1, dtype=torch.long, device=p.device)
    for kind, j, sd, drawn in layers(scene, k, p):
        hit = (sd < 0) & drawn[:, None]
        idx = {"payload": 0, "mover": 1 + n_rob + j, "self": -1}.get(kind, 1 + j)
        owner = torch.where(hit, idx, owner)
    return owner


def patch_owner(scene: dict, k: int, grid: int, rule: str, n_rob: int) -> Tensor:
    """Owner of each patch [E, G*G], row major; -1 for none.

    rule "cover" (the default, decided by Logan on 2026-12-11): the object that covers the most of
    COVER_SAMPLES x COVER_SAMPLES points in the patch; none only if no object covers a point.
    Small objects then keep a patch.
    rule "centre": the top object at the patch centre (the first spec, LOGAN.md section 3.3). It
    leaves 35 to 48 percent of the seen teammates without a patch (README.md, task 1).
    """
    dev = scene["payload"].device
    s = {"centre": 1, "cover": COVER_SAMPLES}.get(rule)
    if s is None:
        raise ValueError(f"rule must be 'centre' or 'cover', got {rule!r}.")
    step = PIXELS / grid
    a = (torch.arange(grid * s, device=dev, dtype=torch.float32) + 0.5) * step / s
    col, row = torch.meshgrid(a, a, indexing="xy")
    owner = top_owner(scene, k, torch.stack((col, row), -1).reshape(-1, 2), n_rob)
    if s == 1:
        return owner
    e, n_obj = owner.shape[0], positions(scene).shape[1]
    owner = owner.reshape(e, grid, s, grid, s).permute(0, 1, 3, 2, 4).reshape(e, grid * grid, s * s)
    counts = torch.nn.functional.one_hot(owner + 1, n_obj + 1)[..., 1:].sum(2)  # [E, G*G, objects]
    best = counts.argmax(-1)
    return torch.where(counts.amax(-1) > 0, best, torch.full_like(best, -1))


def labels(scene: dict, scene_prev: dict, k: int, grid: int, rule: str = "cover") -> dict[str, Tensor]:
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

    e, dev = pos.shape[0], pos.device
    owner = patch_owner(scene, k, grid, rule, n_rob)  # [E, G*G], -1 is none
    kinds = torch.cat((torch.tensor([PAYLOAD]), torch.full((n_rob,), TEAMMATE),
                       torch.full((pos.shape[1] - 1 - n_rob,), MOVER))).to(dev)
    ptype = torch.where(owner >= 0, kinds[owner.clamp(min=0)], torch.zeros_like(owner))
    owner = owner.clamp(min=0)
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
