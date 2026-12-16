"""Draft penalties of the task Deliver: one for each label that has one (jev/LABELS.md decision 10).

jev/design/STUCK_PILOT.md is the specification. A penalty gives each candidate action a cost in
metres from the predicted poses of the robot. It reads the observation row of the robot, the wall
boxes, and three sizes. It reads no state of the simulator that the robot does not observe.

The penalties are a draft of Claude for a pilot. The persons write the penalties of the task card.
"""

from __future__ import annotations

import torch
from torch import Tensor

from jev.workshop.hook import Poses, SceneView, Valid
from qwm.workshop_tasks.deliver import LOCAL_DIM, MAX_CRATES

MARGIN_M = 0.2  # the free gap that the robot and a crate that it grips keep to a wall, a pillar, and the edge
GOAL = 5  # column of local: the goal minus the robot, 2 values
CRATES = 9  # column of local: 5 values for each crate; the first 2 are the crate minus the robot
HELD = CRATES + 5 * MAX_CRATES  # column of local: the one-hot of the held crate


def free_gap(view: SceneView, points: Tensor, radius: float, pillars: Tensor) -> Tensor:
    """Return [E, n, k]: the free distance of a disc at points [E, n, k, 2] to the nearest wall, pillar, or edge.

    pillars is [E, P, 2] in m. A point inside a wall has the gap -radius."""
    p = points[..., None, :]
    edge = view.arena_half - points.abs().amax(dim=-1, keepdim=True)
    outside = torch.maximum(view.walls[:, :2] - p, p - view.walls[:, 2:]).clamp(min=0.0)
    wall = torch.linalg.vector_norm(outside, dim=-1)
    pillar = torch.linalg.vector_norm(p - pillars[:, None, None], dim=-1) - view.pillar_radius
    return torch.cat((edge, wall, pillar), dim=-1).amin(dim=-1) - radius


def pillars_of(view: SceneView) -> Tensor:
    """Return [E, P, 2]: the pillars in m, from the columns of local after the columns of Deliver."""
    columns = view.local[:, LOCAL_DIM:]
    if columns.shape[1] % 2:
        raise ValueError(f"The observation row has {columns.shape[1]} columns after the {LOCAL_DIM} columns of Deliver, "
                         "and a pillar has 2. The penalty gave no cost. Use it with the task Deliver only.")
    return view.pose[:, None, :2] + columns.reshape(len(columns), -1, 2) * view.arena_half


def held_crate(view: SceneView, poses: Poses) -> Tensor:
    """Return [E, n, k, 2]: the predicted place of the gripped crate. It turns with the body as a rigid part."""
    rel = view.local[:, CRATES:HELD].reshape(-1, MAX_CRATES, 5)[..., :2] * view.arena_half  # [E, N, 2]
    offset = (view.local[:, HELD:HELD + MAX_CRATES, None] * rel).sum(dim=1)[:, None, None, :]  # the held crate
    turn = poses[..., 2] - view.pose[:, None, None, 2]
    cos, sin = torch.cos(turn), torch.sin(turn)
    turned = torch.stack((cos * offset[..., 0] - sin * offset[..., 1], sin * offset[..., 0] + cos * offset[..., 1]), dim=-1)
    return poses[..., :2] + turned


def door_term(view: SceneView, poses: Poses) -> Tensor:
    """Return [E, n]: the distance to the door point when the goal is beyond the wall, else 0."""
    count = view.walls.shape[0]
    if count == 0:
        return poses.new_zeros(poses.shape[:2])
    if count != 2:
        raise ValueError(f"The wall map has {count} boxes. The door term knows one wall with one door, which is 2 boxes. "
                         "The penalty gave no cost. Write the door term for this wall map.")
    low, high = view.walls[:, 0].min(), view.walls[:, 2].max()  # the two faces of the wall
    door_y = 0.5 * (view.walls[:, 1].max() + view.walls[:, 3].min())  # the middle of the gap of the two boxes
    here = view.pose[:, 0]
    goal = here + view.local[:, GOAL] * view.arena_half
    side = (goal > high).to(here.dtype) - (goal < low).to(here.dtype)  # 0: the goal is in the band of the wall
    face = torch.where(side > 0, high, low)
    on = (side != 0) & (side * (here - face) < 0)  # the centre of the robot is not yet beyond that face
    point = torch.stack((face + side * (view.body.radius + MARGIN_M), door_y.expand_as(face)), dim=-1)
    way = torch.linalg.vector_norm(poses[:, :, -1, :2] - point[:, None, :], dim=-1)
    return torch.where(on[:, None], way, torch.zeros_like(way))


def stuck(view: SceneView, poses: Poses, valid: Valid) -> Tensor:
    """Cost [E, n] in m: the way to the door when the goal is beyond the wall, and the missing free gap.

    The hook gives the last valid pose after an end in the look-ahead, so `valid` is not read."""
    pillars = pillars_of(view)
    short = MARGIN_M - free_gap(view, poses[..., :2], view.body.radius, pillars)
    if view.body.handle == "grip":  # a towed crate follows the body; the draft does not predict it
        crate = MARGIN_M - free_gap(view, held_crate(view, poses), view.crate_radius, pillars)
        short = torch.where(view.held[:, None, None], torch.maximum(short, crate), short)
    return short.clamp(min=0.0).amax(dim=-1) + door_term(view, poses)


PENALTIES = {"stuck": stuck}
