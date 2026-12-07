"""Renderer tests. PLAN.md sections 4, 5.2 and 8."""
from __future__ import annotations

import inspect

import pytest
import torch

from lgt.render import render
from lgt.sim import SimConfig
from lgt.task import GoalTask


def _scene() -> tuple[torch.Tensor, torch.Tensor]:
    box = torch.tensor([[0.3, -0.2, 0.4], [-1.0, 0.5, -1.2]])
    robot = torch.tensor([[-1.5, 1.5], [1.2, -1.8]])
    return box, robot


def test_render_range_subpixel_forms() -> None:
    box, robot = _scene()
    img = render(box, robot, "pusher")
    assert img.shape == (2, 3, 224, 224) and img.dtype == torch.float32
    assert float(img.min()) >= 0.0 and float(img.max()) <= 1.0

    # One pixel is 6 m / 224 = 0.027 m. A shift of 0.01 m must still change the image.
    shifted = box.clone()
    shifted[:, 0] += 0.01
    assert not torch.equal(img, render(shifted, robot, "pusher"))

    gripper = render(box, robot, "gripper")
    assert (img - gripper).abs().amax(dim=(1, 2, 3)).min() > 0.1

    with pytest.raises(ValueError):
        render(box, robot, "walker")


def test_scene_image_has_no_goal(stub_backbone) -> None:
    assert "goal" not in inspect.signature(render).parameters
    task = GoalTask(4, "pusher", stub_backbone, SimConfig(), seed=0)
    feat = task.features().clone()
    task.sim.goal = -task.sim.goal + 0.5
    assert torch.equal(feat, task.features())
