"""CPU tests of render.py and labels.py (jev/LOGAN.md section 3.4).

Run from the repository root: python -m pytest jev/perception/test_render_labels.py
"""
from __future__ import annotations

import math
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

from labels import MOVER, labels, positions  # noqa: E402
from render import DT, PIXELS, SCALE_LOCAL, render_crop  # noqa: E402


def scene(robot_pos, mover_pos=(), mover_vel=None, radius=0.3, types=(0, 1, 2), payload=(2.0, 0.0, 0.0)):
    """One scene (E = 1) where every robot sees every object."""
    k, m = len(types), len(mover_pos)
    return {
        "payload": torch.tensor([payload], dtype=torch.float32),
        "robot_pos": torch.tensor([robot_pos], dtype=torch.float32),
        "robot_type": torch.tensor(types),
        "mover_pos": torch.tensor([list(mover_pos)], dtype=torch.float32).reshape(1, m, 2),
        "mover_vel": torch.tensor([mover_vel or [[0.0, 0.0]] * m], dtype=torch.float32).reshape(1, m, 2),
        "mover_radius": torch.full((1, m), radius),
        "seen_payload": torch.ones(1, k, dtype=torch.bool),
        "seen_robot": torch.ones(1, k, k, dtype=torch.bool),
        "seen_mover": torch.ones(1, k, m, dtype=torch.bool),
    }


ROBOTS = [[0.0, 0.0], [-1.5, 1.0], [0.0, -4.0]]


def test_subpixel_motion_changes_image():
    a = scene(ROBOTS, mover_pos=[[1.0, 1.0]])
    b = scene(ROBOTS, mover_pos=[[1.0 + 1.0 / SCALE_LOCAL, 1.0]])
    assert not torch.equal(render_crop(a, 0), render_crop(b, 0))


def test_unseen_object_is_not_drawn():
    a = scene(ROBOTS, mover_pos=[[1.0, 1.0]])
    b = scene(ROBOTS, mover_pos=[[1.0, 1.0]])
    b["seen_mover"][:] = False
    empty = scene(ROBOTS)
    empty["mover_pos"], empty["mover_vel"], empty["mover_radius"] = (
        torch.zeros(1, 0, 2), torch.zeros(1, 0, 2), torch.zeros(1, 0))
    empty["seen_mover"] = torch.zeros(1, 3, 0, dtype=torch.bool)
    assert not torch.equal(render_crop(a, 0), render_crop(b, 0))
    assert torch.equal(render_crop(b, 0), render_crop(empty, 0))
    lab = labels(b, b, 0, 16)
    assert not lab["obj_visible"][0, -1]
    assert not (lab["patch_type"] == MOVER).any()


def test_own_entry_not_visible():
    a = scene(ROBOTS)
    lab = labels(a, a, 1, 16)
    assert not lab["obj_visible"][0, 2]  # robot 1 is entry 1 + 1
    assert lab["obj_visible"][0, 1]


@pytest.mark.parametrize("grid", [14, 16])
@pytest.mark.parametrize("centre", [(1.0, 1.0), (-1.3, 0.7), (0.37, -1.81)])
def test_mover_patch_count_matches_area(grid, centre):
    r = 0.8
    a = scene(ROBOTS, mover_pos=[list(centre)], radius=r)
    count = int((labels(a, a, 0, grid, rule="centre")["patch_type"] == MOVER).sum())
    patch_m = PIXELS / grid / SCALE_LOCAL
    area = math.pi * r * r / patch_m**2
    row = 2 * r / patch_m  # patches across the disc
    assert abs(count - area) <= row, (count, area, row)


def test_static_object_velocity_is_minus_own():
    prev = scene(ROBOTS, mover_pos=[[1.0, 1.0]])
    now = scene([[0.1, -0.05], [-1.5, 1.0], [0.0, -4.0]], mover_pos=[[1.0, 1.0]])
    lab = labels(now, prev, 0, 16)
    own = torch.tensor([1.0, -0.5])
    assert torch.allclose(lab["own_vel"][0], own, atol=1e-5)
    for i in (0, 2, 3, 4):  # payload, robot 1, robot 2, mover
        assert torch.allclose(lab["obj_vel"][0, i], -own, atol=1e-5)


def test_patch_velocity_of_moving_mover():
    prev = scene(ROBOTS, mover_pos=[[1.0, 1.0]], radius=0.6)
    now = scene(ROBOTS, mover_pos=[[1.1, 1.0]], radius=0.6)
    lab = labels(now, prev, 0, 16)
    mask = lab["patch_type"][0] == MOVER
    assert mask.any()
    v = lab["patch_vel"][0][mask]
    assert torch.allclose(v, torch.tensor([1.0, 0.0]).expand_as(v), atol=1e-4)
    assert (lab["patch_vel"][0][lab["patch_type"][0] == 0] == 0).all()


def test_reset_raises():
    prev = scene(ROBOTS)
    now = scene([[0.0, 0.0], [-1.5, 1.0], [3.0, 3.0]])
    with pytest.raises(ValueError):
        labels(now, prev, 0, 16)


def test_same_input_same_output():
    a = scene(ROBOTS, mover_pos=[[1.0, 1.0], [-2.0, 0.5]])
    assert torch.equal(render_crop(a, 0), render_crop(a, 0))
    assert torch.equal(render_crop(a, 2), render_crop(a, 2))
    la, lb = labels(a, a, 0, 14), labels(a, a, 0, 14)
    assert all(torch.equal(la[key], lb[key]) for key in la)


def test_crop_range_and_scout():
    a = scene(ROBOTS, mover_pos=[[1.0, 1.0]])
    img = render_crop(a, 0)
    assert img.shape == (1, 3, PIXELS, PIXELS) and img.dtype == torch.float32
    assert 0 <= img.min() and img.max() <= 1
    scout = render_crop(a, 2)  # the full arena: no dark outside area except the edge pixels
    assert (scout[0, :, 2:-2, 2:-2] > 0.15).any(0).all()


def test_env_mover_velocity_agrees():
    """On the 2d env, the position difference of a mover equals mover_vel, except after a bounce."""
    sys.path.insert(0, ROOT)
    from qwm.env import EnvConfig, TransportEnv

    env = TransportEnv(64, device="cpu", cfg=EnvConfig(num_movers=4, mover_speed=(0.9, 1.5)), seed=0)
    env.reset()
    agree, total = 0, 0
    for _ in range(20):
        prev = {key: v.clone() for key, v in env.state().items()}
        env.step(torch.zeros(64, env.num_robots, 3))
        now = env.state()
        keep = ((positions(now) - positions(prev)).norm(dim=-1) < 0.5).all(-1)  # no reset
        diff = (now["mover_pos"] - prev["mover_pos"]) / DT
        good = ((diff - now["mover_vel"]).norm(dim=-1) < 1e-3)[keep]
        agree += int(good.sum())
        total += good.numel()
        pick = lambda s: {key: (v if key == "robot_type" else v[keep]) for key, v in s.items()}  # noqa: E731
        lab = labels(pick(now), pick(prev), 0, 16)
        assert lab["obj_vel"].isfinite().all()
    assert agree / total > 0.95, (agree, total)


def test_cover_rule_keeps_small_teammate():
    """A teammate between patch centres has no patch under "centre" and one or more under "cover"."""
    from labels import TEAMMATE

    step_m = PIXELS / 16 / SCALE_LOCAL
    corner = [8 * step_m - 3 * step_m, 0.0]  # on a patch corner line, x between two centres
    a = scene([[0.0, 0.0], corner, [0.0, -4.0]], types=(0, 0, 2))
    a["robot_pos"][0, 1, 1] = 3 * step_m  # y on a patch edge too
    centre = labels(a, a, 0, 16, rule="centre")["patch_type"]
    cover = labels(a, a, 0, 16)["patch_type"]  # the default
    assert not (centre == TEAMMATE).any()
    assert 1 <= int((cover == TEAMMATE).sum()) <= 4


@pytest.mark.parametrize("grid", [14, 16])
def test_cover_rule_area(grid):
    r = 0.8
    a = scene(ROBOTS, mover_pos=[[1.0, 1.0]], radius=r)
    count = int((labels(a, a, 0, grid, rule="cover")["patch_type"] == MOVER).sum())
    patch_m = PIXELS / grid / SCALE_LOCAL
    area = math.pi * r * r / patch_m**2
    ring = 2 * math.pi * r / patch_m  # each patch the edge crosses counts
    assert area <= count <= area + ring + 4, (count, area, ring)


def test_cover_rule_unknown_raises():
    a = scene(ROBOTS)
    with pytest.raises(ValueError):
        labels(a, a, 0, 16, rule="area")
