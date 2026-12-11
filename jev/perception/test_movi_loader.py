"""Test of movi_loader.py on the downloaded validation files (skipped when they are missing).

Run in jev/perception/env_baselines, from the repository root:
    jev/perception/env_baselines/.venv/Scripts/python -m pytest jev/perception/test_movi_loader.py
MOVI_DIR is the folder that holds tfds/ (default: ../jev_external/movi next to the repository).
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from movi_loader import load_clip, rate, records, scene  # noqa: E402

MOVI_DIR = os.environ.get("MOVI_DIR", os.path.join(HERE, "..", "..", "..", "jev_external", "movi"))


def first_file(variant: str) -> str:
    files = sorted(glob.glob(os.path.join(MOVI_DIR, "tfds", variant, "256x256", "1.0.0", "*-validation.tfrecord-*")))
    if not files:
        pytest.skip(f"no {variant} validation file in {MOVI_DIR}")
    return files[0]


def videos(variant: str, n: int = 5) -> list[dict]:
    out = []
    for rec in records(first_file(variant)):
        out.append(rec)
        if len(out) == n:
            break
    return out


@pytest.mark.parametrize("variant", ["movi_a", "movi_e"])
def test_clip_shapes_and_masks(variant):
    rec = videos(variant, 1)[0]
    clip = load_clip(rec, start=3, n_frames=4)
    k = int(rec["metadata/num_instances"][0])
    assert clip["frames"].shape == (4, 256, 256, 3) and clip["frames"].dtype == np.uint8
    assert clip["masks"].shape == (4, k, 256, 256)
    assert clip["masks"].sum(1).max() <= 1  # one object per pixel
    vis = np.array(rec["instances/visibility"]).reshape(k, -1)[:, 3:7].T
    assert np.array_equal(clip["masks"].sum((2, 3)), vis)
    for key in ("vel_cam", "vel_cam_translation", "vel_cam_full", "vel_world"):
        assert clip[key].shape == (4, k, 3) and np.isfinite(clip[key]).all()
    assert np.array_equal(clip["vel_cam"], clip["vel_cam_full"])  # the label is the full form


@pytest.mark.parametrize("variant", ["movi_a", "movi_e"])
def test_velocity_is_units_per_second_world(variant):
    errs = []
    for rec in videos(variant):
        s = scene(rec)
        fd = (s["positions"][:, 2:] - s["positions"][:, :-2]) * 6.0  # central difference at 12 fps
        v = s["velocities"][:, 1:-1]
        moving = np.linalg.norm(v, axis=-1) > 0.5
        errs.append(np.linalg.norm(fd - v, axis=-1)[moving] / np.linalg.norm(v, axis=-1)[moving])
    # Measured 0.02 (A) and 0.04 (E). A unit per frame would be off by a factor of 12.
    assert np.median(np.concatenate(errs)) < 0.15


def test_static_camera_forms_agree():
    for rec in videos("movi_a"):
        s = scene(rec)
        assert np.abs(s["camera_velocities"]).max() < 1e-4
        assert np.allclose(s["vel_cam_translation"], s["vel_cam_full"], atol=1e-4)


def test_moving_camera_full_form_matches_image_motion():
    """vel_cam_full equals the rate of the camera frame position; the translation form does not."""
    full, trans = [], []
    for rec in videos("movi_e"):
        s = scene(rec)
        fd = np.stack([rate(p) for p in s["pos_cam"]])[:, 1:-1]
        full.append(np.linalg.norm(fd - s["vel_cam_full"][:, 1:-1], axis=-1).ravel())
        trans.append(np.linalg.norm(fd - s["vel_cam_translation"][:, 1:-1], axis=-1).ravel())
    full, trans = np.median(np.concatenate(full)), np.median(np.concatenate(trans))
    assert full < 0.5 * trans, (full, trans)


def test_forward_flow_follows_objects():
    """The mean flow over a mask equals the image motion of the object centre (about 1 px)."""
    errs = []
    for rec in videos("movi_a", 4):
        k = int(rec["metadata/num_instances"][0])
        ip = np.array(rec["instances/image_positions"]).reshape(k, -1, 2) * 256  # (col, row)
        for start in (0, 10):
            clip = load_clip(rec, start, 2)
            for i in range(k):
                m = clip["masks"][0, i]
                d = ip[i, start + 1] - ip[i, start]
                if m.sum() >= 100 and np.linalg.norm(d) >= 1:
                    errs.append(np.linalg.norm(clip["forward_flow"][0][m].mean(0) - d))
    assert len(errs) > 5 and np.median(errs) < 2.0, (len(errs), np.median(errs))
