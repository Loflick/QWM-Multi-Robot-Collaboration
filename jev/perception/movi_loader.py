"""Loader for MOVi of Kubric (jev/LOGAN.md section 5). No TensorFlow: it reads the TFDS tfrecord
files with the `tfrecord` package (environment: jev/perception/env_baselines).

    for rec in records("<dir>/movi_e-validation.tfrecord-00000-of-00064"):
        clip = load_clip(rec, start=5, n_frames=3)

The facts behind it are in jev/perception/movi.md:
- velocities are in scene units per second, in the world frame (checked against positions);
- quaternions are (w, x, y, z); R maps camera to world; the camera looks along -Z;
- camera +X points to the image right, +Y to the image top (the README says "leftwards" for X).

Two forms of the velocity relative to the camera are given (jev/LITERATURE.md section 9, number 1).
"vel_cam" is the label: it is "vel_cam_full" (decision of Logan, 2026-12-11), because only that form
matches the motion that the image shows when the camera turns (movi.md section 4).
- "vel_cam_translation": R^T (v_object - v_camera). The camera motion as a translation only.
- "vel_cam_full": the time derivative of the object position in camera axes,
  R^T (v_object - v_camera) - w x p_cam, with w the angular velocity of the camera in its own axes.
  This is the motion that the image shows when the camera turns.
"""
from __future__ import annotations

import io
from collections.abc import Iterator

import numpy as np
from PIL import Image
from tfrecord import example_pb2
from tfrecord.reader import tfrecord_iterator

FPS = 12.0


def records(path: str) -> Iterator[dict]:
    """Each video of one tfrecord file as a dict of raw feature lists."""
    for raw in tfrecord_iterator(path):
        ex = example_pb2.Example()
        ex.ParseFromString(raw)
        yield {k: getattr(f, f.WhichOneof("kind")).value for k, f in ex.features.feature.items()}


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    """(w, x, y, z) [..., 4] to rotation matrices [..., 3, 3]."""
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def rate(x: np.ndarray) -> np.ndarray:
    """Time derivative along axis 0 at 12 fps: central difference, one sided at the two ends."""
    d = np.empty_like(x)
    d[1:-1] = (x[2:] - x[:-2]) * FPS / 2
    d[0] = (x[1] - x[0]) * FPS
    d[-1] = (x[-1] - x[-2]) * FPS
    return d


def _png(b: bytes) -> np.ndarray:
    return np.array(Image.open(io.BytesIO(b)))


def scene(rec: dict) -> dict:
    """Per video arrays: positions, velocities, camera pose and motion, all frames."""
    n, k = int(rec["metadata/num_frames"][0]), int(rec["metadata/num_instances"][0])
    pos = np.array(rec["instances/positions"], np.float64).reshape(k, n, 3)
    vel = np.array(rec["instances/velocities"], np.float64).reshape(k, n, 3)
    cam_pos = np.array(rec["camera/positions"], np.float64).reshape(n, 3)
    rot = quat_to_rot(np.array(rec["camera/quaternions"], np.float64).reshape(n, 4))  # camera to world
    cam_vel = rate(cam_pos)
    omega_skew = np.einsum("tji,tjk->tik", rot, rate(rot))  # R^T dR/dt, camera axes
    omega = np.stack([omega_skew[:, 2, 1], omega_skew[:, 0, 2], omega_skew[:, 1, 0]], -1)
    p_cam = np.einsum("tji,ktj->kti", rot, pos - cam_pos[None])
    v_trans = np.einsum("tji,ktj->kti", rot, vel - cam_vel[None])
    v_full = v_trans - np.cross(omega[None], p_cam)
    return {"num_frames": n, "num_instances": k, "positions": pos, "velocities": vel,
            "camera_positions": cam_pos, "camera_rotations": rot, "camera_velocities": cam_vel,
            "camera_omega": omega, "pos_cam": p_cam, "vel_cam_translation": v_trans,
            "vel_cam_full": v_full, "visibility": np.array(rec["instances/visibility"]).reshape(k, n)}


def load_clip(rec: dict, start: int, n_frames: int = 2) -> dict:
    """Frames start .. start + n_frames - 1 of one video.

    frames [T, H, W, 3] uint8; masks [T, K, H, W] bool (instance i is segmentation id i + 1);
    vel_cam [T, K, 3], the label: equal to vel_cam_full. vel_cam_translation and vel_cam_full
    [T, K, 3] in scene units per second, camera axes;
    vel_world [T, K, 3]; visible [T, K] (visibility in pixels > 0);
    forward_flow [T, H, W, 2] in pixels from frame t to t + 1, as (dx to the right, dy down). The file
    stores (dy, dx) as uint16 with the range in metadata/forward_flow_range; the last frame is zero.
    """
    if not 2 <= n_frames <= 4:
        raise ValueError(f"n_frames must be 2 to 4, got {n_frames}.")
    s = scene(rec)
    if not 0 <= start <= s["num_frames"] - n_frames:
        raise ValueError(f"start must be in 0 .. {s['num_frames'] - n_frames}, got {start}.")
    t = slice(start, start + n_frames)
    frames = np.stack([_png(b) for b in rec["video"][t]])
    seg = np.stack([_png(b) for b in rec["segmentations"][t]])
    seg = seg[..., 0] if seg.ndim == 4 else seg
    h, w = int(rec["metadata/height"][0]), int(rec["metadata/width"][0])
    lo, hi = rec["metadata/forward_flow_range"]
    raw = np.array(rec["forward_flow"], np.float32).reshape(s["num_frames"], h, w, 2)[t]
    flow = (raw / 65535 * (hi - lo) + lo)[..., ::-1].copy()
    ids = np.arange(1, s["num_instances"] + 1)
    masks = seg[:, None] == ids[None, :, None, None]
    return {
        "frames": frames,
        "masks": masks,
        "vel_cam": s["vel_cam_full"][:, t].transpose(1, 0, 2),
        "vel_cam_translation": s["vel_cam_translation"][:, t].transpose(1, 0, 2),
        "vel_cam_full": s["vel_cam_full"][:, t].transpose(1, 0, 2),
        "vel_world": s["velocities"][:, t].transpose(1, 0, 2),
        "visible": s["visibility"][:, t].T > 0,
        "camera_omega": s["camera_omega"][t],
        "forward_flow": flow,
    }
