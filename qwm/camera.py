"""A batched top view of the workshop world (jev/design/CAMERA.md).

A task gives a draw list of shapes in metres. `render` turns it into pictures uint8 [E, H, W, 3] on
the device of the shapes, with no Python loop over scenes. Row 0 is the top (largest y). Column 0
is the left (smallest x). The camera reads no state and imports no task.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

KINDS = {"disc": 3, "ring": 4, "box": 4, "box_ring": 5, "segment": 5}  # columns of geom
MIN_LINE_PX = 1.5  # the smallest width of a ring, a box outline, or a segment, in pixels


def _rgb(code: str) -> tuple[int, int, int]:
    return int(code[1:3], 16), int(code[3:5], 16), int(code[5:7], 16)


COLOURS: dict[str, tuple[int, int, int]] = {
    name: _rgb(code)
    for name, code in (
        ("outside", "#2a2a2a"),
        ("floor", "#f4f4f4"),
        ("static", "#8a8a8a"),
        ("crate_0", "#257de0"),
        ("crate_1", "#f47230"),
        ("crate_2", "#00b894"),
        ("robot", "#191919"),
        ("arm", "#666666"),
        ("held_rim", "#191919"),
        ("gate", "#8e5a2b"),
        ("pad", "#c9a400"),
        ("mover", "#8e44ad"),
        ("mover_track", "#d0d0d0"),
        ("stage_0", "#c2c2c2"),
        ("stage_1", "#e0b000"),
        ("stage_2", "#2e9e44"),
        ("stage_3", "#7a1f1f"),
        ("timer", "#191919"),
        ("timer_back", "#d0d0d0"),
    )
}


@dataclass(frozen=True)
class Camera:
    pixels: int  # H = W. No default: question 4 of LABELS.md stays open.
    half_view: float  # metres from the world origin to the picture edge
    min_feature_px: float = 2.0
    max_pixels_per_call: int = 2**25

    def __post_init__(self) -> None:
        if isinstance(self.pixels, bool) or not isinstance(self.pixels, int) or self.pixels < 1:
            raise ValueError(f"Camera: pixels must be an int of 1 or more, got {self.pixels!r}. No camera was made. Pass a positive int.")
        if not (isinstance(self.half_view, (int, float)) and math.isfinite(self.half_view) and self.half_view > 0):
            raise ValueError(f"Camera: half_view must be positive and finite, got {self.half_view!r}. No camera was made. Pass the half width of the view in metres.")


@dataclass(frozen=True)
class Shapes:
    name: str  # used in error messages, for example "crates"
    kind: str  # a key of KINDS
    geom: Tensor  # float32 [E, n, KINDS[kind]]
    colour: Tensor  # uint8 [n, 3] or [E, n, 3]
    show: Tensor | None = None  # bool [E, n]; None shows all


DrawList = tuple[Shapes, ...]  # the order is the draw order, bottom first


def _boxes(rows: Iterable) -> tuple[tuple[float, float, float, float], ...]:
    return tuple(tuple(float(v) for v in row) for row in np.asarray(rows, dtype=np.float64).reshape(-1, 4))


@dataclass(frozen=True)
class SceneSpec:
    """The world geometry of one run. It is not a task, so it lives here."""

    arena_half: float
    crate_radius: float
    bay_tol: float
    pillar_radius: float
    body_radius: float
    body_reach: float
    body_handle: str  # "grip" or "tow"
    walls: tuple[tuple[float, float, float, float], ...]
    gates: tuple[tuple[float, float, float, float], ...]  # empty for Deliver

    def __post_init__(self) -> None:
        if self.body_handle not in ("grip", "tow"):
            raise ValueError(f"SceneSpec: body_handle must be 'grip' or 'tow', got {self.body_handle!r}. No spec was made. Pass a handle of the body table.")

    @classmethod
    def from_env(cls, env) -> SceneSpec:
        cfg, body = env.cfg, env.body
        gates = getattr(env, "gates", None)
        return cls(
            arena_half=float(cfg.arena_half),
            crate_radius=float(cfg.crate_radius),
            bay_tol=float(cfg.bay_tol),
            pillar_radius=float(cfg.pillar_radius),
            body_radius=float(body.radius),
            body_reach=float(body.reach),
            body_handle=str(body.handle),
            walls=_boxes(env.walls.detach().cpu().numpy()),
            gates=() if gates is None else _boxes(gates.detach().cpu().numpy()),
        )

    @classmethod
    def from_record(cls, record: Mapping) -> SceneSpec:
        keys = ("arena_half", "crate_radius", "bay_tol", "pillar_radius", "body_radius", "body_reach", "body_handle", "walls")
        missing = [k for k in keys if k not in record]
        if missing:
            raise ValueError(f"SceneSpec.from_record: the record has no keys {missing}. No spec was made. Pass a record that record_scenes.py wrote.")
        return cls(
            **{k: float(record[k]) for k in keys[:6]},
            body_handle=str(record["body_handle"]),
            walls=_boxes(record["walls"]),
            gates=_boxes(record["gates"]) if "gates" in record else (),
        )


# ---- validation ------------------------------------------------------------------------------


def _bad(shape: Shapes, problem: str, fix: str) -> ValueError:
    return ValueError(f"render: shape {shape.name!r} {problem}. render drew nothing. {fix}.")


def _check(draw: DrawList, cam: Camera) -> tuple[int, torch.device]:
    """Return E and the device. Raise ValueError before any pixel work."""
    if len(draw) == 0:
        raise ValueError("render: the draw list is empty, so the scene count E is not known. render drew nothing. Pass at least one Shapes, for example the floor.")
    device = draw[0].geom.device
    for s in draw:
        if s.kind not in KINDS:
            raise _bad(s, f"has kind {s.kind!r}", f"Use a kind of {sorted(KINDS)}")
        tensors = {"geom": s.geom, "colour": s.colour} | ({} if s.show is None else {"show": s.show})
        devices = {k: str(t.device) for k, t in tensors.items()}
        if any(t.device != device for t in tensors.values()):
            raise _bad(s, f"has tensors on devices {devices}, and the first shape is on {device}", "Move every tensor of the draw list to one device")
        wanted = {"geom": torch.float32, "colour": torch.uint8, "show": torch.bool}
        dtypes = {k: t.dtype for k, t in tensors.items()}
        if any(dtypes[k] != wanted[k] for k in tensors):
            raise _bad(s, f"has dtypes {dtypes}", "Use float32 geom, uint8 colour, and bool show")
        width = KINDS[s.kind]
        if s.geom.dim() != 3 or s.geom.shape[2] != width:
            raise _bad(s, f"has geom of shape {tuple(s.geom.shape)}, kind {s.kind!r} needs [E, n, {width}]", "Give geom the columns of the kind")
    num_scenes = draw[0].geom.shape[0]
    for s in draw:
        e, n = s.geom.shape[:2]
        shapes = {"geom": tuple(s.geom.shape), "colour": tuple(s.colour.shape)} | ({} if s.show is None else {"show": tuple(s.show.shape)})
        if e != num_scenes:
            raise _bad(s, f"has E = {e}, the first shape has E = {num_scenes} (shapes {shapes})", "Give every shape the same scene count")
        if tuple(s.colour.shape) not in ((n, 3), (e, n, 3)):
            raise _bad(s, f"has colour of shape {tuple(s.colour.shape)}, geom needs [{n}, 3] or [{e}, {n}, 3]", "Give one colour for each shape")
        if s.show is not None and tuple(s.show.shape) != (e, n):
            raise _bad(s, f"has show of shape {tuple(s.show.shape)}, geom needs [{e}, {n}]", "Give one show flag for each scene and shape")

    # One combined check, so that the call waits for the device one time only.
    px = 2.0 * cam.half_view / cam.pixels
    inf = torch.full((1,), math.inf, device=device)
    values = [(~torch.isfinite(s.geom)).sum().double() for s in draw]
    discs = [s for s in draw if s.kind == "disc"]
    for s in discs:
        radius = s.geom[..., 2] if s.show is None else torch.where(s.show, s.geom[..., 2], math.inf)
        values.append(torch.cat((radius.flatten(), inf)).min().double())
    boxes = [s for s in draw if s.kind in ("box", "box_ring")]
    for s in boxes:
        values.append(((s.geom[..., 0] > s.geom[..., 2]) | (s.geom[..., 1] > s.geom[..., 3])).sum().double())
    values = torch.stack(values).tolist()
    for s, count in zip(draw, values):
        if count:
            raise _bad(s, f"has {int(count)} geom values that are not finite", "Find the step that wrote NaN or inf into the state")
    for s, count in zip(boxes, values[len(draw) + len(discs):]):
        if count:
            # A box with x0 > x1 or y0 > y1 has a positive distance at each pixel, so it would vanish.
            raise _bad(s, f"has {int(count)} boxes with x0 > x1 or y0 > y1", "Give each box as x0, y0, x1, y1 with x0 <= x1 and y0 <= y1")
    for s, radius in zip(discs, values[len(draw):len(draw) + len(discs)]):
        if 2.0 * radius < cam.min_feature_px * px:
            raise _bad(
                s,
                f"has a disc of radius {radius:.4g} m, narrower than {cam.min_feature_px} pixels of {px:.4g} m",
                "Use more pixels, a smaller half_view, or a smaller min_feature_px",
            )
    return num_scenes, device


# ---- signed distance, negative inside, each [Ec, P] --------------------------------------------
# Only element-wise operations along the scene axis, with no fused multiply-add: then a scene in a
# batch gives the same bits as the scene alone (CAMERA.md section 6, step 7).


def _length(dx: Tensor, dy: Tensor) -> Tensor:
    return torch.sqrt(dx * dx + dy * dy)


def _disc(g: Tensor, x: Tensor, y: Tensor, px: float) -> Tensor:
    return _length(x - g[:, 0:1], y - g[:, 1:2]) - g[:, 2:3]


def _ring(g: Tensor, x: Tensor, y: Tensor, px: float) -> Tensor:
    return (_length(x - g[:, 0:1], y - g[:, 1:2]) - g[:, 2:3]).abs() - g[:, 3:4].clamp(min=MIN_LINE_PX * px) * 0.5


def _box(g: Tensor, x: Tensor, y: Tensor, px: float) -> Tensor:
    qx = (x - (g[:, 0:1] + g[:, 2:3]) * 0.5).abs() - (g[:, 2:3] - g[:, 0:1]) * 0.5
    qy = (y - (g[:, 1:2] + g[:, 3:4]) * 0.5).abs() - (g[:, 3:4] - g[:, 1:2]) * 0.5
    return _length(qx.clamp(min=0.0), qy.clamp(min=0.0)) + torch.maximum(qx, qy).clamp(max=0.0)


def _box_ring(g: Tensor, x: Tensor, y: Tensor, px: float) -> Tensor:
    return _box(g, x, y, px).abs() - g[:, 4:5].clamp(min=MIN_LINE_PX * px) * 0.5


def _segment(g: Tensor, x: Tensor, y: Tensor, px: float) -> Tensor:
    ax, ay, abx, aby = g[:, 0:1], g[:, 1:2], g[:, 2:3] - g[:, 0:1], g[:, 3:4] - g[:, 1:2]
    # A segment of length zero is a dot at a: the clamp keeps t at 0, not NaN.
    t = (((x - ax) * abx + (y - ay) * aby) / (abx * abx + aby * aby).clamp(min=1e-12)).clamp(0.0, 1.0)
    return _length(x - (ax + t * abx), y - (ay + t * aby)) - g[:, 4:5].clamp(min=MIN_LINE_PX * px * 0.5)


_DISTANCE = {"disc": _disc, "ring": _ring, "box": _box, "box_ring": _box_ring, "segment": _segment}


def _paint(draw: DrawList, rows: slice, x: Tensor, y: Tensor, px: float, count: int) -> Tensor:
    """Return float32 [count, P, 3] on the scale 0 to 255 for the scenes of rows."""
    img = torch.tensor(COLOURS["outside"], dtype=torch.float32, device=x.device).expand(count, x.shape[1], 3).clone()
    for s in draw:
        geom = s.geom[rows]
        colour = s.colour.to(torch.float32)
        for j in range(geom.shape[1]):
            cover = (0.5 - _DISTANCE[s.kind](geom[:, j], x, y, px) / px).clamp(0.0, 1.0)
            if s.show is not None:
                cover = cover * s.show[rows, j, None].to(torch.float32)
            c = colour[j].view(1, 1, 3) if colour.dim() == 2 else colour[rows, j].view(-1, 1, 3)
            img = img + cover[..., None] * (c - img)
    return img


def render(draw: DrawList, cam: Camera) -> Tensor:
    """Return uint8 [E, n, n, 3] on the device of the draw list."""
    num_scenes, device = _check(draw, cam)
    n, h = cam.pixels, cam.half_view
    px = 2.0 * h / n
    centres = (torch.arange(n, dtype=torch.float32, device=device) + 0.5) / n * (2.0 * h) - h
    x = centres.repeat(n)[None, :]  # pixel r * n + q is at column q
    y = (-centres).repeat_interleave(n)[None, :]  # and at row r
    out = torch.empty((num_scenes, n, n, 3), dtype=torch.uint8, device=device)
    chunk = max(1, cam.max_pixels_per_call // (n * n))
    for start in range(0, num_scenes, chunk):
        rows = slice(start, min(start + chunk, num_scenes))
        img = _paint(draw, rows, x, y, px, rows.stop - rows.start)
        if not bool(torch.isfinite(img).all()):
            # Finite geom can still overflow in a distance, for example a segment of 1e38 m.
            raise ValueError(f"render: scenes {rows.start} to {rows.stop - 1} gave a pixel value that is not finite. No picture was returned. Check the draw list for a coordinate far outside the view.")
        out[rows] = img.round().clamp(0.0, 255.0).to(torch.uint8).view(-1, n, n, 3)
    return out


def render_clip(draw_fn: Callable[[dict[str, Tensor], SceneSpec], DrawList], frames: dict[str, Tensor], spec: SceneSpec, cam: Camera) -> Tensor:
    """Return uint8 [E, T, n, n, 3]. Each tensor of frames has the leading shape [E, T]."""
    leads = {k: tuple(v.shape[:2]) for k, v in frames.items()}
    if not frames or min(v.dim() for v in frames.values()) < 2 or len(set(leads.values())) != 1:
        raise ValueError(f"render_clip: the frames need one leading shape [E, T], got {leads}. Nothing was drawn. Use gather_frames to build the frames.")
    num_scenes, steps = next(iter(leads.values()))
    state = {k: v.reshape(num_scenes * steps, *v.shape[2:]) for k, v in frames.items()}
    pictures = render(draw_fn(state, spec), cam)
    return pictures.view(num_scenes, steps, cam.pixels, cam.pixels, 3)


def clip_index(length: Tensor, count: int, every: int, mode: str) -> Tensor:
    """Return long [E, count]: the frame numbers of a clip. Frame length[i] is the last state.

    The mode "spread" rounds a half up: length 1 and count 3 give 0, 1, 1.
    """
    if count < 1 or every < 1 or mode not in ("end", "spread"):
        raise ValueError(f"clip_index: count and every must be 1 or more and mode 'end' or 'spread', got count {count}, every {every}, mode {mode!r}. No index was made. Pass valid values.")
    if length.dtype.is_floating_point or length.dtype == torch.bool or length.dim() != 1:
        raise ValueError(f"clip_index: length must be an integer tensor [E], got {length.dtype} of shape {tuple(length.shape)}. No index was made. Pass the record length.")
    length = length.to(torch.long)
    negative = int((length < 0).sum())
    if negative:
        raise ValueError(f"clip_index: length holds {negative} negative values. No index was made. Pass the record length.")
    j = torch.arange(count, dtype=torch.long, device=length.device)[None, :]
    total = length[:, None]
    if mode == "end":
        return (total - every * (count - 1 - j)).clamp(min=0)
    if count == 1:
        return total.clone()
    # round(j * length / (count - 1)) in integers, with a half rounded up, so that it is exact.
    return (2 * j * total + (count - 1)) // (2 * (count - 1))


def gather_frames(record: Mapping, frame_keys: Iterable[str], scene_keys: Iterable[str], rows: Tensor, index: Tensor, device) -> dict[str, Tensor]:
    """Return {key: tensor [E, T, ...]} on device from a record of numpy arrays."""
    frame_keys, scene_keys = list(frame_keys), list(scene_keys)
    missing = [k for k in frame_keys + scene_keys if k not in record]
    if missing:
        raise ValueError(f"gather_frames: the record has no keys {missing}. No frames were gathered. Pass keys that the record holds.")
    r = rows.detach().cpu().numpy()
    i = index.detach().cpu().numpy()
    if r.ndim != 1 or i.ndim != 2 or i.shape[0] != r.shape[0]:
        # numpy would broadcast an index of one row to each scene and return frames of the wrong scene.
        raise ValueError(f"gather_frames: rows must be [E] and index [E, T] with the same E, got {r.shape} and {i.shape}. No frames were gathered. Build the index from the length of these rows: clip_index(length[rows], ...).")
    steps = i.shape[1]
    for k in frame_keys:
        scenes, frames = np.asarray(record[k]).shape[:2]
        if r.size and (r.min() < 0 or r.max() >= scenes or i.min() < 0 or i.max() >= frames):
            raise ValueError(f"gather_frames: a row or a frame number is outside the array of '{k}' with {scenes} scenes and {frames} frames. No frames were gathered. Pass rows of the record and an index from its length.")

    def tensor(key: str, value: np.ndarray) -> Tensor:
        if value.dtype == np.float64:
            value = value.astype(np.float32)
        t = torch.from_numpy(np.ascontiguousarray(value)).to(device)
        return t.to(torch.long) if key == "held" else t

    out = {k: tensor(k, np.asarray(record[k])[r[:, None], i]) for k in frame_keys}
    for k in scene_keys:
        t = tensor(k, np.asarray(record[k])[r])
        out[k] = t[:, None].expand(t.shape[0], steps, *t.shape[1:])
    return out
