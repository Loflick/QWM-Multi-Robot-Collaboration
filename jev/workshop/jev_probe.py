"""Ask a hosted decision model questions about our camera pictures. Design: jev/design/JEV_PROBE.md.

Usage: PYTHONPATH=. python jev/workshop/jev_probe.py --record <deliver record npz> --out <folder> [--dry-run | --send]
The service is the Jev model of TypeSafe, or with --service gemini the Decisions API of Google.
Use one output folder for one service.
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import hashlib
import io
import json
import math
import os
import socket
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import deliver_labels
from qwm.camera import COLOURS, Camera, SceneSpec, Shapes, clip_index, gather_frames, render_clip
from qwm.workshop_tasks.deliver import TASK as DELIVER

URL = "https://api.typesafe.ai/v1/systemone"
MODEL = "jev-1.14.0"
USD_PER_INPUT_TOKEN = 0.042 / 1e6  # models page, 2026-12-13; output tokens are free
USER_AGENT = "jev-probe/1"
KEY_VAR = "TYPESAFE_API_KEY"
MIN_PIXELS, MAX_PIXELS = 280, 1568  # images page: each side 280 to 1568 px
RETRY_STATUS = (429, 529)


@dataclasses.dataclass(frozen=True)
class Service:
    """One hosted decision model: where the request goes, which key it needs, and what a token costs."""

    name: str
    url: str
    model: str
    key_var: str
    usd_per_input_token: float
    retry_status: tuple[int, ...]


SERVICES = {
    "typesafe": Service("typesafe", URL, MODEL, KEY_VAR, USD_PER_INPUT_TOKEN, RETRY_STATUS),
    # Decisions API, model page of 2026-12-15: $0.10 for a million input tokens on the paid tier, no output tokens.
    "gemini": Service("gemini", "https://generativelanguage.googleapis.com/v1beta/decisions", "gemini-decision-2",
                      "GEMINI_API_KEY", 0.10 / 1e6, (429, 500, 503)),
}
RESOLUTIONS = ("low", "medium", "high", "ultra_high")  # image blocks of the Decisions API
STATE_TEXT = "Top-down camera frames of one robot, oldest first. The last frame is now."
MAX_RETRIES = 5
MOVE_M = 0.5
DRY_RUN_CLIPS = 3
RECORD_KEYS = ("robot", "crates", "held", "bays", "pillars", "length", "success", "walls", "dt",
               "arena_half", "crate_radius", "bay_tol", "pillar_radius", "body_radius", "body_reach", "body_handle")
LEGEND = ("The picture is a top-down view of a workshop. The robot is the dark disc with a nose line. "
          "A crate is a coloured disc. A bay is a ring of the same colour as its crate. "
          "A held crate has a dark rim. A grey bar is a wall.")
LOUD_LEGEND = ("The picture is a top-down view of a workshop. The robot is the dark disc with a nose line. "
               "A crate is a coloured disc. A bay is a ring of the same colour as its crate. "
               "A held crate has a thick dark rim. A bay whose crate is inside has a dark square frame round it. "
               "A grey bar is a wall.")
PLACE_NOTE = "A grey disc is a pillar. The thin grey line from the robot is its arm; the arm passes above a wall."
TRAIL_NOTE = ("The purple line is the path of the robot since the start of the scene. "
              "A purple ring marks the start of the path. The robot is at the end of the path.")
FAILURE_NOTE = ("A grey disc is a pillar. A thin grey line from the robot to a crate shows that the robot holds that crate. "
                "The robot must bring each crate into the ring of its colour. This attempt failed: "
                "the time ended before each crate was in its ring.")
# The draft label list of the task Deliver (jev/LABELS.md section 11). The keys are deliver_labels.LABELS.
FAILURE_CRITERIA = {
    "stuck": ("The robot, or the crate that it holds, stays against a wall, a pillar, or the edge of the floor for a long time.",
              "The robot keeps moving and does not stay against a wall, a pillar, or the edge of the floor."),
    "knocks_out": ("A crate that lay in its ring is outside its ring at the end: the robot pushed it out or took it out.",
                   "Each crate that lay in its ring is in its ring at the end."),
    "fumbles": ("The robot takes the same crate again and again and does not bring it into its ring.",
                "The robot does not take the same crate again and again."),
    "none": ("None of these.", ""),
}
TRAIL_STEP = 2  # frames between two points of the path
TRAIL_HALF_M = 0.04  # half of the line width
CRATE_NAMES = ("blue", "orange", "green")  # crate_0 to crate_2 of qwm/camera.py
LOUD_RIM_M = 0.8  # ring width of a held crate with loud marks: 0.4 m shows outside the crate
HOME_PAD_M = 0.3  # the square frame of a full bay is this far outside the bay ring
HOME_LINE_M = 0.12
CROP_M = 3.5
MAX_CROP_SOURCE = 4096  # the largest side of the picture that a crop is cut from
TOUCH_M, FREE_M = 0.1, 0.4  # at_wall: yes below TOUCH_M of clearance, no from FREE_M, not asked between
SIDE_M = 0.6  # a crate nearer than this to the wall line has no clear room
ROBOT_SIDE_M = 0.3
NEAR_M = 0.5  # nearest: not asked when the two nearest crates differ by less
HALF_M = 0.3
FAR_M, FAR_BAND_M = 2.0, 0.5  # far_move: not asked within FAR_BAND_M of FAR_M
CHECKS = {
    400: "Check the request shape in build_request and the image sizes (JEV_PROBE.md section 2).",
    401: f"Check that {KEY_VAR} holds a valid key.",
    403: f"Check that the key in {KEY_VAR} may use images and the model {MODEL}.",
    413: "The body is over 32 MiB. Use fewer frames or fewer pixels.",
    415: "Check the Content-Type header in send_once.",
    422: "The body failed validation. Check the open parts O1, O2, and O6 of JEV_PROBE.md in build_request and questions.",
}


class ProbeError(Exception):
    """A stop with a message for the user. Code 2: bad input, nothing sent. Code 1: a refused request or no connection."""

    def __init__(self, message: str, code: int = 1) -> None:
        super().__init__(message)
        self.code = code


class BudgetStop(Exception):
    """A stop because --max-calls or --max-usd is reached."""


# ---- record and clips ------------------------------------------------------------------------


def load_record(path: str) -> dict[str, np.ndarray]:
    try:
        with np.load(path, allow_pickle=False) as data:
            record = {k: data[k] for k in data.files}
    except (OSError, ValueError) as err:
        raise ProbeError(f"Cannot read the record {path}: {err}. Nothing was sent. Pass the npz that record_scenes.py wrote.", 2) from err
    missing = [k for k in RECORD_KEYS if k not in record]
    if missing:
        raise ProbeError(f"The record has no keys {missing}. Nothing was sent. Pass a record of a Deliver run.", 2)
    return record


def choose_clips(success: np.ndarray, count: int, seed: int) -> list[int]:
    """Return sorted scene numbers: half with success and half without when both exist."""
    total = len(success)
    if not 1 <= count <= total:
        raise ProbeError(f"--clips must be 1 to {total}, got {count}. Nothing was sent. Pass a smaller --clips.", 2)
    rng = np.random.default_rng(seed)
    good = rng.permutation(np.flatnonzero(success))
    bad = rng.permutation(np.flatnonzero(~success.astype(bool)))
    take_good = min(len(good), max(count // 2, count - len(bad)))
    chosen = np.concatenate((good[:take_good], bad[: count - take_good]))
    return sorted(int(s) for s in chosen)


def frame_index(record: dict, scene: int, frames: int, mode: str, every: int, cut: str = "end") -> list[int]:
    """Return the frame numbers of the clip. The cut "half" ends the clip at half of the scene."""
    last = int(record["length"][scene])
    length = torch.tensor([last if cut == "end" else last // 2], dtype=torch.long)
    return [int(i) for i in clip_index(length, frames, every, mode)[0]]


def loud_draw(state: dict, spec: SceneSpec) -> tuple[Shapes, ...]:
    """Return the Deliver draw list with larger marks: a thick rim on a held crate, a square frame round a full bay.

    The frame uses the rule of `truths`: the crate centre is inside the bay ring.
    """
    crates, bays = state["crates"], state["bays"]
    dark = torch.tensor([COLOURS["held_rim"]] * crates.shape[1], dtype=torch.uint8, device=crates.device)
    half = spec.bay_tol + HOME_PAD_M
    frame = torch.cat((bays - half, bays + half, torch.full_like(bays[..., :1], HOME_LINE_M)), dim=-1)
    home = Shapes("home", "box_ring", frame, dark, (crates - bays).norm(dim=-1) < spec.bay_tol)
    out = []
    for shape in DELIVER.draw(state, spec):
        if shape.name == "held_rim":
            geom = shape.geom.clone()
            geom[..., 3] = LOUD_RIM_M
            shape = dataclasses.replace(shape, geom=geom)
        out.append(shape)
        if shape.name == "bays":
            out.append(home)
    return tuple(out)


def trail_shapes(record: dict, scene: int, index: list[int]) -> tuple[Shapes, Shapes]:
    """Return the path of the robot from frame 0 to each frame of the clip, and a ring at its start.

    Each frame gets the same count of segments; a frame shows only the segments up to its own time.
    """
    track = torch.as_tensor(np.asarray(record["robot"][scene, :, :2], dtype=np.float32))
    stops = list(range(0, max(index) + 1, TRAIL_STEP))
    purple = torch.tensor([COLOURS["mover"]], dtype=torch.uint8)
    geom = torch.zeros((len(index), max(len(stops), 1), 5))
    show = torch.zeros(geom.shape[:2], dtype=torch.bool)
    for k, i in enumerate(index):
        ends = [min(a + TRAIL_STEP, i) for a in stops if a < i]  # the last segment ends at the robot of this frame
        if ends:
            geom[k, : len(ends), :2], geom[k, : len(ends), 2:4] = track[stops[: len(ends)]], track[ends]
            show[k, : len(ends)] = True
    geom[..., 4] = TRAIL_HALF_M
    start = torch.cat((track[0].expand(len(index), 1, 2), torch.tensor([[[0.25, 2 * TRAIL_HALF_M]]]).expand(len(index), 1, 2)), dim=-1)
    return (Shapes("trail", "segment", geom, purple.expand(geom.shape[1], 3).contiguous(), show),
            Shapes("trail_start", "ring", start.contiguous(), purple))


def draw_pngs(record: dict, spec: SceneSpec, scene: int, index: list[int], pixels: int,
              view: str = "full", crop_m: float = CROP_M, loud: bool = False, trail: bool = False) -> list[bytes]:
    """Return one PNG for each frame. The view "crop" shows a square of crop_m metres round the robot of the frame."""
    half = spec.arena_half + 0.25  # the view of tests/test_camera.py
    if view == "crop":
        half += crop_m / 2  # so that a window round a robot at the floor edge stays inside the picture
        cam = Camera(round(pixels * 2 * half / crop_m), half)
    else:
        cam = Camera(pixels, half)
    rows = torch.tensor([scene], dtype=torch.long)
    frames = gather_frames(record, ("robot", "crates", "held"), ("bays", "pillars"), rows, torch.tensor([index]), "cpu")
    base = loud_draw if loud else DELIVER.draw
    extra = trail_shapes(record, scene, index) if trail else ()

    def draw(state: dict, spec: SceneSpec) -> tuple[Shapes, ...]:
        shapes = base(state, spec)
        under = next(k for k, shape in enumerate(shapes) if shape.name == "arm")  # the path lies under the arm, the crates, and the robot
        return (*shapes[:under], *extra, *shapes[under:])

    clip = list(render_clip(draw, frames, spec, cam)[0].numpy())
    if view == "crop":
        n = cam.pixels
        for k, i in enumerate(index):
            x, y = (float(v) for v in record["robot"][scene, i, :2])
            col = min(max(round((x - crop_m / 2 + half) / (2 * half) * n), 0), n - pixels)
            row = min(max(round((half - y - crop_m / 2) / (2 * half) * n), 0), n - pixels)
            clip[k] = np.ascontiguousarray(clip[k][row:row + pixels, col:col + pixels])
    out = []
    for picture in clip:
        buf = io.BytesIO()
        Image.fromarray(picture).save(buf, format="PNG")  # PIL writes no text chunk by default
        out.append(buf.getvalue())
    return out


# ---- questions and true answers --------------------------------------------------------------


def questions(num_crates: int, num_frames: int, has_wall: bool, floor_m: float, loud: bool = False) -> dict[str, dict]:
    """Return the questions about marks. With loud marks, the legend and the criteria name the larger marks."""
    legend, rim = (LOUD_LEGEND, "thick dark rim") if loud else (LEGEND, "dark rim")

    def noul(text: str, yes: str, no: str) -> dict:
        return {"type": "noul", "instructions": f"{legend} {text}", "criteria": {"true": yes, "false": no}}

    def frames_of(k: int) -> str:
        return f" {k} bays have a dark square frame." if loud else ""

    out = {"holding": noul("In the last frame, does the robot hold a crate?",
                           f"A crate has a {rim} and sits at the robot.", f"No crate has a {rim}.")}
    if has_wall:
        out["room"] = {"type": "choice", "instructions": f"{legend} In the last frame, which room holds the robot?",
                       "criteria": {"left": "The robot is left of the grey wall bar.", "right": "The robot is right of the grey wall bar."}}
    out["in_bays"] = {"type": "choice", "instructions": f"{legend} In the last frame, how many crates have their centre inside the ring of their colour?",
                      "criteria": {str(k): f"{k} crates are inside their ring.{frames_of(k)}" for k in range(num_crates + 1)}}
    out["all_delivered"] = noul("Did the scene end with each crate inside the ring of its colour?",
                                "In the last frame, each crate is inside its ring." + (" Each bay has a dark square frame." if loud else ""),
                                "In the last frame, at least one crate is outside its ring." + (" At least one bay has no dark square frame." if loud else ""))
    if num_frames > 1:
        out["moved"] = noul(f"Did the robot move more than {MOVE_M} m between the first and the last frame? The floor is {floor_m:g} m wide.",
                            "The dark disc is at a clearly different place.", "The dark disc is at almost the same place.")
    return out


def truths(record: dict, scene: int, index: list[int]) -> dict[str, str]:
    first, last = index[0], index[-1]
    crates = np.asarray(record["crates"][scene, last], dtype=np.float64)
    in_bay = np.linalg.norm(crates - np.asarray(record["bays"][scene], dtype=np.float64), axis=-1) < float(record["bay_tol"])
    robot = np.asarray(record["robot"][scene], dtype=np.float64)
    out = {"holding": "yes" if int(record["held"][scene, last]) >= 0 else "no"}
    walls = np.asarray(record["walls"], dtype=np.float64).reshape(-1, 4)
    if len(walls):
        wall_x = float(((walls[:, 0] + walls[:, 2]) / 2).mean())
        out["room"] = "left" if robot[last, 0] < wall_x else "right"
    out["in_bays"] = str(int(in_bay.sum()))
    out["all_delivered"] = "yes" if bool(in_bay.all()) else "no"
    if len(index) > 1:
        out["moved"] = "yes" if float(np.linalg.norm(robot[last, :2] - robot[first, :2])) > MOVE_M else "no"
    return out


def place_questions(num_crates: int, floor_m: float, loud: bool = False, trail: bool = False) -> dict[str, dict]:
    """Return the questions about places and paths. `place_truths` says which of them a clip gets.

    With a trail, the two path questions ask about the drawn path, not about a first frame.
    """
    legend = f"{LOUD_LEGEND if loud else LEGEND} {PLACE_NOTE}" + (f" {TRAIL_NOTE}" if trail else "")
    names = CRATE_NAMES[:num_crates]

    def noul(text: str, yes: str, no: str) -> dict:
        return {"type": "noul", "instructions": f"{legend} {text}", "criteria": {"true": yes, "false": no}}

    def choice(text: str, criteria: dict[str, str]) -> dict:
        return {"type": "choice", "instructions": f"{legend} {text}", "criteria": criteria}

    out = {"at_wall": noul("In the last frame, does the dark disc of the robot touch a wall, a pillar, or the edge of the floor?",
                           "The dark disc touches a grey shape or the edge of the floor.", "The dark disc has free floor all round it.")}
    for name in names:
        out[f"crate_room_{name}"] = choice(f"In the last frame, which room holds the {name} crate?",
                                           {"left": f"The {name} disc is left of the grey wall bar.", "right": f"The {name} disc is right of the grey wall bar."})
    out["nearest"] = choice("In the last frame, which crate is nearest to the robot?", {n: f"The {n} disc is nearest to the dark disc." for n in names})
    out["half"] = choice("In the last frame, is the robot in the upper half or the lower half of the picture?",
                         {"upper": "The dark disc is above the middle of the picture.", "lower": "The dark disc is below the middle of the picture."})
    if trail:
        out["crossed"] = noul("In the last frame, is the robot in a different room than at the start of its path?",
                              "The purple ring and the dark disc are on different sides of the grey wall bar.",
                              "The purple ring and the dark disc are on the same side of the grey wall bar.")
        out["far_move"] = noul(f"In the last frame, is the robot more than {FAR_M:g} m from the start of its path? The floor is {floor_m:g} m wide.",
                               "The dark disc is far from the purple ring.", "The dark disc is near the purple ring.")
        return out
    out["crossed"] = noul("Is the robot in a different room in the last frame than in the first frame?",
                          "The dark disc is on the other side of the grey wall bar.", "The dark disc is on the same side of the grey wall bar.")
    out["far_move"] = noul(f"Did the robot move more than {FAR_M:g} m between the first and the last frame? The floor is {floor_m:g} m wide.",
                           "The dark disc is at a place far from its first place.", "The dark disc is near its first place.")
    return out


def place_truths(record: dict, scene: int, index: list[int], view: str, trail: bool = False) -> dict[str, str]:
    """Return the true answer of each place question that has a clear answer in this clip.

    A question with a value near its limit has no entry, so the clip does not get that question.
    The crop view keeps only the question that a window round the robot can answer.
    With a trail, the path questions compare the last frame with frame 0, the start of the drawn path.
    """
    first, last = (0 if trail else index[0]), index[-1]
    paths = trail or len(index) > 1
    robot = np.asarray(record["robot"][scene], dtype=np.float64)
    crates = np.asarray(record["crates"][scene, last], dtype=np.float64)
    walls = np.asarray(record["walls"], dtype=np.float64).reshape(-1, 4)
    x, y = robot[last, 0], robot[last, 1]
    a = float(record["arena_half"])
    gaps = [a - abs(x), a - abs(y)]
    gaps += [math.hypot(max(x0 - x, 0.0, x - x1), max(y0 - y, 0.0, y - y1)) for x0, y0, x1, y1 in walls]
    gaps += [math.hypot(x - px, y - py) - float(record["pillar_radius"]) for px, py in np.asarray(record["pillars"][scene], dtype=np.float64)]
    clear = min(gaps) - float(record["body_radius"])
    out = {}
    if clear < TOUCH_M or clear >= FREE_M:
        out["at_wall"] = "yes" if clear < TOUCH_M else "no"
    if view == "crop":
        return out
    if len(walls):
        wall_x = float(((walls[:, 0] + walls[:, 2]) / 2).mean())
        for name, (cx, _) in zip(CRATE_NAMES, crates):
            if abs(cx - wall_x) >= SIDE_M:
                out[f"crate_room_{name}"] = "left" if cx < wall_x else "right"
        if paths and min(abs(robot[first, 0] - wall_x), abs(x - wall_x)) >= ROBOT_SIDE_M:
            out["crossed"] = "yes" if (robot[first, 0] < wall_x) != (x < wall_x) else "no"
    dist = np.linalg.norm(crates - robot[last, :2], axis=-1)
    order = np.argsort(dist)
    if len(dist) > 1 and dist[order[1]] - dist[order[0]] >= NEAR_M:
        out["nearest"] = CRATE_NAMES[int(order[0])]
    if abs(y) >= HALF_M:
        out["half"] = "upper" if y > 0 else "lower"
    if paths:
        moved = float(np.linalg.norm(robot[last, :2] - robot[first, :2]))
        if abs(moved - FAR_M) >= FAR_BAND_M:
            out["far_move"] = "yes" if moved > FAR_M else "no"
    return out


# ---- request ---------------------------------------------------------------------------------


def failure_questions(num_frames: int, trail: bool = False) -> dict[str, dict]:
    """Return the label question over the draft list, and one yes or no question for each label."""
    if trail:
        view = f"The picture shows the end of the attempt. {TRAIL_NOTE}"
    elif num_frames > 1:
        view = f"The {num_frames} frames are spread over the whole attempt, in time order."
    else:
        view = "The picture shows the end of the attempt."
    legend = f"{LEGEND} {FAILURE_NOTE} {view}"
    out = {"label": {"type": "choice", "instructions": f"{legend} What went wrong first?",
                     "criteria": {name: yes for name, (yes, _) in FAILURE_CRITERIA.items()}}}
    for name in deliver_labels.TESTS:
        yes, no = FAILURE_CRITERIA[name]
        out[f"is_{name}"] = {"type": "noul", "instructions": f"{legend} Did this happen in the attempt?", "criteria": {"true": yes, "false": no}}
    return out


def failure_truths(record: dict, scene: int) -> dict[str, str]:
    """Return the answers of the draft written tests: the label of the first fault, and yes or no for each label."""
    labels = deliver_labels.label_scene(record, scene)
    out = {"label": deliver_labels.first_label(labels)}
    out.update({f"is_{name}": "yes" if name in labels else "no" for name in deliver_labels.TESTS})
    return out


def choose_failed(success: np.ndarray, count: int, seed: int) -> list[int]:
    """Return sorted numbers of failed scenes: each of them, or a random part when there are more than count."""
    failed = np.flatnonzero(~success.astype(bool))
    if len(failed) == 0:
        raise ProbeError("The record has no failed scene, and a failure label needs one. Nothing was sent. Pass a record with failed scenes.", 2)
    if count < 1:
        raise ProbeError(f"--clips must be 1 or more, got {count}. Nothing was sent. Pass a positive number.", 2)
    if len(failed) > count:
        failed = np.random.default_rng(seed).permutation(failed)[:count]
    return sorted(int(s) for s in failed)


def encode_assets(pngs: list[bytes]) -> tuple[list[str], dict[str, dict]]:
    """Return the refs and the assets map (open part O2: a UUID as the ref)."""
    refs = [str(uuid.UUID(bytes=hashlib.sha256(f"{k}:".encode() + png).digest()[:16])) for k, png in enumerate(pngs)]
    assets = {ref: {"type": "image", "format": "png", "data_base64": base64.b64encode(png).decode("ascii")} for ref, png in zip(refs, pngs)}
    return refs, assets


def decision_request(model: str, pngs: list[bytes], seconds_ago: list[float], qs: dict[str, dict], note: str, resolution: str | None) -> dict:
    """Return the JSON body for the Decisions API: one text block, then a time line and an image block for each frame."""
    blocks: list[dict] = [{"type": "text", "text": STATE_TEXT + note}]
    for k, (png, seconds) in enumerate(zip(pngs, seconds_ago)):
        # The API joins text blocks with no separator, so each time line starts with a new line.
        blocks.append({"type": "text", "text": f"\nFrame {k + 1} of {len(pngs)}, {seconds:g} seconds ago:"})
        image = {"type": "image", "data": base64.b64encode(png).decode("ascii"), "mime_type": "image/png"}
        blocks.append({**image, "resolution": resolution} if resolution else image)
    names = {"true": "true_description", "false": "false_description"}
    questions = {q: ({**spec, "criteria": {names[k]: v for k, v in spec["criteria"].items()}}
                     if spec["type"] == "noul" and "criteria" in spec else spec) for q, spec in qs.items()}
    return {"model": model, "input": blocks, "questions": questions}


def build_request(model: str, pngs: list[bytes], seconds_ago: list[float], qs: dict[str, dict], note: str = "",
                  service: str = "typesafe", resolution: str | None = None) -> dict:
    """Return the JSON body. Open part O1: the shape of `state` is our choice."""
    if service == "gemini":
        return decision_request(model, pngs, seconds_ago, qs, note, resolution)
    refs, assets = encode_assets(pngs)
    state = {"description": STATE_TEXT + note,
             "frames": [{"seconds_ago": s, "frame": ref} for s, ref in zip(seconds_ago, refs)]}
    return {"model": model, "state": state, "questions": qs, "assets": assets}


def image_hash(data_base64: str) -> str:
    return "sha256:" + hashlib.sha256(base64.b64decode(data_base64)).hexdigest()


def without_images(body: dict) -> dict:
    """Return the body with a hash in place of each picture, for the saved file."""
    if "assets" in body:
        return {**body, "assets": {ref: {**a, "data_base64": image_hash(a["data_base64"])} for ref, a in body["assets"].items()}}
    return {**body, "input": [{**b, "data": image_hash(b["data"])} if b["type"] == "image" else b for b in body["input"]]}


def headers(key: str, service: str = "typesafe") -> dict[str, str]:
    if service == "gemini":
        return {"x-goog-api-key": key, "Content-Type": "application/json", "User-Agent": USER_AGENT}
    return {"Authorization": f"Bearer {key}", "TypeSafe-Danger-Zone-Images": "true",
            "Content-Type": "application/json", "User-Agent": USER_AGENT}


def check_text(service: Service, status: int) -> str:
    """Return what the user checks after a refused request."""
    if service.name == "typesafe":
        checks = CHECKS
    else:
        checks = {400: "Check the request shape in decision_request, the image format, and the limits of the API.",
                  401: f"Check that {service.key_var} holds a valid key.",
                  403: f"Check that the key in {service.key_var} may use the model {service.model}."}
    return checks.get(status, "Check the status page of the vendor, then run the same command again.")


# ---- sending ---------------------------------------------------------------------------------


def send_once(url: str, data: bytes, head: dict[str, str], timeout: float) -> tuple[int, bytes]:
    """Return (status, body). Raise TimeoutError on a timeout, ProbeError when there is no connection."""
    req = urllib.request.Request(url, data=data, headers=head, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, err.read()
    except urllib.error.URLError as err:
        if isinstance(err.reason, (TimeoutError, socket.timeout)):
            raise TimeoutError(str(err.reason)) from err
        raise ProbeError(f"No connection to {url}: {err.reason}. The run stopped; done clips are saved. Check the network, then run the same command again.") from err


class Budget:
    def __init__(self, max_calls: int, max_usd: float, spent_usd: float, largest_usd: float) -> None:
        self.max_calls, self.max_usd, self.spent_usd, self.largest_usd = max_calls, max_usd, spent_usd, largest_usd
        self.calls = 0

    def take_call(self) -> None:
        if self.calls >= self.max_calls:
            raise BudgetStop(f"The run reached --max-calls {self.max_calls}. It sent no more requests. Raise --max-calls to go on.")
        if self.spent_usd + self.largest_usd > self.max_usd:
            raise BudgetStop(f"The spend ${self.spent_usd:.4f} plus one call (${self.largest_usd:.4f}) would pass --max-usd {self.max_usd}. "
                             "It sent no more requests. Raise --max-usd to go on.")
        self.calls += 1

    def add(self, usd: float) -> None:
        self.spent_usd += usd
        self.largest_usd = max(self.largest_usd, usd)


def send_with_retry(url: str, body: dict, key: str, timeout: float, retry_wait: float, budget: Budget,
                    service: Service = SERVICES["typesafe"]) -> tuple[int, bytes, float, int]:
    """Return (status, body, latency in s, attempts) of the first answer that is not a retry status."""
    data = json.dumps(body).encode("utf-8")
    head = headers(key, service.name)
    for attempt in range(MAX_RETRIES + 1):
        budget.take_call()
        start = time.perf_counter()
        try:
            status, raw = send_once(url, data, head, timeout)
            reason = f"status {status}"
        except TimeoutError:
            status, raw, reason = None, b"", f"a timeout after {timeout} s"
        latency = time.perf_counter() - start
        if status is not None and status not in service.retry_status:
            if status >= 400:
                text = raw[:500].decode("utf-8", errors="replace")
                raise ProbeError(f"The API answered {status}: {text}. The run stopped; done clips are saved. {check_text(service, status)}")
            return status, raw, latency, attempt + 1
        if attempt < MAX_RETRIES:
            time.sleep(retry_wait * 2**attempt)
    raise ProbeError(f"The API gave {reason} {MAX_RETRIES + 1} times. The run stopped; done clips are saved. Wait some minutes, then run the same command again.")


def call_cost(response: object, usd_per_token: float = USD_PER_INPUT_TOKEN) -> tuple[int, float]:
    """Return (input tokens, USD) from a response. Open part O3: no token count is known before the call."""
    usage = response.get("usage") if isinstance(response, dict) else None
    # TypeSafe names the count input_tokens, and the Decisions API names it total_input_tokens.
    tokens = usage.get("input_tokens", usage.get("total_input_tokens")) if isinstance(usage, dict) else None
    tokens = int(tokens) if isinstance(tokens, (int, float)) else 0
    return tokens, tokens * usd_per_token


# ---- files -----------------------------------------------------------------------------------


def write_text(path: Path, text: str, secret: str) -> None:
    if secret and secret in text:
        raise RuntimeError(f"The text for {path.name} holds the API key. Nothing was written. This is a bug in jev_probe.py.")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def clip_files(out: Path) -> list[Path]:
    return sorted(out.glob("*/clip*.json"))  # dry-run files are one folder deeper


def spent_usd(out: Path, usd_per_token: float = USD_PER_INPUT_TOKEN) -> tuple[float, float]:
    """Return the spend of all saved clips and the cost of the largest one."""
    costs = [call_cost(json.loads(p.read_text(encoding="utf-8")).get("response"), usd_per_token)[1] for p in clip_files(out)]
    return sum(costs), max(costs, default=0.0)


# ---- scores ----------------------------------------------------------------------------------


def score_answer(kind: str, answer: object, truth: str) -> dict | None:
    """Return pick, confidence of the pick, probability of the truth, and correct; None for a bad answer."""
    if not isinstance(answer, dict):
        return None
    if kind == "noul":
        p = answer.get("noul")
        if not isinstance(p, (int, float)) or not 0.0 <= p <= 1.0:
            return None
        pick = "yes" if p >= 0.5 else "no"
        conf, p_true = max(p, 1.0 - p), (p if truth == "yes" else 1.0 - p)
    else:
        probs, pick = answer.get("probabilities"), answer.get("choice")
        if not isinstance(probs, dict) or pick not in probs:
            return None
        conf, p_true = float(probs[pick]), float(probs.get(truth, 0.0))
    return {"pick": pick, "conf": float(conf), "p_true": float(p_true), "correct": pick == truth}


def ece(conf: list[float], correct: list[bool], bins: int = 10) -> float:
    conf_a, ok = np.asarray(conf, dtype=np.float64), np.asarray(correct, dtype=np.float64)
    which = np.minimum((conf_a * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        m = which == b
        if m.any():
            total += m.sum() / len(conf_a) * abs(ok[m].mean() - conf_a[m].mean())
    return float(total)


def auc(p_first: np.ndarray, is_first: np.ndarray) -> float | None:
    """Return the chance that a clip with the first answer gets a higher probability of it than a clip with the other answer."""
    pos, neg = p_first[is_first], p_first[~is_first]
    if not len(pos) or not len(neg):
        return None
    wins = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(wins / (len(pos) * len(neg)))


def report(out: Path) -> dict:
    by_q: dict[tuple[str, str], dict] = {}
    tokens, latency, models, settings, cost = [], [], set(), {}, 0.0
    for path in clip_files(out):
        saved = json.loads(path.read_text(encoding="utf-8"))
        setting, resp = saved["setting_name"], saved.get("response")
        settings[setting] = settings.get(setting, 0) + 1
        made_with = saved.get("setting") or {}
        service = SERVICES[made_with.get("service", "typesafe")]  # a file from before the second service has no name
        count, usd = call_cost(resp, service.usd_per_input_token)
        tokens.append(count)
        cost += usd
        latency.append(saved["latency_s"])
        answers = resp.get("answers") if isinstance(resp, dict) else None
        # The Decisions API does not name the model in its answer, so the setting of the request gives it.
        model = resp.get("model") if isinstance(resp, dict) and isinstance(resp.get("model"), str) else made_with.get("model")
        if model:
            models.add(model)
        for q, truth in saved["truth"].items():
            row = by_q.setdefault((setting, q), {"conf": [], "correct": [], "p_true": [], "truth": [], "bad": 0, "two": True})
            kind = saved["request"]["questions"][q]["type"]
            row["two"] &= kind == "noul" or len(saved["request"]["questions"][q]["criteria"]) == 2
            s = score_answer(kind, answers.get(q) if isinstance(answers, dict) else None, truth)
            if s is None:
                row["bad"] += 1
                continue
            for k in ("conf", "correct", "p_true"):
                row[k].append(s[k])
            row["truth"].append(truth)
    rows = []
    for (setting, q), r in sorted(by_q.items()):
        n = len(r["correct"])
        common = max((r["truth"].count(t) for t in set(r["truth"])), default=0)
        ok, truth = np.asarray(r["correct"], dtype=np.float64), np.asarray(r["truth"])
        answers = sorted(set(r["truth"]))
        # With two true answers, p_true gives the probability of the first one for each clip.
        p_first = np.where(truth == answers[0], r["p_true"], 1.0 - np.asarray(r["p_true"])) if len(answers) == 2 and r["two"] else None
        rows.append({"setting": setting, "question": q, "n": n, "bad_answers": r["bad"],
                     "accuracy": float(np.mean(r["correct"])) if n else None,
                     "majority": common / n if n else None,
                     # The mean over the true answers of the accuracy on the clips with that answer. A constant guess gives 1 / answers.
                     "balanced": float(np.mean([ok[truth == t].mean() for t in answers])) if n else None,
                     "auc": auc(p_first, truth == answers[0]) if p_first is not None else None,
                     "ece": ece(r["conf"], r["correct"]) if n else None,
                     "mean_p_true": float(np.mean(r["p_true"])) if n else None})
    lat = np.asarray(latency, dtype=np.float64)
    return {"clips": settings, "scores": rows, "input_tokens": tokens, "total_input_tokens": int(sum(tokens)),
            "cost_usd": cost,
            "latency_s": {"median": float(np.median(lat)), "p95": float(np.percentile(lat, 95))} if len(lat) else None,
            "models": sorted(models)}


def print_report(rep: dict) -> None:
    def f(v: float | None) -> str:
        return "-" if v is None else f"{v:.3f}"

    print(f"{'setting':<38}{'question':<20}{'n':>5}{'acc':>8}{'major':>8}{'balan':>8}{'auc':>8}{'ece':>8}{'p_true':>8}{'bad':>5}")
    for r in rep["scores"]:
        print(f"{r['setting']:<38}{r['question']:<20}{r['n']:>5}{f(r['accuracy']):>8}{f(r['majority']):>8}{f(r.get('balanced')):>8}{f(r.get('auc')):>8}{f(r['ece']):>8}{f(r['mean_p_true']):>8}{r['bad_answers']:>5}")
    tok = rep["input_tokens"]
    if tok:
        print(f"calls {len(tok)}, input tokens per call mean {np.mean(tok):.0f} max {max(tok)}, total {rep['total_input_tokens']}, cost ${rep['cost_usd']:.4f}")
    if rep["latency_s"]:
        print(f"latency median {rep['latency_s']['median']:.2f} s, p95 {rep['latency_s']['p95']:.2f} s; models {rep['models']}")


# ---- run -------------------------------------------------------------------------------------


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--clips", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--frames", type=int, choices=(1, 4, 8, 16), default=1)
    p.add_argument("--mode", choices=("end", "spread"), default="end")
    p.add_argument("--every", type=int, default=10)
    p.add_argument("--pixels", type=int, default=MIN_PIXELS)
    p.add_argument("--view", choices=("full", "crop"), default="full")
    p.add_argument("--crop-m", type=float, default=CROP_M)
    p.add_argument("--cut", choices=("end", "half"), default="end")
    p.add_argument("--marks", choices=("plain", "loud"), default="plain")
    p.add_argument("--set", dest="qset", choices=("marks", "places", "failure"), default="marks")
    p.add_argument("--trail", action="store_true")
    p.add_argument("--service", choices=tuple(SERVICES), default="typesafe")
    p.add_argument("--model", default=None, help="default: the model of the service")
    p.add_argument("--url", default=None, help="default: the address of the service")
    p.add_argument("--resolution", choices=RESOLUTIONS, default=None, help="--service gemini only: the resolution of each image block")
    p.add_argument("--send", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--max-calls", type=int, default=250)
    p.add_argument("--max-usd", type=float, default=2.0)
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--retry-wait", type=float, default=2.0)
    return p.parse_args(argv)


def prepare(record: dict, spec: SceneSpec, scene: int, a: argparse.Namespace) -> tuple[dict, list[bytes], dict]:
    """Return (body, pngs, facts) for one clip."""
    index = frame_index(record, scene, a.frames, a.mode, a.every, a.cut)
    loud = a.marks == "loud"
    pngs = draw_pngs(record, spec, scene, index, a.pixels, a.view, a.crop_m, loud, a.trail)
    dt = float(record["dt"])
    seconds = [round((index[-1] - i) * dt, 3) for i in index]
    num_crates, floor_m = int(record["crates"].shape[2]), 2 * spec.arena_half
    if a.qset == "places":
        every, truth = place_questions(num_crates, floor_m, loud, a.trail), place_truths(record, scene, index, a.view, a.trail)
    elif a.qset == "failure":
        every, truth = failure_questions(a.frames, a.trail), failure_truths(record, scene)
    else:
        every, truth = questions(num_crates, a.frames, len(spec.walls) > 0, floor_m, loud), truths(record, scene, index)
        if a.view == "crop":  # a window round the robot shows no bay and no room
            truth = {"holding": truth["holding"]}
        elif a.cut == "half":  # all_delivered asks how the scene ends, and this clip ends before
            del truth["all_delivered"]
    qs = {k: every[k] for k in truth}
    note = f" Each frame shows a square of {a.crop_m:g} m round the robot; the floor is {floor_m:g} m wide." if a.view == "crop" else ""
    body = build_request(a.model, pngs, seconds, qs, note, a.service, a.resolution)
    facts = {"scene": scene, "success": bool(record["success"][scene]), "index": index, "truth": truth}
    return body, pngs, facts


def run(a: argparse.Namespace, key: str) -> int:
    out = Path(a.out)
    service = SERVICES[a.service]
    a.model, a.url = a.model or service.model, a.url or service.url
    if a.report_only:
        rep = report(out)
        write_text(out / "report.json", json.dumps(rep, indent=1), key)
        print_report(rep)
        return 0
    if not MIN_PIXELS <= a.pixels <= MAX_PIXELS:
        raise ProbeError(f"--pixels must be {MIN_PIXELS} to {MAX_PIXELS}, got {a.pixels}. The API refuses other sizes; nothing was drawn or sent. Pass --pixels 280.", 2)
    if a.every < 1:
        raise ProbeError(f"--every must be 1 or more, got {a.every}. Nothing was sent. Pass a positive step count.", 2)
    if a.resolution and a.service != "gemini":
        raise ProbeError("--resolution is a field of the Decisions API. Nothing was drawn or sent. Add --service gemini or leave out --resolution.", 2)
    record = load_record(a.record)
    spec = SceneSpec.from_record(record)
    if a.view == "crop":
        if not (math.isfinite(a.crop_m) and a.crop_m > 0):
            raise ProbeError(f"--crop-m must be positive, got {a.crop_m}. Nothing was drawn or sent. Pass the side of the window in metres.", 2)
        source = a.pixels * (2 * spec.arena_half + 0.5 + a.crop_m) / a.crop_m
        if source > MAX_CROP_SOURCE:
            raise ProbeError(f"--crop-m {a.crop_m:g} with --pixels {a.pixels} needs a source picture of {source:.0f} pixels; the limit is {MAX_CROP_SOURCE}. "
                             "Nothing was drawn or sent. Pass a larger --crop-m or fewer --pixels.", 2)
    if a.qset == "failure":
        if a.view != "full" or a.cut != "end" or a.marks != "plain":
            raise ProbeError("--set failure asks about the whole attempt in the plain full view. Nothing was drawn or sent. "
                             "Leave out --view crop, --cut half, and --marks loud.", 2)
        scenes = choose_failed(np.asarray(record["success"], dtype=bool), a.clips, a.seed)
    else:
        scenes = choose_clips(np.asarray(record["success"], dtype=bool), a.clips, a.seed)
    name = (f"f{a.frames}_{a.mode}_e{a.every}_p{a.pixels}" + (f"_crop{a.crop_m:g}" if a.view == "crop" else "")
            + ("_half" if a.cut == "half" else "") + ("_loud" if a.marks == "loud" else "") + {"marks": "", "places": "_places", "failure": "_failure"}[a.qset] + ("_trail" if a.trail else "")
            + (f"_r{a.resolution}" if a.resolution else ""))
    setting = {"service": a.service, "resolution": a.resolution, "frames": a.frames, "mode": a.mode, "every": a.every, "pixels": a.pixels, "model": a.model,
               "view": a.view, "crop_m": a.crop_m if a.view == "crop" else None, "marks": a.marks, "set": a.qset, "cut": a.cut, "trail": a.trail}
    todo = [s for s in scenes if not (out / name / f"clip{s:05d}.json").exists()]
    if a.dry_run:
        for scene in scenes[:DRY_RUN_CLIPS]:
            body, pngs, facts = prepare(record, spec, scene, a)
            base = out / "dry_run" / name / f"clip{scene:05d}"
            write_text(base.with_name(base.name + ".request.json"), json.dumps({**facts, "request": without_images(body)}, indent=1), key)
            for k, png in enumerate(pngs):
                (base.with_name(f"{base.name}_f{k}.png")).write_bytes(png)
        print(f"Dry run: wrote {min(DRY_RUN_CLIPS, len(scenes))} requests and their pictures to {out / 'dry_run' / name}. Nothing was sent.")
        return 0
    if not a.send or not key:
        need = [x for x, ok in (("the flag --send", a.send), (f"the variable {service.key_var}", bool(key))) if not ok]
        print(f"Would send {len(todo)} of {len(scenes)} clips of {name} to {a.url}. Nothing was sent. Add {' and '.join(need)} to send.")
        return 2
    budget = Budget(a.max_calls, a.max_usd, *spent_usd(out, service.usd_per_input_token))
    for scene in todo:
        body, _, facts = prepare(record, spec, scene, a)
        if not body["questions"]:  # the API refuses a request with no question (422)
            print(f"clip {scene}: no question has a clear answer in this clip. Nothing was sent for it.")
            continue
        status, raw, latency, attempts = send_with_retry(a.url, body, key, a.timeout, a.retry_wait, budget, service)
        try:
            response: object = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            response = {"unparsed": raw[:2000].decode("utf-8", errors="replace")}
            print(f"clip {scene}: the answer is not JSON. The file keeps the first 2000 characters; the report counts it as a bad answer.")
        budget.add(call_cost(response, service.usd_per_input_token)[1])
        saved = {"setting_name": name, "setting": setting, **facts, "request": without_images(body), "response": response,
                 "status": status, "latency_s": latency, "attempts": attempts, "sent_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        write_text(out / name / f"clip{scene:05d}.json", json.dumps(saved, indent=1), key)
        print(f"clip {scene}: status {status}, {latency:.2f} s, spend ${budget.spent_usd:.4f}")
    rep = report(out)
    write_text(out / "report.json", json.dumps(rep, indent=1), key)
    print_report(rep)
    return 0


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    key = os.environ.get(SERVICES[a.service].key_var, "").strip()
    try:
        return run(a, key)
    except ProbeError as err:
        print(f"jev_probe stopped: {err}", file=sys.stderr)
        return err.code
    except BudgetStop as err:
        print(f"jev_probe stopped: {err}", file=sys.stderr)
        rep = report(Path(a.out))
        write_text(Path(a.out) / "report.json", json.dumps(rep, indent=1), key)
        print_report(rep)
        return 3


if __name__ == "__main__":
    sys.exit(main())
