"""Draft written tests of the failure labels of the task Deliver (jev/LABELS.md section 11).

Usage: deliver_labels.py <scenes file> [<scenes file> ...]

A scenes file is a record of record_scenes.py. The script prints, for each record, how many failed
scenes get each label, and one line for each failed scene. It reads files only.

Each test reads the state of the simulator of one scene and returns the step of the first fault, or
None. The label list is a draft: the persons write the list (jev/LABELS.md decision 1), and a number
in this file can change until the list is frozen.
"""
import sys

import numpy as np

# The order is the order of the list that a labeller reads. "none" is the last entry.
LABELS = ("stuck", "knocks_out", "fumbles", "none")
RECORD_KEYS = ("robot", "crates", "held", "bays", "pillars", "walls", "length", "success",
               "arena_half", "crate_radius", "bay_tol", "pillar_radius", "body_radius")

STUCK_STEPS = 60  # the length of the span of the stuck test: 15 s at 0.25 s for a step
STUCK_SHARE = 0.8  # the robot or its crate touches an obstacle in this share of the span
TOUCH_M = 0.05  # the robot or its crate touches an obstacle when the free gap is below this
FUMBLE_GRIPS = 5  # this many grips of one crate that end outside its bay


class LabelError(Exception):
    """The input is not a record that the tests can read."""


def load_record(path: str) -> dict[str, np.ndarray]:
    try:
        with np.load(path, allow_pickle=False) as data:
            record = {k: data[k] for k in data.files}
    except (OSError, ValueError) as err:
        raise LabelError(f"Cannot read the record {path}: {err}. No label was made. "
                         "Pass the npz file that record_scenes.py wrote.") from err
    missing = [k for k in RECORD_KEYS if k not in record]
    if missing:
        raise LabelError(f"The record {path} has no keys {missing}. No label was made. "
                         "Pass a record of a Deliver run.")
    return record


def obstacle_gap(points: np.ndarray, radius: float, record: dict, scene: int) -> np.ndarray:
    """Return [T]: the free distance from a disc at points [T, 2] to the nearest wall, pillar, or edge."""
    gap = float(record["arena_half"]) - np.abs(points).max(axis=-1) - radius
    for x0, y0, x1, y1 in np.asarray(record["walls"], dtype=np.float64).reshape(-1, 4):
        dx = np.maximum(np.maximum(x0 - points[:, 0], points[:, 0] - x1), 0.0)
        dy = np.maximum(np.maximum(y0 - points[:, 1], points[:, 1] - y1), 0.0)
        gap = np.minimum(gap, np.hypot(dx, dy) - radius)
    for pillar in np.asarray(record["pillars"][scene], dtype=np.float64).reshape(-1, 2):
        gap = np.minimum(gap, np.linalg.norm(points - pillar, axis=-1) - radius - float(record["pillar_radius"]))
    return gap


def scene_arrays(record: dict, scene: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the robot place [T, 2], the crates [T, N, 2], the held crate [T], and in_bay [T, N]."""
    if not 0 <= scene < len(record["length"]):
        raise LabelError(f"The record has no scene {scene}: it holds {len(record['length'])} scenes. "
                         "No label was made. Pass a scene number of the record.")
    last = int(record["length"][scene]) + 1
    robot = np.asarray(record["robot"][scene, :last, :2], dtype=np.float64)
    crates = np.asarray(record["crates"][scene, :last], dtype=np.float64)
    held = np.asarray(record["held"][scene, :last], dtype=np.int64)
    bays = np.asarray(record["bays"][scene], dtype=np.float64)
    in_bay = np.linalg.norm(crates - bays[None], axis=-1) < float(record["bay_tol"])
    return robot, crates, held, in_bay


def spans(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return (start, end) of each run of True values; end is the first index after the run."""
    edges = np.flatnonzero(np.diff(np.concatenate(([False], mask.astype(bool), [False])).astype(np.int8)))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def stuck_step(record: dict, scene: int) -> int | None:
    """The robot or the crate that it holds touches an obstacle in STUCK_SHARE of a span of STUCK_STEPS."""
    robot, crates, held, _ = scene_arrays(record, scene)
    gap = obstacle_gap(robot, float(record["body_radius"]), record, scene)
    for crate in range(crates.shape[1]):
        crate_gap = obstacle_gap(crates[:, crate], float(record["crate_radius"]), record, scene)
        gap = np.where(held == crate, np.minimum(gap, crate_gap), gap)
    touch = gap < TOUCH_M
    if len(touch) <= STUCK_STEPS:
        return None
    count = np.concatenate(([0], np.cumsum(touch)))
    spans_ok = np.flatnonzero(count[STUCK_STEPS:] - count[:-STUCK_STEPS] >= STUCK_SHARE * STUCK_STEPS)
    if len(spans_ok) == 0:
        return None
    start = int(spans_ok[0])
    return start + int(np.argmax(touch[start:]))  # the first step of the span with a touch


def knocks_out_step(record: dict, scene: int) -> int | None:
    """A crate lay in its bay with no grip, and it is outside its bay at the end: the step of its last exit.

    An exit that the robot repairs before the end does not count: it occurs in one solved scene of four.
    """
    _, _, held, in_bay = scene_arrays(record, scene)
    steps = []
    for crate in range(in_bay.shape[1]):
        if in_bay[-1, crate]:
            continue
        exits = [end for start, end in spans(in_bay[:, crate]) if (held[start:end] != crate).any()]
        if exits:
            steps.append(exits[-1])
    return min(steps) if steps else None


def fumbles_step(record: dict, scene: int) -> int | None:
    """The robot grips one crate FUMBLE_GRIPS times or more, and each of these grips ends outside its bay."""
    _, _, held, in_bay = scene_arrays(record, scene)
    steps = []
    for crate in range(in_bay.shape[1]):
        ends = [end for _, end in spans(held == crate) if end < len(held) and not in_bay[end, crate]]
        if len(ends) >= FUMBLE_GRIPS:
            steps.append(ends[0])
    return min(steps) if steps else None


TESTS = {"stuck": stuck_step, "knocks_out": knocks_out_step, "fumbles": fumbles_step}


def label_scene(record: dict, scene: int) -> dict[str, int]:
    """Return the labels of one scene with the step of the first fault of each. Empty means "none"."""
    found = {name: test(record, scene) for name, test in TESTS.items()}
    return {name: step for name, step in found.items() if step is not None}


def first_label(labels: dict[str, int]) -> str:
    """Return the label with the earliest fault; with equal steps the earlier entry of LABELS."""
    if not labels:
        return "none"
    return min(labels, key=lambda name: (labels[name], LABELS.index(name)))


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    try:
        for path in argv:
            record = load_record(path)
            failed = np.flatnonzero(~record["success"].astype(bool))
            rows = [(int(s), label_scene(record, int(s))) for s in failed]
            body = str(record["body"]) if "body" in record else path
            print(f"{body}: {len(failed)} failed scenes of {len(record['success'])}")
            for name in LABELS:
                any_count = sum(name in labels for _, labels in rows) if name != "none" else sum(not labels for _, labels in rows)
                first_count = sum(first_label(labels) == name for _, labels in rows)
                print(f"  {name:<11} in {any_count:>3} scenes, the first fault in {first_count:>3}")
            for scene, labels in rows:
                text = ", ".join(f"{name} from step {step}" for name, step in sorted(labels.items(), key=lambda kv: kv[1]))
                print(f"  scene {scene}: {text or 'none'}")
    except LabelError as err:
        print(f"deliver_labels.py: {err}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
