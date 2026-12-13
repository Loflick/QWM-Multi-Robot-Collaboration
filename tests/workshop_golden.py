"""The golden script of the workshop world (jev/design/KIT.md section 7).

It uses only the API that exists at commit 224ed82 and after the task seam. So the same script runs
against the old package and the new package, and the hashes must be equal. It prints one line for
each case and the folder of the qwm package that it imported.

Run: python tests/workshop_golden.py, with PYTHONPATH set to the folder that holds qwm.
QWM_GOLDEN_DEVICE names the device (default cpu). The one-time GPU check sets it to cuda.
"""

from __future__ import annotations

import dataclasses
import hashlib
import os
import sys

import numpy as np
import torch

import qwm
from qwm.workshop import WorkshopConfig, WorkshopEnv
from qwm.workshop_script import WorkshopScript

BODY_NAMES = ("omni", "diff", "car", "reach", "fork")
OPTIONS = {
    "open3": {},
    "open1": {"num_crates": 1},
    "door": {"layout": "door", "arena_half": 5.0, "horizon": 300, "num_pillars": 2},
}
SCENES, SEED, STEPS, SNAP_AT = 64, 5, 320, 100
NOISE, SCRIPT_SEED, RANDOM_SEED = 0.2, 5, 7
DEVICE = os.environ.get("QWM_GOLDEN_DEVICE", "cpu")
SAVED = ("robot", "crates", "bays", "pillars", "held", "hold_offset", "step_count")
STATE_KEYS = ("bays", "in_bay", "target", "decoder_target")
INFO_KEYS = ("success", "final_local", "final_pos_error", "final_in_bay")


def _feed(digest: "hashlib._Hash", value: torch.Tensor) -> None:
    array = value.detach().cpu().contiguous().numpy()
    digest.update(str((array.dtype.str, array.shape)).encode())
    digest.update(np.ascontiguousarray(array).tobytes())


def _step_digest(env: WorkshopEnv, action: torch.Tensor) -> bytes:
    """Return the SHA-256 digest of one step: the action, the step results, and the state after it."""
    obs, reward, terminated, truncated, info = env.step(action)
    digest = hashlib.sha256()
    for name in SAVED:
        _feed(digest, getattr(env, name))
    for value in (obs["local"], action, reward, terminated, truncated):
        _feed(digest, value)
    for key in INFO_KEYS:
        _feed(digest, info[key])
    state = env.state()
    for key in STATE_KEYS:
        _feed(digest, state[key])
    return digest.digest()


def run_case(body: str, options: dict[str, object]) -> str:
    """Run one case and return its hash. Raise RuntimeError when the replay after a restore differs."""
    cfg = dataclasses.replace(WorkshopConfig(), **options)
    env = WorkshopEnv(SCENES, body, DEVICE, cfg, SEED)
    script = WorkshopScript(env, NOISE, SCRIPT_SEED)
    gen = torch.Generator().manual_seed(RANDOM_SEED)
    total = hashlib.sha256()
    actions: dict[int, torch.Tensor] = {}
    first: dict[int, bytes] = {}
    saved = None
    for k in range(1, STEPS + 1):
        if k % 2 == 0:
            action = script.act()
        else:
            action = (torch.rand(SCENES, 1, 3, generator=gen) * 2 - 1).to(DEVICE)
        actions[k] = action.clone()
        first[k] = _step_digest(env, action)
        total.update(first[k])
        if k == SNAP_AT:
            saved = env.snapshot()
    env.restore(saved)
    for k in range(SNAP_AT + 1, STEPS + 1):
        again = _step_digest(env, actions[k])
        if again != first[k]:
            raise RuntimeError(
                f"Case {body} {options}: step {k} after the restore differs from the first run. "
                "The snapshot misses a state. Check the saved names of the world."
            )
        total.update(again)
    total.update(str(env.fallback_layouts).encode())
    return total.hexdigest()


def main() -> None:
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    print(f"QWM {os.path.dirname(os.path.abspath(qwm.__file__))}")
    print(f"DEVICE {DEVICE}")
    for options_name, options in OPTIONS.items():
        for body in BODY_NAMES:
            print(f"CASE {body} {options_name} {run_case(body, options)}")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
