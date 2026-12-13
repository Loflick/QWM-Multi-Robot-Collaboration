"""The saved motion model of a robot: one definition of its input, its file, and its prediction.

The model is `move_action` of jev/workshop/readout.py (jev/design/PLANNER_HOOK.md sections 2.3 and
3). It maps the present belief, the sensed pose, the actions, and the count of steps to the change
of the pose. readout.py trains it and writes the file. The planner hook loads the file.
"""

from __future__ import annotations

import hashlib
import os

import torch
from torch import Tensor

from qwm.nets import LATENT, mlp

FORMAT = 1
INPUT = ["belief 64", "pose 4", "a0 3", "a1 3", "k 1"]
IN_DIM = LATENT + 4 + 3 + 3 + 1  # 75
HIDDEN, LAYERS = 256, 2
TASK = "deliver"  # the world of this commit has one task only
# The arguments of scripts/evaluate.py that set the action rule and the belief: readout.py reads them.
# The motion file holds them in eval.args, and the hook run must have the same values.
RULE_ARGS = ("policy", "depth", "candidates", "beam", "beta", "mode", "scorer", "gate", "gate_fallback",
             "gate_shuffle", "lcb", "lag", "dropout", "no_messages", "no_roll")
COMMAND = "python jev/workshop/readout.py <body folder> <out.json> --eval <eval of the selected rule>"


class Refusal(ValueError):
    """The hook refuses a setting or a file. The message names the cause and the next step."""


def action_input(b0: Tensor, start: Tensor, a0: Tensor, a1: Tensor, k: int | Tensor) -> Tensor:
    """The 75 input values of the model for step k (1 or 2). For k = 1 the second action is zero.

    k is an int, or a tensor of shape [..., 1] that holds 1 or 2 for each row.
    """
    if isinstance(k, Tensor):
        second = torch.where(k == 2, a1, torch.zeros_like(a1))
        steps = k.to(a0.dtype)
    else:
        second = a1 if k == 2 else torch.zeros_like(a1)
        steps = torch.full_like(a0[..., :1], float(k))
    return torch.cat((b0, start, a0, second, steps), dim=-1)


def sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save(path: str, net: torch.nn.Module, meta: dict) -> None:
    """Write the motion file. meta holds the facts of PLANNER_HOOK.md section 3 that the caller knows."""
    torch.save({"format": FORMAT, "state_dict": net.state_dict(), "input": INPUT, "hidden": HIDDEN,
                "layers": LAYERS, "norm": "none", **meta}, path)


class MotionModel:
    """A loaded motion model in eval mode. It makes no random draw."""

    def __init__(self, net: torch.nn.Module) -> None:
        self.net = net.eval()

    @classmethod
    def load(cls, path: str, expect: dict, max_error_1: float, max_error_2: float,
             device: str | torch.device = "cpu") -> "MotionModel":
        """Load the file and refuse it when it does not belong to this robot (section 12).

        expect holds `body`, `task`, `QWM_WS_OPTS`, `sha256` of the checkpoint, `arena_half`, `dt`,
        and `eval_args`, the rule arguments of this run that the file must hold in `eval.args`.
        """
        if not os.path.exists(path):
            raise Refusal(f"The motion file {path} does not exist. The hook did not start. "
                          f"Write it with: {COMMAND}")
        saved = torch.load(path, map_location=device, weights_only=False)
        if not isinstance(saved, dict) or "format" not in saved:
            raise Refusal(f"The file {path} has no format: it is an old readout_*.pt or another file. "
                          f"The hook did not start. Write a motion file with: {COMMAND}")

        def need(*keys):
            value = saved
            for key in keys:
                if not isinstance(value, dict) or key not in value:
                    raise Refusal(f"The motion file {path} has no key {'.'.join(keys)}. The hook did not start. "
                                  f"Write the file again with: {COMMAND}")
                value = value[key]
            return value

        if saved["format"] != FORMAT:
            raise Refusal(f"The file {path} has format {saved['format']}, this code reads format {FORMAT}. "
                          f"The hook did not start. Write the file again with: {COMMAND}")
        facts = [(("body",), expect["body"]), (("task",), expect["task"]), (("QWM_WS_OPTS",), expect["QWM_WS_OPTS"]),
                 (("checkpoint", "sha256"), expect["sha256"]), (("arena_half",), expect["arena_half"]),
                 (("dt",), expect["dt"])]
        facts += [(("eval", "args", key), want) for key, want in expect["eval_args"].items()]
        for keys, want in facts:
            have = need(*keys)
            if have != want:
                raise Refusal(f"The motion file {path} is for {keys[-1]} {have!r}, this run has {want!r}. "
                              f"The hook did not start. Train the motion model for this run with: {COMMAND}")
        for k, limit in ((1, max_error_1), (2, max_error_2)):
            error = need("error", "pick", f"{k}_steps", "median")
            if not error <= limit:
                raise Refusal(f"The motion model has a median place error of {error} m after {k} step(s) on "
                              f"the pick candidates, above the limit {limit} m. The hook did not start. "
                              f"Train a better model, or give --max-error-{k} on purpose.")
        weight = need("state_dict", "0.weight")
        if need("input") != INPUT or weight.shape[1] != IN_DIM:
            raise Refusal(f"The motion model of {path} has the input {saved['input']} of dimension "
                          f"{weight.shape[1]}, this code needs {INPUT} of dimension {IN_DIM}. "
                          f"The hook did not start. Write the file again with: {COMMAND}")
        net = mlp(IN_DIM, 4, need("hidden"), need("layers")).to(device)
        net.load_state_dict(saved["state_dict"])
        return cls(net)

    @torch.no_grad()
    def predict(self, b0: Tensor, start: Tensor, a0: Tensor, a1: Tensor, k: int | Tensor) -> Tensor:
        """The pose (x / A, y / A, cos, sin) after step k. The heading is not renormalized."""
        return start + self.net(action_input(b0, start, a0, a1, k))
