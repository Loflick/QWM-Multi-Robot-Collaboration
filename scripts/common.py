"""Shared argument handling for the scripts."""

from __future__ import annotations

import dataclasses
import json
import os
import random
import re

import numpy as np
import torch

from qwm.compute import clamp_envs, limit_memory, pick_device
from qwm.env import DEFAULT_TEAM, TYPE_GRIPPER, TYPE_PUSHER, TYPE_SCOUT, EnvConfig, TransportEnv


def team(pushers: int, grippers: int, scouts: int = 1) -> tuple[int, ...]:
    return (TYPE_PUSHER,) * pushers + (TYPE_GRIPPER,) * grippers + (TYPE_SCOUT,) * scouts


TEAMS = {
    "default": tuple(DEFAULT_TEAM),
    "p2g1s1": team(2, 1),
    "p4g4s1": team(4, 4),
    "p6g5s1": team(6, 5),
    "p8g7s1": team(8, 7),
}


def parse_team(name: str | None = None) -> tuple[int, ...]:
    """Return a team from a name or a p<N>g<N>s<N> spec.

    None reads QWM_TEAM, then "default". "p10g6s2" is 10 pushers, 6 grippers, 2 scouts.
    """
    name = name or os.environ.get("QWM_TEAM", "default")
    if name in TEAMS:
        return TEAMS[name]
    m = re.fullmatch(r"p(\d+)g(\d+)s(\d+)", name)
    if not m or sum(map(int, m.groups())) < 1:
        raise ValueError(f"team must be one of {list(TEAMS)} or p<N>g<N>s<N>, got {name!r}")
    return team(*map(int, m.groups()))


def setup(seed: int) -> str:
    limit_memory()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return pick_device(SIM)


SIM = os.environ.get("QWM_SIM", "2d")


def env_config() -> EnvConfig:
    """The task constants for the selected simulator.

    On mjlab the robots are velocity servos that accelerate, so a higher top speed gives the same
    reach per episode as the 2D task's instantaneous motion. Every other constant is shared.
    """
    if SIM == "mjlab":
        cfg = EnvConfig(v_max=2.5)
    elif SIM == "2d_momentum":
        cfg = EnvConfig(dynamics="momentum")
    else:
        cfg = EnvConfig()
    # QWM_ENV_OPTS="num_walls=3,num_rough=1" overrides EnvConfig fields.
    return dataclasses.replace(cfg, **parse_opts(cfg, os.environ.get("QWM_ENV_OPTS", "")))


def parse_opts(obj, text: str) -> dict:
    """Parse "key=value,..." into typed fields of a dataclass.

    A bad item raises ValueError that names the item and the valid field names, so a typo in an
    option line stops the run before it starts.
    """
    names = sorted(f.name for f in dataclasses.fields(obj))
    kind = type(obj).__name__
    out = {}
    for item in filter(None, text.split(",")):
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"The option {item!r} has no '='. No run starts. Write key=value, with a key of {kind}: {names}.")
        if key not in names:
            raise ValueError(f"{kind} has no field {key!r}. No run starts. Use one of these fields: {names}.")
        current = getattr(obj, key)
        try:
            if isinstance(current, bool):
                out[key] = value.lower() == "true"
            elif isinstance(current, tuple):
                out[key] = tuple(float(v) for v in value.split(":"))  # wall_half=1.0:0.2
            else:
                out[key] = type(current)(value)
        except ValueError:
            raise ValueError(
                f"The option {key}={value!r} is not a value of type {type(current).__name__}. No run starts. "
                f"Write a value like the default {current!r}."
            ) from None
    return out


def make_env(num_envs: int, seed: int, training: bool, team: str | None = None, device: str = "cuda", world=None):
    """Build the task on the simulator named by the QWM_SIM environment variable (2d, mjlab, or workshop).

    `world` is a subclass of WorkshopEnv to build in its place, for the workshop only."""
    n = clamp_envs(num_envs, training)
    if SIM == "workshop":
        from qwm.workshop import WorkshopConfig, WorkshopEnv

        # One robot of the body QWM_BODY. QWM_WS_OPTS="num_crates=1" overrides WorkshopConfig fields.
        # The field task names a module of qwm/workshop_tasks, for example QWM_WS_OPTS="task=route,layout=<name>".
        # The default task is deliver. The constructor of the world loads the task, and it raises
        # ValueError with the valid values for a bad task, layout, or field (jev/design/KIT.md section 10).
        # The team option has no effect here. See jev/WORKSHOP.md.
        # No default body: data and checkpoints do not record the body, so a silent default would
        # let a run mix two bodies.
        body = os.environ.get("QWM_BODY")
        if not body:
            raise ValueError("QWM_SIM=workshop needs QWM_BODY: omni, diff, car, reach, or fork.")
        if os.environ.get("QWM_ENV_OPTS"):
            raise ValueError("QWM_ENV_OPTS has no effect on the workshop world. Use QWM_WS_OPTS, or remove it.")
        ws = WorkshopConfig()
        ws = dataclasses.replace(ws, **parse_opts(ws, os.environ.get("QWM_WS_OPTS", "")))
        return (world or WorkshopEnv)(n, body=body, device=device, cfg=ws, seed=seed)
    if world is not None:
        raise ValueError(f"The world {world.__name__} needs QWM_SIM=workshop, got {SIM}. Nothing ran.")
    if SIM == "mjlab" and env_config().num_movers:
        raise ValueError("The mover option exists on the 2D simulators only. Set QWM_SIM=2d, or remove num_movers.")
    if SIM == "mjlab" and env_config().object_record:
        raise ValueError("The object record exists on the 2D simulators only. Set QWM_SIM=2d, or remove object_record.")
    if SIM == "mjlab":
        from qwm.env_mjlab import MjlabConfig, MjlabTransportEnv

        # QWM_MJ_OPTS="pusher_shape=box,robot_collision=true" overrides MjlabConfig fields.
        mj = MjlabConfig()
        for key, value in parse_opts(mj, os.environ.get("QWM_MJ_OPTS", "")).items():
            setattr(mj, key, value)
        return MjlabTransportEnv(n, team=parse_team(team), device=device, cfg=env_config(), seed=seed, mj=mj)
    if SIM not in ("2d", "2d_momentum"):
        raise ValueError(f"QWM_SIM must be 2d, 2d_momentum, mjlab, or workshop, got {SIM}")
    return TransportEnv(n, team=parse_team(team), device=device, cfg=env_config(), seed=seed)


def write_json(path: str, data: dict) -> None:
    # A result file marks a finished step, so a killed write must not leave a part of the file.
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    try:
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    print(f"wrote {path}")
