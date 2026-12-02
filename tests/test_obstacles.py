"""Obstacles, team specs, and the platform helpers. docs/obstacles.md."""

import os
import sys

import pytest
import torch

from qwm.buffer import Buffer
from qwm.compute import os_name, pick_device
from qwm.env import (
    LOCAL_DIM,
    OBST_DIM,
    EnvConfig,
    TransportEnv,
    payload_hits_boxes,
)
from qwm.rlpd import Agent, RLPDConfig
from qwm.scripted import ScriptedController

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from common import parse_team  # noqa: E402

DEV = pick_device()


def roll(env, steps, seed=0):
    g = torch.Generator(device=env.device).manual_seed(seed)
    for _ in range(steps):
        a = torch.rand(env.num_envs, env.num_robots, 3, generator=g, device=env.device) * 2 - 1
        env.step(a)
        yield env


def test_zero_obstacles_keep_the_task():
    a = TransportEnv(8, device=DEV, seed=3)
    b = TransportEnv(8, device=DEV, cfg=EnvConfig(num_walls=0, num_rough=0), seed=3)
    assert a.local_dim == LOCAL_DIM and a.full_dim == b.full_dim
    for _ in zip(roll(a, 20), roll(b, 20)):
        torch.testing.assert_close(a.payload, b.payload)
        torch.testing.assert_close(a.robot_pos, b.robot_pos)


def test_sensing_adds_columns_and_blind_does_not():
    on = TransportEnv(4, device=DEV, cfg=EnvConfig(num_walls=2, num_rough=1), seed=0)
    off = TransportEnv(4, device=DEV, cfg=EnvConfig(num_walls=2, num_rough=1, obstacle_sense=False), seed=0)
    # Sensing draws no random numbers, so both see the same layout.
    torch.testing.assert_close(on.obst_center, off.obst_center)
    obs_on, obs_off = on.reset(), off.reset()
    assert obs_on["local"].shape[-1] == LOCAL_DIM + OBST_DIM == on.local_dim
    assert obs_off["local"].shape[-1] == LOCAL_DIM == off.local_dim
    assert obs_on["full"].shape[-1] == on.full_dim


def test_walls_clear_start_and_goal():
    cfg = EnvConfig(num_walls=4)
    env = TransportEnv(512, device=DEV, cfg=cfg, seed=1)
    c, h, a = env._walls()
    for pose in (env.payload, env.goal):
        hit = payload_hits_boxes(pose, cfg.payload_hx, cfg.payload_hy, c, h, cfg.obstacle_clear - 1e-4)
        assert not (hit & a).any()
    assert a.float().mean() > 0.9


def test_payload_never_enters_a_wall():
    cfg = EnvConfig(num_walls=4)
    env = TransportEnv(256, device=DEV, cfg=cfg, seed=2)
    ctl = ScriptedController(env)
    for _ in range(200):
        env.step(ctl.act())
        c, h, a = env._walls()
        assert not (payload_hits_boxes(env.payload, cfg.payload_hx, cfg.payload_hy, c, h) & a).any()


def test_wall_blocks_messages_and_sight():
    env = TransportEnv(1, team=(0, 0), device=DEV, cfg=EnvConfig(num_walls=1), seed=0)
    env.payload[:] = torch.tensor([[3.0, 3.0, 0.0]], device=DEV)
    env.robot_pos[:] = torch.tensor([[[-1.0, 0.0], [1.0, 0.0]]], device=DEV)
    env.obst_center[:] = torch.tensor([[[0.0, 0.0]]], device=DEV)
    env.obst_half[:] = torch.tensor([[[0.15, 0.8]]], device=DEV)
    env.obst_active[:] = True
    assert not env._comm_mask()[0, 0, 1]
    env.obst_active[:] = False
    assert env._comm_mask()[0, 0, 1]
    # Sight: a wall between robot 0 and the payload.
    env.payload[:] = torch.tensor([[-3.0, 0.0, 0.0]], device=DEV)
    env.robot_pos[:] = torch.tensor([[[1.0, 0.0], [-4.5, 0.0]]], device=DEV)
    env.obst_active[:] = True
    seen = env._visible()[0]
    assert not seen[0] and seen[1]


def test_rough_patch_slows_the_push():
    def travel(cfg):
        env = TransportEnv(1, team=(0, 0, 0, 0), device=DEV, cfg=cfg, seed=0)
        env.payload[:] = torch.tensor([[0.0, 0.0, 0.0]], device=DEV)
        env.goal[:] = torch.tensor([[4.0, 0.0, 0.0]], device=DEV)
        if env.num_rough:
            env.obst_center[:] = torch.tensor([[[0.0, 0.0]]], device=DEV)
            env.obst_half[:] = 2.0
            env.obst_active[:] = True
        # Four pushers on the back face push +x.
        env.robot_pos[:] = torch.tensor([[[-1.0, y] for y in (-0.3, -0.1, 0.1, 0.3)]], device=DEV)
        act = torch.tensor([[[1.0, 0.0, 1.0]] * 4], device=DEV)
        for _ in range(5):
            env.step(act)
        return float(env.payload[0, 0])
    plain, rough = travel(EnvConfig()), travel(EnvConfig(num_rough=1, rough_mult=1.1))
    assert 0 < rough < plain


def test_robots_spawn_outside_walls():
    cfg = EnvConfig(num_walls=4)
    env = TransportEnv(256, device=DEV, cfg=cfg, seed=4)
    c, h, a = env._walls()
    p = env.robot_pos[:, :, None]
    q = torch.maximum(torch.minimum(p, (c + h)[:, None]), (c - h)[:, None])
    d = torch.linalg.vector_norm(q - p, dim=-1)
    assert ((d >= cfg.robot_radius - 1e-4) | ~a[:, None]).float().mean() > 0.999


def test_agent_learns_from_obstacle_obs():
    env = TransportEnv(4, device=DEV, cfg=EnvConfig(num_walls=2, num_rough=1), seed=0)
    agent = Agent(env.types, RLPDConfig(local_dim=env.local_dim), DEV)
    buf = Buffer(4, 64, env.types, DEV, 0, env.local_dim)
    from qwm.belief import BeliefConfig
    from qwm.rollout import Runner
    runner = Runner(env, buf, BeliefConfig(lag=1), agent.nets, "belief")
    for _ in range(40):
        runner.step("sample")
    out = agent.update(buf, buf)
    assert all(torch.isfinite(torch.tensor(v)) for v in out.values())


def test_team_spec():
    assert parse_team("p10g6s2") == (0,) * 10 + (1,) * 6 + (2,) * 2
    assert len(parse_team("default")) == 6
    with pytest.raises(ValueError):
        parse_team("p0g0s0")
    env = TransportEnv(4, team=parse_team("p12g8s2"), device=DEV, seed=0)
    assert env.reset()["local"].shape[1] == 22


def test_platform_helpers():
    assert os_name() in ("linux", "windows", "macos")
    assert pick_device("mjlab") in ("cuda", "cpu")
