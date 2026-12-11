"""Movers: discs with a constant velocity that the team does not cause. jev/e0/MOVERS.md."""

import pytest
import torch

from qwm.belief import BeliefConfig
from qwm.buffer import Buffer
from qwm.compute import pick_device
from qwm.env import LOCAL_DIM, MOVER_DIM, OBST_DIM, RECORD_DIM, EnvConfig, TransportEnv, rect_contact
from qwm.rlpd import Agent, RLPDConfig
from qwm.rollout import Runner
from qwm.scripted import ScriptedController

DEV = pick_device()
FAST = EnvConfig(num_movers=4, mover_speed=(0.9, 1.5))
STILL = EnvConfig(num_movers=1, mover_speed=(0.0, 0.0), mover_turn=0.0)

# Sums after 60 steps of the scripted controller on the CPU with 8 envs and seed 3, from the env
# before the mover option existed: payload, robot positions, local observation, open links.
BEFORE = {
    "default": (EnvConfig(), -38.657528, -135.117735, 62.846871, 106),
    "momentum": (EnvConfig(dynamics="momentum"), -32.266920, -130.205622, 55.598894, 120),
    "walls": (EnvConfig(num_walls=2, num_rough=1), -40.238275, -133.736341, 121.584070, 100),
}


def place(env, payload, robots, movers):
    """Put one env in a known scene. A mover gets zero velocity."""
    env.payload[:] = torch.tensor([payload], device=env.device)
    env.robot_pos[:] = torch.tensor([robots], device=env.device)
    env.mover_pos[:] = torch.tensor([movers], device=env.device)
    env.mover_vel[:] = 0.0


@pytest.mark.parametrize("name", list(BEFORE))
def test_zero_movers_keep_the_task(name):
    cfg, payload, robots, local, links = BEFORE[name]
    env = TransportEnv(8, device="cpu", cfg=cfg, seed=3)
    torch.manual_seed(0)
    controller = ScriptedController(env, noise=0.0)
    for _ in range(60):
        obs = env.step(controller.act())[0]
    assert env.payload.double().sum().item() == pytest.approx(payload, abs=1e-3)
    assert env.robot_pos.double().sum().item() == pytest.approx(robots, abs=1e-3)
    assert obs["local"].double().sum().item() == pytest.approx(local, abs=1e-3)
    assert int(obs["comm"].sum()) == links


def test_movers_keep_bounds_speed_and_the_payload():
    env = TransportEnv(32, device=DEV, cfg=FAST, seed=1)
    cfg = env.cfg
    limit = cfg.arena_half - cfg.mover_radius
    torch.manual_seed(0)
    controller = ScriptedController(env, noise=0.2)
    inside_mover = free_robots = 0
    for _ in range(200):
        _, _, terminated, truncated, _ = env.step(controller.act())
        assert env.mover_pos.abs().max() <= limit + 1e-5
        speed = torch.linalg.vector_norm(env.mover_vel, dim=-1)
        assert speed.min() >= 0.9 - 1e-4 and speed.max() <= 1.5 + 1e-4
        # A mover never enters the payload, and the payload never enters a mover.
        reach = rect_contact(env.mover_pos, env.payload, cfg.payload_hx, cfg.payload_hy).sdist
        assert reach.min() >= cfg.mover_radius - 1e-4
        live = ~(terminated | truncated)
        gap = torch.linalg.vector_norm(env.robot_pos[:, :, None, :] - env.mover_pos[:, None, :, :], dim=-1)
        free = ~env.latched[live]
        inside_mover += int(((gap[live] < cfg.mover_radius + cfg.robot_radius - 1e-4).any(-1) & free).sum())
        free_robots += int(free.sum())
    # A robot squeezed between a mover and the payload can stay inside the mover. Measured: 0.4 percent.
    assert inside_mover / free_robots < 0.02


def test_mover_blocks_the_payload():
    env = TransportEnv(1, device=DEV, cfg=STILL, seed=0)
    place(env, [0.0, 0.0, 0.0], [[4.0, 4.0]] * env.num_robots, [[1.3, 0.0]])
    old = env.payload.clone()
    # The right face moves from 0.8 to 1.3, the center of the mover. Only the rest pose is free.
    assert torch.equal(env._block_payload(old, torch.tensor([[0.5, 0.0, 0.0]], device=DEV)), old)
    # A step away from the mover is free.
    away = torch.tensor([[-0.5, 0.0, 0.0]], device=DEV)
    assert torch.equal(env._block_payload(old, away), away)


def test_mover_blocks_messages_and_sight():
    env = TransportEnv(1, team=(0, 0), device=DEV, cfg=STILL, seed=0)
    place(env, [3.0, 3.0, 0.0], [[-1.0, 0.0], [1.0, 0.0]], [[0.0, 0.0]])
    assert not env._comm_mask()[0, 0, 1] and not env._seen_robots()[0, 0, 1]
    env.mover_pos[:] = torch.tensor([[[0.0, 2.0]]], device=DEV)
    assert env._comm_mask()[0, 0, 1] and env._seen_robots()[0, 0, 1]
    assert not env._seen_robots()[0, 0, 0]
    # Sight of the payload: robot 0 is 2.5 m from the payload, inside its range of 3 m.
    place(env, [-3.0, 0.0, 0.0], [[-0.5, 0.0], [-4.5, 0.0]], [[-1.4, 0.0]])
    seen = env._visible()[0]
    assert not seen[0] and seen[1]
    env.mover_pos[:] = torch.tensor([[[-1.4, 2.0]]], device=DEV)
    assert env._visible()[0, 0]


def test_robots_see_movers_by_range_and_occlusion():
    cfg = EnvConfig(num_movers=2, mover_speed=(0.0, 0.0), mover_turn=0.0, mover_range=(1.0, 1.0, 15.0))
    env = TransportEnv(1, team=(0, 2), device=DEV, cfg=cfg, seed=0)
    # Robot 0 is a pusher with a mover range of 1 m. Robot 1 is the scout.
    place(env, [4.0, 4.0, 0.0], [[0.0, 0.0], [-2.0, 0.0]], [[0.8, 0.0], [2.0, 0.0]])
    seen = env._seen_movers()[0]
    assert seen[0, 0] and not seen[0, 1]          # in range, out of range
    assert seen[1, 0] and not seen[1, 1]          # the scout: mover 0 hides mover 1
    env.mover_pos[:] = torch.tensor([[[0.8, 0.0], [2.0, 2.0]]], device=DEV)
    assert env._seen_movers()[0, 1, 1]
    # The payload between the scout and a mover blocks the sight.
    place(env, [0.0, 0.0, 0.0], [[4.0, 4.0], [-2.0, 0.0]], [[2.0, 0.0], [-2.0, 2.0]])
    seen = env._seen_movers()[0]
    assert not seen[1, 0] and seen[1, 1]


def test_sensing_adds_columns_and_blind_does_not():
    on = TransportEnv(4, device=DEV, cfg=FAST, seed=0)
    off = TransportEnv(4, device=DEV, cfg=EnvConfig(num_movers=4, mover_speed=(0.9, 1.5), mover_sense=False), seed=0)
    both = TransportEnv(4, device=DEV, cfg=EnvConfig(num_movers=1, num_walls=1), seed=0)
    # Sensing draws no random numbers, so both see the same movers.
    torch.testing.assert_close(on.mover_pos, off.mover_pos)
    obs_on, obs_off = on.reset(), off.reset()
    assert obs_on["local"].shape[-1] == LOCAL_DIM + MOVER_DIM == on.local_dim
    assert obs_off["local"].shape[-1] == LOCAL_DIM == off.local_dim
    assert obs_on["full"].shape[-1] == on.full_dim and obs_off["full"].shape[-1] == off.full_dim
    assert both.local_dim == LOCAL_DIM + OBST_DIM + MOVER_DIM
    assert both.reset()["full"].shape[-1] == both.full_dim


def test_mover_columns_hold_the_nearest_seen_movers():
    cfg = EnvConfig(num_movers=3, mover_speed=(0.0, 0.0), mover_turn=0.0)
    env = TransportEnv(1, team=(0,), device=DEV, cfg=cfg, seed=0)
    place(env, [4.0, 4.0, 0.0], [[0.0, 0.0]], [[2.0, 0.0], [0.0, -1.0], [-4.0, 0.0]])
    columns = env._local_obs()[0, 0, LOCAL_DIM:]
    scale = env.cfg.arena_half
    expected = torch.tensor([0.0, -1.0 / scale, 1.0, 2.0 / scale, 0.0, 1.0], device=DEV)
    torch.testing.assert_close(columns, expected)
    # One mover in range: the second slot is empty.
    env.mover_pos[:] = torch.tensor([[[4.0, 0.0], [0.0, -1.0], [-4.0, 0.0]]], device=DEV)
    columns = env._local_obs()[0, 0, LOCAL_DIM:]
    torch.testing.assert_close(columns, torch.tensor([0.0, -1.0 / scale, 1.0, 0.0, 0.0, 0.0], device=DEV))


@pytest.mark.parametrize("movers", [0, 3])
def test_state_holds_the_scene(movers):
    env = TransportEnv(5, device=DEV, cfg=EnvConfig(num_movers=movers), seed=0)
    state, k = env.state(), env.num_robots
    assert state["robot_type"].shape == (k,)
    assert state["mover_pos"].shape == (5, movers, 2) and state["mover_vel"].shape == (5, movers, 2)
    assert state["mover_radius"].shape == (5, movers)
    assert state["seen_payload"].shape == (5, k) and state["seen_payload"].dtype == torch.bool
    assert state["seen_robot"].shape == (5, k, k) and state["seen_mover"].shape == (5, k, movers)


def test_a_wrong_mover_config_fails_at_the_start():
    with pytest.raises(ValueError, match="mover_speed"):
        TransportEnv(2, device=DEV, cfg=EnvConfig(num_movers=1, mover_speed=(1.0, 0.5)))
    with pytest.raises(ValueError, match="mover_radius"):
        TransportEnv(2, device=DEV, cfg=EnvConfig(num_movers=1, mover_radius=0.0))
    with pytest.raises(ValueError, match="num_movers"):
        TransportEnv(2, device=DEV, cfg=EnvConfig(num_movers=-1))


def test_agent_learns_from_mover_obs():
    env = TransportEnv(4, device=DEV, cfg=FAST, seed=0)
    agent = Agent(env.types, RLPDConfig(local_dim=env.local_dim), DEV)
    buf = Buffer(4, 64, env.types, DEV, 0, env.local_dim)
    runner = Runner(env, buf, BeliefConfig(lag=1), agent.nets, "belief")
    for _ in range(40):
        runner.step("sample")
    out = agent.update(buf, buf)
    assert all(torch.isfinite(torch.tensor(v)) for v in out.values())


def test_a_hit_robot_cannot_act_for_the_stun_steps():
    cfg = EnvConfig(num_movers=1, mover_speed=(0.0, 0.0), mover_turn=0.0, mover_stun=3)
    env = TransportEnv(1, team=(0, 0), device=DEV, cfg=cfg, seed=0)
    # Robot 0 stands inside the reach of the mover (0.5 m). Robot 1 is far away.
    place(env, [4.0, 4.0, 0.0], [[0.3, 0.0], [-3.0, 0.0]], [[0.0, 0.0]])
    go = torch.tensor([[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], device=DEV)
    info = env.step(go)[4]
    assert info["mover_hit"][0, 0] and not info["mover_hit"][0, 1]
    start = env.robot_pos.clone()
    for _ in range(3):
        env.step(go)
    assert torch.allclose(env.robot_pos[0, 0], start[0, 0])           # stunned for 3 steps
    assert env.robot_pos[0, 1, 0] > start[0, 1, 0] + 0.4             # the other robot moves
    env.step(go)
    assert env.robot_pos[0, 0, 0] > start[0, 0, 0] + 0.1             # free again


def test_a_mover_only_blocks_without_the_stun_rule():
    env = TransportEnv(1, team=(0, 0), device=DEV, cfg=STILL, seed=0)
    place(env, [4.0, 4.0, 0.0], [[0.3, 0.0], [-3.0, 0.0]], [[0.0, 0.0]])
    go = torch.tensor([[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], device=DEV)
    info = env.step(go)[4]
    start = env.robot_pos.clone()
    env.step(go)
    assert info["mover_hit"][0, 0]
    assert env.robot_pos[0, 0, 0] > start[0, 0, 0] + 0.1



def test_a_mover_that_runs_into_the_payload_sets_the_flag():
    cfg = EnvConfig(num_movers=1, mover_speed=(1.0, 1.0), mover_turn=0.0)
    env = TransportEnv(1, device=DEV, cfg=cfg, seed=0)
    # The right face is at 0.8. The mover starts 0.45 m from it and comes at 0.1 m in each step.
    place(env, [0.0, 0.0, 0.0], [[4.0, 4.0]] * env.num_robots, [[1.25, 0.0]])
    env.mover_vel[:] = torch.tensor([[[-1.0, 0.0]]], device=DEV)
    idle = torch.zeros(1, env.num_robots, 3, device=DEV)
    infos = [env.step(idle)[4] for _ in range(3)]
    assert [bool(i["payload_hit"][0]) for i in infos] == [False, True, False]      # free, the touch, the mover leaves
    assert not any(bool(i["payload_driven"][0]) for i in infos)                    # the payload rests


def test_a_payload_that_moves_into_a_mover_sets_the_flag():
    env = TransportEnv(1, team=(0, 0, 0, 0), device=DEV, cfg=STILL, seed=0)
    # Four pushers on the left face move the payload by 0.025 m. The mover rests 0.01 m from the right face.
    robots = [[-1.0, -0.3], [-1.0, -0.1], [-1.0, 0.1], [-1.0, 0.3]]
    place(env, [0.0, 0.0, 0.0], robots, [[1.11, 0.0]])
    push = torch.tensor([[[0.0, 0.0, 1.0]] * 4], device=DEV)
    info = env.step(push)[4]
    assert info["payload_hit"][0] and info["payload_driven"][0]
    assert abs(float(info["final_payload"][0, 0])) < 1e-6      # the mover blocks the move
    place(env, [0.0, 0.0, 0.0], robots, [[3.0, 0.0]])
    info = env.step(push)[4]
    assert not info["payload_hit"][0] and float(info["final_payload"][0, 0]) > 0.02


def test_no_movers_never_set_the_payload_flag():
    env = TransportEnv(4, device=DEV, cfg=EnvConfig(), seed=0)
    controller = ScriptedController(env, noise=0.2)
    for _ in range(20):
        info = env.step(controller.act())[4]
        assert not info["payload_hit"].any()


def test_the_object_record_adds_columns_only_when_it_is_on():
    plain = TransportEnv(2, device=DEV, cfg=FAST, seed=0)
    assert plain.record_col == -1 and plain.mover_col == LOCAL_DIM and plain.local_dim == LOCAL_DIM + MOVER_DIM
    cfg = EnvConfig(num_movers=4, mover_speed=(0.9, 1.5), object_record=True)
    env = TransportEnv(2, device=DEV, cfg=cfg, seed=0)
    assert env.record_col == LOCAL_DIM + MOVER_DIM and env.local_dim == LOCAL_DIM + MOVER_DIM + RECORD_DIM
    assert env.reset()["local"].shape[-1] == env.local_dim
    # Without movers the record has the payload only, and the mover part is zero.
    alone = TransportEnv(2, device=DEV, cfg=EnvConfig(object_record=True), seed=0)
    assert alone.mover_col == -1 and alone.record_col == LOCAL_DIM and alone.local_dim == LOCAL_DIM + RECORD_DIM
    with pytest.raises(ValueError, match="object_record needs mover_sense"):
        TransportEnv(1, device=DEV, cfg=EnvConfig(num_movers=1, mover_sense=False, object_record=True), seed=0)


def test_the_object_record_holds_the_exact_relative_velocities():
    cfg = EnvConfig(num_movers=1, mover_speed=(1.0, 1.0), mover_turn=0.0, object_record=True)
    env = TransportEnv(1, team=(0, 0), device=DEV, cfg=cfg, seed=0)
    # Robot 0 is 2 m from the payload center and moves at 1.5 m/s along x. Robot 1 is far from all.
    place(env, [0.0, 0.0, 0.0], [[-2.0, 0.0], [4.5, 4.5]], [[-2.0, 1.5]])
    env.mover_vel[:] = torch.tensor([[[0.0, -1.0]]], device=DEV)
    go = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]], device=DEV)
    record = env.step(go)[0]["local"][0, :, env.record_col:]
    want = torch.tensor([-1.0, 0.0, 0.0, -1.0, -1.0 / 1.5, 0.0, 0.0, 0.0, 0.0], device=DEV)
    assert torch.allclose(record[0], want, atol=1e-5)      # payload, the mover, no second mover
    assert torch.equal(record[1], torch.zeros(RECORD_DIM, device=DEV))      # robot 1 sees no object
    # The record follows the order of the mover columns: the seen flag of the first mover is set for robot 0.
    assert env._observe()["local"][0, 0, env.mover_col + 2] == 1.0
    # After a reset the velocities are zero.
    env.reset()
    assert torch.equal(env.robot_vel, torch.zeros_like(env.robot_vel))


def test_agent_learns_from_the_object_record():
    cfg = EnvConfig(num_movers=4, mover_speed=(0.9, 1.5), object_record=True)
    env = TransportEnv(4, device=DEV, cfg=cfg, seed=0)
    agent = Agent(env.types, RLPDConfig(local_dim=env.local_dim), DEV)
    buf = Buffer(4, 64, env.types, DEV, 0, env.local_dim)
    runner = Runner(env, buf, BeliefConfig(lag=1), agent.nets, "belief")
    for _ in range(40):
        runner.step("sample")
    out = agent.update(buf, buf)
    assert all(torch.isfinite(torch.tensor(v)) for v in out.values())
