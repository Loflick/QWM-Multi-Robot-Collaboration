"""The object record in a message, moved forward by its age. jev/e0/ORACLE.md section 4."""

import pytest
import torch

from qwm.belief import BeliefConfig, beliefs, estimates
from qwm.buffer import Buffer
from qwm.compute import pick_device
from qwm.env import EnvConfig, TransportEnv
from qwm.nets import FEAT_DIM, LATENT, RECORD_FEAT
from qwm.rlpd import Agent, RLPDConfig
from qwm.rollout import Runner

DEV = pick_device()
CFG = EnvConfig(num_movers=1, mover_speed=(0.5, 0.5), mover_turn=0.0, object_record=True)
# Three pushers, two grippers, the scout. No robot is behind the payload, and each link is open.
ROBOTS = [[-3.0, 1.5], [-2.0, 1.5], [-1.0, 2.0], [1.0, 2.0], [2.0, 2.0], [0.0, 3.5]]


class Fixed:
    """Each robot moves at 0.3 m/s along y and does not touch the payload."""

    def __init__(self, env):
        self.action = torch.tensor([0.0, 0.2, -1.0], device=env.device).expand(1, env.num_robots, 3).clone()

    def act(self):
        return self.action


def learner_config(env, cfg=CFG):
    return RLPDConfig(local_dim=env.local_dim, message_record=True, mover_col=env.mover_col,
                      record_col=env.record_col, record_step=cfg.v_max * cfg.dt / cfg.arena_half)


def scene(lag):
    env = TransportEnv(1, device=DEV, cfg=CFG, seed=0)
    agent = Agent(env.types, learner_config(env), DEV)
    buf = Buffer(1, 64, env.types, DEV, 0, env.local_dim)
    runner = Runner(env, buf, BeliefConfig(lag=lag), agent.nets, "belief")
    env.payload[:] = torch.tensor([[0.0, 0.0, 0.0]], device=DEV)
    env.robot_pos[:] = torch.tensor([ROBOTS], device=DEV)
    env.mover_pos[:] = torch.tensor([[[-3.0, 3.0]]], device=DEV)
    env.mover_vel[:] = torch.tensor([[[0.5, 0.0]]], device=DEV)
    runner.obs = env._observe()
    return env, agent, buf, runner


@pytest.mark.parametrize("lag", [1, 4, 8])
def test_the_moved_position_is_the_true_position_for_a_constant_velocity(lag):
    env, agent, buf, runner = scene(lag)
    controller = Fixed(env)
    for _ in range(12):
        truth = env.mover_pos[0, 0] / CFG.arena_half      # what the row of this step observes
        runner.step("scripted", scripted=controller)
    row = torch.full((1,), buf.t - 1, device=DEV)
    feat = estimates(agent.nets, buf, runner.env_idx, row, False)[1][0]      # [receiver, sender, F]
    assert feat.shape == (env.num_robots, env.num_robots, FEAT_DIM + RECORD_FEAT)
    age = feat[..., 0] * 8
    payload, mover = feat[..., FEAT_DIM : FEAT_DIM + 3], feat[..., FEAT_DIM + 3 : FEAT_DIM + 6]
    off_diagonal = ~torch.eye(env.num_robots, dtype=torch.bool, device=DEV)
    old = off_diagonal & (age.round() == lag) & (mover[..., 0] == 1.0)
    assert old.sum() >= 5      # the scout sees the mover, and it sends to five robots
    assert torch.allclose(mover[old][:, 1:], truth.expand(int(old.sum()), 2), atol=1e-5)
    seen = payload[..., 0] == 1.0
    assert seen.any() and torch.allclose(payload[seen][:, 1:], torch.zeros(int(seen.sum()), 2, device=DEV), atol=1e-5)
    # An object that the sender did not see has zeros. The second mover does not exist.
    assert torch.equal(mover[mover[..., 0] == 0.0], torch.zeros_like(mover[mover[..., 0] == 0.0]))
    assert torch.equal(feat[..., FEAT_DIM + 6 :], torch.zeros_like(feat[..., FEAT_DIM + 6 :]))


def test_the_own_entry_holds_the_fresh_record():
    env, agent, buf, runner = scene(4)
    controller = Fixed(env)
    for _ in range(12):
        truth = env.mover_pos[0, 0] / CFG.arena_half
        runner.step("scripted", scripted=controller)
    row = torch.full((1,), buf.t - 1, device=DEV)
    feat = beliefs(agent.nets, buf, runner.env_idx, row, False)["feat"][0]
    own = feat.diagonal(dim1=0, dim2=1).T[:, FEAT_DIM + 3 : FEAT_DIM + 6]      # [robot, 3]
    sees = own[:, 0] == 1.0
    assert sees[0] and sees[5]      # the nearest pusher and the scout
    assert torch.allclose(own[sees][:, 1:], truth.expand(int(sees.sum()), 2), atol=1e-5)


def test_the_learner_updates_and_a_checkpoint_keeps_the_record(tmp_path):
    cfg = EnvConfig(num_movers=4, mover_speed=(0.9, 1.5), object_record=True)
    env = TransportEnv(4, device=DEV, cfg=cfg, seed=0)
    agent = Agent(env.types, learner_config(env, cfg), DEV)
    buf = Buffer(4, 64, env.types, DEV, 0, env.local_dim)
    runner = Runner(env, buf, BeliefConfig(lag=4), agent.nets, "belief")
    for _ in range(40):
        runner.step("sample")
    out = agent.update(buf, buf)
    assert all(torch.isfinite(torch.tensor(v)) for v in out.values())
    path = str(tmp_path / "agent.pt")
    agent.save(path)
    loaded = Agent.load(path, DEV)
    assert loaded.nets.record is not None and loaded.nets.fuse.kv.in_features == LATENT + FEAT_DIM + RECORD_FEAT


def test_the_message_record_needs_the_object_record():
    env = TransportEnv(1, device=DEV, cfg=EnvConfig(), seed=0)
    with pytest.raises(ValueError, match="message_record needs the object record"):
        Agent(env.types, RLPDConfig(local_dim=env.local_dim, message_record=True), DEV)
    plain = Agent(env.types, RLPDConfig(local_dim=env.local_dim), DEV)
    assert plain.nets.record is None and plain.nets.fuse.kv.in_features == LATENT + FEAT_DIM
