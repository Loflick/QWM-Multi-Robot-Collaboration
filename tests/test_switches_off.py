"""With every new switch off, the learner is the learner of before the oracle path. jev/e0/ORACLE.md section 5.7.

The reference values come from commit 9b8161b, the last one before the message record, on the CPU with
one thread: the sum of the absolute parameters after the build and after one update, and two losses of
that update. A new module that is built without its switch moves the random stream and fails this test.
"""

import pytest
import torch

from qwm.belief import BeliefConfig
from qwm.buffer import Buffer
from qwm.env import EnvConfig, TransportEnv
from qwm.rlpd import Agent, RLPDConfig
from qwm.rollout import Runner

BEFORE = {
    "default": (EnvConfig(), 112821.810191, 0.18604559, 0.39572251, 112826.836299),
    "movers": (EnvConfig(num_movers=4, mover_speed=(0.9, 1.5)), 113705.687247, 0.13904142, 0.32645085, 113710.099643),
}


def total(agent):
    return sum(float(p.detach().abs().sum()) for p in agent.nets.parameters())


@pytest.mark.parametrize("name", list(BEFORE))
def test_the_learner_is_the_same_with_the_switches_off(name):
    cfg, built, critic_loss, dec_b_loss, updated = BEFORE[name]
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(0)
        env = TransportEnv(4, device="cpu", cfg=cfg, seed=0)
        agent = Agent(env.types, RLPDConfig(local_dim=env.local_dim), "cpu")
        assert total(agent) == pytest.approx(built, abs=1.0)      # another machine sums in another order
        buf = Buffer(4, 64, env.types, "cpu", 0, env.local_dim)
        runner = Runner(env, buf, BeliefConfig(lag=4), agent.nets, "belief")
        for _ in range(40):
            runner.step("sample")
        out = agent.update(buf, buf)
        assert out["critic_loss"] == pytest.approx(critic_loss, abs=1e-4)
        assert out["dec_b_loss"] == pytest.approx(dec_b_loss, abs=1e-4)
        assert total(agent) == pytest.approx(updated, abs=1.0)
    finally:
        torch.set_num_threads(threads)


def test_a_checkpoint_of_before_the_message_record_loads(tmp_path):
    env = TransportEnv(2, device="cpu", cfg=EnvConfig(), seed=0)
    agent = Agent(env.types, RLPDConfig(local_dim=env.local_dim), "cpu")
    path = str(tmp_path / "old.pt")
    agent.save(path)
    saved = torch.load(path, map_location="cpu")
    for key in ("message_record", "mover_col", "record_col", "record_step"):
        saved["cfg"].pop(key)      # a checkpoint of before the change has no such key
    torch.save(saved, path)
    loaded = Agent.load(path, "cpu")
    assert loaded.nets.record is None
    assert all(torch.equal(a, b) for a, b in zip(agent.nets.state_dict().values(), loaded.nets.state_dict().values()))
