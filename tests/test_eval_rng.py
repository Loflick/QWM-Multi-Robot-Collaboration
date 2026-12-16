"""The evaluation and the random stream of its caller. qwm/evaluate.py."""

import dataclasses

import torch

from qwm.belief import BeliefConfig
from qwm.evaluate import evaluate
from qwm.rlpd import Agent, RLPDConfig
from qwm.search import SearchConfig
from qwm.workshop import WorkshopConfig, WorkshopEnv

SHORT = dataclasses.replace(WorkshopConfig(), num_crates=1, horizon=6)


def run_evaluation(agent, policy, search_cfg, seed):
    return evaluate(agent, lambda s: WorkshopEnv(4, "omni", "cpu", SHORT, seed=s), BeliefConfig(lag=1),
                    policy, search_cfg, batches=2, seed=seed)


def test_an_evaluation_keeps_the_random_stream_of_its_caller():
    torch.manual_seed(0)
    agent = Agent(WorkshopEnv(4, "omni", "cpu", SHORT, seed=0).types, RLPDConfig(local_dim=28), "cpu")
    for policy, search_cfg in (("mean", None), ("sample", None), ("search", SearchConfig(depth=1))):
        torch.manual_seed(7)
        want = torch.rand(5)  # the draw of a caller that ran no evaluation
        torch.manual_seed(7)
        run_evaluation(agent, policy, search_cfg, seed=1000)
        assert torch.equal(torch.rand(5), want), policy


def test_an_evaluation_repeats_with_its_seed_and_differs_with_another():
    torch.manual_seed(0)
    agent = Agent(WorkshopEnv(4, "omni", "cpu", SHORT, seed=0).types, RLPDConfig(local_dim=28), "cpu")
    torch.manual_seed(1)
    first = run_evaluation(agent, "sample", None, seed=1000)
    torch.manual_seed(2)  # another state of the caller must not change the result
    again = run_evaluation(agent, "sample", None, seed=1000)
    other = run_evaluation(agent, "sample", None, seed=2000)
    assert first["pos_error"] == again["pos_error"]
    assert first["pos_error"] != other["pos_error"]


class Watched(WorkshopEnv):
    """A world that keeps its state before the first step and the actions of each step."""

    def step(self, actions):
        if not hasattr(self, "actions"):
            self.start, self.actions = self.snapshot(), []
        self.actions.append(actions.clone())
        return super().step(actions)


def watch(agent, policy, action_seed):
    worlds = []

    def make_env(seed):
        worlds.append(Watched(4, "omni", "cpu", SHORT, seed=seed))
        return worlds[-1]

    evaluate(agent, make_env, BeliefConfig(lag=1), policy, None, batches=2, seed=1000, action_seed=action_seed)
    return [w.start for w in worlds], [torch.stack(w.actions) for w in worlds]


def same(a, b):
    return all(torch.equal(x[k], y[k]) if torch.is_tensor(x[k]) else x[k] == y[k] for x, y in zip(a, b, strict=True) for k in x)


def test_an_action_seed_changes_the_actions_and_not_the_scenes():
    torch.manual_seed(0)
    agent = Agent(WorkshopEnv(4, "omni", "cpu", SHORT, seed=0).types, RLPDConfig(local_dim=28), "cpu")
    scenes, actions = watch(agent, "sample", None)
    for seed, repeats in ((1000, True), (11000, False)):
        again, other = watch(agent, "sample", seed)
        assert same(scenes, again)  # the snapshot holds the state of the generator of the scenes also
        assert [torch.equal(a, b) for a, b in zip(actions, other, strict=True)] == [repeats] * 2
    # The mean action makes no draw, so a try with it repeats the attempt.
    assert all(torch.equal(a, b) for a, b in zip(watch(agent, "mean", None)[1], watch(agent, "mean", 11000)[1], strict=True))
