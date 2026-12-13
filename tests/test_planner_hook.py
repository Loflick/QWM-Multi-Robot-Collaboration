"""The planner hook (jev/design/PLANNER_HOOK.md section 14, criteria 1 to 6 and 8, on the CPU).

The agent is a random agent on the CPU. The motion model is a random network: the tests check the
plumbing, not the quality of a model. The penalties are test penalties.
"""

import dataclasses
import importlib.util
import json
import math
import os
import sys
import types

import pytest
import torch

import qwm.rollout

from jev.workshop.hook import (MotionSource, PlannerHook, SimSource, active_masks, hook_arg_problems,
                               load_rules, scene_view)
from jev.workshop.motion import IN_DIM, MotionModel, Refusal
from qwm.belief import BeliefConfig
from qwm.buffer import Buffer
from qwm.evaluate import evaluate, run_batch
from qwm.nets import mlp
from qwm.rlpd import Agent, RLPDConfig
from qwm.rollout import Runner
from qwm.search import SearchConfig
from qwm.workshop import WorkshopConfig, WorkshopEnv

BODIES = ("omni", "diff", "car", "reach", "fork")
SHORT = dataclasses.replace(WorkshopConfig(), num_crates=1, horizon=8)
E, T = 16, SHORT.horizon
LONG = dataclasses.replace(SHORT, horizon=3)  # with STEPS steps, each scene ends inside the run
STEPS = 8
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RULES = {  # the four action rules of jev/workshop/action_rules.py, with the settings of section 2.1
    "mean": ("mean", None),
    "sample": ("sample", None),
    "search_random": ("search", SearchConfig(depth=2, candidates=8, beam=4, beta=0.5, scorer="random")),
    "search_critic": ("search", SearchConfig(depth=2, candidates=8, beam=4, beta=0.5, scorer="q", lcb=2.0)),
}


def recorded(envs, body, seed, cfg=SHORT):
    """A plain WorkshopEnv that logs the action, the observation, and the ends of each step of the run.

    The log sits on the instance, so source C, which calls WorkshopEnv.step, does not log its steps.
    """
    env = WorkshopEnv(envs, body, "cpu", cfg, seed=seed)
    env.log, real = [], env.step

    def step(actions):
        out = real(actions)
        env.log.append((actions.clone(), out[0]["local"].clone(), out[2] | out[3]))
        return out
    env.step = step
    return env


def agent_for(body):
    torch.manual_seed(0)
    env = WorkshopEnv(1, body, "cpu", SHORT)
    return Agent(env.types, RLPDConfig(local_dim=env.local_dim), "cpu")


def random_model(seed=0):
    torch.manual_seed(seed)
    return MotionModel(mlp(IN_DIM, 4))


def maker(source="model", model=None, penalties=None, entries=(), lookahead=1, form="fixed", value=1.0, extra=8):
    penalties = penalties or {}

    def make(batch, seed, env):
        src = MotionSource(model) if source == "model" else SimSource(env)
        masks = active_masks(list(entries), batch, penalties, env.num_envs, env.device)
        return PlannerHook(env, src, penalties, masks, lookahead, form, value, extra, seed)
    return make


def run(agent, body, rule, make_hook=None, envs=E):
    made = []

    def make_env(seed):
        made.append(recorded(envs, body, seed))
        return made[-1]
    policy, scfg = RULES[rule]
    res = evaluate(agent, make_env, BeliefConfig(lag=1), policy, scfg, batches=1, seed=1000, make_hook=make_hook)
    return res, made[0].log


def run_long(agent, body, rule, make_hook=None, envs=E):
    """run_batch of evaluate for STEPS steps on LONG, so that the first episode ends inside the run."""
    torch.manual_seed(1000)
    env = recorded(envs, body, 1000, LONG)
    policy, scfg = RULES[rule]
    hook = None if make_hook is None else make_hook(0, 1000, env)
    return run_batch(agent, env, BeliefConfig(lag=1), policy, scfg, STEPS, hook), env.log


def first_lengths(log):
    """The length [E] of the first episode of each scene. Each scene must end inside the log."""
    done = torch.stack([d for *_, d in log])
    assert done.any(0).all()
    return done.int().argmax(0) + 1


def same_rows(log_a, log_b, rows):
    assert len(log_a) == len(log_b)
    return all(torch.equal(a[rows], b[rows]) and torch.equal(oa[rows], ob[rows])
               for (a, oa, _), (b, ob, _) in zip(log_a, log_b))


def pull_to(point):
    """A test penalty: the distance of the last pose of the look-ahead to a point [E, 2] in m."""
    return lambda view, poses, valid: torch.linalg.vector_norm(poses[:, :, -1, :2] - point[:, None], dim=-1)


def half_away(point):
    """A test penalty: 1 for a candidate farther from the point than the median candidate, else 0."""
    def cost(view, poses, valid):
        d = pull_to(point)(view, poses, valid)
        return (d > d.median(1, keepdim=True).values).float()
    return cost


FAR = torch.tensor([4.0, 4.0]).expand(E, 2)


# ---- criterion 1: identity ---------------------------------------------------------------------


@pytest.mark.parametrize("body", BODIES)
def test_the_empty_rule_file_gives_the_baseline_bit_for_bit(body):
    agent, model = agent_for(body), random_model()
    rows = torch.arange(E)
    for i, rule in enumerate(RULES):
        base, base_log = run(agent, body, rule)
        lookahead = 1 + i % 2  # mean and search_random with 1 step, sample and search_critic with 2
        on, on_log = run(agent, body, rule, maker(model=model, lookahead=lookahead))
        assert same_rows(base_log, on_log, rows), (body, rule)
        assert on["per_batch_success"] == base["per_batch_success"], (body, rule)
        counters = on["per_batch_hook_counters"][0]
        assert counters["motion_calls"] == [T] * E, (body, rule)  # the motion model ran at each step
        assert counters["active_steps"] == [0] * E


@pytest.mark.parametrize("rule", RULES)
def test_source_c_with_the_empty_rule_file_gives_the_baseline_past_the_first_episode(rule):
    agent = agent_for("car")
    base, base_log = run_long(agent, "car", rule)
    on, on_log = run_long(agent, "car", rule, maker(source="sim", lookahead=2))
    assert same_rows(base_log, on_log, torch.arange(E))
    assert on["per_env_success"] == base["per_env_success"]
    length = first_lengths(base_log)
    assert (length < STEPS).all()
    counters = on["hook_counters"]
    assert counters["sim_steps"] == (length * 9 * 2).tolist()  # 9 candidates, 2 steps, first episode only
    assert counters["plain_searches"] == [0] * E


# ---- criterion 2: isolation --------------------------------------------------------------------


@pytest.mark.parametrize("rule, source, form, value, penalty", [
    *[(rule, "model", "fixed", 100.0, pull_to) for rule in RULES],
    ("mean", "sim", "filter", 0.5, half_away),
    ("sample", "sim", "fixed", 100.0, pull_to),
    ("search_random", "sim", "rank", 0.0, pull_to),
    ("sample", "model", "rank", 0.0, pull_to),
    ("search_critic", "model", "filter", 0.5, half_away),
])
def test_a_penalty_in_scene_0_leaves_the_other_scenes(rule, source, form, value, penalty):
    agent, model = agent_for("car"), random_model()
    base, base_log = run(agent, "car", rule)
    hook = maker(source, model, {"pull": penalty(FAR)}, [{"penalty": "pull", "batch": 0, "row": 0}], form=form,
                 value=value)
    on, on_log = run(agent, "car", rule, hook)
    assert same_rows(base_log, on_log, torch.arange(1, E))
    assert not same_rows(base_log, on_log, torch.tensor([0]))
    counters = on["per_batch_hook_counters"][0]
    assert counters["changed_steps"][1:] == [0] * (E - 1)
    assert counters["changed_steps"][0] > 0


# ---- criterion 3: the candidates of sample -----------------------------------------------------


def test_the_extra_candidates_keep_the_global_stream():
    agent = agent_for("car")
    env = WorkshopEnv(E, "car", "cpu", SHORT, seed=3)
    b0 = torch.randn(E, 64)
    hook = PlannerHook(env, MotionSource(random_model()), {}, {}, 1, "fixed", 1.0, extra=8, seed=1000)
    torch.manual_seed(1000)
    plain = agent.nets.actor.sample(b0)[0]
    state = torch.random.get_rng_state()
    cands = hook.candidates(agent.nets.actor, b0, plain)
    assert torch.equal(torch.random.get_rng_state(), state)
    assert torch.equal(cands[:, 0], plain)
    assert cands.shape == (E, 9, 3)
    torch.manual_seed(1000)
    global_draw = torch.randn(E, 8, 3)
    other = PlannerHook(env, MotionSource(random_model()), {}, {}, 1, "fixed", 1.0, extra=8, seed=1000)
    assert not torch.equal(torch.randn(E, 8, 3, generator=other.gen), global_draw)


# ---- criterion 4: pull -------------------------------------------------------------------------


def fresh_state(body="car", envs=E, steps=3):
    """A world and the belief of a random agent after a few steps."""
    agent = agent_for(body)
    env = WorkshopEnv(envs, body, "cpu", SHORT, seed=5)
    runner = Runner(env, Buffer(envs, 16, env.types, "cpu", 0, env.local_dim), BeliefConfig(lag=1), agent.nets, "belief")
    for _ in range(steps):
        runner.step("sample")
    from qwm.belief import beliefs
    rows = torch.arange(envs)
    b0 = beliefs(agent.nets, runner.buf, rows, torch.full_like(rows, runner.buf.t), False)["b"][:, 0]
    return agent, env, runner, b0


def near_point(env, local, seed=0):
    gen = torch.Generator().manual_seed(seed)
    angle = torch.rand(env.num_envs, generator=gen) * 2 * math.pi
    return scene_view(env, local).pose[:, :2] + 1.5 * torch.stack((torch.cos(angle), torch.sin(angle)), -1)


@pytest.mark.parametrize("lookahead", (1, 2))
def test_pull_picks_the_best_candidate_of_b_and_has_no_regret_with_c(lookahead):
    agent, env, runner, b0 = fresh_state()
    local = runner.obs["local"][:, 0]
    plain = agent.nets.actor.mean(b0)
    point = near_point(env, local)
    penalty = {"pull": pull_to(point)}
    masks = active_masks([{"penalty": "pull", "batch": 0, "row": e} for e in range(E)], 0, penalty, E, "cpu")
    model = random_model()
    for source in (MotionSource(model), SimSource(env)):
        hook = PlannerHook(env, source, penalty, masks, lookahead, "rank", 0.0, extra=8, seed=7)
        chosen = hook.choose(local, b0, plain, agent.nets.actor)
        cands = PlannerHook(env, source, {}, {}, lookahead, "rank", 0.0, extra=8, seed=7).candidates(agent.nets.actor, b0, plain)
        poses, valid = source.poses(scene_view(env, local), b0, cands.unsqueeze(2).expand(E, 9, lookahead, 3))
        cost = penalty["pull"](None, poses, valid)
        best = cost.argmin(1)
        assert torch.equal(chosen, cands[torch.arange(E), best])
        if isinstance(source, SimSource):  # the regret against the true poses, stepped here again
            before, true = env.snapshot(), []
            for j in range(9):
                env.restore(before)
                for _ in range(lookahead):
                    _, _, _, _, info = env.step(cands[:, j][:, None])
                true.append(torch.linalg.vector_norm(scene_view(env, info["final_local"][:, 0]).pose[:, :2] - point, dim=-1))
            env.restore(before)
            true = torch.stack(true, 1)
            regret = true[torch.arange(E), best] - true.min(1).values
            assert torch.equal(regret, torch.zeros(E))


@pytest.mark.parametrize("source", ("model", "sim"))
def test_pull_in_the_search_picks_the_least_cost_root_candidate(source):
    agent, env, runner, b0 = fresh_state()
    point = near_point(env, runner.obs["local"][:, 0])
    seen, pull = {}, pull_to(point)

    def spy_pull(view, poses, valid):
        seen["cost"] = pull(view, poses, valid)
        return seen["cost"]

    base = MotionSource if source == "model" else SimSource

    class Spy(base):
        def poses(self, view, b0, actions):
            seen["actions"] = actions[:, :, 0]
            return super().poses(view, b0, actions)

    penalty = {"pull": spy_pull}
    masks = active_masks([{"penalty": "pull", "batch": 0, "row": e} for e in range(E)], 0, penalty, E, "cpu")
    hook = PlannerHook(env, Spy(random_model() if source == "model" else env), penalty, masks, 1, "rank", 0.0)
    log, real_step, before = [], env.step, env.snapshot()
    env.step = lambda a: (log.append(a.clone()), real_step(a))[1]
    runner.step("search", search_cfg=RULES["search_random"][1], hook=hook)
    assert seen["actions"].shape == (E, 9, 3)
    best = seen["cost"].argmin(1)
    assert torch.equal(log[0][:, 0], seen["actions"][torch.arange(E), best])
    if source == "sim":  # the regret against the true poses, stepped here again
        true = []
        for j in range(9):
            env.restore(before)
            _, _, _, _, info = WorkshopEnv.step(env, seen["actions"][:, j][:, None])
            true.append(torch.linalg.vector_norm(scene_view(env, info["final_local"][:, 0]).pose[:, :2] - point, dim=-1))
        true = torch.stack(true, 1)
        assert torch.equal(true[torch.arange(E), best], true.min(1).values)


# ---- criterion 5: source C restores the world --------------------------------------------------


def test_source_c_restores_the_world_and_marks_an_end():
    env = WorkshopEnv(8, "car", "cpu", SHORT, seed=4)
    for _ in range(T - 1):  # the next step ends each scene by the horizon
        obs, *_ = env.step(torch.rand(8, 1, 3) * 2 - 1)
    sample = env._sample_layout  # each reset of source C now counts a fallback layout
    env._sample_layout = lambda count: (sample(count)[0], torch.ones(count, dtype=torch.bool))
    before, fallback = env.snapshot(), env.fallback_layouts
    actions = torch.rand(8, 3, 2, 3) * 2 - 1
    poses, valid = SimSource(env).poses(scene_view(env, obs["local"][:, 0]), torch.zeros(8, 64), actions)
    after = env.snapshot()
    for name, value in before.items():
        # The snapshot also holds the name of the task, which is a string.
        same = torch.equal(value, after[name]) if isinstance(value, torch.Tensor) else value == after[name]
        assert same, name
    assert env.fallback_layouts == fallback
    assert valid[:, :, 0].all() and not valid[:, :, 1].any()
    assert torch.equal(poses[:, :, 1], poses[:, :, 0])  # after the end, the last valid pose


# ---- criterion 6: refusals of the hook ---------------------------------------------------------


def stub_env(robots=1, envs=8):
    return types.SimpleNamespace(num_envs=envs, device="cpu", types=torch.zeros(robots, dtype=torch.long),
                                 cfg=SHORT, walls=torch.zeros(0, 4))


@pytest.mark.parametrize("env, obs_mode, policy, cfg, source, words", [
    (stub_env(robots=2), "belief", "mean", None, "model", "K = 1"),
    (stub_env(), "full", "mean", None, "model", "obs_mode is full"),
    (stub_env(), "belief", "search", SearchConfig(mode="leader"), "model", "independent mode"),
    (stub_env(), "belief", "search", SearchConfig(gate=0.5), "model", "gate is 0.5"),
    (stub_env(), "belief", "scripted", None, "model", "the rule is 'scripted'"),
    (stub_env(envs=20000), "belief", "search", SearchConfig(), "sim", "more than one chunk"),
])
def test_the_hook_refuses_a_rule_that_it_does_not_support(env, obs_mode, policy, cfg, source, words):
    src = SimSource(WorkshopEnv(2, "car", "cpu", SHORT)) if source == "sim" else MotionSource(random_model())
    hook = PlannerHook(env, src, {}, {}, 1, "fixed", 1.0, extra=8, seed=0)
    with pytest.raises(Refusal, match=words):
        hook.check(obs_mode, policy, cfg)


def test_the_hook_stops_on_a_pose_or_a_cost_that_is_not_finite_or_has_a_wrong_shape():
    agent, env, runner, b0 = fresh_state()
    local, plain = runner.obs["local"][:, 0], agent.nets.actor.mean(b0)
    rows = [{"penalty": "bad", "batch": 0, "row": 3}]
    broken = random_model()
    with torch.no_grad():
        broken.net[-1].bias.fill_(float("nan"))
    cases = [
        (broken, lambda v, p, ok: torch.zeros(E, 9), "pose that is not finite in scene 0 at step 0"),
        (random_model(), lambda v, p, ok: torch.full((E, 9), float("inf")), "penalty bad .* scene 3 at step 0"),
        (random_model(), lambda v, p, ok: torch.zeros(E, 8), "shape"),
    ]
    for model, penalty, words in cases:
        bad = {"bad": penalty}
        hook = PlannerHook(env, MotionSource(model), bad, active_masks(rows, 0, bad, E, "cpu"), 1, "fixed", 1.0, 8, 0)
        with pytest.raises(RuntimeError, match=words):
            hook.choose(local, b0, plain, agent.nets.actor)


def test_the_rule_file_and_the_arguments_are_checked(tmp_path):
    path = tmp_path / "rules.json"
    path.write_text(json.dumps({"active": []}))
    assert load_rules(str(path), {"pull"}, 2) == []
    for bad in ({"penalty": "push", "batch": 0, "row": 0}, {"penalty": "pull", "batch": 2, "row": 0},
                {"penalty": "pull", "batch": 0, "row": -1}):
        path.write_text(json.dumps({"active": [bad]}))
        with pytest.raises(Refusal, match="The rule file"):
            load_rules(str(path), {"pull"}, 2)
    with pytest.raises(Refusal, match="look-ahead"):
        PlannerHook(stub_env(), None, {}, {}, 3, "fixed", 1.0)
    assert active_masks([{"penalty": "pull", "batch": 1, "row": 7}], 0, {"pull"}, 8, "cpu")["pull"].sum() == 0
    full = {"motion": "m.pt", "source": "model", "rules": "r.json", "lookahead": 1, "weight_form": "filter",
            "reject": 0.5, "extra_candidates": 8}
    assert hook_arg_problems(full, "mean") == []
    assert hook_arg_problems({**full, "reject": None}, "mean") == ["--reject"]
    assert hook_arg_problems({**full, "extra_candidates": None}, "search") == []
    assert hook_arg_problems({}, "sample") == ["--motion", "--source", "--rules", "--lookahead", "--weight-form",
                                               "--extra-candidates"]


@pytest.mark.parametrize("form, value, words", [
    ("fixed", float("inf"), "--weight is inf"), ("fixed", -1.0, "--weight is -1.0"),
    ("filter", float("nan"), "--reject is nan"), ("filter", -0.5, "--reject is -0.5"),
    ("rank", -1e-9, "--tol is -1e-09"), ("rank", float("-inf"), "--tol is -inf"),
])
def test_the_hook_refuses_a_weight_value_that_is_not_finite_or_below_0(form, value, words):
    with pytest.raises(Refusal, match=words):
        PlannerHook(stub_env(), None, {}, {}, 1, form, value)
    PlannerHook(stub_env(), None, {}, {}, 1, form, 0.0)


def test_source_c_refuses_a_subclass_of_the_world():
    class Wrapped(WorkshopEnv):
        pass
    with pytest.raises(Refusal, match="class Wrapped, not WorkshopEnv"):
        SimSource(Wrapped(2, "car", "cpu", SHORT))


def test_a_rule_row_beyond_the_scenes_of_the_world_is_refused():
    # --envs can ask for more scenes than the world gets (clamp_envs): the world count decides.
    entries = [{"penalty": "pull", "batch": 1, "row": 8}]
    with pytest.raises(Refusal, match="the world has 8 scenes"):
        active_masks(entries, 0, {"pull"}, 8, "cpu")
    assert active_masks(entries, 1, {"pull"}, 9, "cpu")["pull"][8]


def load_script(name, folder):
    sys.path.insert(0, os.path.join(ROOT, folder))
    spec = importlib.util.spec_from_file_location(f"script_{name}", os.path.join(ROOT, folder, f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_weight_help_says_that_sample_and_mean_do_not_read_it():
    import argparse
    p = argparse.ArgumentParser()
    load_script("evaluate", "scripts").add_hook_args(p)
    assert "sample and mean" in next(a.help for a in p._actions if a.dest == "weight")


class Stopped(Exception):
    pass


def raise_stop(message):
    raise Stopped(message)


def test_a_result_of_a_run_with_the_hook_is_not_a_baseline(tmp_path):
    action_rules = load_script("action_rules", "jev/workshop")
    args = {"seed": 1000, "envs": 8, "batches": 1, "ckpt": "none.pt"}
    held = {**args, "wm": "trained", "depth": 2, "scorer": "q"}
    path = tmp_path / "eval_depth2.json"
    path.write_text("{}")
    action_rules.check_result(str(path), str(tmp_path), {"args": held}, args, 1000, "search_critic", raise_stop)
    action_rules.check_result(str(path), str(tmp_path), {"args": {**held, "hook": False}}, args, 1000,
                              "search_critic", raise_stop)
    with pytest.raises(Stopped, match="planner hook"):
        action_rules.check_result(str(path), str(tmp_path), {"args": {**held, "hook": True}}, args, 1000,
                                  "search_critic", raise_stop)


def body_folder(tmp_path, args):
    folder = tmp_path / "car_s1"
    (folder / "results").mkdir(parents=True)
    (folder / "run.env").write_text("QWM_SIM=workshop QWM_BODY=car SEED=1\n")
    (folder / "checkpoint.pt").write_text("")
    for name in ("eval_depth2", "eval_x"):
        (folder / "results" / f"{name}.json").write_text(json.dumps({"args": args, "envs": 8, "batches": 1}))
    return folder


def test_record_scenes_refuses_a_saved_evaluation_with_the_hook(tmp_path):
    record_scenes = load_script("record_scenes", "jev/workshop")
    args = {"wm": "trained", "ckpt": "checkpoint.pt"}
    record_scenes.load_inputs(str(body_folder(tmp_path / "a", args)), "eval_x")  # no hook key: it passes
    with pytest.raises(SystemExit, match="planner hook"):
        record_scenes.load_inputs(str(body_folder(tmp_path / "b", {**args, "hook": True})), "eval_x")


def test_rule_scenes_refuses_a_saved_evaluation_with_the_hook(tmp_path, monkeypatch):
    rule_scenes = load_script("rule_scenes", "jev/workshop")
    body_folder(tmp_path, {"seed": 1000, "batches": 1, "hook": True})
    rules = tmp_path / "rules.json"
    settings = {"QWM_SIM": "workshop", "QWM_BODY": "car", "SEED": "1"}
    rules.write_text(json.dumps({"bodies": {"car": {"settings": settings, "selected": "mean",
                                                    "scene_set": "rule selection"}}}))
    monkeypatch.setenv("QWM_PYTHON", sys.executable)
    monkeypatch.setattr(sys, "argv", ["rule_scenes.py", str(tmp_path), str(rules), "development", "car"])
    with pytest.raises(SystemExit, match="planner hook"):
        rule_scenes.main()


# ---- criterion 8: counters, and the filter that rejects each candidate --------------------------


@pytest.mark.parametrize("rule, source, n, k", [("mean", "model", 5, 2), ("search_critic", "model", 9, 1),
                                                ("sample", "sim", 5, 2)])
def test_the_counters_follow_the_formula_and_stop_after_the_first_episode(rule, source, n, k):
    agent, model = agent_for("car"), random_model()
    penalties = {"pull": pull_to(FAR[:8]), "zero": lambda v, p, ok: torch.zeros(p.shape[:2])}
    entries = [{"penalty": "pull", "batch": 0, "row": 0}, {"penalty": "zero", "batch": 0, "row": 0},
               {"penalty": "zero", "batch": 0, "row": 1}]
    res, log = run_long(agent, "car", rule, maker(source, model, penalties, entries, k, "rank", 1e9, extra=n - 1),
                        envs=8)
    c = res["hook_counters"]
    length = first_lengths(log)
    assert (length < STEPS).all()
    on = torch.tensor([1, 1] + [0] * 6)
    model_on, sim_on = int(source == "model"), int(source == "sim")
    assert c["planner_calls"] == length.tolist()
    assert c["motion_calls"] == (length * model_on).tolist()
    assert c["motion_rows"] == (length * n * k * model_on).tolist()
    assert c["sim_steps"] == (length * n * k * sim_on).tolist()
    assert c["active_steps"] == (length * on).tolist()
    assert c["candidates_scored"] == (length * n * on).tolist()
    assert c["penalty_calls"] == (length * torch.tensor([2, 1] + [0] * 6)).tolist()
    assert c["changed_steps"] == [0] * 8  # rank with a tol of 1e9 keeps each candidate: no change
    assert c["all_rejected"] == [0] * 8
    # The search runs again with no cost at each step at which scene 0 or 1 is in its first episode.
    again = torch.arange(STEPS) < length[:2].max()
    want = [int(again[:m].sum()) * (RULES[rule][0] == "search") for m in length.tolist()]
    assert c["plain_searches"] == want


def test_changed_steps_of_the_search_equals_the_change_against_a_search_with_no_cost(monkeypatch):
    real, calls = qwm.rollout.search, []

    def spy(*args):
        """Log the stream state at each call and, for the call with the cost, the action with no cost."""
        state = torch.random.get_rng_state()
        plain = None
        if args[-1] is not None:
            plain = real(*args[:-1], None)[0]
            torch.random.set_rng_state(state)
        out = real(*args)
        calls.append((args[-1] is None, state, plain, out[0]))
        return out
    monkeypatch.setattr(qwm.rollout, "search", spy)
    agent, model = agent_for("car"), random_model()
    rows = torch.arange(8)
    entries = [{"penalty": "pull", "batch": 0, "row": e} for e in range(0, 8, 2)]
    res, log = run_long(agent, "car", "search_random",
                        maker("model", model, {"pull": pull_to(FAR[:8])}, entries, 1, "fixed", 100.0), envs=8)
    length = first_lengths(log)
    costed = [(state, plain, a) for no_cost, state, plain, a in calls if not no_cost]
    first = [state for no_cost, state, _, _ in calls if no_cost]
    assert len(costed) == STEPS and len(first) == int((torch.arange(STEPS) < length[0::2].max()).sum())
    # The search with the cost starts from the state of the search with no cost: the same draws.
    assert all(torch.equal(a, state) for a, (state, _, _) in zip(first, costed))
    want = torch.zeros(8, dtype=torch.long)
    for t, (_, plain, a) in enumerate(costed):
        want += ((a != plain).flatten(1).any(1) & (rows % 2 == 0) & (t < length)).long()
    assert want.sum() > 0
    assert res["hook_counters"]["changed_steps"] == want.tolist()


@pytest.mark.parametrize("rule", ("mean", "search_random"))
def test_a_filter_that_rejects_each_candidate_acts_with_the_plain_choice(rule):
    agent, model = agent_for("car"), random_model()
    base, base_log = run(agent, "car", rule, envs=8)
    penalties = {"pull": pull_to(FAR[:8])}
    hook = maker(model=model, penalties=penalties, entries=[{"penalty": "pull", "batch": 0, "row": 2}],
                 form="filter", value=0.0)
    on, on_log = run(agent, "car", rule, hook, envs=8)
    assert same_rows(base_log, on_log, torch.arange(8))
    c = on["per_batch_hook_counters"][0]
    assert c["all_rejected"] == [0, 0, T] + [0] * 5
    assert c["changed_steps"] == [0] * 8
