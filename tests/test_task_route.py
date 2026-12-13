"""Tests of the task Route (jev/design/ROUTE.md section 12). Each test runs on the CPU."""

from __future__ import annotations

import dataclasses
import math

import pytest
import torch

from qwm.workshop import BODIES, TARGET_DIM, WorkshopConfig, WorkshopEnv
from qwm.workshop_script import WorkshopScript
from qwm.workshop_tasks.route import TASK, C

DEV = "cpu"
ALL = sorted(BODIES)
# The option line of the runs (ROUTE.md section 14). edge_margin 0.8 gives the pillars a place.
CFG = dataclasses.replace(
    WorkshopConfig(), task="route", layout="route", arena_half=5.0, horizon=300, num_pillars=2, edge_margin=0.8
)
H = C.width / 2  # the inner faces of the walls are at x = -H and x = H
GATE_Y = sum(C.gate_y) / 2
G2_CENTRE = (H + C.wall / 2, GATE_Y)
STILL = (0.0, 0.0, -1.0)
EAST = (1.0, 0.0, -1.0)  # with heading 0, each body drives to +x


def make(body: str = "omni", n: int = 1, seed: int = 0, **opts: object) -> WorkshopEnv:
    return WorkshopEnv(n, body, DEV, dataclasses.replace(CFG, **opts), seed=seed)


def act(env: WorkshopEnv, action: tuple[float, float, float]) -> torch.Tensor:
    return torch.tensor(action).expand(env.num_envs, 1, 3).clone()


def put(env: WorkshopEnv, xy: tuple[float, float], heading: float = 0.0) -> None:
    """Write the robot pose of every scene, and move the pillars and pad A out of the way."""
    env.robot[:] = torch.tensor([xy[0], xy[1], heading])
    env.pillars[:] = torch.tensor([[-4.2, -4.2], [4.2, -4.2]])
    env.pads[:, 0] = torch.tensor([-3.5, -3.5])


def run(env: WorkshopEnv, action: tuple[float, float, float], steps: int):
    for _ in range(steps):
        out = env.step(act(env, action))
    return out


def penetration(env: WorkshopEnv) -> torch.Tensor:
    """Return [E]: the depth of the robot disc in the walls, the closed gates, and the pillars."""
    xy, r = env.robot[:, :2], env.body.radius
    depth = torch.zeros(env.num_envs)
    for box in env.walls:
        depth = torch.maximum(depth, r - env._box_distance(xy, box))
    for g in range(env.num_gates):
        pen = r - env._box_distance(xy, env.gates[g])
        depth = torch.maximum(depth, torch.where(env.gate_closed[:, g], pen, torch.zeros_like(pen)))
    pillar = r + env.cfg.pillar_radius - torch.linalg.vector_norm(env.pillars - xy[:, None], dim=-1)
    return torch.maximum(depth, pillar.amax(dim=1)).clamp(min=0.0)


def expected_goal(env: WorkshopEnv) -> torch.Tensor:
    """ROUTE.md section 7, written again here: the next target [E, 2]."""
    x = env.robot[:, 0]
    room1, room3 = x < -(H + C.room_edge), x > H + C.room_edge
    out = torch.where(env.gate_closed[:, 1:2], env.pads[:, 1], torch.tensor([H + C.past_g2, GATE_Y]).expand(env.num_envs, 2))
    out = torch.where(room1[:, None], torch.where(env.gate_closed[:, 0:1], env.pads[:, 0], torch.tensor([-H + C.past_g1, GATE_Y])), out)
    return torch.where(room3[:, None], env.exit, out)


# ---- 1. contract -----------------------------------------------------------------------------


@pytest.mark.parametrize("body", ALL)
def test_1_contract_shapes(body):
    env = make(body, 4)
    obs = env.reset()
    assert env.local_dim == 28 and obs["local"].shape == (4, 1, 28)
    assert env.state()["decoder_target"].shape == (4, 1, TARGET_DIM) and TARGET_DIM == 6
    _, reward, terminated, truncated, info = env.step(act(env, STILL))
    assert "failed" in info and info["failed"].shape == (4,) and info["failed"].dtype == torch.bool
    assert reward.shape == terminated.shape == truncated.shape == (4,)
    assert not bool(env.crate_on.any()) and bool((env.held < 0).all())


def test_1_route_refuses_a_value_that_it_cannot_use():
    with pytest.raises(ValueError, match="edge_margin"):
        WorkshopEnv(1, "omni", DEV, dataclasses.replace(CFG, edge_margin=1.8))
    with pytest.raises(ValueError, match="arena_half"):
        WorkshopEnv(1, "omni", DEV, dataclasses.replace(CFG, arena_half=4.0, num_pillars=0))
    with pytest.raises(ValueError, match="num_crates"):
        WorkshopEnv(1, "omni", DEV, dataclasses.replace(CFG, num_crates=2))


# ---- 2. gates and overlap ---------------------------------------------------------------------


@pytest.mark.parametrize("body", ALL)
def test_2_a_closed_gate_stops_a_body_and_an_open_gate_lets_it_pass(body):
    env = make(body)
    r = env.body.radius
    put(env, (-2.8, GATE_Y))
    run(env, EAST, 20)
    x = float(env.robot[0, 0])
    assert -H - C.wall - r - 0.2 < x < -H - C.wall - r + 0.07, x
    env.gate_closed[:, 0] = False  # the rule keeps an open gate 0 open
    run(env, EAST, 20)
    x = float(env.robot[0, 0])
    assert -H + r < x < H - r + 0.07, x  # past gate 1, stopped by the closed gate 2
    env.timer2[:] = 10_000  # the close wish of gate 2 stays false for the whole run
    env.gate_closed[:, 1] = False
    env.exit[:] = torch.tensor([4.4, -4.4])  # off the path, so that the run does not end at the exit
    run(env, EAST, 30)
    x = float(env.robot[0, 0])
    assert x > H + C.wall + r, x  # past gate 2, in room 3


@pytest.mark.parametrize("body", ALL)
def test_2_random_steps_keep_each_overlap_small(body):
    env = make(body, 64, seed=1)
    gen = torch.Generator().manual_seed(0)
    worst = 0.0
    for t in range(2000):
        if t % 50 == 0:
            env.gate_closed[:, 0] = torch.rand(64, generator=gen) < 0.5  # visit the corridor too
        env.step(torch.rand(64, 1, 3, generator=gen) * 2 - 1)
        worst = max(worst, float(penetration(env).max()))
    assert worst <= 0.07, worst


# ---- 3. pads and timer ----------------------------------------------------------------------


@pytest.mark.parametrize("body", ALL)
def test_3_pads_open_the_gates_and_the_timer_runs_down(body):
    env = make(body)
    t_b = TASK.t_b(env)
    assert bool(env.gate_closed.all())
    env.robot[:, :2] = env.pads[:, 0]
    env.step(act(env, STILL))
    assert not bool(env.gate_closed[0, 0])
    env.robot[:, :2] = torch.tensor([-3.0, -4.0])
    env.pads[:, 0] = torch.tensor([-3.0, 4.0])
    run(env, STILL, 5)
    assert not bool(env.gate_closed[0, 0])  # gate 0 stays open after pad A
    env.robot[:, :2] = env.pads[:, 1]
    for _ in range(3):
        env.step(act(env, STILL))
        assert int(env.timer2[0]) == t_b and not bool(env.gate_closed[0, 1])
    env.robot[:, :2] = torch.tensor([0.0, 2.6])  # off pad B, out of each gate box
    for k in range(1, t_b + 1):
        env.step(act(env, STILL))
        assert int(env.timer2[0]) == t_b - k
        assert bool(env.gate_closed[0, 1]) == (k == t_b)
    run(env, STILL, 3)
    assert int(env.timer2[0]) == 0 and bool(env.gate_closed[0, 1]) and not bool(env.gate_closed[0, 0])


# ---- 4. a gate waits for a free box ---------------------------------------------------------


@pytest.mark.parametrize("body", ALL)
def test_4_a_body_in_gate_2_keeps_it_open_until_its_box_is_free(body):
    env = make(body)
    env.gate_closed[:, 1] = False
    env.timer2[:] = 1
    env.robot[:, :2] = torch.tensor(G2_CENTRE)
    run(env, STILL, 4)
    assert int(env.timer2[0]) == 0 and not bool(env.gate_closed[0, 1])
    assert env.state()["gate_held"][0].tolist() == [False, True]
    env.robot[:, :2] = torch.tensor([H - env.body.radius - 0.05, GATE_Y])  # just inside the corridor, box free
    env.step(act(env, STILL))
    assert bool(env.gate_closed[0, 1])
    assert float(penetration(env)[0]) == 0.0
    state = env.state()
    assert not bool(state["gate_held"].any())
    assert torch.equal(state["mover_dist"], torch.linalg.vector_norm(env.movers()[:, 0] - env.robot[:, :2], dim=-1))


def gate_depth(env: WorkshopEnv) -> torch.Tensor:
    """Return [E, 2]: the depth of the robot disc in each gate box, 0 when the disc is out of it."""
    xy, r = env.robot[:, :2], env.body.radius
    return torch.stack([(r - env._box_distance(xy, env.gates[g])).clamp(min=0.0) for g in range(2)], dim=1)


@pytest.mark.parametrize("body", ALL)
def test_4_no_body_is_inside_a_closed_gate_in_a_random_run(body):
    env = make(body, 64, seed=9)
    gen = torch.Generator().manual_seed(9)
    r = env.body.radius
    closes = held = 0
    for t in range(400):
        if t % 25 == 0:
            # Robots near gate 2, on the corridor side, out of its box.
            y = GATE_Y + (torch.rand(64, generator=gen) - 0.5) * 0.6
            env.robot[:, 0] = H - r - 0.05 - torch.rand(64, generator=gen) * 0.4
            env.robot[:, 1] = y
        if t % 5 == 0:
            # Open gate 2 in a random half of the scenes, with a short time-out.
            pick = torch.rand(64, generator=gen) < 0.5
            env.gate_closed[pick, 1] = False
            env.timer2[pick] = torch.randint(1, 4, (int(pick.sum()),), generator=gen)
        before = env.gate_closed.clone()
        _, _, terminated, truncated, _ = env.step(torch.rand(64, 1, 3, generator=gen) * 2 - 1)
        kept = ~(terminated | truncated)  # a reset writes a new scene
        depth = gate_depth(env)
        closed = env.gate_closed & kept[:, None]
        new = closed & ~before
        assert float(depth.masked_fill(~new, 0.0).max()) == 0.0  # a gate closes only on a free box
        assert float(depth.masked_fill(~closed, 0.0).max()) <= 0.07  # a contact, as with a wall (test 2)
        closes += int(new.sum())
        held += int(env.state()["gate_held"][kept].sum())
    assert closes > 50 and held > 10, (closes, held)


# ---- 5. mover -------------------------------------------------------------------------------


def test_5_the_mover_follows_the_closed_form_triangle_wave():
    env = make("omni", 32, seed=2)
    put(env, (-3.0, 0.0))
    s0, v0 = env.mover_s[:, 0].clone(), env.mover_v[:, 0].clone()
    end = H - C.track_inset
    assert torch.equal(env.mover_track[:, 0], torch.tensor([-end, 0.0, end, 0.0]).expand(32, 4))
    assert bool(((v0.abs() >= C.mover_speed[0]) & (v0.abs() <= C.mover_speed[1])).all())
    assert bool(((s0 >= 0) & (s0 <= 2 * end)).all())
    for k in range(1, 121):
        env.step(act(env, STILL))
        u = torch.remainder(s0 + v0 * k * CFG.dt, 4 * end)
        x = -end + torch.where(u <= 2 * end, u, 4 * end - u)
        mover = env.movers()[:, 0]
        assert torch.allclose(mover[:, 0], x, atol=1e-4) and bool((mover[:, 1] == 0).all())
        assert torch.equal(env.mover_v[:, 0].abs(), v0.abs())


# ---- 6. touch -------------------------------------------------------------------------------


@pytest.mark.parametrize("body", ALL)
def test_6_a_touch_is_a_failed_end(body):
    env = make(body, 2)
    env.robot[:, :2] = env.movers()[:, 0]
    _, reward, terminated, _, info = env.step(act(env, STILL))
    assert bool(terminated.all()) and bool(info["failed"].all())
    assert not bool(info["success"].any()) and float(reward.abs().sum()) == 0.0


@pytest.mark.parametrize("body", ALL)
def test_6_a_failed_end_comes_only_from_a_contact_in_a_physics_step(body):
    env = make(body, 64, seed=3)
    script = WorkshopScript(env, noise=0.5, seed=3)
    contact = env.body.radius + C.mover_radius
    dists: list[torch.Tensor] = []
    touch = env._touch_movers

    def spy() -> None:
        dists.append(torch.linalg.vector_norm(env.movers()[:, 0] - env.robot[:, :2], dim=-1))
        touch()

    env._touch_movers = spy
    fails = 0
    for _ in range(300):
        dists.clear()
        _, _, _, _, info = env.step(script.act())
        near = torch.stack(dists).amin(dim=0) < contact
        assert torch.equal(info["failed"], near)
        fails += int(info["failed"].sum())
    assert fails >= 5  # the test saw failed ends


# ---- 7. success -----------------------------------------------------------------------------


@pytest.mark.parametrize("body", ALL)
def test_7_the_exit_gives_reward_1(body):
    env = make(body, 2)
    env.robot[0, :2] = env.exit[0] + torch.tensor([C.exit_radius - 0.05, 0.0])
    env.robot[1, :2] = env.exit[1] + torch.tensor([C.exit_radius + 0.05, 0.0])
    _, reward, terminated, _, info = env.step(act(env, STILL))
    assert reward.tolist() == [1.0, 0.0] and info["success"].tolist() == [True, False]
    assert terminated.tolist() == [True, False] and not bool(info["failed"].any())


# ---- 8. restore -----------------------------------------------------------------------------


@pytest.mark.parametrize("body", ALL)
def test_8_restore_replays_bit_for_bit_across_a_reset_and_a_failed_end(body):
    env = make(body, 16, seed=4, horizon=60)
    script = WorkshopScript(env, noise=0.5, seed=4)
    for _ in range(10):
        env.step(script.act())
    saved = env.snapshot()
    actions, states, ends, fails, closes = [], [], 0, 0, 0
    for t in range(90):
        a = script.act()  # calls subgoal, which writes the script memory `side`
        if t == 30:
            env.robot[0, :2] = env.movers()[0, 0]  # a failed end in scene 0, the same in the replay
        if t == 20:
            env.timer2[1:] = 1  # a time-out of gate 2 in the next step, the same in the replay
            env.gate_closed[1:, 1] = False
        before = env.gate_closed[:, 1].clone()
        out = env.step(a)
        closes += int((~before & env.gate_closed[:, 1] & ~(out[2] | out[3])).sum())
        actions.append(a)
        states.append({k: v.clone() for k, v in env.snapshot().items() if k not in ("generator", "task")} | {"local": out[0]["local"]})
        ends += int((out[2] | out[3]).sum())
        fails += int(out[4]["failed"].sum())
    assert ends > 0 and fails > 0 and closes > 0, (ends, fails, closes)
    env.restore(saved)
    for t, (a, want) in enumerate(zip(actions, states)):
        env.task.subgoal(env)
        if t == 30:
            env.robot[0, :2] = env.movers()[0, 0]
        if t == 20:
            env.timer2[1:] = 1
            env.gate_closed[1:, 1] = False
        obs = env.step(a)[0]
        got = {k: v for k, v in env.snapshot().items() if k not in ("generator", "task")} | {"local": obs["local"]}
        for k in want:
            assert torch.equal(got[k], want[k]), k
    assert {"pads", "exit", "timer2", "timer_share", "side", "gate_closed", "mover_s", "mover_v"} <= set(env._SAVED)


# ---- 9. resets ------------------------------------------------------------------------------


def test_9_resets_keep_the_regions_and_the_gaps():
    env = make("car", 4096, seed=5)
    lim = CFG.arena_half - C.edge_gap
    room = H + C.wall + C.room_gap
    start, pad_a, pad_b, exit_ = env.robot[:, :2], env.pads[:, 0], env.pads[:, 1], env.exit

    def inside(p: torch.Tensor, box: tuple[float, float, float, float]) -> bool:
        return bool(((p[:, 0] >= box[0]) & (p[:, 1] >= box[1]) & (p[:, 0] <= box[2]) & (p[:, 1] <= box[3])).all())

    assert inside(start, (-lim, -lim, -room, lim)) and inside(pad_a, (-lim, -lim, -room, lim))
    assert inside(pad_b, (-H + C.room_gap, -lim, H - C.room_gap, C.pad_b_top))
    assert inside(exit_, (room, -lim, lim, lim))
    assert float(torch.linalg.vector_norm(pad_a - start, dim=-1).min()) >= C.pad_a_gap
    assert float(torch.linalg.vector_norm(exit_ - torch.tensor(G2_CENTRE), dim=-1).min()) >= C.exit_gap
    points = torch.stack((start, pad_a, pad_b, exit_), dim=1)
    assert float(env._wall_distance(points, doors=True).min()) >= C.wall_gap
    every = torch.cat((points, env.pillars), dim=1)
    pair = torch.linalg.vector_norm(every[:, :, None] - every[:, None], dim=-1) + torch.eye(every.shape[1]) * 99
    assert float(pair.min()) >= C.point_gap
    assert float(env.pillars[..., 0].abs().min()) >= H + C.wall + CFG.pillar_gap  # no pillar in the corridor
    # The gap of a pair is the larger gap of its two points (ROUTE.md section 14.2, decision 4).
    to_pillar = torch.linalg.vector_norm(env.pillars - pad_a[:, None], dim=-1)
    assert float(to_pillar.min()) >= C.pad_a_gap
    to_pillar = torch.linalg.vector_norm(env.pillars - exit_[:, None], dim=-1)
    assert float(to_pillar.min()) >= max(C.point_gap, CFG.min_gap)
    for g in range(2):
        assert float(env._box_distance(env.pillars.reshape(-1, 2), env.gates[g]).min()) >= CFG.pillar_gap
    env.reset()  # a second batch of 4,096 resets raises nothing
    _, again = env._sample_layout(4096)
    assert float(again.float().mean()) <= 0.25  # the share of scenes that need a second round


# ---- 10. seed -------------------------------------------------------------------------------


def test_10_the_same_seed_gives_the_same_scenes():
    a, b, c = make("diff", 64, seed=7), make("diff", 64, seed=7), make("diff", 64, seed=8)
    for name in ("robot", "pads", "exit", "pillars", "mover_s", "mover_v"):
        assert torch.equal(getattr(a, name), getattr(b, name)), name
    assert not torch.equal(a.pads, c.pads)


# ---- 11. columns and target -----------------------------------------------------------------


@pytest.mark.parametrize("body", ALL)
def test_11_task_columns_and_target_follow_the_specification(body):
    env = make(body, 64, seed=6)
    script = WorkshopScript(env, noise=0.1, seed=6)
    a, t_b, band = CFG.arena_half, TASK.t_b(env), C.mover_radius + env.body.radius
    rooms = set()
    count = torch.zeros(64, dtype=torch.long)  # control steps since the last reset
    for _ in range(160):
        xy = env.robot[:, :2]
        goal = expected_goal(env)
        local = env._observe()["local"][:, 0]
        assert torch.allclose(local[:, 5:7], (goal - xy) / a, atol=1e-6)
        task = torch.cat(
            (
                (env.pads[:, 0] - xy) / a, (env.pads[:, 1] - xy) / a, (env.exit - xy) / a,
                env.timer2[:, None].float() / t_b, (xy[:, 1:2].abs() < band).float(),
            ),
            dim=-1,
        )
        assert torch.allclose(local[:, 9:17], task, atol=1e-6)
        assert torch.equal(local[:, 15], env.timer2.float() / t_b)  # the timer column keeps its bits
        assert torch.equal(local[:, 22:24], env.gate_closed.float())
        direction = (goal - xy) / torch.linalg.vector_norm(goal - xy, dim=-1, keepdim=True).clamp(min=1e-6)
        assert torch.allclose(local[:, 7:9], direction, atol=1e-5)
        assert torch.allclose(local[:, 17], count.float() / CFG.horizon, atol=1e-6)
        assert torch.allclose(local[:, 18:22], ((env.pillars - xy[:, None]) / a).flatten(1), atol=1e-6)
        assert torch.allclose(local[:, 24:26], (env.movers()[:, 0] - xy) / a, atol=1e-6)
        velocity = torch.stack((env.mover_v[:, 0], torch.zeros(64)), dim=-1) / a  # the track lies along +x
        assert torch.allclose(local[:, 26:28], velocity, atol=1e-6)
        x = xy[:, 0]
        room = 2 + (x > H + C.room_edge).long() - (x < -(H + C.room_edge)).long()
        rooms |= set(room.tolist())
        opened = ~env.gate_closed
        share = ((opened[:, 0]).float() + (room >= 2).float() + (opened[:, 1] | (room == 3)).float() + (room == 3).float()) / 4
        target = torch.cat(((goal - xy) / a, (env.movers()[:, 0] - xy) / a, torch.zeros(64, 1), share[:, None]), dim=-1)
        assert torch.allclose(env.state()["decoder_target"][:, 0], target, atol=1e-6)
        error, done = TASK.progress(env)
        assert torch.allclose(error, torch.linalg.vector_norm(env.exit - xy, dim=-1)) and torch.equal(done, share)
        _, _, terminated, truncated, _ = env.step(script.act())
        count = torch.where(terminated | truncated, 0, count + 1)
    assert rooms == {1, 2, 3}


# ---- 12. script floor -----------------------------------------------------------------------


def scripted(body: str, n: int, noise: float, seed: int) -> dict[str, float]:
    """Run the script on the first scene of n envs. Return the success, the touch rate, the mean
    steps of a solved scene, and the p99 and the max of the steps from leaving pad B to room 3."""
    env = make(body, n, seed=seed)
    script = WorkshopScript(env, noise=noise, seed=seed)
    done = torch.zeros(n, dtype=torch.bool)
    success, failed = done.clone(), done.clone()
    steps = torch.zeros(n, dtype=torch.long)
    last_b, passed = torch.full((n,), -1), torch.full((n,), -1)
    for t in range(1, CFG.horizon + 1):
        _, _, terminated, truncated, info = env.step(script.act())
        ended = terminated | truncated
        live = ~done & ~ended
        last_b = torch.where(live & TASK.pad_on(env)[:, 1] & (passed < 0), t, last_b)
        passed = torch.where(~done & (passed < 0) & ((live & (TASK.room(env) == 3)) | info["success"]), t, passed)
        new = ~done & ended
        success |= new & info["success"]
        failed |= new & info["failed"]
        steps = torch.where(new, t, steps)
        done |= new
        if bool(done.all()):
            break
    b_to_g2 = (passed - last_b)[(passed > 0) & (last_b > 0)].float()
    return {
        "success": float(success.float().mean()),
        "touch": float(failed.float().mean()),
        "steps": float(steps[success].float().mean()),
        "p99": float(torch.quantile(b_to_g2, 0.99)),
        "max": float(b_to_g2.max()),
    }


@pytest.mark.parametrize("body", ALL)
def test_12_the_script_solves_route(body):
    out = scripted(body, 1024, 0.0, seed=0)
    print(f"route script {body}: {out}")
    assert out["success"] >= 0.9, out
    assert out["touch"] <= 0.02, out
    assert out["p99"] <= TASK.t_b(make(body)), out  # T_B is not below the scripted p99


# ---- 13. learner ----------------------------------------------------------------------------


@pytest.mark.parametrize("body", ALL)
def test_13_the_learner_updates_on_route(body):
    from qwm.belief import BeliefConfig
    from qwm.buffer import Buffer
    from qwm.rlpd import Agent, RLPDConfig
    from qwm.rollout import Runner

    torch.manual_seed(0)
    env = make(body, 4)
    agent = Agent(env.types, RLPDConfig(local_dim=env.local_dim), DEV)
    prior = Buffer(4, 64, env.types, DEV, 0, env.local_dim)
    scripted_runner = Runner(env, prior, BeliefConfig(lag=1))
    script = WorkshopScript(env, noise=0.2)
    for _ in range(20):
        scripted_runner.step("scripted", scripted=script)
    online = Buffer(4, 64, env.types, DEV, 0, env.local_dim)
    runner = Runner(env, online, BeliefConfig(lag=1), agent.nets, "belief")
    for _ in range(20):
        runner.step("sample")
    for _ in range(5):
        out = agent.update(prior, online)
    assert all(math.isfinite(float(v)) for v in out.values())


# ---- camera ---------------------------------------------------------------------------------


@pytest.mark.parametrize("body", ["omni", "car"])
def test_the_draw_list_renders(body):
    from qwm.camera import Camera, SceneSpec, render

    env = make(body, 3)
    env.robot[0, :2] = env.pads[0, 0]
    env.step(act(env, STILL))  # pad A on in scene 0
    env.timer_share[1] = 0.5
    cam = Camera(pixels=96, half_view=CFG.arena_half + 0.25)
    picture = render(TASK.draw(env.state(), SceneSpec.from_env(env)), cam)
    assert picture.shape == (3, 96, 96, 3) and picture.dtype == torch.uint8
    with pytest.raises(ValueError, match="Route.draw"):
        TASK.draw({"robot": env.robot}, SceneSpec.from_env(env))


def test_a_record_frame_draws_the_same_picture_as_the_live_state():
    """A frame of a record of jev/workshop/record_scenes.py draws as the state of the world at that
    step, here with gate 2 open and the timer of gate 2 running."""
    import os
    import sys

    from qwm.camera import Camera, SceneSpec, gather_frames, render, render_clip

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "jev", "workshop"))
    import record_scenes

    n, frame = 2, 4
    env = record_scenes.RecordingEnv(n, "omni", DEV, dataclasses.replace(CFG, horizon=6), seed=0)
    success, ended, live = torch.zeros(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool), None
    for t in range(6):
        if t == 0:
            env.robot[:, :2] = env.pads[:, 1]  # pad B on: gate 2 opens and the timer starts
        if t == 1:
            env.robot[:, :2] = torch.tensor([0.0, GATE_Y])  # off pad B: the timer runs down
        if t == frame:
            live = env.state()
        _, _, term, trunc, info = env.step(act(env, STILL))
        success |= ~ended & info["success"]
        ended |= term | trunc
    assert not bool(live["gate_closed"][:, 1].any()) and bool(((live["timer_share"] > 0) & (live["timer_share"] < 1)).all())
    data = record_scenes.collect(env, success, seed=0)
    keys = ("robot", "gate_closed", "movers", "task_pads", "task_exit", "task_timer_share")
    frames = gather_frames(data, keys, ["pillars"], torch.arange(n), torch.full((n, 1), frame), DEV)
    spec, cam = SceneSpec.from_env(env), Camera(pixels=96, half_view=CFG.arena_half + 0.25)
    want = render(TASK.draw(live, spec), cam)
    got = render_clip(TASK.draw, frames, spec, cam)[:, 0]
    assert torch.equal(got, want)
    with pytest.raises(ValueError, match="has 0 gates, and Route needs 2"):
        TASK.draw(live, dataclasses.replace(spec, gates=()))
