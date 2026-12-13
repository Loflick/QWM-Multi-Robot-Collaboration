"""The workshop world: five bodies and the task Deliver. jev/WORKSHOP.md section 8."""

import dataclasses
import math

import pytest
import torch

from qwm.belief import BeliefConfig
from qwm.buffer import Buffer
from qwm.rlpd import Agent, RLPDConfig
from qwm.rollout import Runner
from qwm.search import SearchConfig
from qwm.workshop import BODIES, LOCAL_DIM, TARGET_DIM, WorkshopConfig, WorkshopEnv
from qwm.workshop_script import WorkshopScript

# The tests run on the CPU, so that they do not disturb a training on the GPU.
DEV = "cpu"
ONE = dataclasses.replace(WorkshopConfig(), num_crates=1)
ALL = sorted(BODIES)
HEADING = ["diff", "dozer", "reach"]


def act(env: WorkshopEnv, a0: float = 0.0, a1: float = 0.0, a2: float = -1.0) -> torch.Tensor:
    return torch.tensor([a0, a1, a2]).expand(env.num_envs, 1, 3).clone()


def place(env: WorkshopEnv, robot, crate, bay=(3.0, 3.0)) -> None:
    """Put the robot, the first crate, and its bay of every env at known places."""
    env.robot[:] = torch.tensor(robot)
    env.crates[:, 0] = torch.tensor(crate)
    env.bays[:, 0] = torch.tensor(bay)
    env.held[:] = -1


@pytest.mark.parametrize("body", ALL)
def test_contract_with_the_learner(body):
    env = WorkshopEnv(4, body, DEV, seed=0)
    obs = env.reset()
    assert obs["local"].shape == (4, 1, LOCAL_DIM) and obs["full"].shape == (4, 1, LOCAL_DIM)
    assert obs["comm"].shape == (4, 1, 1) and bool(obs["comm"].all())
    assert env.types.tolist() == [0] and env.local_dim == env.full_dim == LOCAL_DIM
    obs, reward, terminated, truncated, info = env.step(act(env))
    assert reward.shape == terminated.shape == truncated.shape == (4,)
    for key in ("success", "final_local", "final_full", "final_pos_error", "final_angle_error"):
        assert key in info
    assert env.state()["decoder_target"].shape == (4, 1, TARGET_DIM)
    assert torch.isfinite(obs["local"]).all()


def test_bad_input_raises_and_changes_nothing():
    with pytest.raises(ValueError, match="body must be one of"):
        WorkshopEnv(2, "crane", DEV)
    with pytest.raises(ValueError, match="num_crates"):
        WorkshopEnv(2, "omni", DEV, dataclasses.replace(WorkshopConfig(), num_crates=4))
    env = WorkshopEnv(2, "omni", DEV, seed=0)
    before = env.snapshot()
    with pytest.raises(ValueError, match="shape"):
        env.step(torch.zeros(2, 3))
    with pytest.raises(ValueError, match="not finite"):
        env.step(torch.full((2, 1, 3), float("nan")))
    assert all(torch.equal(before[name], getattr(env, name)) for name in env._SAVED)


def test_omni_moves_in_each_direction():
    env = WorkshopEnv(2, "omni", DEV, ONE, seed=0)
    place(env, (0.0, 0.0, 0.0), (3.0, -3.0))
    env.step(act(env, 0.0, 1.0))
    assert torch.allclose(env.robot[:, :2], torch.tensor([0.0, BODIES["omni"].v_max * ONE.dt]), atol=1e-5)
    env.step(act(env, -1.0, 0.0))
    assert torch.allclose(env.robot[:, 0], torch.tensor(-BODIES["omni"].v_max * ONE.dt), atol=1e-5)


@pytest.mark.parametrize("body", HEADING)
def test_a_body_with_a_heading_does_not_move_sideways(body):
    env = WorkshopEnv(2, body, DEV, ONE, seed=0)
    place(env, (0.0, 0.0, 0.0), (3.0, -3.0))
    env.step(act(env, 0.0, 1.0))  # a turn on the spot
    assert torch.allclose(env.robot[:, :2], torch.zeros(2, 2), atol=1e-6)
    assert bool((env.robot[:, 2] > 0).all())
    place(env, (0.0, 0.0, 0.0), (3.0, -3.0))
    env.step(act(env, 1.0, 0.0))
    assert torch.allclose(env.robot[:, 1], torch.zeros(2), atol=1e-6)
    assert torch.allclose(env.robot[:, 0], torch.tensor(BODIES[body].v_max * ONE.dt), atol=1e-5)


@pytest.mark.parametrize("body", ["car", "fork"])
def test_the_drive_of_a_car_does_not_turn_on_the_spot(body):
    env = WorkshopEnv(2, body, DEV, ONE, seed=0)
    place(env, (0.0, 0.0, 0.5), (3.0, -3.0))
    before = env.robot.clone()
    env.step(act(env, 0.0, 1.0))
    assert torch.allclose(env.robot, before, atol=1e-6)


@pytest.mark.parametrize("body", ["car", "fork"])
def test_the_drive_of_a_car_has_a_turn_radius(body):
    env = WorkshopEnv(1, body, DEV, ONE, seed=0)
    place(env, (0.0, 0.0, 0.0), (3.0, -3.0))
    path, turned = 0.0, 0.0
    for _ in range(4):
        before = env.robot.clone()
        env.step(act(env, 1.0, 1.0))
        path += float(torch.linalg.vector_norm(env.robot[0, :2] - before[0, :2]))
        turned += float(torch.atan2(torch.sin(env.robot[0, 2] - before[0, 2]), torch.cos(env.robot[0, 2] - before[0, 2])))
    assert turned > 0
    # The design radius: the wheel base over the tangent of the steering limit, 0.731 m.
    radius = ONE.wheel_base / math.tan(BODIES[body].turn)
    # The path is the sum of the chords of the control steps. A chord is shorter than its arc, so
    # the measured value (0.722 m) is a little below the design radius.
    assert 0.95 * radius <= path / turned <= 1.05 * radius


@pytest.mark.parametrize("body", ["omni", "diff", "reach", "car", "fork"])
def test_a_held_crate_slows_the_robot(body):
    top = BODIES[body].v_max * ONE.dt
    # The crate at the grip point, or 0.4 m behind the hitch: in catch range. The link takes its
    # length in the first step, so the second step has a steady speed. The body of the fork is
    # wider, so its crate starts 0.1 m past the grip point, where it does not touch the body.
    ahead = {"omni": 0.6, "car": -0.65, "fork": 0.6}.get(body, BODIES[body].reach)
    for crate, hold, distance in (((ahead, 0.0), 1.0, top * ONE.carry_slow), ((3.0, -3.0), -1.0, top)):
        env = WorkshopEnv(2, body, DEV, ONE, seed=0)
        place(env, (0.0, 0.0, 0.0), crate)
        env.step(act(env, 1.0, 0.0, hold))  # the latch takes the crate in this step
        assert env.held.tolist() == ([0, 0] if hold > 0 else [-1, -1])
        start = env.robot[:, 0].clone()
        env.step(act(env, 1.0, 0.0, hold))  # a step at a steady speed
        assert torch.allclose(env.robot[:, 0] - start, torch.tensor(distance), atol=1e-5)


@pytest.mark.parametrize("body", ["omni", "diff", "reach", "fork"])
def test_a_grip_holds_and_releases(body):
    env = WorkshopEnv(2, body, DEV, ONE, seed=0)
    ahead = {"omni": 0.6, "fork": 0.6}.get(body, BODIES[body].reach)
    place(env, (0.0, 0.0, 0.0), (ahead, 0.0))
    for _ in range(3):
        env.step(act(env, 1.0, 0.0, 1.0))
    assert env.held.tolist() == [0, 0]
    assert torch.allclose(env.crates[:, 0, 0] - env.robot[:, 0], torch.tensor(ahead), atol=1e-5)
    env.step(act(env, 0.0, 0.0, -1.0))
    left_at = env.crates.clone()
    assert env.held.tolist() == [-1, -1]
    env.step(act(env, -1.0, 0.0, -1.0))
    assert torch.equal(env.crates, left_at)


def test_a_towed_crate_stays_at_the_link_length():
    env = WorkshopEnv(2, "car", DEV, ONE, seed=0)
    place(env, (0.0, 0.0, 0.0), (-0.65, 0.0))
    for _ in range(8):
        env.step(act(env, 1.0, 0.5, 1.0))
        link = torch.linalg.vector_norm(env.crates[:, 0] - env.handle_point(), dim=-1)
        assert env.held.tolist() == [0, 0]
        assert torch.allclose(link, torch.tensor(ONE.tow_link), atol=1e-4)


def test_a_blade_pushes_and_does_not_pull():
    env = WorkshopEnv(2, "dozer", DEV, ONE, seed=0)
    place(env, (0.0, 0.0, 0.0), (1.0, 0.0))
    for _ in range(6):
        env.step(act(env, 1.0, 0.0))
    pushed = env.crates[:, 0].clone()
    # The crate settles between two discs of the blade, a little off the middle.
    assert bool((pushed[:, 0] > 1.5).all()) and bool((pushed[:, 1].abs() < 0.2).all())
    for _ in range(6):
        env.step(act(env, -1.0, 0.0))
    assert torch.equal(env.crates[:, 0], pushed)
    assert bool((env.robot[:, 0] < pushed[:, 0] - 1.5).all())


def test_a_robot_knocks_a_free_crate_out_of_its_bay():
    env = WorkshopEnv(2, "omni", DEV, dataclasses.replace(WorkshopConfig(), num_crates=2), seed=0)
    place(env, (0.0, 0.0, 0.0), (1.0, 0.0), bay=(1.0, 0.0))
    env.crates[:, 1] = torch.tensor([-3.0, -3.0])
    env.bays[:, 1] = torch.tensor([3.0, 3.0])
    assert bool(env.in_bay()[:, 0].all())
    for _ in range(4):
        env.step(act(env, 1.0, 0.0))
    assert not bool(env.in_bay()[:, 0].any())


def test_success_needs_a_release():
    env = WorkshopEnv(2, "omni", DEV, ONE, seed=0)
    place(env, (0.0, 0.0, 0.0), (0.6, 0.0), bay=(0.6, 0.0))
    _, reward, terminated, _, _ = env.step(act(env, 0.0, 0.0, 1.0))
    assert env.held.tolist() == [0, 0] and not bool(terminated.any()) and float(reward.sum()) == 0.0
    _, reward, terminated, _, info = env.step(act(env, 0.0, 0.0, -1.0))
    assert bool(terminated.all()) and reward.tolist() == [1.0, 1.0] and bool(info["success"].all())
    assert env.step_count.tolist() == [0, 0]  # the scene reset inside step


def edge_excess(env: WorkshopEnv) -> torch.Tensor:
    """Return how far past its edge limit the robot, the free crates, and a held crate are: [3].
    A value of 0 or less is inside. A held crate has the limit of a free crate."""
    cfg = env.cfg
    robot = env.robot[:, :2].abs().amax() - (cfg.arena_half - env.body.radius)
    crates = env.crates.abs().amax(dim=-1) - (cfg.arena_half - cfg.crate_radius)
    held = torch.arange(cfg.num_crates)[None, :] == env.held[:, None]
    lowest = torch.tensor(-math.inf)
    return torch.stack(
        (robot, torch.where(held, lowest, crates).amax(), torch.where(held, crates, lowest).amax())
    )


def assert_inside_the_edge(worst: torch.Tensor) -> None:
    """Check the largest excess of edge_excess over all steps."""
    assert bool(torch.isfinite(worst[:2]).all())
    assert float(worst[0]) <= 1e-4  # the robot centre
    assert float(worst[1]) <= 1e-4  # a free crate
    # A held crate: _settle lets a gripped crate pass the edge by up to 0.01 m before it moves the
    # robot back. Measured largest values: omni 0.0097 m and reach 0.0022 m in the door scenes.
    assert float(worst[2]) <= 0.01 + 1e-4


@pytest.mark.parametrize("body", ALL)
def test_random_steps_stay_inside_the_arena(body):
    env = WorkshopEnv(64, body, DEV, seed=1)
    gen = torch.Generator().manual_seed(0)
    worst = torch.full((3,), -math.inf)
    for _ in range(2000):
        env.step(torch.rand(64, 1, 3, generator=gen) * 2 - 1)
        worst = torch.maximum(worst, edge_excess(env))
    assert torch.isfinite(env.robot).all() and torch.isfinite(env.crates).all()
    assert_inside_the_edge(worst)


@pytest.mark.parametrize("body", ALL)
def test_a_restore_repeats_the_same_steps(body):
    env = WorkshopEnv(8, body, DEV, seed=2)
    gen = torch.Generator().manual_seed(0)
    actions = [torch.rand(8, 1, 3, generator=gen) * 2 - 1 for _ in range(50)]
    saved = env.snapshot()
    ended = torch.zeros(8, dtype=torch.bool)
    for a in actions:
        _, _, terminated, truncated, _ = env.step(a)
        ended |= terminated | truncated
    first = env.snapshot()
    assert not bool(ended.any())  # a reset draws a new scene, which a restore does not repeat
    env.restore(saved)
    for a in actions:
        env.step(a)
    assert all(torch.equal(first[name], getattr(env, name)) for name in env._SAVED)
    with pytest.raises(ValueError, match="same world size"):
        WorkshopEnv(4, body, DEV).restore(saved)


def test_a_restore_of_some_rows_leaves_the_others():
    env = WorkshopEnv(4, "diff", DEV, seed=2)
    saved = env.snapshot()
    for _ in range(5):
        env.step(act(env, 1.0, 0.3))
    moved = env.robot.clone()
    env.restore(saved, torch.tensor([1, 3]))
    assert torch.equal(env.robot[[1, 3]], saved["robot"][[1, 3]])
    assert torch.equal(env.robot[[0, 2]], moved[[0, 2]])


def test_the_same_seed_gives_the_same_scenes():
    a, b, c = (WorkshopEnv(16, "diff", DEV, seed=s) for s in (5, 5, 6))
    assert torch.equal(a.robot, b.robot) and torch.equal(a.crates, b.crates) and torch.equal(a.bays, b.bays)
    assert not torch.equal(a.crates, c.crates)


def test_layouts_keep_the_margins():
    env = WorkshopEnv(4096, "diff", DEV, seed=0)
    cfg = env.cfg
    assert env.fallback_layouts < 0.01 * 4096
    points = torch.cat((env.robot[:, None, :2], env.crates, env.bays), dim=1)
    assert float(points.abs().max()) <= cfg.arena_half - cfg.edge_margin + 1e-5
    gap = torch.cdist(points, points) + torch.eye(points.shape[1]) * 1e3
    assert float(gap.min()) >= cfg.min_gap - 1e-5


def test_the_fixed_layout_keeps_the_margins():
    env = WorkshopEnv(4, "diff", DEV, dataclasses.replace(WorkshopConfig(), min_gap=9.0), seed=0)
    assert env.fallback_layouts == 4  # no place has a gap of 9 m, so every scene gets the fixed layout
    points = torch.cat((env.robot[:, None, :2], env.crates, env.bays), dim=1)
    gap = torch.cdist(points, points) + torch.eye(points.shape[1]) * 1e3
    assert float(gap.min()) >= WorkshopConfig().min_gap
    assert float(points.abs().max()) <= env.cfg.arena_half - env.cfg.edge_margin


def test_the_observation_names_the_next_target():
    env = WorkshopEnv(1, "omni", DEV, dataclasses.replace(WorkshopConfig(), num_crates=2), seed=0)
    place(env, (0.0, 0.0, 0.0), (1.0, 0.0), bay=(2.0, 2.0))
    env.crates[:, 1] = torch.tensor([0.0, -2.0])
    env.bays[:, 1] = torch.tensor([-2.0, -2.0])
    local = env._observe()["local"][0, 0]
    scale = env.cfg.arena_half
    assert torch.allclose(local[5:7] * scale, torch.tensor([1.0, 0.0]), atol=1e-5)  # the nearest crate
    assert torch.allclose(local[7:9], torch.tensor([1.0, 0.0]), atol=1e-5)
    env.crates[:, 0] = env.bays[:, 0]  # crate 0 is in its bay, so crate 1 is the target
    local = env._observe()["local"][0, 0]
    assert torch.allclose(local[5:7] * scale, torch.tensor([0.0, -2.0]), atol=1e-5)
    assert local[13] == 1.0 and local[18] == 0.0 and float(local[19:24].abs().sum()) == 0.0


@pytest.mark.parametrize("body", ALL)
@pytest.mark.parametrize("crates,floor", [(1, 0.9), (3, 0.7)])
def test_the_script_solves_the_scenes(body, crates, floor):
    env = WorkshopEnv(256, body, DEV, dataclasses.replace(WorkshopConfig(), num_crates=crates), seed=1)
    script = WorkshopScript(env)
    done = torch.zeros(256, dtype=torch.bool)
    solved = torch.zeros(256, dtype=torch.bool)
    for _ in range(env.cfg.horizon):
        _, _, terminated, truncated, _ = env.step(script.act())
        solved |= terminated & ~done
        done |= terminated | truncated
    assert bool(done.all())
    assert float(solved.float().mean()) >= floor


@pytest.mark.parametrize("body", ALL)
def test_the_learner_updates_on_this_world(body):
    torch.manual_seed(0)
    env = WorkshopEnv(4, body, DEV, seed=0)
    agent = Agent(env.types, RLPDConfig(local_dim=env.local_dim), DEV)
    prior = Buffer(4, 64, env.types, DEV, 0, env.local_dim)
    scripted = Runner(env, prior, BeliefConfig(lag=1))
    script = WorkshopScript(env, noise=0.2)
    for _ in range(20):
        scripted.step("scripted", scripted=script)
    online = Buffer(4, 64, env.types, DEV, 0, env.local_dim)
    runner = Runner(env, online, BeliefConfig(lag=1), agent.nets, "belief")
    for _ in range(20):
        runner.step("sample")
    for _ in range(5):
        out = agent.update(prior, online)
    assert all(math.isfinite(float(v)) for v in out.values())
    runner.step("search", search_cfg=SearchConfig())


def test_a_towed_crate_does_not_enter_the_body():
    env = WorkshopEnv(64, "car", DEV, seed=4)
    gen = torch.Generator().manual_seed(0)
    touch = BODIES["car"].radius + env.cfg.crate_radius
    limit = env.cfg.arena_half - env.cfg.crate_radius
    towed = 0
    for _ in range(400):
        action = torch.rand(64, 1, 3, generator=gen) * 2 - 1
        action[..., 2] = action[..., 2].abs()  # the car always wants to tow
        env.step(action)
        rows = (env.held >= 0).nonzero()[:, 0]
        crate = env.crates[rows, env.held[rows]]
        gap = torch.linalg.vector_norm(crate - env.robot[rows, :2], dim=-1)
        assert bool((gap >= touch - 1e-4).all())
        # The link has its length, but for a crate that the arena edge stopped in this step.
        free = (crate.abs() < limit - 1e-4).all(dim=-1)
        link = torch.linalg.vector_norm(crate - env.handle_point()[rows], dim=-1)
        assert torch.allclose(link[free], torch.tensor(env.cfg.tow_link), atol=1e-4)
        towed += len(rows)
    assert towed > 1000  # the test saw many towed steps


@pytest.mark.parametrize(
    "body,layout",
    [("diff", "open"), ("dozer", "open"), ("diff", "door"), ("dozer", "door"), ("car", "door"), ("fork", "door")],
)
def test_a_restore_repeats_a_reset(body, layout):
    # With walls, a reset samples a scene again and moves a robot out of a wall, so it draws more
    # numbers from the generator of the world.
    cfg = WorkshopConfig() if layout == "open" else DOOR
    env = WorkshopEnv(8, body, DEV, cfg, seed=2)
    env.step_count[:] = env.cfg.horizon - 10  # every scene ends inside the window
    gen = torch.Generator().manual_seed(0)
    actions = [torch.rand(8, 1, 3, generator=gen) * 2 - 1 for _ in range(30)]
    saved = env.snapshot()
    for a in actions:
        env.step(a)
    first = env.snapshot()
    assert bool((env.step_count < 30).all())  # each scene started again
    env.restore(saved)
    for a in actions:
        env.step(a)
    assert all(torch.equal(first[name], getattr(env, name)) for name in env._SAVED)


def test_state_returns_copies():
    env = WorkshopEnv(2, "omni", DEV, ONE, seed=0)
    place(env, (0.0, 0.0, 0.0), (0.6, 0.0))
    env.step(act(env, 0.0, 0.0, 1.0))
    state = env.state()
    kept = {name: state[name].clone() for name in ("robot", "crates", "bays", "held")}
    env.step(act(env, 1.0, 0.0, 1.0))
    env.restore(env.snapshot(), torch.tensor([1]))
    assert all(torch.equal(state[name], kept[name]) for name in kept)
    assert not torch.equal(env.crates, kept["crates"])


# ---- walls and pillars: the layout door (jev/WORKSHOP.md section 12) ------------------------

DOOR = WorkshopConfig(layout="door", arena_half=5.0, horizon=300, num_pillars=2)
DOOR_BARE = dataclasses.replace(DOOR, num_pillars=0, num_crates=1)
DOOR_FLOORS = {"omni": 0.9, "diff": 0.9, "car": 0.9, "reach": 0.85, "dozer": 0.05, "fork": 0.9}


def door_wall_distance(points: torch.Tensor, doors: bool = False) -> torch.Tensor:
    """Return the distance of each point [..., 2] to the walls of the layout door, from the DOOR
    constants alone, so that the tests do not measure with the code under test. It is 0 inside a wall.

    The walls are two boxes: x in [-wall_half, wall_half] with y in [door_half, arena_half] or in
    [-arena_half, -door_half]. With `doors`, the walls and the door fill the full strip of x."""
    dx = (points[..., 0].abs() - DOOR.wall_half).clamp(min=0.0)
    if doors:
        return dx
    y = points[..., 1].abs()  # the two walls are mirror images in y
    dy = torch.maximum(DOOR.door_half - y, y - DOOR.arena_half).clamp(min=0.0)
    return torch.hypot(dx, dy)


@pytest.mark.parametrize("body", ALL)
def test_door_contract(body):
    env = WorkshopEnv(4, body, DEV, DOOR, seed=0)
    obs = env.reset()
    width = LOCAL_DIM + 2 * DOOR.num_pillars
    assert obs["local"].shape == (4, 1, width) and env.local_dim == env.full_dim == width
    pillars = (env.pillars - env.robot[:, None, :2]) / DOOR.arena_half
    assert torch.allclose(obs["local"][:, 0, LOCAL_DIM:], pillars.flatten(1))
    state = env.state()
    assert state["pillars"].shape == (4, 2, 2) and state["walls"].shape == (2, 4)
    assert state["decoder_target"].shape == (4, 1, TARGET_DIM)


def expected_observation(env: WorkshopEnv, row: int) -> tuple[list[float], list[float]] | None:
    """Return the local row and the decoder target of one scene, from the tables of jev/WORKSHOP.md
    sections 6 and 12.2 and the state tensors alone. Return None when the scene has no target."""
    cfg, scale, n = env.cfg, env.cfg.arena_half, env.cfg.num_crates
    x, y, theta = env.robot[row].tolist()
    crates, bays, held = env.crates[row].tolist(), env.bays[row].tolist(), int(env.held[row])
    in_bay = [math.dist(crates[i], bays[i]) < cfg.bay_tol for i in range(n)]
    if held >= 0:
        target = held
    else:
        open_crates = [i for i in range(n) if not in_bay[i]]
        if not open_crates:
            return None
        target = min(open_crates, key=lambda i: math.dist(crates[i], (x, y)))
    goal_point = bays[target] if held >= 0 else crates[target]
    goal = (goal_point[0] - x, goal_point[1] - y)
    length = math.hypot(*goal)
    holding = 1.0 if held >= 0 else 0.0
    local = [x / scale, y / scale, math.cos(theta), math.sin(theta), holding]
    local += [goal[0] / scale, goal[1] / scale, goal[0] / length, goal[1] / length]
    for i in range(3):  # three crate slots; an unused slot is 0
        if i < n:
            (cx, cy), (bx, by) = crates[i], bays[i]
            local += [(cx - x) / scale, (cy - y) / scale, (bx - cx) / scale, (by - cy) / scale, float(in_bay[i])]
        else:
            local += [0.0] * 5
    local += [1.0 if i == held else 0.0 for i in range(3)]
    local.append(int(env.step_count[row]) / cfg.horizon)
    for px, py in env.pillars[row].tolist():
        local += [(px - x) / scale, (py - y) / scale]
    (cx, cy), (bx, by) = crates[target], bays[target]
    decoder_target = [(cx - x) / scale, (cy - y) / scale, (bx - cx) / scale, (by - cy) / scale, holding, sum(in_bay) / n]
    return local, decoder_target


@pytest.mark.parametrize("body", ALL)
def test_the_observation_and_the_decoder_target_hold_their_values(body):
    env = WorkshopEnv(32, body, DEV, DOOR, seed=3)
    script = WorkshopScript(env, noise=0.0)
    rows_held = rows_free = 0
    for step in range(121):
        if step % 20 == 0:
            local = env._observe()["local"][:, 0]
            decoder_target = env.state()["decoder_target"][:, 0]
            for row in range(env.num_envs):
                expected = expected_observation(env, row)
                if expected is None:  # each crate is in its bay and no crate is held
                    continue
                torch.testing.assert_close(local[row], torch.tensor(expected[0]), atol=1e-5, rtol=0.0)
                torch.testing.assert_close(decoder_target[row], torch.tensor(expected[1]), atol=1e-5, rtol=0.0)
                rows_held += int(env.held[row] >= 0)
                rows_free += int(env.held[row] < 0)
        env.step(script.act())
    assert rows_free > 0
    assert rows_held > 0 or body == "dozer"  # a blade holds no crate


def test_bad_wall_settings_raise():
    with pytest.raises(ValueError, match="layout must be one of"):
        WorkshopEnv(2, "omni", DEV, dataclasses.replace(DOOR, layout="maze"))
    with pytest.raises(ValueError, match="num_pillars must be"):
        WorkshopEnv(2, "omni", DEV, dataclasses.replace(DOOR, num_pillars=5))
    with pytest.raises(ValueError, match="thick or more"):
        WorkshopEnv(2, "omni", DEV, dataclasses.replace(DOOR, wall_half=0.2))


@pytest.mark.parametrize("body", ALL)
def test_walls_and_pillars_stop_each_part(body):
    env = WorkshopEnv(64, body, DEV, DOOR, seed=5)
    gen = torch.Generator().manual_seed(11)
    action = torch.zeros(64, 1, 3)
    radius, crate_radius, door = env.body.radius, DOOR.crate_radius, DOOR.door_half
    wrong_room = torch.zeros((), dtype=torch.bool)
    overlap = torch.zeros(())
    worst = torch.full((3,), -math.inf)
    for step in range(2000):
        if step % 8 == 0:  # an action that lasts 8 steps takes a robot further than noise does
            action = torch.rand(64, 1, 3, generator=gen) * 2 - 1
            action[:, :, 2] = (action[:, :, 2] > -0.7).float() * 2 - 1
        robot, crates = env.robot[:, :2].clone(), env.crates.clone()
        env.step(action)
        live = env.step_count > 0  # the scene did not start in this step
        now, crates_now = env.robot[:, :2], env.crates
        # A change of the room happens inside the door only.
        moved = live & (torch.sign(robot[:, 0]) != torch.sign(now[:, 0]))
        wrong_room |= (moved & (robot[:, 1].abs() > door) & (now[:, 1].abs() > door)).any()
        moved = live[:, None] & (torch.sign(crates[..., 0]) != torch.sign(crates_now[..., 0]))
        wrong_room |= (moved & (crates[..., 1].abs() > door) & (crates_now[..., 1].abs() > door)).any()
        # The largest overlap with a wall or a pillar, and the largest excess past the edge limit.
        robot_pillar = torch.linalg.vector_norm(now[:, None, :] - env.pillars, dim=-1)
        crate_pillar = torch.linalg.vector_norm(crates_now[:, :, None, :] - env.pillars[:, None, :, :], dim=-1)
        overlap = torch.stack(
            (
                overlap,
                (radius - door_wall_distance(now)).max(),
                (crate_radius - door_wall_distance(crates_now)).max(),
                (radius + DOOR.pillar_radius - robot_pillar).max(),
                (crate_radius + DOOR.pillar_radius - crate_pillar).max(),
            )
        ).max()
        worst = torch.maximum(worst, edge_excess(env))
    assert not bool(wrong_room)
    assert float(overlap) <= 0.07
    assert_inside_the_edge(worst)


# The link (0.6 m) cannot span the wall (0.6 m) while it is taut, so a run never gives this state.
# The test checks the rule for a link that is too long, which a wall in a run also gives.
def test_a_link_that_is_too_long_breaks_and_the_crate_stays_in_its_room():
    env = WorkshopEnv(2, "car", DEV, DOOR_BARE, seed=0)
    place(env, (0.9, 3.0, 0.0), (-0.75, 3.0))  # the car right of the wall, the crate left of it
    env.held[:] = 0
    env.step(act(env, 1.0, 0.0, 1.0))
    assert bool((env.held == -1).all())
    assert float(env.crates[:, 0, 0].max()) < -0.3 - DOOR.crate_radius + 0.07  # the crate stays in its room


def test_a_link_pulls_a_crate_round_a_door_post_and_not_through_it():
    env = WorkshopEnv(2, "car", DEV, DOOR_BARE, seed=0)
    # The hitch is at (0.6, 1.5). The crate touches the underside of the upper wall, left of the
    # corner of the post at (0.3, 1.2). The straight line from the hitch to the crate crosses the wall.
    place(env, (0.85, 1.5, 0.0), (0.2, 0.9), bay=(3.0, -3.0))
    env.held[:] = 0
    for _ in range(20):
        env.step(act(env, 0.0, 0.0, 1.0))
        assert float((DOOR.crate_radius - door_wall_distance(env.crates[:, 0])).max()) <= 0.07
    assert bool((env.held == 0).all())
    link = torch.linalg.vector_norm(env.crates[:, 0] - env.handle_point(), dim=-1)
    assert torch.allclose(link, torch.tensor(DOOR.tow_link), atol=1e-4)
    # The crate went round the corner: it ends right of the post, and it touches the corner.
    assert bool((env.crates[:, 0, 0] > DOOR.wall_half).all())
    corner = torch.tensor([DOOR.wall_half, DOOR.door_half])
    touch = torch.linalg.vector_norm(env.crates[:, 0] - corner, dim=-1)
    assert torch.allclose(touch, torch.tensor(DOOR.crate_radius), atol=1e-3)


def test_a_car_that_reverses_keeps_the_crate_in_its_room():
    env = WorkshopEnv(2, "car", DEV, DOOR_BARE, seed=0)
    place(env, (1.6, 3.0, 0.0), (1.0, 3.0))  # the crate between the car and the wall
    env.step(act(env, 0.0, 0.0, 1.0))
    assert bool((env.held == 0).all())
    for _ in range(40):
        env.step(act(env, -1.0, 0.0, 1.0))
        assert float(env.crates[:, 0, 0].min()) > 0.3 + DOOR.crate_radius - 0.07
        assert float(env.robot[:, 0].min()) > 0.3 + env.body.radius - 0.07


def test_free_towing_does_not_break_the_link():
    cfg = WorkshopConfig(num_pillars=1, num_crates=1, horizon=2000)  # the wall rules are on, with no wall
    env = WorkshopEnv(64, "car", DEV, cfg, seed=3)
    env.pillars[:] = torch.tensor([40.0, 40.0])  # out of the way
    place(env, (0.0, 0.0, 0.0), (-0.6, 0.0))
    env.step(act(env, 0.0, 0.0, 1.0))
    assert bool((env.held == 0).all())
    gen = torch.Generator().manual_seed(4)
    for _ in range(600):
        action = torch.rand(64, 1, 3, generator=gen) * 2 - 1
        action[:, :, 2] = 1.0
        env.step(action)
    assert bool((env.held == 0).all())


def test_reach_takes_a_crate_from_the_other_side_of_a_wall():
    env = WorkshopEnv(2, "reach", DEV, DOOR_BARE, seed=0)
    place(env, (0.6, 3.0, math.pi), (-0.62, 3.0))  # the arm passes above the wall
    env.step(act(env, 0.0, 0.0, 1.0))
    assert bool((env.held == 0).all())
    for _ in range(20):  # the crate does not come through the wall
        env.step(act(env, -1.0, 0.0, 1.0))
    assert float(env.crates[:, 0, 0].max()) < -0.3 - DOOR.crate_radius + 0.07


def test_door_layouts_keep_the_gaps():
    env = WorkshopEnv(4096, "omni", DEV, DOOR, seed=1)
    n = DOOR.num_crates
    points = torch.cat((env.robot[:, None, :2], env.crates, env.bays, env.pillars), dim=1)
    gaps = torch.linalg.vector_norm(points[:, :, None] - points[:, None], dim=-1)
    gaps = gaps + 99.0 * torch.eye(points.shape[1])
    assert float(gaps.min()) >= DOOR.min_gap - 1e-4
    assert float(points.abs().max()) <= DOOR.arena_half - DOOR.edge_margin + 1e-4
    assert float(door_wall_distance(points[:, : 1 + 2 * n], doors=True).min()) >= DOOR.wall_gap - 1e-4
    assert float(door_wall_distance(env.pillars, doors=True).min()) >= DOOR.pillar_gap - 1e-4
    assert env.fallback_layouts < 0.5 * 4096  # these scenes were sampled again


def test_a_blade_starts_outside_the_walls_and_the_pillars():
    env = WorkshopEnv(4096, "dozer", DEV, DOOR, seed=1)
    _, depth = env._overlap()
    assert float((depth > 0.01).float().mean()) < 0.002  # a blade between a wall and a pillar can stay
    start = env.robot.clone()
    env.step(torch.zeros(4096, 1, 3))
    moved = torch.linalg.vector_norm(env.robot[:, :2] - start[:, :2], dim=-1)
    assert float((moved > 0.01).float().mean()) < 0.002


@pytest.mark.parametrize("body", ALL)
def test_a_restore_repeats_the_same_steps_with_walls(body):
    env = WorkshopEnv(8, body, DEV, DOOR, seed=2)
    gen = torch.Generator().manual_seed(0)
    actions = [torch.rand(8, 1, 3, generator=gen) * 2 - 1 for _ in range(50)]
    saved = env.snapshot()
    for a in actions:
        env.step(a)
    first = env.snapshot()
    env.restore(saved)
    for a in actions:
        env.step(a)
    assert all(torch.equal(first[name], getattr(env, name)) for name in env._SAVED)


@pytest.mark.parametrize("body", ALL)
def test_the_script_solves_the_door_scenes(body):
    env = WorkshopEnv(256, body, DEV, DOOR, seed=1)
    script = WorkshopScript(env)
    done = torch.zeros(256, dtype=torch.bool)
    solved = torch.zeros(256, dtype=torch.bool)
    for _ in range(env.cfg.horizon):
        action = script.act()
        assert torch.isfinite(action).all() and float(action.abs().max()) <= 1.0
        _, _, terminated, truncated, _ = env.step(action)
        solved |= terminated & ~done
        done |= terminated | truncated
    assert bool(done.all())
    assert float(solved.float().mean()) >= DOOR_FLOORS[body]


@pytest.mark.parametrize("body", ALL)
def test_the_learner_updates_with_walls(body):
    torch.manual_seed(0)
    env = WorkshopEnv(4, body, DEV, DOOR, seed=0)
    agent = Agent(env.types, RLPDConfig(local_dim=env.local_dim), DEV)
    prior = Buffer(4, 64, env.types, DEV, 0, env.local_dim)
    scripted = Runner(env, prior, BeliefConfig(lag=1))
    script = WorkshopScript(env, noise=0.2)
    for _ in range(20):
        scripted.step("scripted", scripted=script)
    online = Buffer(4, 64, env.types, DEV, 0, env.local_dim)
    runner = Runner(env, online, BeliefConfig(lag=1), agent.nets, "belief")
    for _ in range(20):
        runner.step("sample")
    for _ in range(5):
        out = agent.update(prior, online)
    assert all(math.isfinite(float(v)) for v in out.values())
    runner.step("search", search_cfg=SearchConfig())
