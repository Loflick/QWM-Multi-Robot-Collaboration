"""Tests of the task Build (jev/design/BUILD.md section 13). The numbers name the tests of that section."""

from __future__ import annotations

import dataclasses
import functools
import math

import pytest
import torch

from qwm.belief import BeliefConfig
from qwm.buffer import Buffer
from qwm.rlpd import Agent, RLPDConfig
from qwm.rollout import Runner
from qwm.search import SearchConfig
from qwm.workshop import BODIES, WorkshopConfig, WorkshopEnv, heading_vec, rotate
from qwm.workshop_script import WorkshopScript
from qwm.workshop_tasks.build import C, PARTS, TASK, UNDO_CARRY, Build, BuildConstants

DEV = "cpu"
ALL = sorted(BODIES)
# The run options of BUILD.md section 2.
BUILD = dataclasses.replace(
    WorkshopConfig(), task="build", layout="frame", arena_half=5.0, horizon=400, num_pillars=2, edge_margin=1.3
)
LOCAL = 32  # 9 + 18 + 1 + 2 * 2
FAR_PILLARS = ((-3.6, -3.6), (-3.6, 3.6))
S3, S2, S1 = C.slots
# The insert phase and the staged pose of each body: robot x, robot heading, the part offset ahead
# of the robot (behind the hitch for the car).
STAGED = {
    "omni": (3, 0.4, 0.0, 0.55),
    "diff": (3, 0.4, 0.0, 0.5),
    "reach": (3, 0.4, 0.0, 1.2),
    "fork": (3, -1.0, 0.0, 0.5),
    "car": (3, 0.5, math.pi, 0.85),  # hitch 0.25 behind the centre, link 0.6
}


def make(body: str = "omni", n: int = 1, seed: int = 0, task: Build | None = None, **opts: object) -> WorkshopEnv:
    return WorkshopEnv(n, body, DEV, dataclasses.replace(BUILD, **opts), seed=seed, task=task)


def put(env: WorkshopEnv, robot, parts, held: int = -1, heading: float = 0.0, phase: int = 0, side: float = 1.0) -> None:
    """Write one aimed scene in each row."""
    env.robot[:] = torch.tensor([robot[0], robot[1], heading])
    env.crates[:] = torch.tensor(parts, dtype=torch.float32)
    env.pillars[:] = torch.tensor(FAR_PILLARS)
    env.held[:], env.step_count[:] = held, 0
    if held >= 0:
        env.hold_offset[:] = torch.tensor([STAGED[env.body_name][3], 0.0])
    env.phase[:], env.side[:] = phase, side


def staged(env: WorkshopEnv, part: int, others) -> None:
    """Put the robot at the stage pose of its body with `part` held, ready for the insert phase."""
    phase, x, heading, lead = STAGED[env.body_name]
    parts = list(others)
    sign = -1.0 if env.body_name == "car" else 1.0
    parts[part] = (x - sign * lead, 0.0) if env.body_name == "car" else (x + lead, 0.0)
    put(env, (x, 0.0), parts, held=part, heading=heading, phase=phase)


# ---- 1. walls ------------------------------------------------------------------------------------


def test_1_the_walls_are_as_listed_and_a_bad_width_raises():
    env = make()
    walls = {tuple(round(v, 4) for v in row.tolist()) for row in env.walls}
    assert walls == {(2.0, 0.45, 5.0, 1.05), (2.0, -1.05, 5.0, -0.45)}
    keep_out = {tuple(round(v, 4) for v in row.tolist()) for row in env._keep_out}
    assert {(2.0, -0.45, 5.0, 0.45), (-1.0, -1.6, 2.0, 1.6)} <= keep_out
    assert env.local_dim == LOCAL
    for half in (0.6, 0.65, 0.34):
        with pytest.raises(ValueError, match="inner width"):
            make(task=Build(BuildConstants(inner_half=half)))
    make(task=Build(BuildConstants(inner_half=0.55)))  # width 1.1, an option of section 10
    with pytest.raises(ValueError, match="arena_half"):
        make(arena_half=4.5)


# ---- 2. wrong order ------------------------------------------------------------------------------


@pytest.mark.parametrize("body", ALL)
def test_2_a_wrong_order_puts_part_2_in_a_wrong_slot(body):
    env = make(body)
    staged(env, 0, [None, (-3.0, 3.0), S1])
    script = WorkshopScript(env)
    for _ in range(80):
        env.step(script.act())
        assert float(torch.dist(env.crates[0, 0], torch.tensor(S3))) >= C.bay_tol
        assert float(env.crates[0, 0, 0]) < float(env.crates[0, 2, 0])  # no part passes another
    holder = TASK._holder(env)[0].tolist()
    assert 2 in holder[:2], holder  # part 2 rests in S3 or S2


# ---- 3. channel order ----------------------------------------------------------------------------
# The order of the parts rests on the strict contact rule of the core (KIT.md section 5.9). LOOSE is
# Build with the rule off. Each aimed case shows the fault with LOOSE, so the case can fail.

LOOSE = Build(strict=False)
ROOM = 0.011  # m: STRICT_ROOM of the core and a margin for float error


def in_channel(crates: torch.Tensor) -> torch.Tensor:
    return (crates[..., 0] > C.mouth_x) & (crates[..., 1].abs() < C.inner_half)


def part_overlap(crates: torch.Tensor) -> float:
    """Return the largest overlap of two parts in m."""
    dist = torch.linalg.vector_norm(crates[:, :, None] - crates[:, None, :], dim=-1) + torch.eye(crates.shape[1]) * 9.0
    return float((2 * BUILD.crate_radius - dist).max())


def press(env: WorkshopEnv, y: float) -> torch.Tensor:
    """Return the action that drives forward along +x and holds the robot y at y, with no grip."""
    x, ry, theta = env.robot[:, 0], env.robot[:, 1], env.robot[:, 2]
    steer = 2.0 * (y - ry) if env.body_name == "omni" else (3.0 * (y - ry) - 2.0 * theta).clamp(-1.0, 1.0)
    return torch.stack((torch.ones_like(x), steer, -torch.ones_like(x)), dim=-1)[:, None]


def robot_lead(body: str, task: Build) -> tuple[float, float]:
    """Case 1 of the review: a robot beside a free part presses to one side and drives on. Return the
    largest lead of the robot over the part in the channel, and the largest overlap of the two."""
    lead, overlap = -9.0, 0.0
    for y in (-0.25, -0.2, -0.15, -0.1):
        env = make(body, task=task, horizon=10_000)
        put(env, (2.6, y), [(3.4, 0.0), (-3.0, 3.0), (-3.0, -3.0)])
        for _ in range(40):
            env.step(press(env, y))
            if bool(in_channel(env.crates)[0, 0]):
                lead = max(lead, float(env.robot[0, 0] - env.crates[0, 0, 0]))
            gap = float(torch.dist(env.robot[0, :2], env.crates[0, 0]))
            overlap = max(overlap, env.body.radius + BUILD.crate_radius - gap)
    return lead, overlap


@pytest.mark.parametrize("body", ALL)
def test_3a_a_robot_does_not_pass_a_free_part_in_the_channel(body):
    lead, overlap = robot_lead(body, TASK)
    assert lead < 0.0 and overlap <= ROOM, (lead, overlap)
    assert robot_lead(body, LOOSE)[0] > 0.3  # without the rule the robot ends ahead of the part


def swing(task: Build) -> tuple[WorkshopEnv, bool]:
    """Case 2 of the review: diff holds part 1 behind free part 2 and swings it past, part 0 in S3.
    Return the env and whether the scene ended as a success after the release."""
    env = make("diff", task=task, horizon=10_000)
    robot, theta = torch.tensor([3.42, 0.24]), -2.61
    put(env, robot.tolist(), [(4.62, 0.0), (3.11, -0.15), (3.8, -0.15)], held=1, heading=theta)
    env.hold_offset[:] = rotate((torch.tensor([3.11, -0.15]) - robot)[None], torch.tensor([-theta]))
    success = False
    for _ in range(6):
        _, _, terminated, _, info = env.step(torch.tensor([[[-0.91, -0.56, 1.0]]]))
        success |= bool(info["success"][0])
        if bool(terminated[0]):
            return env, success
        assert part_overlap(env.crates) <= ROOM or task is LOOSE
        assert float(env.crates[0, 1, 0]) < float(env.crates[0, 2, 0]) or task is LOOSE
    _, _, _, _, info = env.step(torch.tensor([[[0.0, 0.0, -1.0]]]))
    return env, success or bool(info["success"][0])


def test_3b_a_held_part_does_not_pass_a_free_part():
    env, success = swing(TASK)
    assert not success
    assert float(env.crates[0, 1, 0]) < float(env.crates[0, 2, 0])
    assert swing(LOOSE)[1]  # without the rule the swing ends as a success in the wrong order


def side_by_side(body: str, task: Build) -> WorkshopEnv:
    """Case 3 of the review: part 1 lies at the back wall at y = -0.15. The robot pushes part 0 in
    along y = +0.15 to the back wall, beside part 1."""
    env = make(body, task=task, horizon=10_000)
    put(env, (2.3, 0.15), [(2.9, 0.15), (4.70, -0.15), (-3.0, -3.0)])
    for _ in range(60):
        env.step(press(env, 0.15))
        assert part_overlap(env.crates) <= ROOM or task is LOOSE
    return env


@pytest.mark.parametrize("body", ["omni", "diff"])
def test_3c_two_parts_do_not_share_the_deepest_slot(body):
    def near_s3(env: WorkshopEnv) -> list[bool]:
        return (torch.linalg.vector_norm(env.crates[0, :2] - torch.tensor(S3), dim=-1) < C.bay_tol).tolist()

    env = side_by_side(body, TASK)
    assert near_s3(env) == [False, True] and not bool(TASK.in_slot(env)[0, 0]), env.crates[0]
    loose = side_by_side(body, LOOSE)
    assert near_s3(loose) == [True, True], loose.crates[0]  # without the rule both parts lie in S3


def shake(body: str, task: Build, n: int = 64, steps: int = 600) -> dict[str, float]:
    """Drive n scenes with strong persistent random actions. Half start with the robot at the mouth
    and the parts in the channel in the wrong order, half with the robot holding part 0 at the mouth.

    Return the count of order swaps of two parts in the channel, the largest overlap of two parts,
    and the count of successes with a pair that entered the channel in the wrong order."""
    env = make(body, n, seed=1, task=task, horizon=10_000)
    gen = torch.Generator().manual_seed(2)
    heading = math.pi if body == "car" else 0.0
    put(env, (1.3, 0.0), [(2.7, 0.0), (3.5, 0.05), (4.5, -0.05)], heading=heading)
    half = n // 2
    lead = STAGED[body][3]
    x = 1.0 if body == "reach" else 1.6
    env.robot[half:, :2] = torch.tensor([x, 0.0])
    env.crates[half:, 0] = torch.tensor([x + lead, 0.0])  # the car heads along -x, so its part is at +x
    env.held[half:] = 0
    env.hold_offset[half:] = torch.tensor([lead, 0.0])
    # order[e, i, j] = 1: part i lay behind part j (smaller x) when both were last in the channel.
    order = torch.zeros(n, PARTS, PARTS)
    upper = torch.ones(PARTS, PARTS).triu(1).bool()  # i < j: part i belongs deeper than part j
    action, left = torch.zeros(n, 1, 3), torch.zeros(n, dtype=torch.long)
    found = {"swaps": 0, "overlap": 0.0, "wrong successes": 0}
    for _ in range(steps):
        fresh = torch.rand(n, 1, 3, generator=gen) * 2 - 1
        fresh = torch.sign(fresh) * fresh.abs() ** 0.3  # mostly strong
        forward = torch.rand(n, 1, generator=gen) < 0.7
        fresh[..., 0] = torch.where(forward, -1.0 if body == "car" else 1.0, fresh[..., 0])
        fresh[..., 2] = torch.where(torch.rand(n, 1, generator=gen) < 0.8, 1.0, -1.0)
        new = left <= 0
        action = torch.where(new[:, None, None], fresh, action)
        left = torch.where(new, torch.randint(3, 25, (n,), generator=gen), left - 1)
        wrong = ((order > 0) & upper).flatten(1).any(dim=1)
        _, _, terminated, truncated, info = env.step(action)
        ended = terminated | truncated
        found["wrong successes"] += int((ended & info["success"] & wrong).sum())
        order[ended] = 0.0
        xs, inside = env.crates[..., 0], in_channel(env.crates)
        both = inside[:, :, None] & inside[:, None, :] & ~ended[:, None, None]
        behind = (xs[:, :, None] < xs[:, None, :]).float()
        found["swaps"] += int((both & (order > 0) & (behind == 0)).sum())
        order = torch.where(both, torch.where(order > 0, order, behind), torch.zeros_like(order))
        found["overlap"] = max(found["overlap"], part_overlap(env.crates))
    return found


@pytest.mark.parametrize("body", ALL)
def test_3d_strong_random_actions_keep_the_order_of_the_parts(body):
    found = shake(body, TASK)
    assert found["swaps"] == 0 and found["overlap"] <= ROOM and found["wrong successes"] == 0, found


def test_3d_the_random_actions_find_the_fault_without_the_rule():
    found = shake("diff", LOOSE)
    assert found["swaps"] > 0 or found["overlap"] > 0.1, found


# ---- 4. reach over a wall ------------------------------------------------------------------------


def test_4_reach_grips_a_part_over_a_wall_and_the_part_stays_in_the_channel():
    env = make("reach", 8, seed=4)
    put(env, (3.5, 1.35), [(3.5, 0.1), (-3.0, 3.0), (-3.0, -3.0)], heading=-math.pi / 2)
    env.step(torch.tensor([0.0, 0.0, 1.0]).expand(8, 1, 3))
    assert bool((env.held == 0).all())
    gen = torch.Generator().manual_seed(4)
    for _ in range(100):
        action = torch.rand(8, 1, 3, generator=gen) * 2 - 1
        action[..., 2] = 1.0
        env.step(action)
        part = env.crates[:, 0]
        assert bool((part[:, 0] > C.mouth_x).all()) and bool((part[:, 1].abs() <= C.inner_half - 0.3 + 0.02).all())
        assert bool((env.robot[:, 1].abs() >= C.inner_half + C.wall_thick).all())


# ---- 5. car reverse ------------------------------------------------------------------------------


def car_reverse(slot: str, n: int = 256) -> float:
    """Return the share of staged starts from which the car reverses its part into `slot`."""
    env = make("car", n, seed=5)
    gen = torch.Generator().manual_seed(5)

    def spread(width: float) -> torch.Tensor:
        return (torch.rand(n, generator=gen) * 2 - 1) * width

    part = 0 if slot == "S3" else 2
    others = [S3, S2, (-3.0, 3.0)] if part == 2 else [(-3.0, 3.0), (-3.0, -3.0), (-2.0, 3.5)]
    theta = math.pi + spread(0.15)
    xy = torch.stack((0.1 + torch.rand(n, generator=gen) * 0.6, spread(0.15)), dim=-1)
    hitch = xy - 0.25 * heading_vec(theta)
    parts = torch.tensor(others, dtype=torch.float32)[None].repeat(n, 1, 1)
    parts[:, part] = hitch + 0.6 * heading_vec(theta + math.pi + spread(0.15))
    put(env, (0.0, 0.0), [(0, 0)] * 3, held=part, phase=3)
    env.robot[:] = torch.cat((xy, theta[:, None]), dim=-1)
    env.crates[:] = parts
    script = WorkshopScript(env)
    home = torch.zeros(n, dtype=torch.bool)
    for _ in range(120):
        _, _, terminated, _, info = env.step(script.act())
        home |= (TASK.in_slot(env)[:, part] & (env.held < 0)) | info["success"]
    return float(home.float().mean())


@pytest.mark.parametrize("slot", ["S3", "S1"])
def test_5_the_car_reverses_a_part_in_from_a_staged_start(slot):
    share = car_reverse(slot)
    assert share >= 0.95, share


# ---- 6. success ----------------------------------------------------------------------------------


def test_6_success_needs_each_part_in_its_own_slot():
    env = make("diff", 3)
    put(env, (0.0, 0.0), [S3, S2, S1])
    env.crates[1] = torch.tensor([S2, S3, S1])  # parts 0 and 1 in the wrong slots
    env.held[2] = 0
    assert TASK.success(env).tolist() == [True, False, False]
    assert TASK.stage(env).tolist() == [3, 0, 3]


# ---- 7. restore ----------------------------------------------------------------------------------


@pytest.mark.parametrize("body", ["diff", "car"])
def test_7_a_restore_replays_bit_for_bit_with_phase_and_side(body):
    env = make(body, 16, seed=7, horizon=60)
    assert {"phase", "side", "bays"} <= set(env._SAVED)
    saved = env.snapshot()

    def play():
        script = WorkshopScript(env, noise=0.2, seed=7)
        seen = {"phase change": 0, "reset": 0}
        frames = []
        for _ in range(130):
            phase = env.phase.clone()
            _, _, terminated, truncated, _ = env.step(script.act())
            seen["phase change"] += int((env.phase != phase).sum())
            seen["reset"] += int((terminated | truncated).sum())
            frames.append({name: getattr(env, name).clone() for name in env._SAVED})
        return seen, frames, env.state()

    seen, first, first_state = play()
    assert all(v > 0 for v in seen.values()), seen
    assert bool((env.side != 0).any())
    env.reset()
    env.restore(saved)
    _, second, second_state = play()
    for a, b in zip(first, second):
        for name in env._SAVED:
            assert torch.equal(a[name], b[name]), name
    for name in first_state:
        assert torch.equal(first_state[name], second_state[name]), name


# ---- 8. layout -----------------------------------------------------------------------------------


def test_8_resets_keep_out_of_the_frame_and_keep_the_gaps():
    env = make("omni", 256, seed=8)
    cfg = env.cfg
    limit = cfg.arena_half - cfg.edge_margin
    env.fallback_layouts = 0
    for _ in range(16):  # 4,096 resets
        env.reset()
        points = torch.cat((env.robot[:, None, :2], env.crates), dim=1)
        assert bool((points.abs() <= limit).all()) and bool((env.pillars.abs() <= limit).all())
        assert bool((env._wall_distance(points, doors=True) >= cfg.wall_gap).all())
        assert bool((env._wall_distance(env.pillars, doors=True) >= cfg.pillar_gap).all())
        both = torch.cat((points, env.pillars), dim=1)
        dist = torch.linalg.vector_norm(both[:, :, None] - both[:, None, :], dim=-1)
        dist = dist + torch.eye(both.shape[1]) * 1e3
        assert bool((dist >= cfg.min_gap - 1e-5).all())
        assert torch.equal(env.bays, torch.tensor(C.slots).expand(256, 3, 2))
    # With walls the core samples a failed scene again and never uses a fixed layout, so no scene
    # is a fallback. The share of scenes that needed a second round is a cost of time only.
    assert TASK.fallback(env) is None
    assert env.fallback_layouts / 4096 < 0.06, env.fallback_layouts  # measured: 139 of 4,096


# ---- 9. the script -------------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def scripted(body: str, noise: float = 0.0, n: int = 256, seed: int = 1) -> dict[str, float]:
    """Run the script on n scenes to the first end of each. Return the share solved and the steps."""
    env = WorkshopEnv(n, body, DEV, BUILD, seed=seed)
    script = WorkshopScript(env, noise=noise, seed=seed)
    done = torch.zeros(n, dtype=torch.bool)
    solved = torch.zeros(n, dtype=torch.bool)
    steps = torch.zeros(n)
    for t in range(env.cfg.horizon):
        _, _, terminated, truncated, info = env.step(script.act())
        new = (terminated | truncated) & ~done
        solved |= new & info["success"]
        steps = torch.where(new, float(t + 1), steps)
        done |= terminated | truncated
    assert bool(done.all())
    return {"success": float(solved.float().mean()), "p95": float(torch.quantile(steps[solved], 0.95)), "mean": float(steps[solved].mean())}


@pytest.mark.parametrize("body", ALL)
def test_9_the_script_solves_build(body):
    result = scripted(body)
    assert result["success"] >= 0.9, result
    assert result["p95"] <= BUILD.horizon / 1.5, result


# ---- 10. undo ------------------------------------------------------------------------------------


def undo(body: str, n: int = 128) -> float:
    """Return the share solved of scenes that start with a blocker in the channel."""
    env = WorkshopEnv(n, body, DEV, BUILD, seed=10)
    half = n // 2
    env.crates[:half, 2] = torch.tensor(S1)  # part 2 in S1: the wrong order
    env.crates[half:, 1] = torch.tensor(S3)  # part 1 in S3: a wrong slot
    assert bool((TASK._blocker(env) >= 0).all())
    script = WorkshopScript(env, seed=10)
    done = torch.zeros(n, dtype=torch.bool)
    solved = torch.zeros(n, dtype=torch.bool)
    for _ in range(BUILD.horizon):
        _, _, terminated, truncated, info = env.step(script.act())
        solved |= (terminated | truncated) & ~done & info["success"]
        done |= terminated | truncated
    return float(solved.float().mean())


@pytest.mark.parametrize("body", ALL)
def test_10_the_script_undoes_a_blocker(body):
    share = undo(body)
    assert share >= 0.8, share


class Recorder(Build):
    """Build that keeps the last subgoal of the script."""

    def subgoal(self, env):
        self.last = super().subgoal(env)
        return self.last


@pytest.mark.parametrize("body", ["diff", "car"])
def test_10_the_drop_of_the_script_is_the_goal_of_the_target(body):
    """In each carry step of an undo, the script carries the part to the goal that target() shows."""
    task = Recorder()
    env = WorkshopEnv(64, body, DEV, BUILD, seed=10, task=task)
    env.crates[:32, 2] = torch.tensor(S1)
    env.crates[32:, 1] = torch.tensor(S3)
    script = WorkshopScript(env, seed=10)
    carry, low = 0, 0
    for _ in range(250):
        action = script.act()
        rows = env.phase == UNDO_CARRY
        part, goal = task._target(env)
        assert torch.equal(part[rows], env.held[rows])
        assert torch.equal(task.last.point[rows], goal[rows])
        carry += int(rows.sum())
        low += int((rows & (env.side < 0)).sum())  # the rows where the old script dropped at y < 0
        env.step(action)
    assert carry > 0 and low > 0, (carry, low)


# ---- 11. observation and target ------------------------------------------------------------------


def test_11_the_task_columns_and_the_target():
    env = make("diff", 4)
    robot = (0.0, -1.0)
    parts = [(-2.0, 3.0), (-3.0, -2.0), (1.0, 3.0)]
    put(env, robot, parts)
    env.crates[1, 2] = torch.tensor(S1)  # row 1: part 2 blocks the channel
    env.held[2] = 1  # row 2: the robot holds part 1, a wrong part
    env.held[3] = 0  # row 3: the robot holds part 0, the next part
    xy = torch.tensor(robot)
    drop = torch.tensor([C.drop[0], C.drop[1]])
    vec_a, vec_b, goal = TASK.target(env)
    crates, slots = env.crates, torch.tensor(C.slots)
    expect = [
        (crates[0, 0] - xy, slots[0] - crates[0, 0], crates[0, 0] - xy),
        (crates[1, 2] - xy, drop - crates[1, 2], crates[1, 2] - xy),
        (crates[2, 1] - xy, drop - crates[2, 1], drop - xy),
        (crates[3, 0] - xy, slots[0] - crates[3, 0], slots[0] - xy),
    ]
    for row, (a, b, g) in enumerate(expect):
        assert torch.allclose(vec_a[row], a) and torch.allclose(vec_b[row], b) and torch.allclose(goal[row], g), row
    extra = TASK.extra_state(env)
    assert extra["blocker"].tolist() == [-1, 2, -1, -1] and extra["next_part"].tolist() == [0, 0, 0, 0]
    assert extra["holder"][1].tolist() == [-1, -1, 2]
    columns = TASK.observe(env)
    assert columns.shape == (4, 18)
    per = columns[:, :15].reshape(4, 3, 5)
    assert torch.allclose(per[..., 0:2], (crates - xy) / 5.0) and torch.allclose(per[..., 2:4], (slots - crates) / 5.0)
    assert per[1, :, 4].tolist() == [0.0, 0.0, 1.0] and per[0, :, 4].tolist() == [0.0, 0.0, 0.0]
    assert columns[:, 15:].tolist() == [[0, 0, 0], [0, 0, 0], [0, 1, 0], [1, 0, 0]]
    local = env._observe()["local"][:, 0]
    assert local.shape[1] == LOCAL and torch.allclose(local[:, 9:27], columns) and torch.allclose(local[:, 5:7], goal / 5.0)


def test_11_phase_and_side_change_no_observation():
    env = make("car", 4, seed=11)
    before = env._observe()["local"].clone()
    env.phase[:], env.side[:] = 3, -1.0
    assert torch.equal(env._observe()["local"], before)


def test_the_picture_of_a_record_frame_equals_the_picture_of_the_live_state():
    """A record frame holds each value that Build.draw needs, so the two pictures are equal pixel for pixel."""
    import os
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "jev", "workshop"))
    import record_scenes

    from qwm.camera import Camera, SceneSpec, gather_frames, render
    from qwm.workshop_tasks.build import DRAW_KEYS

    horizon, frame, n = 8, 5, 2
    env = record_scenes.RecordingEnv(n, "diff", DEV, dataclasses.replace(BUILD, horizon=horizon), seed=0)
    # Row 0 holds part 1 at the mouth with part 0 in S3 (stage 1). Row 1 moves part 0 out of S3.
    staged(env, 1, [S3, None, (-3.0, 3.0)])
    env.crates[1, 0] = torch.tensor([4.0, 0.0])
    live = None
    for t in range(horizon):
        if t == frame:
            live = env.state()
        env.step(torch.tensor([[[0.5, 0.0, 1.0]]]).expand(n, 1, 3))  # the record keeps the action as a float
    data = record_scenes.collect(env, torch.zeros(n, dtype=torch.bool), seed=0)

    # The record keeps the pillars once for each scene, and each task tensor as task_<name>.
    frame_keys = [k if k in data else f"task_{k}" for k in DRAW_KEYS if k != "pillars"]

    def picture(index: int) -> torch.Tensor:
        frames = gather_frames(data, frame_keys, ["pillars"], torch.arange(n), torch.full((n, 1), index), DEV)
        return render(TASK.draw({k: v[:, 0] for k, v in frames.items()}, SceneSpec.from_env(env)), cam)

    cam = Camera(64, 5.25)
    assert torch.equal(picture(frame), render(TASK.draw(live, SceneSpec.from_env(env)), cam))
    assert not torch.equal(picture(frame - 1), picture(frame))  # the robot moves, so the frame number counts


def test_the_draw_list_renders():
    from qwm.camera import Camera, SceneSpec, render

    env = make("car", 2, seed=12)
    env.crates[0] = torch.tensor(C.slots)
    image = render(TASK.draw(env.state(), SceneSpec.from_env(env)), Camera(64, 5.25))
    assert image.shape[0] == 2 and bool((image[0] != image[1]).any())


# ---- 12. learner ---------------------------------------------------------------------------------


@pytest.mark.parametrize("body", ALL)
def test_12_the_learner_updates_on_build(body):
    torch.manual_seed(0)
    env = WorkshopEnv(4, body, DEV, BUILD, seed=0)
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
    runner.step("search", search_cfg=SearchConfig())
