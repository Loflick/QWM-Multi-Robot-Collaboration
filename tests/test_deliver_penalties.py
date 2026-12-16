"""The draft penalty of the label stuck (jev/design/STUCK_PILOT.md): each term against the world of Deliver."""
import dataclasses

import numpy as np
import pytest
import torch

from jev.workshop import deliver_labels
from jev.workshop.deliver_penalties import MARGIN_M, door_term, free_gap, held_crate, pillars_of, stuck
from jev.workshop.hook import CONTROLS, SceneView, SimSource, penalties_of, scene_view
from qwm.workshop import BODIES, WorkshopConfig, WorkshopEnv, rotate

DOOR = dataclasses.replace(WorkshopConfig(), layout="door", num_pillars=2, arena_half=5.0)
E = 6


def world(body="omni", seed=1, cfg=DOOR):
    env = WorkshopEnv(E, body, "cpu", cfg, seed=seed)
    env.reset()
    return env


def view_of(env):
    return scene_view(env, env._observe()["local"][:, 0])


def grip(env, offset):
    """Put crate 0 into the grip of each robot at `offset` in the frame of the body."""
    env.held[:] = 0
    env.hold_offset[:] = torch.tensor(offset)
    env._carry()


def hand_view(env, robot, goal_x):
    """A view with the robot at `robot` [x, y] and the goal at the x value `goal_x`, in each scene."""
    local = torch.zeros(E, env.local_dim)
    pose = torch.tensor([*robot, 0.0]).expand(E, 3).clone()
    local[:, 5] = (goal_x - robot[0]) / env.cfg.arena_half
    return dataclasses.replace(view_of(env), pose=pose, local=local, held=torch.zeros(E, dtype=torch.bool))


def at(points):
    """Poses [E, n, 1, 3] with the same n points [x, y] in each scene."""
    xy = torch.tensor(points, dtype=torch.float32)
    return torch.cat((xy, torch.zeros(len(points), 1)), dim=-1)[None, :, None, :].expand(E, len(points), 1, 3)


def test_the_penalty_reads_the_pillars_and_the_gripped_crate_of_the_world():
    env = world("fork")
    assert torch.allclose(pillars_of(view_of(env)), env.pillars, atol=1e-5)
    grip(env, [0.5, 0.1])
    view = view_of(env)
    now = env.robot[:, None, None, :].clone()
    assert torch.allclose(held_crate(view, now)[:, 0, 0], env.crates[:, 0], atol=1e-5)
    moved = now + torch.tensor([0.3, -0.2, 0.7])  # the body moves and turns; the crate keeps its place on the body
    want = moved[:, 0, 0, :2] + rotate(env.hold_offset, moved[:, 0, 0, 2])
    assert torch.allclose(held_crate(view, moved)[:, 0, 0], want, atol=1e-5)


def test_the_free_gap_is_the_gap_of_the_written_tests():
    env = world()
    view = view_of(env)
    points = (torch.rand(E, 40, 2, 2, generator=torch.Generator().manual_seed(0)) * 2 - 1) * 4.9
    gap = free_gap(view, points, 0.25, env.pillars)
    record = {"arena_half": 5.0, "walls": env.walls.numpy(), "pillars": env.pillars.numpy(), "pillar_radius": 0.3}
    for scene in range(E):
        want = deliver_labels.obstacle_gap(points[scene].reshape(-1, 2).double().numpy(), 0.25, record, scene)
        inside = want <= -0.25 + 1e-6  # in a wall the written test and the penalty give -radius
        assert np.allclose(gap[scene].reshape(-1).numpy(), want, atol=1e-4) and inside.sum() > 0


@pytest.mark.parametrize("robot, goal_x, point_x", [
    ([-2.0, 3.0], 2.0, 0.3 + 0.2 + MARGIN_M),  # the goal is beyond the wall
    ([0.1, 0.0], 2.0, 0.3 + 0.2 + MARGIN_M),  # in the door, not yet beyond the far face
    ([2.0, 0.0], -2.0, -0.3 - 0.2 - MARGIN_M),  # the other direction
    ([2.0, 3.0], 2.0, None),  # the goal is on the side of the robot
    ([0.35, 0.0], 2.0, None),  # the centre is beyond the far face
    ([-2.0, 3.0], 0.1, None),  # the goal is in the band of the wall
])
def test_the_door_term_is_the_way_to_the_door_point_while_the_goal_is_beyond_the_wall(robot, goal_x, point_x):
    env = world("omni")  # radius 0.2
    poses = at([[-1.0, 2.0], [0.0, 0.0], [1.5, -1.0]])
    cost = door_term(hand_view(env, robot, goal_x), poses)
    if point_x is None:
        assert torch.equal(cost, torch.zeros(E, 3))
    else:
        want = torch.linalg.vector_norm(poses[:, :, 0, :2] - torch.tensor([point_x, 0.0]), dim=-1)
        assert torch.allclose(cost, want, atol=1e-6)


def test_the_door_term_reads_the_last_step_and_is_0_with_no_wall_and_refuses_another_wall_map():
    env = world("omni")
    view = hand_view(env, [-2.0, 3.0], 2.0)
    two = torch.cat((at([[-3.0, 3.0]]), at([[-1.0, 1.0]])), dim=2)  # 2 steps of look-ahead
    assert torch.allclose(door_term(view, two), door_term(view, at([[-1.0, 1.0]])))
    assert torch.equal(door_term(dataclasses.replace(view, walls=torch.zeros(0, 4)), two), torch.zeros(E, 1))
    with pytest.raises(ValueError, match="The wall map has 3 boxes"):
        door_term(dataclasses.replace(view, walls=torch.zeros(3, 4)), two)


def test_the_gap_term_is_the_missing_gap_of_the_body_and_of_a_gripped_crate():
    env = world("omni")
    env.pillars[:] = torch.tensor([[-4.0, -4.0], [4.0, -4.0]])
    view = dataclasses.replace(hand_view(env, [-3.0, 3.0], -3.0), local=view_of(env).local)  # the goal is on its side
    view.local[:, 5] = 0.0
    poses = at([[-3.0, 3.0], [-0.3 - 0.2 - 0.05, 3.0], [0.0, 3.0], [-4.75, 0.0]])  # free, 0.05 m at the wall, in the wall, 0.05 m at the edge
    want = torch.tensor([0.0, MARGIN_M - 0.05, MARGIN_M + 0.2, MARGIN_M - 0.05]).expand(E, 4)
    assert torch.allclose(stuck(view, poses, None), want, atol=1e-5)
    both = torch.cat((poses, poses.flip(1)), dim=2)  # the largest value of the look-ahead steps
    assert torch.allclose(stuck(view, both, None), torch.maximum(want, want.flip(1)), atol=1e-5)

    env.robot[:] = torch.tensor([-3.0, 3.0, 0.0])
    grip(env, [0.6, 0.0])  # the crate is 0.6 m ahead of the body, on the +x side
    view = view_of(env)
    view.local[:, 5] = 0.0  # the bay is on the side of the robot: no door term
    near = torch.tensor([-0.3 - 0.3 - 0.6 - 0.1, 3.0, 0.0]).expand(E, 1, 1, 3)  # the crate is 0.1 m from the wall
    assert torch.allclose(stuck(view, near, None), torch.full((E, 1), MARGIN_M - 0.1), atol=1e-5)
    turned = near + torch.tensor([0.0, 0.0, torch.pi])  # the crate is behind the body, away from the wall
    assert torch.allclose(stuck(view, turned, None), torch.zeros(E, 1), atol=1e-5)


def test_a_towed_crate_has_no_gap_term():
    env = world("car")
    env.pillars[:] = torch.tensor([[-4.0, -4.0], [4.0, -4.0]])
    env.robot[:] = torch.tensor([-3.0, 3.0, 0.0])
    env.held[:] = 0
    env.crates[:, 0] = torch.tensor([-0.3 - 0.3 - 0.05, 3.0])  # the towed crate is 0.05 m from the wall
    view = view_of(env)
    assert view.held.all() and view.body is BODIES["car"]
    view.local[:, 5] = 0.0
    assert torch.equal(stuck(view, env.robot[:, None, None, :].clone(), None), torch.zeros(E, 1))


def test_the_penalty_picks_the_move_along_the_wall_to_the_door_with_the_true_poses():
    env = world("omni")
    env.pillars[:] = torch.tensor([[-4.0, -4.0], [4.0, -4.0]])
    env.robot[:] = torch.tensor([-0.3 - 0.2 - 0.01, 3.0, 0.0])  # at the wall, 3 m above the door
    env.crates[:] = torch.tensor([[2.0, 3.0], [3.0, -2.0], [3.0, 0.0]])  # each crate is beyond the wall
    env.bays[:] = torch.tensor([[3.0, 3.5], [3.5, -3.0], [4.0, 1.0]])
    view = view_of(env)
    angle = torch.arange(8) * (2 * torch.pi / 8)
    moves = torch.stack((torch.cos(angle), torch.sin(angle), torch.zeros(8)), dim=-1)  # east, north-east, north, ...
    actions = moves[None, :, None, :].expand(E, 8, 2, 3)
    poses, valid = SimSource(env).poses(view, torch.zeros(E, 64), actions)
    cost = stuck(view, poses, valid)
    assert cost.shape == (E, 8) and torch.isfinite(cost).all() and (cost >= 0).all()
    assert (cost.argmin(dim=1) == 6).all()  # south: along the wall, the short way to the door
    assert (cost[:, 0] > cost[:, 5]).all()  # a push at the wall costs more than a move away from it and down
    assert (cost[:, 2] == cost.amax(dim=1)).all()  # north: away from the door


def test_the_task_deliver_has_the_penalty_stuck_and_each_task_has_the_controls():
    assert penalties_of("deliver") == {"stuck": stuck, **CONTROLS} and sorted(CONTROLS) == ["reroll", "reroll_2", "reroll_3"]
    assert penalties_of("cook") == CONTROLS
    assert isinstance(view_of(world()), SceneView)


def test_the_control_reroll_takes_each_candidate_about_as_often_and_reads_no_generator():
    reroll = CONTROLS["reroll"]
    poses = torch.rand(4000, 9, 2, 3, generator=torch.Generator().manual_seed(0)) * 6 - 3
    state = torch.get_rng_state()
    cost = reroll(None, poses, None)
    assert torch.equal(torch.get_rng_state(), state) and torch.equal(cost, reroll(None, poses, None))
    assert cost.shape == (4000, 9) and (cost >= 0).all() and (cost < 1).all()
    picks = torch.bincount(cost.argmin(dim=1), minlength=9)
    assert picks.min() > 350 and picks.max() < 540  # 444 for each candidate with an even pick
    near = poses[:, :1] + torch.rand(4000, 9, 2, 3, generator=torch.Generator().manual_seed(1)) * 0.02  # candidates 2 cm apart
    assert torch.bincount(reroll(None, near, None).argmin(dim=1), minlength=9).min() > 350
    other = CONTROLS["reroll_2"](None, poses, None).argmin(dim=1)  # another phase gives other picks
    assert 300 < (other == cost.argmin(dim=1)).sum() < 600  # 444 equal picks by chance
