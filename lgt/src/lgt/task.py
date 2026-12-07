"""GoalTask: simulator + renderer + frozen backbone. PLAN.md sections 5.1 to 5.3.

It gives features [E, G, G, 64] float16, proprioception [E, 7], the goal features of the
episode, and the true state. The scene image never shows the goal. The goal image shows the box
at the goal position; the robot pose in it comes from a separate generator.

The scene functions at the top draw box and robot poses for step 0, the goal images, and the
paired scenes. Each takes a CPU torch.Generator.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor

from lgt.backbone import Backbone
from lgt.render import render
from lgt.sim import GoalSim, SimConfig, to_world_vec

CHUNK = 256      # render and encode at most this many images at once (PLAN.md section 6)


def draw_box(n: int, cfg: SimConfig, gen: torch.Generator) -> Tensor:
    """Box poses [n, 3] with the distribution of GoalSim.reset."""
    xy = (torch.rand(n, 2, generator=gen) * 2 - 1) * cfg.spawn_limit
    return torch.cat((xy, (torch.rand(n, 1, generator=gen) * 2 - 1) * math.pi), -1)


def free_robot(box: Tensor, cfg: SimConfig, gen: torch.Generator) -> Tensor:
    """Robot positions [n, 2] away from the box, with the distribution of GoalSim.reset."""
    n, limit = box.shape[0], cfg.arena_half - cfg.robot_radius
    center = box[:, :2].cpu()
    robot = (torch.rand(n, 2, generator=gen) * 2 - 1) * limit
    for _ in range(64):
        bad = (robot - center).norm(dim=-1) < cfg.start_clear
        if not bad.any():
            return robot.to(box.device)
        robot[bad] = (torch.rand(int(bad.sum()), 2, generator=gen) * 2 - 1) * limit
    raise RuntimeError("no free robot pose in 64 draws; check SimConfig.")


def touch_robot(box: Tensor, cfg: SimConfig, gen: torch.Generator) -> Tensor:
    """Robot positions [n, 2] that touch the box at a random point of its surface."""
    n = box.shape[0]
    long_face = torch.rand(n, generator=gen) < cfg.box_hx / (cfg.box_hx + cfg.box_hy)
    along = torch.rand(n, generator=gen) * 2 - 1
    sign = torch.where(torch.rand(n, generator=gen) < 0.5, -1.0, 1.0)
    off = cfg.robot_radius + 0.5 * cfg.contact_gap
    local = torch.where(long_face[:, None],
                        torch.stack((along * cfg.box_hx, sign * (cfg.box_hy + off)), -1),
                        torch.stack((sign * (cfg.box_hx + off), along * cfg.box_hy), -1)).to(box.device)
    limit = cfg.arena_half - cfg.robot_radius
    return (box[:, :2] + to_world_vec(local, box)).clamp(-limit, limit)


def mixed_robot(box: Tensor, cfg: SimConfig, gen: torch.Generator) -> Tensor:
    """Half of the rows get a free pose and half get a touching pose, chosen at random."""
    touching = (torch.rand(box.shape[0], generator=gen) < 0.5).to(box.device)
    return torch.where(touching[:, None], touch_robot(box, cfg, gen), free_robot(box, cfg, gen))


def encode_scenes(bb: Backbone, box: Tensor, robot: Tensor, form: str, cfg: SimConfig) -> Tensor:
    """Features [N, G, G, 64] float16 of N scenes, in chunks."""
    out = [bb.features(render(box[i:i + CHUNK].to(bb.device), robot[i:i + CHUNK].to(bb.device), form, cfg))
           for i in range(0, box.shape[0], CHUNK)]
    return torch.cat(out)


class GoalTask:
    def __init__(self, num_envs: int, form: str, bb: Backbone, cfg: SimConfig = SimConfig(), seed: int = 0,
                 device: str | torch.device = "cpu") -> None:
        self.sim = GoalSim(num_envs, form, cfg, seed, str(device))
        self.n, self.form, self.cfg, self.bb, self.device = num_envs, form, cfg, bb, torch.device(device)
        # The robot pose of a goal image must not use the generator of the env (PLAN.md section 5.2).
        self.goal_gen = torch.Generator().manual_seed(int(seed) + 7_777_777)
        self.goal_box = torch.zeros(num_envs, 3, device=self.device)
        self.goal_robot = torch.zeros(num_envs, 2, device=self.device)
        self.goal_feat = torch.zeros(num_envs, bb.g, bb.g, 64, dtype=torch.float16, device=self.device)
        self._new_goals(torch.ones(num_envs, dtype=torch.bool, device=self.device))

    def _new_goals(self, mask: Tensor) -> None:
        box = torch.cat((self.sim.goal, self.sim.box[:, 2:]), -1)      # the box at the goal, same angle
        robot = mixed_robot(box, self.cfg, self.goal_gen)
        self.goal_box = torch.where(mask[:, None], box, self.goal_box)
        self.goal_robot = torch.where(mask[:, None], robot, self.goal_robot)
        idx = mask.nonzero().squeeze(-1)
        if idx.numel():
            self.goal_feat[idx] = encode_scenes(self.bb, self.goal_box[idx], self.goal_robot[idx], self.form, self.cfg)

    def reset(self, mask: Tensor) -> None:
        """Start a new episode in the envs of `mask` and encode their goal images."""
        self.sim.reset(mask)
        self._new_goals(mask)

    def features(self) -> Tensor:
        return encode_scenes(self.bb, self.sim.box, self.sim.robot, self.form, self.cfg)

    def proprio(self) -> Tensor:
        return self.sim.proprio()

    def step(self, action: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Reward, terminated, truncated. It does not reset; the caller calls reset(mask)."""
        return self.sim.step(action)

    def goal_distance(self) -> Tensor:
        return (self.sim.box[:, :2] - self.sim.goal).norm(dim=-1)


class Collector:
    """Steps a GoalTask with a policy and writes one row for each env and tick to a buffer.

    An env that ended writes its last observation as a row without `valid`, and then resets. So
    an env gives no transition in the tick after its episode ended.
    """

    def __init__(self, task: GoalTask, buf) -> None:
        self.task, self.buf = task, buf
        self.ended = torch.zeros(task.n, dtype=torch.bool, device=task.device)
        self.fresh = torch.ones(task.n, dtype=torch.bool, device=task.device)
        self.episodes, self.successes = 0, 0

    @torch.no_grad()
    def tick(self, policy, on_reset=None) -> None:
        """`policy(features, proprioception) -> action [E, 3]`. `on_reset(mask)` runs after a reset."""
        task = self.task
        feat, prop = task.features(), task.proprio()
        action = policy(feat, prop).clamp(-1.0, 1.0)
        reward, term, trunc = task.step(action)
        live = ~self.ended
        self.buf.add(feat, prop, action, reward, term, trunc, live, self.fresh, task.goal_feat)
        was_ended = self.ended
        self.ended = (term | trunc) & live
        self.fresh = was_ended
        self.episodes += int(self.ended.sum())
        self.successes += int((term & live).sum())
        if bool(was_ended.any()):
            task.reset(was_ended)
            if on_reset is not None:
                on_reset(was_ended)
