"""Talking against showing in the 2D world (humanoid/TALK_TEST.md).

Usage: talk_test.py --task <a name of TASKS> --out <file.json> [--seeds 10] [--budget 900] [--device cuda]

All runs of one task train side by side: one world row and one small network for each run.
"""
from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import time

import torch
from torch import Tensor

from qwm.workshop import WorkshopConfig, WorkshopEnv
from qwm.workshop_tasks.deliver import Deliver

WORDS = ("crate1", "crate2", "crate3", "spot1", "spot2", "spot3", "home1", "home2", "home3", "door", "left", "right", "up", "down", "drop")
SPOT, DOOR, NUDGE, DROP, NONE = 3, 9, 10, 14, 15
SHIFT = (-0.7, 0.0)  # shift: the true place minus the marked spot, in m
LIGHTS = 4
OBS = 2 + 3 + LIGHTS + 9 * 4 + 18 * 2
FACTS = 4 * LIGHTS + 18 * 2 + 2 + 2 + 9
DT = 0.25
SENTENCE_S, MAX_SENTENCES, GIVE_UP, PATIENCE = 1.5, 5, 40, 80
HIDDEN, RATE, BATCH = 128, 1e-3, 128
EVAL_SCENES, EVAL_EVERY, PAY = 100, 200, 16
STEPS_PER_LABEL = 1
SPREAD = 0.05  # the squared action error that the loss accepts as the same motion


@dataclasses.dataclass(frozen=True)
class Task:
    """`plan[r][k]` is the place of crate k in round r: 0 to 2 are the spots, 3 to 5 are the homes, where the crates start.

    The light shows the round. Only the person knows the plan. An empty plan gives each world row its own random plan of 4 rounds."""
    plan: tuple = ((0, 1, 2),)
    door: bool = False
    shift: bool = False
    any_light: bool = False  # the light says nothing: each row starts at another light

    @property
    def horizon(self) -> int:
        return 60 + 240 * max(1, len(self.plan))


ROUNDS = ((1, 2, 0), (5, 3, 4), (2, 0, 1), (4, 5, 3))
BASE = Task(any_light=True)
# The robot practises its words here and never acts here without a word.
PRACTICE = (Task((), any_light=True), Task((), door=True, any_light=True))
# The tasks with one change only find faults of the code. The results come from the routines.
CHECKS = {"swap": Task(ROUNDS[:1]), "door": Task(door=True), "shift": Task(shift=True)}
TASKS = {"routine3": Task(ROUNDS[:1], True, True), "routine6": Task(ROUNDS[:2], True, True), "routine12": Task(ROUNDS, True, True), **CHECKS}


@dataclasses.dataclass(frozen=True)
class Arm:
    name: str
    kind: str  # live, live_late, after, or show
    delay: int = 0  # steps between a visible fault and the person
    wrong: float = 0.0  # share of wrong words
    noise: float = 0.0  # noise of the shown action


ARMS = (Arm("live_0.5s", "live", 2), Arm("live_1s", "live", 4), Arm("live_1s_err", "live", 4, wrong=0.1),
        Arm("live_late_0.5s", "live_late", 2), Arm("live_late_1s", "live_late", 4),
        Arm("after", "after"), Arm("after_err", "after", wrong=0.1),
        Arm("show", "show", 1), Arm("show_noise", "show", 1, noise=0.3))


class Routine(Deliver):
    """Deliver with rounds. When each crate is in its place, the next round starts and each crate has another place."""

    def __init__(self, plan: Tensor, any_round: bool) -> None:
        self.plan = plan  # [E, rounds, 3]
        self.any_round = any_round  # for the practice: a scene starts in any round

    def tensors(self, env: WorkshopEnv) -> dict[str, Tensor]:
        return {**super().tensors(env), "places": torch.zeros(env.num_envs, 6, 2, device=env.device),
                "round": torch.zeros(env.num_envs, dtype=torch.long, device=env.device)}

    def goal(self, env: WorkshopEnv) -> Tensor:
        """The place [E, 3] of each crate in this round."""
        return self.plan[env._rows, env.round]

    def reset(self, env: WorkshopEnv, mask: Tensor, points: Tensor) -> None:
        super().reset(env, mask, points)
        rounds = self.plan.shape[1] if self.any_round else 1
        env.round[mask] = torch.randint(0, rounds, (len(points),), device=env.device, generator=env._gen)
        # The crates stand at the homes before an even round, and at the spots before an odd round.
        odd = (env.round[mask] % 2 == 1)[:, None, None]
        env.places[mask] = torch.where(odd, points[:, :6], torch.cat((points[:, 3:6], points[:, :3]), dim=1))
        self.move_bays(env)

    def move_bays(self, env: WorkshopEnv) -> None:
        env.bays = env.places.gather(1, self.goal(env)[:, :, None].expand(-1, -1, 2))

    def success(self, env: WorkshopEnv) -> Tensor:
        done = super().success(env)
        more = done & (env.round < self.plan.shape[1] - 1)
        env.round = env.round + more
        self.move_bays(env)
        return done & ~more


class World(WorkshopEnv):
    """The world of one task: the marked spots and homes, the wall, the light, and the plan of the person."""

    def __init__(self, envs: int, task: Task, device: str, seed: int) -> None:
        cfg = dataclasses.replace(WorkshopConfig(), layout="door" if task.door else "open", horizon=task.horizon)
        self.change = task
        if task.plan:
            plan = torch.tensor(task.plan, device=device).expand(envs, -1, -1)
        else:
            gen = torch.Generator(device=device).manual_seed(seed)
            side = torch.tensor([0, 3, 0, 3], device=device)[None, :, None]
            plan = torch.rand(envs, 4, 3, device=device, generator=gen).argsort(2) + side
        super().__init__(envs, "omni", device, cfg, seed=seed, task=Routine(plan, not task.plan))
        self.first_light = torch.arange(envs, device=device) * int(task.any_light)

    def spots(self) -> Tensor:
        """The six marks that the robot sees: three spots and three homes."""
        return self.places - torch.tensor(SHIFT, device=self.device) if self.change.shift else self.places

    def share(self) -> Tensor:
        """The share of the deliveries of the routine that are done."""
        return (3 * self.round + self.task.in_bay(self).sum(1)) / (3 * self.task.plan.shape[1])

    def see(self) -> Tensor:
        """What the robot sees: its place, the crate that it holds, the light, and where the crates and the marks are.

        Each gap comes two times: in the scale of the room, and in a scale that shows small distances. The gap of each
        crate to each mark is there too, with no hint which mark belongs to which crate."""
        xy, scale = self.robot[:, :2], self.cfg.arena_half
        held = torch.nn.functional.one_hot(self.held + 1, 4)[:, 1:].float()
        gaps = torch.cat((self.crates, self.spots()), dim=1) - xy[:, None]
        pairs = self.crates[:, :, None] - self.spots()[:, None]
        light = torch.nn.functional.one_hot((self.round + self.first_light) % LIGHTS, LIGHTS).float()
        return torch.cat((xy / scale, held, light, (gaps / scale).flatten(1), torch.tanh(2 * gaps).flatten(1), torch.tanh(2 * pairs).flatten(1)), dim=1)

    def word_action(self, word: Tensor) -> Tensor:
        """The exact meaning of a word [E] as an action [E, 3]. NONE stands still."""
        rows, xy = self._rows, self.robot[:, :2]
        holding = self.held >= 0
        hold = torch.where(holding, 1.0, -1.0)
        carried = self.crates[rows, self.held.clamp(min=0)]
        step = self.body.v_max * DT * torch.where(holding, self.cfg.carry_slow, 1.0)[:, None]
        reach = lambda gap: gap / torch.linalg.vector_norm(gap, dim=1, keepdim=True).maximum(step)  # noqa: E731
        move, grip = torch.zeros_like(xy), hold.clone()
        k = word.clamp(max=2)
        dist = torch.linalg.vector_norm(self.crates - xy[:, None], dim=2)
        to_crate = word < SPOT
        take = (dist.argmin(1) == k) & (dist[rows, k] < 1.0)  # the grip closes early: the world takes a crate only within 0.65 m
        have = self.held == k
        move = torch.where((to_crate & ~have)[:, None], reach(self.crates[rows, k] - xy), move)
        grip = torch.where(to_crate, torch.where(have | (take & ~holding), 1.0, -1.0), grip)
        j = (word - SPOT).clamp(0, 5)
        to_spot = (word >= SPOT) & (word < DOOR)
        move = torch.where(to_spot[:, None], reach(self.spots()[rows, j] - torch.where(holding[:, None], carried, xy)), move)
        move = torch.where((word == DOOR)[:, None], reach(-xy), move)
        side = torch.tensor([[-1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], device=self.device)
        move = torch.where(((word >= NUDGE) & (word < DROP))[:, None], 0.3 * side[(word - NUDGE).clamp(0, 3)], move)
        grip = torch.where(word == DROP, -1.0, grip)
        return torch.cat((move, grip[:, None]), dim=1)

    def right_word(self) -> tuple[Tensor, Tensor]:
        """The word that a person who knows the changed task says now, and the part of the task (round, next crate, held)."""
        rows, xy = self._rows, self.robot[:, :2]
        gap = torch.linalg.vector_norm(self.crates - self.bays, dim=2)
        first = torch.where(gap < self.cfg.bay_tol, 9.0, torch.arange(3.0, device=self.device)).argmin(1)
        holding = self.held >= 0
        k = torch.where(holding, self.held, first)
        crate, bay = self.crates[rows, k], self.bays[rows, k]
        spot = self.task.goal(self)[rows, k]
        miss = bay - crate
        near_spot = torch.linalg.vector_norm(self.spots()[rows, spot] - crate, dim=1) < 0.5
        near = torch.linalg.vector_norm(miss, dim=1) < 0.9
        across = miss.abs()[:, 0] >= miss.abs()[:, 1]
        nudge = torch.where(across, torch.where(miss[:, 0] < 0, NUDGE, NUDGE + 1), torch.where(miss[:, 1] > 0, NUDGE + 2, NUDGE + 3))
        carry = torch.where(self.change.shift & (near_spot | near), nudge, SPOT + spot)
        carry = torch.where(torch.linalg.vector_norm(miss, dim=1) < 0.3, DROP, carry)  # the task accepts 0.35 m
        word = torch.where(holding, carry, k)
        if self.change.door:
            goal = torch.where(holding[:, None], bay, crate)
            other = (xy[:, 0] * goal[:, 0] < 0) & (xy[:, 0].abs() > 0.35)
            cross = xy[:, 1] - xy[:, 0] * (goal[:, 1] - xy[:, 1]) / (goal[:, 0] - xy[:, 0]).where(other, torch.ones_like(k) * 1.0)
            word = torch.where(other & (cross.abs() > 0.5) & (word != DROP), DOOR, word)
        return word, 6 * self.round + 2 * k + holding


class Nets:
    """R small networks side by side, each with its own Adam state."""

    def __init__(self, runs: int, inputs: int, outputs: int, seed: int, device: str) -> None:
        gen = torch.Generator(device=device).manual_seed(seed)
        sizes = (inputs, HIDDEN, HIDDEN, outputs)
        self.p = []
        for a, b in zip(sizes, sizes[1:]):
            self.p += [torch.randn(runs, a, b, device=device, generator=gen) * (2 / a) ** 0.5, torch.zeros(runs, 1, b, device=device)]
        self.p[-2] *= 0.1
        self.restart()

    def restart(self) -> None:
        self.m, self.v = [torch.zeros_like(p) for p in self.p], [torch.zeros_like(p) for p in self.p]
        self.n = torch.zeros(self.p[0].shape[0], 1, 1, device=self.p[0].device)

    def pick(self, rows: Tensor) -> "Nets":
        new = object.__new__(Nets)
        new.p = [p[rows].clone() for p in self.p]
        new.restart()
        return new

    def __call__(self, x: Tensor, p=None) -> Tensor:
        """x [R, B, inputs] to [R, B, outputs]."""
        p = self.p if p is None else p
        x = torch.relu(torch.baddbmm(p[1], x, p[0]))
        x = torch.relu(torch.baddbmm(p[3], x, p[2]))
        return torch.baddbmm(p[5], x, p[4])

    def train(self, loss_of, on: Tensor) -> None:
        """One Adam step on `loss_of(params)` [R] for the runs where `on` [R] is true."""
        params = [p.requires_grad_() for p in self.p]
        grads = torch.autograd.grad(loss_of(params).sum(), params)
        on = on.view(-1, 1, 1)
        with torch.no_grad():
            self.n += on
            for i, g in enumerate(grads):
                self.m[i] = torch.where(on, 0.9 * self.m[i] + 0.1 * g, self.m[i])
                self.v[i] = torch.where(on, 0.999 * self.v[i] + 0.001 * g * g, self.v[i])
                move = (self.m[i] / (1 - 0.9 ** self.n.clamp(min=1))) / ((self.v[i] / (1 - 0.999 ** self.n.clamp(min=1))).sqrt() + 1e-8)
                self.p[i] = torch.where(on, self.p[i] - RATE * move, self.p[i]).detach()


def facts(see: Tensor) -> Tensor:
    """What a trained eye reads from `see` [..., OBS]: the light together with the crate in the hand, which crate is at which mark,
    the way from the held crate to its nearest mark, the place of the robot, and the side of the wall of each thing."""
    xy, held, light, gaps, _, pairs = see.split((2, 3, LIGHTS, 18, 18, 36), -1)
    hand = torch.cat((1 - held.sum(-1, keepdim=True), held), -1)
    both = (hand[..., :, None] * light[..., None, :]).flatten(-2)
    way = torch.atanh(pairs.clamp(-0.999, 0.999)).unflatten(-1, (3, 6, 2)) / 2
    far = torch.linalg.vector_norm(way, dim=-1)
    at = torch.cat(((far < 0.4).float().flatten(-2), (far < 1.0).float().flatten(-2)), -1)
    mine = torch.where(held[..., None] > 0, far, 9.0).flatten(-2).argmin(-1)
    near = torch.tanh(2 * way.flatten(-3, -2).gather(-2, mine[..., None, None].expand(*mine.shape, 1, 2))[..., 0, :]) * held.sum(-1, keepdim=True)
    side = torch.tanh(4 * (gaps.unflatten(-1, (9, 2))[..., 0] + xy[..., :1]))
    return torch.cat((both, at, near, torch.tanh(4 * xy), side), -1)


class Robot:
    """`body` turns a word into a motion and stays fixed after the practice. `habit` picks the word when nobody speaks.

    All arms train only `habit`, with the same loss on the action. So a shown action and an obeyed word give the same kind of label."""

    def __init__(self, body: Nets, habit: Nets) -> None:
        self.body, self.habit = body, habit

    def pick(self, rows: Tensor) -> "Robot":
        return Robot(self.body.pick(rows), self.habit.pick(rows))

    def obey(self, see: Tensor, word: Tensor, p=None) -> Tensor:
        return torch.tanh(self.body(torch.cat((see, torch.nn.functional.one_hot(word, NONE).float()), dim=-1), p))

    def __call__(self, see: Tensor, word: Tensor) -> Tensor:
        """see [R, B, OBS] and word [R, B] to the action [R, B, 3]. With NONE the robot follows its habit."""
        return self.obey(see, torch.where(word == NONE, self.habit(facts(see)).argmax(-1), word))

    def train(self, see: Tensor, want: Tensor, on: Tensor) -> None:
        """Move the habit to the words whose motion is near `want`.

        The loss is the negative log-likelihood of the action under the mixture of all words. A plain mean of the misses has almost
        no gradient for a habit that is sure and wrong, so the robot does not learn from it."""
        R, B = see.shape[:2]
        every = torch.arange(NONE, device=see.device).repeat(B).expand(R, -1)
        with torch.no_grad():
            miss = ((self.obey(see.repeat_interleave(NONE, 1), every).view(R, B, NONE, 3) - want[:, :, None]) ** 2).mean(-1)
        known = facts(see)
        self.habit.train(lambda p: -torch.logsumexp(torch.log_softmax(self.habit(known, p), -1) - miss / SPREAD, -1).mean(1), on)


def pretrain(seeds: int, device: str, seed: int, steps: int = 24000, per: int = 64) -> Robot:
    """Teach each seed the words (the body), and the base task with no word (the habit)."""
    robot = Robot(Nets(seeds, OBS + NONE, 3, seed, device), Nets(seeds, FACTS, NONE, seed + 9, device))
    gen = torch.Generator(device=device).manual_seed(seed + 1)
    worlds = [World(seeds * per, task, device, seed + 2 + i) for i, task in enumerate((BASE, *PRACTICE))]
    for w in worlds:
        w.reset()
    said = [w.right_word()[0] for w in worlds]
    size = 512
    store = [[torch.zeros(seeds, size * per, OBS, device=device), torch.zeros(seeds, size * per, dtype=torch.long, device=device),
              torch.zeros(seeds, size * per, 3, device=device)] for _ in worlds]
    rows, on = torch.arange(seeds, device=device)[:, None], torch.ones(seeds, dtype=torch.bool, device=device)
    for step in range(steps):
        for i, w in enumerate(worlds):
            right = w.right_word()[0]
            if i:  # a new word about each 8 steps: the useful word or any word
                fresh = torch.rand(seeds * per, device=device, generator=gen) < 0.125
                any_word = torch.randint(0, NONE, fresh.shape, device=device, generator=gen)
                useful = torch.rand(fresh.shape, device=device, generator=gen) < 0.5
                said[i] = torch.where(fresh, torch.where(useful, right, any_word), said[i])
            else:
                said[i] = right
            see, want = w.see(), w.word_action(said[i])
            at = slice((step % size) * per, (step % size + 1) * per)
            for kept, new in zip(store[i], (see, said[i], want)):
                kept[:, at] = new.view(seeds, per, *new.shape[1:])
            heard = said[i] if i else torch.full_like(right, NONE)
            with torch.no_grad():
                own = robot(see.view(seeds, per, -1), heard.view(seeds, per)).reshape(-1, 3)
            use_own = torch.rand(seeds * per, 1, device=device, generator=gen) < min(1.0, step / (steps / 2))
            act = torch.where(use_own, own, want) + 0.2 * torch.randn(want.shape, device=device, generator=gen)
            w.step(act.clamp(-1, 1)[:, None])
        pick = torch.randint(0, min(step + 1, size) * per, (seeds, 3 * BATCH), device=device, generator=gen)
        parts = [[kept[rows, pick[:, i * BATCH:(i + 1) * BATCH]] for kept in store[i]] for i in range(3)]
        see, word, want = (torch.cat([p[c] for p in parts], 1) for c in range(3))
        robot.body.train(lambda p: ((robot.obey(see, word, p) - want) ** 2).mean((1, 2)), on)
        base_see, base_word = facts(parts[0][0]), parts[0][1]
        robot.habit.train(lambda p: -torch.log_softmax(robot.habit(base_see, p), -1).gather(2, base_word[:, :, None]).mean((1, 2)), on)
    return robot


def differs(own: Tensor, right: Tensor) -> Tensor:
    """True where the action of the robot is visibly wrong: another direction, or another grip."""
    a, b = own[:, :2], right[:, :2]
    na, nb = torch.linalg.vector_norm(a, dim=1), torch.linalg.vector_norm(b, dim=1)
    turn = (nb > 0.2) & ((a * b).sum(1) < 0.5 * na * nb + 1e-6)
    return turn | ((own[:, 2] > 0) != (right[:, 2] > 0))


@torch.no_grad()
def silent_success(nets: Robot, task: Task, device: str, seed: int, words: bool = False) -> tuple[Tensor, Tensor]:
    """Success [R] and the share of the deliveries done [R], on scenes of its own. With `words` a person says the right word at each step."""
    R = nets.habit.p[0].shape[0]
    w = World(R * EVAL_SCENES, task, device, seed)
    w.reset()
    live, share = torch.ones(R * EVAL_SCENES, dtype=torch.bool, device=device), torch.zeros(R * EVAL_SCENES, device=device)
    solved = ~live
    for _ in range(task.horizon):
        share = torch.where(live, w.share(), share)
        word = w.right_word()[0] if words else torch.full((R * EVAL_SCENES,), NONE, device=device)
        act = nets(w.see().view(R, EVAL_SCENES, -1), word.view(R, -1)).reshape(-1, 1, 3)
        _, _, term, trunc, info = w.step(act)
        solved |= live & info["success"]
        live &= ~(term | trunc)
        if not bool(live.any()):
            break
    return solved.view(R, -1).float().mean(1), torch.where(solved, 1.0, share).view(R, -1).mean(1)


class Lessons:
    """The labels of each run, and the training steps that each run still owes."""

    def __init__(self, runs: int, device: str, size: int = 8192) -> None:
        self.see, self.want = torch.zeros(runs, size, OBS, device=device), torch.zeros(runs, size, 3, device=device)
        self.count, self.owed, self.later = (torch.zeros(runs, dtype=torch.long, device=device) for _ in range(3))
        self.size, self.rows = size, torch.arange(runs, device=device)

    def add(self, rows: Tensor, see: Tensor, want: Tensor, now: Tensor) -> None:
        """One label for each of `rows` (no row two times). `now` [R]: the run trains at once and not after the attempt."""
        at = self.count[rows] % self.size
        self.see[rows, at], self.want[rows, at] = see, want
        self.count[rows] += 1
        self.owed[rows] += STEPS_PER_LABEL * now[rows].long()
        self.later[rows] += STEPS_PER_LABEL * (~now[rows]).long()

    def train(self, robot: Robot, gen: torch.Generator) -> None:
        on = self.owed > 0
        pick = (torch.rand(len(self.rows), BATCH, device=self.see.device, generator=gen) * self.count.clamp(1, self.size)[:, None]).long()
        robot.train(self.see[self.rows[:, None], pick], self.want[self.rows[:, None], pick], on)
        self.owed -= on.long()


def teach(task: Task, base: Robot, seeds: int, budget: float, device: str, seed: int, arms=ARMS) -> list[dict]:
    """Run each arm with each seed until its robot has acted for `budget` seconds. Return the curves."""
    R = len(arms) * seeds
    seeds_of = torch.arange(seeds, device=device).repeat(len(arms))
    per_run = lambda f: torch.tensor([f(a) for a in arms for _ in range(seeds)], device=device)  # noqa: E731
    delay, wrong, noise = per_run(lambda a: a.delay), per_run(lambda a: a.wrong), per_run(lambda a: a.noise)
    show, after = per_run(lambda a: a.kind == "show"), per_run(lambda a: a.kind == "after")
    now = per_run(lambda a: a.kind in ("live", "show"))
    nets, gen = base.pick(seeds_of), torch.Generator(device=device).manual_seed(seed)
    world, lessons = World(R, task, device, seed + 1), Lessons(R, device)
    world.reset()
    rows = torch.arange(R, device=device)
    zero = lambda: torch.zeros(R, device=device)  # noqa: E731
    watch, control, speech, helped, attempts = zero(), zero(), zero(), zero(), zero()
    bad, since, tick = zero().long(), zero().long(), zero().long()  # wrong steps in a row, steps since the last word, step of the attempt
    still, most, rescue = zero().long(), zero(), zero().bool()  # steps since the last delivery, deliveries so far, help until the next delivery
    helps, part0, said = zero().bool(), zero().long(), torch.full((R,), NONE, device=device)
    past = torch.full((R, 5), NONE, device=device)  # the right word of the last steps
    log_see, log_word = torch.zeros(R, task.horizon, OBS, device=device), torch.full((R, task.horizon), NONE, device=device)
    curve, steps = [], 0

    def record() -> None:
        good, share = silent_success(nets, task, device, seed + 2)
        curve.append([t.tolist() for t in (watch, control, speech, helped, attempts, good, share)])

    record()
    while bool((watch < budget).any()):
        active = (watch < budget) & (lessons.owed == 0)  # a run that still trains after an attempt waits, and so does its clock
        kept = world.snapshot()
        see, (right, part) = world.see(), world.right_word()
        past = torch.where(active[:, None], torch.cat((right[:, None], past[:, :-1]), 1), past)
        past = torch.where(((tick == 0) & active)[:, None], right[:, None], past)
        exact = world.word_action(right)
        with torch.no_grad():
            own = nets(see[:, None], torch.full((R, 1), NONE, device=device))[:, 0]
        fault = differs(own, exact)
        ahead = active & (world.share() > most + 1e-4)
        most = torch.where(ahead, world.share(), most)
        still = torch.where(ahead, 0, still + active.long())
        rescue = rescue & ~ahead
        helps = helps & ~(active & (part != part0) & ~rescue)  # the crate is taken or delivered: the person stops
        said = torch.where(helps, said, NONE)
        bad = torch.where(active, torch.where(helps, 0, (bad + 1) * fault), bad)
        idle_robot = still >= PATIENCE  # no delivery for 20 s: the person steps in also when no single step looks wrong
        start = active & ~after & ~helps & ((bad >= 2 + delay) | idle_robot)
        rescue = rescue | (start & idle_robot)
        helps, part0 = helps | start, torch.where(start, part, part0)
        heard = past[rows, delay]
        speak = active & helps & ~show & (heard != said) & ((since >= 2) | (said == NONE))
        slip = torch.rand(R, device=device, generator=gen) < wrong
        random_word = torch.randint(0, NONE, (R,), device=device, generator=gen)
        said = torch.where(speak, torch.where(slip, random_word, heard), said)
        since = torch.where(speak, 0, since + active.long())
        with torch.no_grad():
            obeyed = nets(see[:, None], said[:, None])[:, 0]
        shown = (exact + noise[:, None] * torch.randn(exact.shape, device=device, generator=gen)).clamp(-1, 1)
        act = torch.where((helps & show)[:, None], shown, torch.where((helps & ~show)[:, None], obeyed, own))
        # The silence of the person is an approval: a step with no visible fault keeps the action of the robot as its label.
        taught = (active & (helps | ~(fault | idle_robot))).nonzero()[:, 0]
        lessons.add(taught, see[taught], act[taught], now)
        log_see[rows, tick] = see
        log_word[rows, tick] = torch.where(fault | idle_robot, right, NONE)
        _, _, term, trunc, _ = world.step(act[:, None])
        give_up = active & after & ((bad >= GIVE_UP) | (still >= PATIENCE + GIVE_UP)) & ~(term | trunc)
        world._reset_masked(give_up)
        idle = (~active).nonzero()[:, 0]
        world.restore(kept, idle)
        done = active & (term | trunc | give_up)
        watch += DT * active
        helped += DT * (active & helps)
        control += DT * (active & helps & show)
        for r in (done & after).nonzero()[:, 0].tolist():  # the person speaks after the attempt
            spoken, last, told, mine = 0, NONE, [], nets.pick(rows[r:r + 1])
            for t, word in enumerate(log_word[r, :int(tick[r]) + 1].tolist()):
                if word != NONE and word != last:
                    spoken += 1
                    slip_r = float(torch.rand((), device=device, generator=gen)) < float(wrong[r])
                    use = int(torch.randint(0, NONE, (), device=device, generator=gen)) if slip_r else word
                if spoken > MAX_SENTENCES:
                    break
                last = word
                if word != NONE:
                    told.append((t, use))
            if told:
                at, use_at = (torch.tensor(x, device=device) for x in zip(*told))
                with torch.no_grad():
                    want = mine(log_see[r, at][None], use_at[None])[0]
                for i in range(len(told)):
                    lessons.add(rows[r:r + 1], log_see[r, at[i]][None], want[i:i + 1], now)
            speech[r] += SENTENCE_S * min(spoken, MAX_SENTENCES)
        lessons.owed = torch.where(done, lessons.owed + lessons.later, lessons.owed)
        lessons.later = torch.where(done, 0, lessons.later)
        attempts += done
        tick = torch.where(done, 0, tick + active.long())
        still, most, rescue = torch.where(done, 0, still), torch.where(done, 0.0, most), rescue & ~done
        helps, bad, said = helps & ~done, torch.where(done, 0, bad), torch.where(done, NONE, said)
        for _ in range(PAY):
            if not bool((lessons.owed > 0).any()):
                break
            lessons.train(nets, gen)
        steps += 1
        if steps % EVAL_EVERY == 0:
            record()
    record()
    names = [(a.name, s) for a in arms for s in range(seeds)]
    keys = ("watch", "control", "speech", "helped", "attempts", "success", "share")
    return [{"arm": name, "seed": s, **{k: [c[i][r] for c in curve] for i, k in enumerate(keys)}} for r, (name, s) in enumerate(names)]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Talking against showing in the 2D world.")
    p.add_argument("--task", choices=list(TASKS), required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--budget", type=float, default=900.0, help="seconds of robot time for each run")
    p.add_argument("--pretrain-steps", type=int, default=24000)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    t0, task = time.time(), TASKS[a.task]
    base = pretrain(a.seeds, a.device, 1000 * a.seed + 11, a.pretrain_steps)
    check = {"base": silent_success(base, BASE, a.device, 5)[0].tolist(), "silent": silent_success(base, task, a.device, 6)[0].tolist(),
             "with_words": silent_success(base, task, a.device, 6, words=True)[0].tolist()}
    print(json.dumps({k: round(sum(v) / len(v), 3) for k, v in check.items()}), f"pretraining {time.time() - t0:.0f} s", flush=True)
    runs = teach(task, base, a.seeds, a.budget, a.device, 1000 * a.seed + 21)
    with open(a.out, "w") as f:
        json.dump({"task": a.task, "args": vars(a), "check": check, "minutes": (time.time() - t0) / 60, "runs": runs}, f)
    print(f"done in {(time.time() - t0) / 60:.1f} min, {a.out}", flush=True)


if __name__ == "__main__":
    main()
