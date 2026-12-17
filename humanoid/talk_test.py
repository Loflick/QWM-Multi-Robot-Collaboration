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

WORDS = ("crate1", "crate2", "crate3", "spot1", "spot2", "spot3", "door", "left", "right", "up", "down", "drop")
SPOT, DOOR, NUDGE, DROP, NONE = 3, 6, 7, 11, 12
SHIFT = (-0.7, 0.0)  # shift: the true place minus the marked spot, in m
OBS = 47
DT, HORIZON = 0.25, 300
SENTENCE_S, MAX_SENTENCES, GIVE_UP = 1.5, 5, 40
HIDDEN, RATE, BATCH, REPLAY = 128, 1e-3, 128, 64
EVAL_SCENES, EVAL_EVERY, PAY = 100, 200, 16


@dataclasses.dataclass(frozen=True)
class Task:
    owner: tuple | None = (0, 1, 2)  # the marked spot j is the true place of crate owner[j]. None: each world row has its own order
    door: bool = False
    shift: bool = False
    crates: int = 3  # crates that the robot must bring. The others start in their true place


SWAP = (1, 2, 0)
BASE = Task()
# The robot practises its words here and never acts here without a word.
PRACTICE = (Task(owner=None), Task(owner=None, door=True))
TASKS = {"swap": Task(SWAP), "door": Task(door=True), "shift": Task(shift=True),
         "routine1": Task(SWAP, True, True, 1), "routine2": Task(SWAP, True, True, 2), "routine3": Task(SWAP, True, True, 3)}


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


class World(WorkshopEnv):
    """Deliver with the marked spots, the wall, and the count of crates of one task."""

    def __init__(self, envs: int, task: Task, device: str, seed: int) -> None:
        cfg = dataclasses.replace(WorkshopConfig(), layout="door" if task.door else "open", horizon=HORIZON)
        self.change = task
        orders = torch.tensor(list(itertools.permutations(range(3))) if task.owner is None else [task.owner], device=device)
        self.owner = orders[torch.arange(envs, device=device) % len(orders)]
        super().__init__(envs, "omni", device, cfg, seed=seed)

    def _reset_masked(self, mask: Tensor) -> None:
        super()._reset_masked(mask)
        n = self.change.crates
        self.crates[mask, n:] = self.bays[mask, n:]

    def spots(self) -> Tensor:
        marks = self.bays.gather(1, self.owner[:, :, None].expand(-1, -1, 2))
        return marks - torch.tensor(SHIFT, device=self.device) if self.change.shift else marks

    def see(self) -> Tensor:
        """What the robot sees: its place, the crate that it holds, and where the crates and the marked spots are.

        Each gap comes two times: in the scale of the room, and in a scale that shows small distances. The gap of each
        crate to each spot is there too, with no hint which spot belongs to which crate."""
        xy, scale = self.robot[:, :2], self.cfg.arena_half
        held = torch.nn.functional.one_hot(self.held + 1, 4)[:, 1:].float()
        gaps = torch.cat((self.crates, self.spots()), dim=1) - xy[:, None]
        pairs = self.crates[:, :, None] - self.spots()[:, None]
        return torch.cat((xy / scale, held, (gaps / scale).flatten(1), torch.tanh(2 * gaps).flatten(1), torch.tanh(2 * pairs).flatten(1)), dim=1)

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
        j = (word - SPOT).clamp(0, 2)
        to_spot = (word >= SPOT) & (word < DOOR)
        move = torch.where(to_spot[:, None], reach(self.spots()[rows, j] - torch.where(holding[:, None], carried, xy)), move)
        move = torch.where((word == DOOR)[:, None], reach(-xy), move)
        side = torch.tensor([[-1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], device=self.device)
        move = torch.where(((word >= NUDGE) & (word < DROP))[:, None], 0.3 * side[(word - NUDGE).clamp(0, 3)], move)
        grip = torch.where(word == DROP, -1.0, grip)
        return torch.cat((move, grip[:, None]), dim=1)

    def right_word(self) -> tuple[Tensor, Tensor]:
        """The word that a person who knows the changed task says now, and the part of the task (next crate, held)."""
        rows, xy = self._rows, self.robot[:, :2]
        gap = torch.linalg.vector_norm(self.crates - self.bays, dim=2)
        first = torch.where(gap < self.cfg.bay_tol, 9.0, torch.arange(3.0, device=self.device)).argmin(1)
        holding = self.held >= 0
        k = torch.where(holding, self.held, first)
        crate, bay = self.crates[rows, k], self.bays[rows, k]
        spot = (self.owner == k[:, None]).int().argmax(1)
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
        return word, 2 * k + holding


class Nets:
    """R small networks side by side. Input: what the robot sees and one word. Output: the action."""

    def __init__(self, runs: int, seed: int, device: str) -> None:
        gen = torch.Generator(device=device).manual_seed(seed)
        sizes = (OBS + NONE + 1, HIDDEN, HIDDEN, 3)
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

    def __call__(self, see: Tensor, word: Tensor, params=None) -> Tensor:
        """see [R, B, OBS] and word [R, B] to the action [R, B, 3]."""
        p = self.p if params is None else params
        x = torch.cat((see, torch.nn.functional.one_hot(word, NONE + 1).float()), dim=-1)
        x = torch.relu(torch.baddbmm(p[1], x, p[0]))
        x = torch.relu(torch.baddbmm(p[3], x, p[2]))
        return torch.tanh(torch.baddbmm(p[5], x, p[4]))

    def train(self, see: Tensor, word: Tensor, want: Tensor, on: Tensor) -> None:
        """One Adam step for the runs where `on` [R] is true."""
        params = [p.requires_grad_() for p in self.p]
        loss = ((self(see, word, params) - want) ** 2).mean((1, 2)).sum()
        grads = torch.autograd.grad(loss, params)
        on = on.view(-1, 1, 1)
        with torch.no_grad():
            self.n += on
            for i, g in enumerate(grads):
                self.m[i] = torch.where(on, 0.9 * self.m[i] + 0.1 * g, self.m[i])
                self.v[i] = torch.where(on, 0.999 * self.v[i] + 0.001 * g * g, self.v[i])
                move = (self.m[i] / (1 - 0.9 ** self.n.clamp(min=1))) / ((self.v[i] / (1 - 0.999 ** self.n.clamp(min=1))).sqrt() + 1e-8)
                self.p[i] = torch.where(on, self.p[i] - RATE * move, self.p[i]).detach()


def pretrain(seeds: int, device: str, seed: int, steps: int = 24000, per: int = 64) -> tuple[Nets, tuple[Tensor, Tensor, Tensor]]:
    """Teach each seed the base task with no word, and the words. Return the networks and the word data for the replay."""
    nets = Nets(seeds, seed, device)
    gen = torch.Generator(device=device).manual_seed(seed + 1)
    worlds = [World(seeds * per, task, device, seed + 2 + i) for i, task in enumerate((BASE, *PRACTICE))]
    for w in worlds:
        w.reset()
    said = [torch.full((seeds * per,), NONE, device=device) for _ in worlds]
    size = 512
    store = [[torch.zeros(seeds, size * per, OBS, device=device), torch.full((seeds, size * per), NONE, device=device),
              torch.zeros(seeds, size * per, 3, device=device)] for _ in worlds]
    rows = torch.arange(seeds, device=device)[:, None]
    for step in range(steps):
        for i, w in enumerate(worlds):
            right = w.right_word()[0]
            if i:  # a new word about each 8 steps: the useful word or any word
                fresh = torch.rand(seeds * per, device=device, generator=gen) < 0.125
                any_word = torch.randint(0, NONE, fresh.shape, device=device, generator=gen)
                useful = torch.rand(fresh.shape, device=device, generator=gen) < 0.5
                said[i] = torch.where(fresh | (said[i] == NONE), torch.where(useful, right, any_word), said[i])
            see, want = w.see(), w.word_action(said[i] if i else right)
            at = slice((step % size) * per, (step % size + 1) * per)
            for kept, new in zip(store[i], (see, said[i], want)):
                kept[:, at] = new.view(seeds, per, *new.shape[1:])
            with torch.no_grad():
                own = nets(see.view(seeds, per, -1), said[i].view(seeds, per)).reshape(-1, 3)
            use_own = torch.rand(seeds * per, 1, device=device, generator=gen) < min(1.0, step / (steps / 2))
            act = torch.where(use_own, own, want) + 0.2 * torch.randn(want.shape, device=device, generator=gen)
            w.step(act.clamp(-1, 1)[:, None])
        pick = torch.randint(0, min(step + 1, size) * per, (seeds, 3 * BATCH), device=device, generator=gen)
        parts = [[kept[rows, pick[:, i * BATCH:(i + 1) * BATCH]] for kept in store[i]] for i in range(3)]
        nets.train(*(torch.cat([p[c] for p in parts], 1) for c in range(3)), torch.ones(seeds, dtype=torch.bool, device=device))
    words = tuple(torch.cat((store[1][c], store[2][c]), 1) for c in range(3))
    return nets, words


def differs(own: Tensor, right: Tensor) -> Tensor:
    """True where the action of the robot is visibly wrong: another direction, or another grip."""
    a, b = own[:, :2], right[:, :2]
    na, nb = torch.linalg.vector_norm(a, dim=1), torch.linalg.vector_norm(b, dim=1)
    turn = (nb > 0.2) & ((a * b).sum(1) < 0.5 * na * nb + 1e-6)
    return turn | ((own[:, 2] > 0) != (right[:, 2] > 0))


@torch.no_grad()
def silent_success(nets: Nets, task: Task, device: str, seed: int, words: bool = False) -> Tensor:
    """Success [R] of each run on its own scenes. With `words` a person says the right word at each step."""
    R = nets.p[0].shape[0]
    w = World(R * EVAL_SCENES, task, device, seed)
    w.reset()
    solved, live = torch.zeros(R * EVAL_SCENES, dtype=torch.bool, device=device), torch.ones(R * EVAL_SCENES, dtype=torch.bool, device=device)
    for _ in range(HORIZON):
        word = w.right_word()[0] if words else torch.full((R * EVAL_SCENES,), NONE, device=device)
        act = nets(w.see().view(R, EVAL_SCENES, -1), word.view(R, -1)).reshape(-1, 1, 3)
        _, _, term, trunc, info = w.step(act)
        solved |= live & info["success"]
        live &= ~(term | trunc)
    return solved.view(R, -1).float().mean(1)


class Lessons:
    """The labels of each run, and the training steps that each run still owes."""

    def __init__(self, runs: int, words: tuple, seeds_of: Tensor, device: str, size: int = 8192) -> None:
        self.see, self.want = torch.zeros(runs, size, OBS, device=device), torch.zeros(runs, size, 3, device=device)
        self.count, self.owed, self.later = (torch.zeros(runs, dtype=torch.long, device=device) for _ in range(3))
        self.words, self.seeds_of, self.size, self.rows = words, seeds_of, size, torch.arange(runs, device=device)

    def add(self, rows: Tensor, see: Tensor, want: Tensor, now: Tensor) -> None:
        """One label for each of `rows` (no row two times). `now` [R]: the run trains at once and not after the attempt."""
        at = self.count[rows] % self.size
        self.see[rows, at], self.want[rows, at] = see, want
        self.count[rows] += 1
        self.owed[rows] += now[rows].long()
        self.later[rows] += (~now[rows]).long()

    def train(self, nets: Nets, gen: torch.Generator) -> None:
        on, R, dev = self.owed > 0, len(self.rows), self.see.device
        pick = (torch.rand(R, BATCH, device=dev, generator=gen) * self.count.clamp(1, self.size)[:, None]).long()
        old = torch.randint(0, self.words[0].shape[1], (R, REPLAY), device=dev, generator=gen)
        r, s = self.rows[:, None], self.seeds_of[:, None]
        see = torch.cat((self.see[r, pick], self.words[0][s, old]), 1)
        word = torch.cat((torch.full_like(pick, NONE), self.words[1][s, old]), 1)
        nets.train(see, word, torch.cat((self.want[r, pick], self.words[2][s, old]), 1), on)
        self.owed -= on.long()


def teach(task: Task, base: Nets, words: tuple, seeds: int, budget: float, device: str, seed: int, arms=ARMS) -> list[dict]:
    """Run each arm with each seed until its robot has acted for `budget` seconds. Return the curves."""
    R = len(arms) * seeds
    seeds_of = torch.arange(seeds, device=device).repeat(len(arms))
    per_run = lambda f: torch.tensor([f(a) for a in arms for _ in range(seeds)], device=device)  # noqa: E731
    delay, wrong, noise = per_run(lambda a: a.delay), per_run(lambda a: a.wrong), per_run(lambda a: a.noise)
    show, after = per_run(lambda a: a.kind == "show"), per_run(lambda a: a.kind == "after")
    now = per_run(lambda a: a.kind in ("live", "show"))
    nets, gen = base.pick(seeds_of), torch.Generator(device=device).manual_seed(seed)
    world, lessons = World(R, task, device, seed + 1), Lessons(R, words, seeds_of, device)
    world.reset()
    rows = torch.arange(R, device=device)
    zero = lambda: torch.zeros(R, device=device)  # noqa: E731
    watch, control, speech, helped, attempts = zero(), zero(), zero(), zero(), zero()
    bad, since, tick = zero().long(), zero().long(), zero().long()  # wrong steps in a row, steps since the last word, step of the attempt
    helps, part0, said = zero().bool(), zero().long(), torch.full((R,), NONE, device=device)
    past = torch.full((R, 5), NONE, device=device)  # the right word of the last steps
    log_see, log_word = torch.zeros(R, HORIZON, OBS, device=device), torch.full((R, HORIZON), NONE, device=device)
    curve, steps = [], 0

    def record() -> None:
        good = silent_success(nets, task, device, seed + 2)
        curve.append([t.tolist() for t in (watch, control, speech, helped, attempts, good)])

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
        helps = helps & ~(active & (part != part0))  # the crate is taken or delivered: the person stops
        said = torch.where(helps, said, NONE)
        bad = torch.where(active, torch.where(helps, 0, (bad + 1) * fault), bad)
        start = active & ~after & ~helps & (bad >= 2 + delay)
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
        taught = (active & helps).nonzero()[:, 0]
        lessons.add(taught, see[taught], act[taught], now)
        log_see[rows, tick] = see
        log_word[rows, tick] = torch.where(fault, right, NONE)
        _, _, term, trunc, _ = world.step(act[:, None])
        give_up = active & after & (bad >= GIVE_UP) & ~(term | trunc)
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
    keys = ("watch", "control", "speech", "helped", "attempts", "success")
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
    base, words = pretrain(a.seeds, a.device, 1000 * a.seed + 11, a.pretrain_steps)
    check = {"base": silent_success(base, BASE, a.device, 5).tolist(), "silent": silent_success(base, task, a.device, 6).tolist(),
             "with_words": silent_success(base, task, a.device, 6, words=True).tolist()}
    print(json.dumps({k: round(sum(v) / len(v), 3) for k, v in check.items()}), f"pretraining {time.time() - t0:.0f} s", flush=True)
    runs = teach(task, base, words, a.seeds, a.budget, a.device, 1000 * a.seed + 21)
    with open(a.out, "w") as f:
        json.dump({"task": a.task, "args": vars(a), "check": check, "minutes": (time.time() - t0) / 60, "runs": runs}, f)
    print(f"done in {(time.time() - t0) / 60:.1f} min, {a.out}", flush=True)


if __name__ == "__main__":
    main()
