"""Retries of failed scenes during the training (jev/design/FASTER_TRAINING.md).

A failed episode gets its labels. The mode decides what follows:

  retry   the next episode of that row is the same scene again, with nothing on
  label   the same, with the penalties of the labels on in the retry
  always  no retry: the penalties are on in each scene, and the labels are only counted
  learn   no retry and no penalty: the steps of the failed episode from its label `stuck` on get the value 0
  learnall  the same, from the first of all its labels on
  end     no label: the last step of each failed episode gets the value 0 (the control of the two above)

scripts/train.py uses this file with --practice. Without --practice the training does not read it.

  RetryWorld    the world: it keeps the frames and the start of each episode, and gives a failed
                scene back to its row
  OnlineMotion  the motion model of the penalty (jev/workshop/motion.py), trained along with the robot
  Practice      the two together with the planner hook, and the counts for the log
"""
from __future__ import annotations

import time

import numpy as np
import torch
from torch import Tensor

import jev.workshop.hook as planner_hook
from jev.workshop.deliver_labels import TESTS, label_scene
from jev.workshop.motion import HIDDEN, IN_DIM, LAYERS, MotionModel, action_input
from qwm.belief import BeliefConfig, beliefs
from qwm.buffer import GUARD, Buffer
from qwm.nets import mlp
from qwm.workshop import WorkshopEnv

MODES = ("retry", "label", "always", "learn", "learnall", "end")
RETRY_MODES, PENALTY_MODES = ("retry", "label"), ("label", "always")
MARK_LABELS = {"learn": ("stuck",), "learnall": tuple(TESTS), "end": ()}  # the labels that each marking mode reads
FRAMES = ("robot", "crates", "held")  # what the written tests read of each frame
LOOKAHEAD, EXTRA = 2, 8  # the values of the pilot (jev/design/STUCK_PILOT.md section 5)
MAX_ERROR = (0.05, 0.08)  # m, after 1 and 2 steps: the refusal limits of the hook (PLANNER_HOOK.md section 12)
MOTION_WINDOW = 1024  # the newest rows of the buffer that train the motion model
MOTION_BATCH, MOTION_RATE = 2048, 1e-3
ERROR_MEMORY = 0.98  # the share of the old value in the running error: about the last 50 steps
SEED_OFFSET = 77_000_000  # the motion model has its own random stream, so it changes no draw of the robot


class RetryWorld(WorkshopEnv):
    """A workshop world in which a failed scene comes back to its row, at most `retries` times.

    The world draws a new scene for each ended row as before. A row with a retry then gets the start of
    its failed scene back, and the new scene is lost. `active` holds one mask [E] for each penalty.
    `failures` holds (row, length, labels) of the episodes that failed in the last step.
    """

    def begin(self, retries: int, penalties: tuple[str, ...]) -> None:
        """Switch the retries on. Call it one time, before the first reset of the runner."""
        if self.task.name != "deliver":
            raise ValueError(f"The task {self.task.name!r} has no written tests of labels. The training did not start. "
                             "Use the task deliver, or write the tests of this task first.")
        self.retries = retries
        dev, E = self.device, self.num_envs
        self.frames = {name: torch.zeros(self.cfg.horizon + 1, *getattr(self, name).shape, dtype=getattr(self, name).dtype,
                                         device=dev) for name in FRAMES}
        self.attempt = torch.zeros(E, dtype=torch.long, device=dev)  # 0 is the first attempt of a scene
        self.active = {name: torch.zeros(E, dtype=torch.bool, device=dev) for name in penalties}
        self.label_seconds = 0.0
        self.failures: list[tuple[int, int, dict[str, int]]] = []
        self.clear_counts()

    def clear_counts(self) -> None:
        self.ended = [0] * (self.retries + 1)   # episodes that ended, by the number of the attempt
        self.solved = [0] * (self.retries + 1)
        self.label_counts = dict.fromkeys([*TESTS, "none"], 0)

    def reset(self) -> dict[str, Tensor]:
        obs = super().reset()
        self.start = self.snapshot()
        self.attempt.zero_()
        for mask in self.active.values():
            mask.zero_()
        return obs

    def _keep(self, rows: Tensor) -> None:
        for name, kept in self.frames.items():
            kept[self.step_count[rows], rows] = getattr(self, name)[rows]

    def _reset_masked(self, mask: Tensor) -> None:
        if hasattr(self, "start"):
            self._keep(mask.nonzero()[:, 0])  # the last state of the episode: the reset writes over it
        super()._reset_masked(mask)

    def step(self, actions: Tensor):
        self._keep(self._rows)
        length = self.step_count + 1
        obs, reward, terminated, truncated, info = super().step(actions)
        done = terminated | truncated
        self.failures = []
        if not bool(done.any()):
            return obs, reward, terminated, truncated, info
        failed = done & ~info["success"]
        for row_attempt, row_solved in zip(self.attempt[done].tolist(), info["success"][done].tolist()):
            self.ended[row_attempt] += 1
            self.solved[row_attempt] += int(row_solved)
        rows = failed.nonzero()[:, 0]
        labels = self.labels(rows, length[rows])
        self.failures = list(zip(rows.tolist(), length[rows].tolist(), labels))
        again = failed & (self.attempt < self.retries)
        self.attempt = torch.where(again, self.attempt + 1, torch.where(done, 0, self.attempt))
        for name, mask in self.active.items():
            mask &= ~done | again
            for row, found in zip(rows.tolist(), labels):
                if name in found and bool(again[row]):
                    mask[row] = True
        fresh = (done & ~again).nonzero()[:, 0]
        for name in self._SAVED:
            self.start[name][fresh] = getattr(self, name)[fresh]
        if bool(again.any()):
            self.restore(self.start, again.nonzero()[:, 0])
            obs = self._observe()
        return obs, reward, terminated, truncated, info

    def labels(self, rows: Tensor, length: Tensor) -> list[dict[str, int]]:
        """Return the labels of the failed episodes of `rows`, from the exact written tests."""
        if not rows.numel():
            return []
        t0 = time.time()
        host = lambda t: t.cpu().numpy()  # noqa: E731
        cfg = self.cfg
        record = {name: host(kept[:, rows].transpose(0, 1)) for name, kept in self.frames.items()}
        record |= {"length": host(length), "bays": host(self.start["bays"][rows]), "pillars": host(self.start["pillars"][rows]),
                   "walls": host(self.walls), "success": np.zeros(rows.numel(), dtype=bool), "arena_half": cfg.arena_half,
                   "crate_radius": cfg.crate_radius, "bay_tol": cfg.bay_tol, "pillar_radius": cfg.pillar_radius,
                   "body_radius": self.body.radius}
        found = [label_scene(record, i) for i in range(rows.numel())]
        for labels in found:
            for name in labels or ("none",):
                self.label_counts[name] += 1
        self.label_seconds += time.time() - t0
        return found


class OnlineMotion:
    """The motion model of a robot that still trains. It reads the belief and changes no weight of the robot.

    `error` is a running value of the median place error in m, after 1 and 2 steps. Each value is measured on the
    newest rows of the buffer before the model trains on them."""

    def __init__(self, nets, buf: Buffer, belief_cfg: BeliefConfig, arena_half: float, seed: int, device) -> None:
        self.nets, self.buf, self.cfg, self.scale, self.device = nets, buf, belief_cfg, arena_half, device
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(seed + SEED_OFFSET)
        state = torch.random.get_rng_state()  # the weights come from the CPU stream, which goes back after
        torch.random.default_generator.manual_seed(seed + SEED_OFFSET)
        self.net = mlp(IN_DIM, 4, HIDDEN, LAYERS).to(device)
        torch.random.set_rng_state(state)
        self.model = MotionModel(self.net)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=MOTION_RATE)
        self.error: list[float] | None = None

    @property
    def ready(self) -> bool:
        return self.error is not None and all(e <= limit for e, limit in zip(self.error, MAX_ERROR))

    def data(self, env: Tensor, row: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return the input [2, n, 75], the change of the pose [2, n, 4] for 1 and 2 steps, and the rows that count.

        A row counts when its episode goes on for 2 more steps. A retry starts a new episode in its row."""
        buf = self.buf
        slots = [buf._slot(row + k) for k in range(3)]
        whole = (buf.ep_start[env, slots[2]] == buf.ep_start[env, slots[0]])
        with torch.no_grad():
            b = beliefs(self.nets, buf, env, row, False, self.cfg.mask_messages, self.cfg.roll_messages)["b"][:, 0]
        pose = [buf.local[env, slot, 0, :4] for slot in slots]
        a0, a1 = (buf.action[env, slot, 0] for slot in slots[:2])
        inputs = torch.stack([action_input(b, pose[0], a0, a1, k) for k in (1, 2)])
        return inputs, torch.stack([pose[k] - pose[0] for k in (1, 2)]), whole

    def update(self) -> None:
        """Measure the model on the newest rows, then train it for one step."""
        newest = self.buf.t - 3  # the last row with 2 rows after it
        oldest = max(GUARD, self.buf.t - min(MOTION_WINDOW, self.buf.C - GUARD))
        if newest <= oldest:
            return
        every = torch.arange(self.buf.E, device=self.device)
        inputs, moves, whole = self.data(every, torch.full_like(every, newest))
        if bool(whole.any()):
            with torch.no_grad():
                gap = torch.linalg.vector_norm((self.net(inputs) - moves)[..., :2], dim=-1)[:, whole] * self.scale
            now = gap.median(dim=1).values.tolist()
            self.error = now if self.error is None else [ERROR_MEMORY * old + (1 - ERROR_MEMORY) * new
                                                         for old, new in zip(self.error, now)]
        env = torch.randint(0, self.buf.E, (MOTION_BATCH,), device=self.device, generator=self.gen)
        row = torch.randint(oldest, newest, (MOTION_BATCH,), device=self.device, generator=self.gen)
        inputs, moves, whole = self.data(env, row)
        loss = (((self.net(inputs) - moves) ** 2).mean(-1) * whole).sum() / whole.sum().clamp(min=1) / 2
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()


class Practice:
    """The retries of one training. `hook` goes to the runner, and `after_step` runs after each step."""

    def __init__(self, mode: str, retries: int, env: RetryWorld) -> None:
        if mode not in MODES:
            raise ValueError(f"The practice mode is {mode!r}. The training did not start. Use one of {MODES}.")
        if mode in RETRY_MODES and retries < 1:
            raise ValueError(f"The count of retries is {retries}. The training did not start. Give 1 or more.")
        from jev.workshop.deliver_penalties import PENALTIES

        self.mode, self.env, self.penalties = mode, env, PENALTIES
        env.begin(retries if mode in RETRY_MODES else 0, tuple(PENALTIES))
        self.hook = self.motion = None
        self.marked = 0
        self.on = env.active  # the penalties that are on while the motion model is ready
        if mode == "always":
            self.on = {name: torch.ones_like(mask) for name, mask in env.active.items()}
        self.motion_seconds = 0.0
        self.ready_steps = self.steps = 0
        self.before = {"active_steps": 0, "changed_steps": 0}

    def attach(self, nets, buf: Buffer, belief_cfg: BeliefConfig, seed: int) -> None:
        """Build the motion model and the hook of a mode with penalties. The other modes have none."""
        self.buf = buf
        if self.mode not in PENALTY_MODES:
            return
        self.motion = OnlineMotion(nets, buf, belief_cfg, float(self.env.cfg.arena_half), seed, self.env.device)
        self.hook = planner_hook.PlannerHook(self.env, planner_hook.MotionSource(self.motion.model), self.penalties, {},
                                             LOOKAHEAD, "rank", 0.0, EXTRA, seed)

    def mark_failures(self) -> None:
        """Give the value 0 to the steps of each failed episode from its first label on, or to its last step (`end`).

        The episode earned nothing from that step on, so 0 is its true return. The learner reads `terminated` as
        "no value follows". The rows stay in the buffer, and nothing else of them changes."""
        buf = self.buf
        for row, length, labels in self.env.failures:
            steps = [step for name, step in labels.items() if name in MARK_LABELS[self.mode]]
            if self.mode == "end":
                steps = [length - 1]
            if steps:
                first = buf.t - length + min(steps)  # buf.t - length is the row of the first step of the episode
                buf.terminated[row, buf._slot(torch.arange(first, buf.t, device=buf.device))] = True
                self.marked += buf.t - first

    def after_step(self) -> None:
        self.steps += 1
        if self.mode in MARK_LABELS:
            self.mark_failures()
        if self.motion is None:
            return
        t0 = time.time()
        self.motion.update()
        self.ready_steps += int(self.motion.ready)
        self.hook.active = self.on if self.motion.ready else {}
        self.motion_seconds += time.time() - t0

    def report(self) -> dict:
        """Return the counts since the last report, for one row of the log."""
        env = self.env
        row = {"attempts_ended": env.ended, "attempts_solved": env.solved, "labels": env.label_counts,
               "label_seconds": round(env.label_seconds, 2)}
        if self.mode in MARK_LABELS:
            row["marked_steps"] = self.marked
            self.marked = 0
        if self.hook is not None:
            now = {name: int(self.hook.counters[name].sum()) for name in self.before}
            row |= {f"penalty_{name}": now[name] - self.before[name] for name in now}
            row |= {"motion_error_m": self.motion.error, "motion_ready_share": self.ready_steps / max(self.steps, 1),
                    "motion_seconds": round(self.motion_seconds, 2)}
            self.before = now
        env.clear_counts()
        self.steps = self.ready_steps = 0
        return {"practice": row}
