"""The planner hook: a penalty of a label reads the predicted poses of each candidate action.

jev/design/PLANNER_HOOK.md is the specification. The hook knows no task. A penalty decodes the
columns of its own task from the raw row `local` of the view. With no active penalty the hook
returns None, and each action rule runs the code of the baseline (section 7).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from typing import Callable, Protocol

import torch
from torch import Tensor

from jev.workshop.motion import MotionModel, Refusal
from qwm.search import SearchConfig, chunk_rows
from qwm.workshop import Body, WorkshopEnv

HOOK_SEED_OFFSET = 7_919  # the generator of the extra candidates: batch seed + this value
FORMS = ("fixed", "filter", "rank")
RULES = ("mean", "sample", "search")
COUNTERS = ("planner_calls", "candidates_scored", "motion_calls", "motion_rows", "penalty_calls",
            "sim_steps", "active_steps", "changed_steps", "all_rejected", "plain_searches")
VALUE_ARG = {"fixed": "--weight", "filter": "--reject", "rank": "--tol"}


@dataclass(frozen=True)
class SceneView:
    pose: Tensor        # [E, 3] x, y in m, heading in rad, from local[:, 0:4]
    held: Tensor        # [E] bool, from local[:, 4]
    local: Tensor       # [E, D] the raw row of the robot; a penalty decodes its own task
    arena_half: float   # m
    walls: Tensor       # [W, 4] boxes x0, y0, x1, y1 in m, constants of the layout
    gates: Tensor       # [G, 4] boxes in m, constants of the layout; empty when the world has none
    body: Body          # the body of the robot: a penalty needs its radius and how it holds a crate
    crate_radius: float   # m
    pillar_radius: float  # m

    def take(self, rows: Tensor) -> "SceneView":
        return replace(self, pose=self.pose[rows], held=self.held[rows], local=self.local[rows])


Poses = Tensor   # [E, n, k, 3] x, y in m, heading in rad, after step 1..k
Valid = Tensor   # [E, n, k] bool; false after the scene ended in the look-ahead
Penalty = Callable[[SceneView, Poses, Valid], Tensor]  # -> cost [E, n], finite, in task terms


def to_metres(pose4: Tensor, arena_half: float) -> Tensor:
    """(x / A, y / A, cos, sin) -> (x, y, heading) in m and rad."""
    return torch.stack((pose4[..., 0] * arena_half, pose4[..., 1] * arena_half,
                        torch.atan2(pose4[..., 3], pose4[..., 2])), dim=-1)


def scene_view(env, local: Tensor) -> SceneView:
    """The view of the present step from the row `local` [E, D] of the robot and the layout."""
    half = float(env.cfg.arena_half)
    gates = getattr(env, "gates", None)
    if gates is None:
        gates = torch.zeros(0, 4, device=local.device)
    return SceneView(to_metres(local[:, 0:4], half), local[:, 4] > 0.5, local, half, env.walls, gates,
                     env.body, float(env.cfg.crate_radius), float(env.cfg.pillar_radius))


def rel_metres(view: SceneView, col: int) -> Tensor:
    """[E, 2]: the vector local[:, col:col + 2] in m (a thing minus the robot, as FD3 stores it)."""
    return view.local[:, col:col + 2] * view.arena_half


def reroll_with(phase: float) -> Penalty:
    """Return a control that is the penalty of no label: a cost [E, n] in [0, 1) that has nothing to do with the task.

    With the weight form rank and a tolerance of 0 the rule takes the candidate with the least cost. So a scene
    runs again with other draws and no guidance (jev/design/STUCK_PILOT.md section 6). The cost is a fixed
    function of the predicted poses, and it reads no random generator. It changes with the last bit of a pose:
    a run again gives the same picks only on the same device with the same batch. Another phase gives other draws."""
    def cost(view: SceneView, poses: Poses, valid: Valid) -> Tensor:
        last = poses[:, :, -1]
        mixed = torch.sin(last[..., 0] * 12.9898 + last[..., 1] * 78.233 + last[..., 2] * 37.719 + phase) * 43758.5453
        return mixed - torch.floor(mixed)
    return cost


CONTROLS: dict[str, Penalty] = {"reroll": reroll_with(0.0), "reroll_2": reroll_with(1.0), "reroll_3": reroll_with(2.0)}


def penalties_of(task: str) -> dict[str, Penalty]:
    """The penalties of a task: one for each label that has one (jev/LABELS.md decision 10), and the controls."""
    penalties = dict(CONTROLS)
    if task == "deliver":
        from jev.workshop import deliver_penalties  # here: that module imports this one

        penalties.update(deliver_penalties.PENALTIES)
    return penalties


class PoseSource(Protocol):
    def poses(self, view: SceneView, b0: Tensor, actions: Tensor) -> tuple[Poses, Valid]: ...
    def counts(self, n: int, k: int) -> dict[str, int]: ...


class MotionSource:
    """Source B: the motion model of the robot, one batched call on [E * n * k, 75]."""

    def __init__(self, model: MotionModel) -> None:
        self.model = model

    def poses(self, view: SceneView, b0: Tensor, actions: Tensor) -> tuple[Poses, Valid]:
        E, n, k, _ = actions.shape
        wide = lambda t: t[:, None, None, :].expand(E, n, k, t.shape[-1])  # noqa: E731
        steps = torch.arange(1, k + 1, device=actions.device).view(1, 1, k, 1).expand(E, n, k, 1)
        second = actions[:, :, k - 1:k, :].expand(E, n, k, 3)  # a1 of step 2; step 1 sets it to zero
        pred = self.model.predict(wide(b0), wide(view.local[:, 0:4]), actions[:, :, :1, :].expand(E, n, k, 3), second, steps)
        return to_metres(pred, view.arena_half), torch.ones(E, n, k, dtype=torch.bool, device=actions.device)

    def counts(self, n: int, k: int) -> dict[str, int]:
        return {"motion_calls": 1, "motion_rows": n * k}


class SimSource:
    """Source C, the control: the true poses from steps of the world, restored at the end."""

    def __init__(self, env) -> None:
        # A subclass can change state in `_reset_masked` that the snapshot does not hold.
        if type(env) is not WorkshopEnv:
            raise Refusal(f"Source C got a world of the class {type(env).__name__}, not WorkshopEnv. The hook did "
                          f"not start. Give source C a plain WorkshopEnv, or use --source model.")
        self.env = env

    def poses(self, view: SceneView, b0: Tensor, actions: Tensor) -> tuple[Poses, Valid]:
        env = self.env
        E, n, k, _ = actions.shape
        if E != env.num_envs:
            raise Refusal(f"Source C got {E} rows, the world has {env.num_envs} scenes. The run stopped. "
                          f"Source C needs all scenes in one chunk of the search: use fewer scenes.")
        before, fallback = env.snapshot(), env.fallback_layouts
        poses, valid = [], []
        for j in range(n):
            env.restore(before)
            alive = torch.ones(E, dtype=torch.bool, device=actions.device)
            last = view.pose
            for s in range(k):
                # The base class step: a record wrapper does not log these steps.
                _, _, term, trunc, info = WorkshopEnv.step(env, actions[:, j, s][:, None, :])
                now = to_metres(info["final_local"][:, 0, :4], view.arena_half)
                last = torch.where(alive[:, None], now, last)
                poses.append(last)
                valid.append(alive)
                alive = alive & ~(term | trunc)
        env.restore(before)
        env.fallback_layouts = fallback
        return torch.stack(poses, 1).view(E, n, k, 3), torch.stack(valid, 1).view(E, n, k)

    def counts(self, n: int, k: int) -> dict[str, int]:
        return {"sim_steps": n * k}


class PlannerHook:
    """The hook of one batch. It holds the source, the penalties, the masks, the weight, and the counters.

    form is fixed (value w: score -= w * cost), filter (value reject), or rank (value tol).
    extra is the count of extra candidates of the rules sample and mean; seed is the batch seed.
    """

    def __init__(self, env, source: PoseSource, penalties: dict[str, Penalty], active: dict[str, Tensor],
                 lookahead: int, form: str, value: float, extra: int | None = None, seed: int | None = None) -> None:
        if lookahead not in (1, 2):
            raise Refusal(f"The look-ahead is {lookahead}. The hook did not start. Give --lookahead 1 or 2.")
        if form not in FORMS:
            raise Refusal(f"The weight form is {form!r}. The hook did not start. Give --weight-form one of {FORMS}.")
        value = float(value)
        if not math.isfinite(value) or value < 0:
            raise Refusal(f"{VALUE_ARG[form]} is {value}. The hook did not start. Give {VALUE_ARG[form]} a finite "
                          f"value of 0 or more.")
        unknown = sorted(set(active) - set(penalties))
        if unknown:
            raise Refusal(f"The active penalties {unknown} are not penalties of the task. The hook did not start. "
                          f"Correct the rule file.")
        self.env, self.source, self.penalties, self.active = env, source, penalties, active
        self.lookahead, self.form, self.value, self.extra = lookahead, form, float(value), extra
        E, dev = env.num_envs, torch.device(env.device)
        self.live = torch.ones(E, dtype=torch.bool, device=dev)  # the scenes in their first episode
        self.counters = {name: torch.zeros(E, dtype=torch.long, device=dev) for name in COUNTERS}
        self.gen = None
        if extra is not None:
            self.gen = torch.Generator(device=dev)
            self.gen.manual_seed(int(seed) + HOOK_SEED_OFFSET)
        self.t = -1  # the step of the last planner call

    def check(self, obs_mode: str, policy: str, search_cfg: SearchConfig | None) -> None:
        """Refuse a rule that the hook does not support (section 12)."""
        why = None
        if self.env.types.numel() != 1:
            why = f"the world has {self.env.types.numel()} robots; the hook needs K = 1"
        elif obs_mode == "full":
            why = "obs_mode is full; the hook needs the belief"
        elif policy not in RULES:
            why = f"the rule is {policy!r}; the hook works with {RULES}"
        elif policy == "search" and search_cfg.mode != "independent":
            why = f"the search mode is {search_cfg.mode!r}; the hook needs the independent mode"
        elif policy == "search" and search_cfg.gate > 0:
            why = f"the gate is {search_cfg.gate}; with a gate above 0 the draws depend on the state"
        elif policy != "search" and self.gen is None:
            why = "the rule sample or mean needs --extra-candidates"
        elif isinstance(self.source, SimSource) and self.env.num_envs > chunk_rows(1):
            why = f"source C has {self.env.num_envs} rows, more than one chunk of the search ({chunk_rows(1)})"
        if why:
            raise Refusal(f"The hook refuses this run: {why}. Nothing ran. Change the setting or turn the hook off.")

    def _add(self, name: str, rows: Tensor, inc: Tensor | int) -> None:
        self.counters[name].index_add_(0, rows, (torch.as_tensor(inc, device=rows.device) * self.live[rows]).long())

    def _on(self, rows: Tensor) -> Tensor:
        on = torch.zeros(rows.numel(), dtype=torch.bool, device=rows.device)
        for mask in self.active.values():
            on = on | mask[rows]
        return on

    def cost(self, view: SceneView, b0: Tensor, actions: Tensor, rows: Tensor | None = None) -> Tensor | None:
        """The summed cost [R, n] of the active penalties, or None when no scene has one.

        view, b0, and actions hold the rows `rows` of the batch (all rows when None).
        """
        R, n, _ = actions.shape
        rows = torch.arange(R, device=actions.device) if rows is None else rows
        k = self.lookahead
        seq = actions.unsqueeze(2).expand(R, n, k, 3)  # k = 2 holds the action
        poses, valid = self.source.poses(view, b0, seq)
        for name, inc in self.source.counts(n, k).items():
            self._add(name, rows, inc)
        bad = ~torch.isfinite(poses).flatten(1).all(1)
        if bad.any():
            raise RuntimeError(f"The pose source gave a pose that is not finite in scene {int(rows[bad][0])} at "
                               f"step {self.t}. The run stopped. Check the motion file or the world.")
        on = self._on(rows)
        if not on.any():
            return None
        total = torch.zeros(R, n, device=actions.device)
        for name, mask in self.active.items():
            mask = mask[rows]
            if not mask.any():
                continue
            c = self.penalties[name](view, poses, valid)
            if c.shape != (R, n):
                raise RuntimeError(f"The penalty {name} gave a cost of shape {tuple(c.shape)}, not {(R, n)}, at "
                                   f"step {self.t}. The run stopped. Correct the penalty.")
            bad = mask & ~torch.isfinite(c).all(1)
            if bad.any():
                raise RuntimeError(f"The penalty {name} gave a cost that is not finite in scene {int(rows[bad][0])} "
                                   f"at step {self.t}. The run stopped. Correct the penalty.")
            total = total + torch.where(mask[:, None], c, torch.zeros_like(c))  # no multiply: 0 * inf is nan
            self._add("penalty_calls", rows, mask)
        self._add("active_steps", rows, on)
        self._add("candidates_scored", rows, on * n)
        return total

    # ---- the rules sample and mean ----------------------------------------------------------

    def candidates(self, actor, b0: Tensor, plain: Tensor) -> Tensor:
        """[E, 1 + extra, 3]: the plain action first, then draws of the separate generator."""
        mu, log_std = actor.dist_params(b0)
        eps = torch.randn(mu.shape[0], self.extra, mu.shape[-1], generator=self.gen, device=mu.device)
        return torch.cat((plain[:, None], torch.tanh(mu[:, None] + log_std.exp()[:, None] * eps)), dim=1)

    def choose(self, local: Tensor, b0: Tensor, plain: Tensor, actor) -> Tensor:
        """The action [E, 3] of the rules sample and mean (section 9). plain is candidate 0."""
        self.t += 1
        rows = torch.arange(plain.shape[0], device=plain.device)
        self._add("planner_calls", rows, 1)
        cands = self.candidates(actor, b0, plain)
        c = self.cost(scene_view(self.env, local), b0, cands)
        if c is None:
            return plain
        on = self._on(rows)
        if self.form == "filter":
            ok = c <= self.value
            every = ~ok.any(1)
            pick = torch.where(every, 0, ok.int().argmax(1))  # argmax gives the first index on a tie
            self._add("all_rejected", rows, every & on)
        else:
            tol = 0.0 if self.form == "fixed" else self.value
            pick = torch.where(c[:, 0] - c.min(1).values > tol, c.argmin(1), 0)
        pick = torch.where(on, pick, 0)
        self._add("changed_steps", rows, pick != 0)
        return cands[rows, pick]

    # ---- the search rules -------------------------------------------------------------------

    def search(self, local: Tensor, b0: Tensor, run: Callable) -> tuple[Tensor, dict]:
        """Run the search rule with the cost at the root. `run(cost_fn)` runs the search once.

        When a scene in its first episode has an active penalty, a search with no cost runs first.
        The global random stream goes back to its state before that search, so the search with the
        cost gets the draws of the baseline step. changed_steps counts the active scenes whose
        action differs from the action with no cost.
        """
        self.t += 1
        rows = torch.arange(b0.shape[0], device=b0.device)
        self._add("planner_calls", rows, 1)
        on = self._on(rows) & self.live
        plain = None
        if on.any():
            cpu = torch.random.get_rng_state()
            cuda = torch.cuda.get_rng_state(b0.device) if b0.device.type == "cuda" else None
            plain, _ = run(None)
            torch.random.set_rng_state(cpu)
            if cuda is not None:
                torch.cuda.set_rng_state(cuda, b0.device)
            self._add("plain_searches", rows, 1)
        a, stats = run(RootCost(self, scene_view(self.env, local), b0))
        if plain is not None:
            self._add("changed_steps", rows, on & (a != plain).flatten(1).any(1))
        return a, stats

    def score_penalty(self, c: Tensor, rows: Tensor) -> Tensor:
        """The cost in units of the score [R, P]: 0, a finite value, or inf. A row with no active
        penalty, or a row in which the filter rejects each candidate, gets 0."""
        on = self._on(rows)
        zero, inf = torch.zeros_like(c), torch.full_like(c, float("inf"))
        if self.form == "fixed":
            pen = self.value * c
        elif self.form == "filter":
            rejected = c > self.value
            every = rejected.all(1)
            self._add("all_rejected", rows, every & on)
            pen = torch.where(rejected & ~every[:, None], inf, zero)
        else:
            pen = torch.where(c <= c.min(1, keepdim=True).values + self.value, zero, inf)
        return torch.where(on[:, None], pen, zero)

    def report(self) -> dict[str, list[int]]:
        return {name: v.tolist() for name, v in self.counters.items()}


class RootCost:
    """The `cost_fn` of qwm/search.py for one planner call."""

    def __init__(self, hook: PlannerHook, view: SceneView, b0: Tensor) -> None:
        self.hook, self.view, self.b0 = hook, view, b0

    def cost(self, rows: Tensor, a: Tensor) -> Tensor | None:
        c = self.hook.cost(self.view.take(rows), self.b0[rows], a, rows)
        return None if c is None else self.hook.score_penalty(c, rows)


# ---- the rule file and the arguments ----------------------------------------------------------


def load_rules(path: str, names, batches: int) -> list[dict]:
    """Read the rule file {"active": [{"penalty", "batch", "row"}]}. An empty list is the empty rule file.

    active_masks checks the rows against the scene count of the world, which can be below --envs.
    """
    with open(path) as f:
        data = json.load(f)
    if not isinstance(data, dict) or not isinstance(data.get("active"), list):
        raise Refusal(f"The rule file {path} has no list 'active'. The hook did not start. "
                      f"Write {{\"active\": []}} for the empty rule file.")
    for entry in data["active"]:
        ok = (isinstance(entry, dict) and entry.get("penalty") in names
              and isinstance(entry.get("batch"), int) and 0 <= entry["batch"] < batches
              and isinstance(entry.get("row"), int) and entry["row"] >= 0)
        if not ok:
            raise Refusal(f"The rule file {path} has the entry {entry}. The hook did not start. Each entry needs "
                          f"a penalty of {sorted(names)}, a batch in 0..{batches - 1}, and a row of 0 or more.")
    return data["active"]


def active_masks(entries: list[dict], batch: int, names, num_envs: int, device) -> dict[str, Tensor]:
    """The masks [num_envs] of the batch. num_envs is the scene count of the world."""
    beyond = [entry for entry in entries if entry["row"] >= num_envs]
    if beyond:
        raise Refusal(f"The rule file has the entry {beyond[0]}, and the world has {num_envs} scenes. The hook did "
                      f"not start. Give rows in 0..{num_envs - 1}, or more scenes with --envs.")
    masks = {name: torch.zeros(num_envs, dtype=torch.bool, device=device) for name in names}
    for entry in entries:
        if entry["batch"] == batch:
            masks[entry["penalty"]][entry["row"]] = True
    return masks


def hook_arg_problems(values: dict, policy: str) -> list[str]:
    """The names of the arguments that the hook needs and that have no value (section 10)."""
    need = ["motion", "source", "rules", "lookahead", "weight_form"]
    if values.get("source") == "sim":
        need.remove("motion")
    need += {"fixed": ["weight"], "filter": ["reject"], "rank": ["tol"]}.get(values.get("weight_form"), [])
    if policy != "search":
        need.append("extra_candidates")
    return ["--" + name.replace("_", "-") for name in need if values.get(name) is None]
