"""Task Build: three parts into a frame, in the order that keeps the next slot free (jev/design/BUILD.md).

The frame is a channel with one mouth and a dead end at the arena edge. Each part has one slot, and
a part in the channel closes each deeper slot. So the parts go in from the deepest slot outward.
The script of each body is a chain of phases (BUILD.md section 8). `phase` and `side` are memory of
the script: a learner episode leaves them at 0, and they change no physics, observation, or success.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from qwm.workshop import WorkshopConfig, WorkshopEnv, heading_vec, rotate
from qwm.workshop_script import wrap
from qwm.workshop_tasks.base import CARRY, CUSTOM, GO, TAKE, Box, Layout, ScriptTools, Sizes, Subgoal, Task

if TYPE_CHECKING:
    from qwm.camera import SceneSpec, Shapes


@dataclass(frozen=True)
class BuildConstants:
    """The constants of BUILD.md section 2. A change is a commit, not a run option (FD7)."""

    inner_half: float = 0.45  # m: half of the inner width of the channel
    wall_thick: float = 0.6  # m: thickness of each side wall
    mouth_x: float = 2.0  # m: the channel runs from here to the arena edge
    arena_half: float = 5.0  # m: the back wall of the frame is the arena edge
    slots: tuple[tuple[float, float], ...] = ((4.65, 0.0), (4.05, 0.0), (3.45, 0.0))  # S3, S2, S1
    apron: Box = (-1.0, -1.6, 2.0, 1.6)  # keep-out box in front of the mouth
    bay_tol: float = 0.35  # m: a part is in a slot within this distance
    stage_grip: tuple[float, float] = (0.4, 0.0)  # the stage point of the centre of omni, diff, reach
    fork_far: tuple[float, float] = (-1.0, 0.0)  # the start of the straight line of the fork
    car_turn: tuple[float, float] = (2.6, 2.0)  # the approach point of the car; y times side
    drop: tuple[float, float] = (-2.0, 2.8)  # the point where an undo leaves a part
    release_back: float = 0.1  # m: release when the part x is at least the slot x less this
    omni_lead: float = 0.55  # m: omni grips its part from this far on the -x side


C = BuildConstants()
PARTS = 3
OBS = 5 * PARTS + PARTS
MIN_WIDTH, MAX_WIDTH = 0.7, 1.2  # m: two parts pass each other at 1.2; a part needs room below 0.7
# A record keeps no derived value, so draw() computes the stage from the parts (it needs no "stage").
DRAW_KEYS = ("robot", "crates", "pillars", "held")
PART_COLOURS = ("crate_0", "crate_1", "crate_2")
STEP_SHORT = 0.2  # m: strict contact stops a body up to 0.19 m short of a contact (KIT.md section 5.9)
REVERSE = 0.8  # the reverse speed of the car with its part in phase 3
FOLD_BACK = 0.8  # rad: in phase 3 a larger link angle of the car sends it back to phase 2
JACKKNIFE = 1.2  # rad: the largest link angle phi of a forward turn of the car with a part
STALL_STEPS = 3  # a car that has not moved for this many steps in phase 1 reverses
UNSTALL_STEPS = 4  # the steps of that reverse

# The phases of the script chain (BUILD.md section 8). The insert phases differ for each body.
FETCH = 0
UNDO_GO, UNDO_IN, UNDO_OUT, UNDO_CARRY, CAR_UNDO_AXIS = 5, 6, 7, 8, 9


def _dist(p: Tensor, q: Tensor) -> Tensor:
    return torch.linalg.vector_norm(p - q, dim=-1)


def _sign(x: Tensor) -> Tensor:
    """Return +1 or -1, with +1 at 0."""
    return torch.where(x >= 0, 1.0, -1.0)


def _act(a0: Tensor, a1: Tensor, hold: float | Tensor) -> Tensor:
    return torch.stack((a0, a1, torch.as_tensor(hold, dtype=a0.dtype, device=a0.device).expand_as(a0)), dim=-1)


class Build(Task):
    name = "build"

    def __init__(self, consts: BuildConstants = C, strict: bool = True) -> None:
        """`strict=False` exists only for the tests that show what the strict contact rule prevents."""
        self.c = consts
        self.strict = strict
        self.layouts = {"frame": self._frame}

    # ---- layout and reset ----------------------------------------------------------------------

    def _frame(self, cfg: WorkshopConfig) -> Layout:
        """Two side walls from the mouth to the arena edge. The channel and the apron are keep-out
        boxes: the layout gives them as doors, which the sampler avoids and the physics ignores."""
        c, a = self.c, cfg.arena_half
        top = (c.mouth_x, c.inner_half, a, c.inner_half + c.wall_thick)
        bottom = (c.mouth_x, -c.inner_half - c.wall_thick, a, -c.inner_half)
        channel = (c.mouth_x, -c.inner_half, a, c.inner_half)
        return (top, bottom), (channel, c.apron), ()

    def sizes(self, cfg: WorkshopConfig) -> Sizes:
        width = 2 * self.c.inner_half
        if not MIN_WIDTH <= width < MAX_WIDTH:
            raise ValueError(
                f"Build: the inner width of the channel is {width:.2f} m. The world was not built. "
                f"Use a width of {MIN_WIDTH} m or more and below {MAX_WIDTH} m, so that a part fits and two parts cannot pass."
            )
        if cfg.arena_half != self.c.arena_half:
            raise ValueError(
                f"Build: arena_half is {cfg.arena_half}. The world was not built. The slots are drawn for "
                f"arena_half={self.c.arena_half}, because the arena edge is the back wall of the frame. Use that value."
            )
        # The order of the parts in the channel rests on the strict contact rule (KIT.md section 5.9).
        # Without it, a wall squeezes a robot past a part and a held part past a free part.
        return Sizes(crates=PARTS, points=PARTS, obs=OBS, strict_contact=self.strict)

    def tensors(self, env: WorkshopEnv) -> dict[str, Tensor]:
        e, d = env.num_envs, env.device
        return {
            "bays": torch.zeros(e, PARTS, 2, device=d),
            "phase": torch.zeros(e, dtype=torch.long, device=d),
            "side": torch.zeros(e, device=d),
            # Memory of the car script: the robot pose at the last call, and the stall count. A
            # count of -k means k reverse steps are left (BUILD.md section 15).
            "last_pose": torch.zeros(e, 3, device=d),
            "stall": torch.zeros(e, dtype=torch.long, device=d),
        }

    def reset(self, env: WorkshopEnv, mask: Tensor, points: Tensor) -> None:
        env.crates[mask] = points
        env.bays[mask] = torch.tensor(self.c.slots, device=env.device)
        env.phase[mask] = 0
        env.side[mask] = 0.0
        env.last_pose[mask] = 0.0
        env.stall[mask] = 0

    # ---- derived state -------------------------------------------------------------------------

    def in_slot(self, env: WorkshopEnv) -> Tensor:
        """Return [E, 3]: true for a part whose centre is within the bay tolerance of its own slot."""
        return _dist(env.crates, env.bays) < self.c.bay_tol

    def stage(self, env: WorkshopEnv) -> Tensor:
        """Return [E] long: the count of slots filled in order from S3 (0 to 3)."""
        return self.in_slot(env).long().cumprod(dim=1).sum(dim=1)

    def in_channel(self, env: WorkshopEnv) -> Tensor:
        """Return [E, 3]: true for a part with x > mouth_x and |y| < inner_half."""
        return (env.crates[..., 0] > self.c.mouth_x) & (env.crates[..., 1].abs() < self.c.inner_half)

    def _next(self, env: WorkshopEnv) -> Tensor:
        """Return [E]: the part of the deepest slot that does not hold its own part."""
        return self.stage(env).clamp(max=PARTS - 1)

    def _blocker(self, env: WorkshopEnv) -> Tensor:
        """Return [E]: the outermost part in the channel that is not part of the filled stage, or -1.

        A part k >= stage in the channel is out of its slot, or in its slot while a deeper slot does
        not hold its own part. Both close the way to the next slot."""
        index = torch.arange(PARTS, device=env.device)[None, :]
        block = self.in_channel(env) & (index >= self.stage(env)[:, None])
        x = torch.where(block, env.crates[..., 0], torch.full_like(env.crates[..., 0], math.inf))
        return torch.where(block.any(dim=1), x.argmin(dim=1), torch.full_like(env.held, -1))

    def _holder(self, env: WorkshopEnv) -> Tensor:
        """Return [E, 3]: for each slot, the part within the bay tolerance of it, or -1."""
        near = _dist(env.crates[:, None, :, :], env.bays[:, :, None, :]) < self.c.bay_tol  # [E, slot, part]
        return torch.where(near.any(dim=2), near.to(torch.float32).argmax(dim=2), torch.full_like(near[..., 0], -1, dtype=torch.long))

    def _drop(self, env: WorkshopEnv) -> Tensor:
        """Return [E, 2]: the drop point of an undo, always on the +1 side.

        The script and target() both use it. It must not read `side`, because `side` is memory of the
        script and a learner episode leaves it at 0 (KIT.md section 16.1)."""
        return torch.tensor(self.c.drop, device=env.device).expand(env.num_envs, 2)

    # ---- ends, target, observation -------------------------------------------------------------

    def success(self, env: WorkshopEnv) -> Tensor:
        return self.in_slot(env).all(dim=1) & (env.held < 0)

    def progress(self, env: WorkshopEnv) -> tuple[Tensor, Tensor]:
        return _dist(env.crates, env.bays).mean(dim=1), self.stage(env).to(torch.float32) / PARTS

    def _target(self, env: WorkshopEnv) -> tuple[Tensor, Tensor]:
        """Return the target part [E] and its goal point [E, 2] (BUILD.md section 7)."""
        nxt, blocker, holding = self._next(env), self._blocker(env), env.held >= 0
        part = torch.where(holding, env.held, torch.where(blocker >= 0, blocker, nxt))
        drop = self._drop(env)
        to_slot = (holding & (env.held == nxt)) | (~holding & (blocker < 0))
        goal = torch.where(to_slot[:, None], env.bays[env._rows, part], drop)
        return part, goal

    def target(self, env: WorkshopEnv) -> tuple[Tensor, Tensor, Tensor]:
        part, goal = self._target(env)
        xy, at = env.robot[:, :2], env.crates[env._rows, part]
        aim = torch.where((env.held == part)[:, None], goal - xy, at - xy)
        return at - xy, goal - at, aim

    def observe(self, env: WorkshopEnv) -> Tensor:
        scale = env.cfg.arena_half
        xy = env.robot[:, :2]
        per_part = torch.cat(
            ((env.crates - xy[:, None, :]) / scale, (env.bays - env.crates) / scale, self.in_slot(env).to(torch.float32)[..., None]), dim=-1
        )
        one_hot = torch.zeros(env.num_envs, PARTS, device=env.device)
        one_hot[env._rows, env.held.clamp(min=0)] = (env.held >= 0).to(torch.float32)
        return torch.cat((per_part.flatten(1), one_hot), dim=-1)

    def extra_state(self, env: WorkshopEnv) -> dict[str, Tensor]:
        return {
            "bays": env.bays.clone(),
            "stage": self.stage(env),
            "next_part": self._next(env),
            "blocker": self._blocker(env),
            "in_slot": self.in_slot(env),
            "holder": self._holder(env),
        }

    # ---- script: the phase chain ---------------------------------------------------------------

    def _advance(self, env: WorkshopEnv) -> None:
        """Move `phase` and `side` by the rules of BUILD.md section 8, one step of the chain at a time.

        The shared script calls subgoal() at each act(), but script() only when a row has the kind
        CUSTOM. So the phase moves here, where each row passes at each call."""
        c, body = self.c, env.body_name
        xy, theta = env.robot[:, :2], env.robot[:, 2]
        x, y = xy[:, 0], xy[:, 1]
        held, holding = env.held, env.held >= 0
        nxt, blocker = self._next(env), self._blocker(env)
        part_x = env.crates[env._rows, held.clamp(min=0), 0]
        slot_x = env.bays[env._rows, held.clamp(min=0), 0]
        # A part that starts beside the frame can be past its slot x. Only a part in the channel is home.
        inside = self.in_channel(env)[env._rows, held.clamp(min=0)]
        # A towed part pushes no free part, so strict contact stops it up to one physics step
        # (STEP_SHORT) short of the part in the deeper slot. Then the part of the car is home too.
        deeper = env.crates[env._rows, (held - 1).clamp(min=0), 0] - 2 * env.cfg.crate_radius - STEP_SHORT
        slot_ok = self.in_slot(env)
        both_set = slot_ok[env._rows, (held - 1).clamp(min=0)] & slot_ok[env._rows, held.clamp(min=0)]
        set_below = (held > 0) & both_set & (body == "car")
        home = torch.where(set_below, torch.minimum(slot_x - c.release_back, deeper), slot_x - c.release_back)
        released = holding & inside & (part_x >= home)
        p = env.phase
        new = p.clone()

        def at(point: tuple[float, float], radius: float) -> Tensor:
            return _dist(xy, torch.tensor(point, device=env.device)) < radius

        # Phase 0: choose. Hold a wrong part: carry it to the drop. A blocker: undo. Else fetch.
        env.side.copy_(torch.where(p == FETCH, _sign(y), env.side))
        wrong = holding & (held != nxt)
        undo = ~holding & (blocker >= 0)
        start = torch.where(wrong, UNDO_CARRY, torch.where(undo, UNDO_GO, FETCH))
        if body == "omni":
            near = _dist(xy, env.crates[env._rows, nxt] - torch.tensor([c.omni_lead, 0.0], device=env.device)) < 0.15
            go_on = torch.where(holding & (held == nxt), 2, torch.where(near, 1, FETCH))
        else:
            go_on = torch.where(holding & (held == nxt), 1, FETCH)
        new = torch.where(p == FETCH, torch.where(wrong | undo, start, go_on), new)

        lost = ~holding
        if body == "omni":
            new = torch.where((p == 1) & holding, torch.where(held == nxt, 2, UNDO_CARRY), new)
            new = torch.where((p == 2) & at(c.stage_grip, 0.15), 3, new)
            new = torch.where((p == 3) & released, 4, new)
            new = torch.where((p >= 2) & (p <= 3) & lost, FETCH, new)
            new = torch.where((p == 4) & (x < 1.4), FETCH, new)
        elif body in ("diff", "reach"):
            reach = env.body.reach
            new = torch.where((p == 1) & at(c.stage_grip, 0.15), 2, new)
            new = torch.where((p == 2) & (wrap(theta).abs() < 0.08), 3, new)
            new = torch.where((p == 3) & released, 4, new)
            new = torch.where((p >= 1) & (p <= 3) & lost, FETCH, new)
            new = torch.where((p == 4) & (x < c.mouth_x - reach - 0.5), FETCH, new)
        elif body == "fork":
            # Phase 1 goes to fork_far and phase 3 follows the line. The line law turns the fork to the
            # axis, and that can lift |y| above 0.5 again. Without the latch the two laws take turns
            # and the fork loops (measured: about 36 steps).
            new = torch.where((p == 1) & ~self._fork_far(env), 3, new)
            new = torch.where((p == 3) & released, 2, new)
            new = torch.where(((p == 1) | (p == 3)) & lost, FETCH, new)
            new = torch.where((p == 2) & (x < c.mouth_x - 1.2), FETCH, new)
        else:  # car
            turn = torch.stack((torch.full_like(x, c.car_turn[0]), env.side * c.car_turn[1]), dim=-1)
            new = torch.where((p == 1) & (_dist(xy, turn) < 0.7), 2, new)
            new = torch.where((p == 2) & self._staged(env) & holding, 3, new)
            # A reverse that folds the link goes back to the axis law of phase 2 to stage again.
            folded = (self._phi(env)[1].abs() > FOLD_BACK) & (x < c.mouth_x)
            new = torch.where((p == 3) & holding & folded, 2, new)
            new = torch.where((p == 3) & released, 4, new)
            new = torch.where((p >= 1) & (p <= 3) & lost, FETCH, new)
            new = torch.where((p == 4) & (x < c.mouth_x - 1.0), FETCH, new)
            # Strict contact can send each step of the car back in phase 1, with the towed part against
            # the car body. A short reverse frees it (BUILD.md section 15).
            still = (env.robot == env.last_pose).all(dim=-1)
            count = torch.where(env.stall < 0, env.stall + 1, torch.where(still, env.stall + 1, 0))
            count = torch.where(count >= STALL_STEPS, -UNSTALL_STEPS, count)
            env.stall.copy_(torch.where((p == 1) & (new == 1), count, 0))
            env.last_pose.copy_(env.robot)

        # The undo (BUILD.md section 8.5).
        stage_point = self._stage_point(env)
        arrived = _dist(xy, stage_point) < (0.15 if body == "omni" else 0.25)
        new = torch.where((p == UNDO_GO) & arrived, CAR_UNDO_AXIS if body == "car" else UNDO_IN, new)
        if body == "car":
            new = torch.where((p == CAR_UNDO_AXIS) & self._staged(env), UNDO_IN, new)
        none = blocker < 0
        new = torch.where(((p == UNDO_GO) | (p == UNDO_IN) | (p == CAR_UNDO_AXIS)) & none & lost, FETCH, new)
        new = torch.where((p == UNDO_IN) & holding, UNDO_OUT, new)
        new = torch.where((p == UNDO_OUT) & holding & (part_x < 1.0), UNDO_CARRY, new)
        new = torch.where((p == UNDO_OUT) & lost, FETCH, new)
        new = torch.where((p == UNDO_CARRY) & lost, FETCH, new)
        env.phase.copy_(new)

    def _staged(self, env: WorkshopEnv) -> Tensor:
        """The car is on the axis, heads along -x, and (with a part) its link is straight."""
        xy, theta = env.robot[:, :2], env.robot[:, 2]
        ok = (xy[:, 1].abs() < 0.15) & (wrap(theta - math.pi).abs() < 0.15) & (xy[:, 0] < self.c.mouth_x - 1.2)
        phi = self._phi(env)[1]
        # The reverse law corrects a small link angle. A limit of 0.15 kept the car on the axis law too
        # long, up to the arena edge when a pillar was on the axis.
        return ok & ((env.held < 0) | (phi.abs() < 0.3))

    def _phi(self, env: WorkshopEnv) -> tuple[Tensor, Tensor]:
        """Return the link angle and phi = wrap(link - theta - pi) of the car (BUILD.md section 8)."""
        theta = env.robot[:, 2]
        hitch = env.robot[:, :2] - env.body.reach * heading_vec(theta)
        line = env.crates[env._rows, env.held.clamp(min=0)] - hitch
        link = torch.atan2(line[:, 1], line[:, 0])
        return link, wrap(link - theta - math.pi)

    def _fork_far(self, env: WorkshopEnv) -> Tensor:
        """The fork is beside the frame or in front of it, off the axis: it goes to fork_far first."""
        xy = env.robot[:, :2]
        return (xy[:, 0] > self.c.mouth_x - 2.6) & (xy[:, 1].abs() >= 0.5)

    def _stage_point(self, env: WorkshopEnv) -> Tensor:
        """Return [E, 2]: the point where the undo of the body begins."""
        c, e = self.c, env.num_envs
        if env.body_name == "fork":
            return torch.tensor(c.fork_far, device=env.device).expand(e, 2)
        if env.body_name == "car":
            return torch.stack((torch.full_like(env.side, c.car_turn[0]), env.side * c.car_turn[1]), dim=-1)
        return torch.tensor(c.stage_grip, device=env.device).expand(e, 2)

    def subgoal(self, env: WorkshopEnv) -> Subgoal:
        self._advance(env)
        c, body, p = self.c, env.body_name, env.phase
        e, dev = env.num_envs, env.device
        nxt = self._next(env)
        kind = torch.full((e,), CUSTOM, dtype=torch.long, device=dev)
        crate = nxt.clone()
        point = env.bays[env._rows, nxt].clone()
        if body == "omni":
            kind = torch.where(p == 0, GO, torch.where(p == 1, TAKE, kind))
            point = torch.where((p == 0)[:, None], env.crates[env._rows, nxt] - torch.tensor([c.omni_lead, 0.0], device=dev), point)
        else:
            kind = torch.where(p == 0, TAKE, kind)
        kind = torch.where(p == UNDO_GO, GO, kind)
        point = torch.where((p == UNDO_GO)[:, None], self._stage_point(env), point)
        carry = p == UNDO_CARRY
        kind = torch.where(carry, CARRY, kind)
        crate = torch.where(carry, env.held.clamp(min=0), crate)
        point = torch.where(carry[:, None], self._drop(env), point)
        return Subgoal(kind=kind, crate=crate, point=point, settled=self.in_slot(env), speed=torch.ones(e, device=dev))

    def script(self, env: WorkshopEnv, tools: ScriptTools) -> Tensor:
        """Return the action [E, 3] of the CUSTOM phases of the body (BUILD.md sections 8.1 to 8.5)."""
        laws = {"omni": self._omni, "diff": self._turner, "reach": self._turner, "fork": self._fork, "car": self._car}
        return laws[env.body_name](env, tools)

    def _avoid(self, env: WorkshopEnv, tools: ScriptTools, way: Tensor, clearance: float) -> Tensor:
        """Return way, or a point round the first present part that is not held, or a pillar."""
        index = torch.arange(PARTS, device=env.device)[None, :]
        others = (index != env.held[:, None]) & env.crate_on
        return tools.detour(env.robot[:, :2], way, others, clearance)

    def _omni(self, env: WorkshopEnv, tools: ScriptTools) -> Tensor:
        c, p = self.c, env.phase
        xy = env.robot[:, :2]
        holding = env.held >= 0
        part = env.crates[env._rows, env.held.clamp(min=0)]
        stage = torch.tensor(c.stage_grip, device=env.device).expand_as(xy)
        # Phase 2: the robot goes round walls and pillars to the stage point, the part ahead.
        way = self._avoid(env, tools, tools.route(xy, stage, holding), tools.clear_hold + 0.3)
        line = way - xy
        dist = torch.linalg.vector_norm(line, dim=-1, keepdim=True)
        to_stage = line / dist.clamp(min=1e-6) * (dist / 0.3).clamp(max=1.0)
        # Phase 3: in along the axis. The part leads and its y goes to 0.
        slot_x = env.bays[env._rows, env.held.clamp(min=0), 0]
        left = (slot_x - c.release_back - part[:, 0]).clamp(min=0.0)
        aim = torch.stack((torch.ones_like(left), -2.0 * part[:, 1]), dim=-1)
        insert = aim / torch.linalg.vector_norm(aim, dim=-1, keepdim=True) * (left / 0.3).clamp(0.3, 1.0)[:, None]
        # Phase 4 and the way out of an undo: move along -x. Phase 6: in along the axis to the blocker.
        out = torch.stack((-torch.ones_like(left), -2.0 * xy[:, 1]), dim=-1)
        into = torch.stack((torch.full_like(left, 0.6), -2.0 * xy[:, 1]), dim=-1)
        vel = torch.where((p == 2)[:, None], to_stage, torch.where((p == 3)[:, None], insert, torch.where((p == UNDO_IN)[:, None], into, out)))
        hold = torch.where((p == 4), -1.0, 1.0)
        return torch.cat((vel, hold[:, None]), dim=-1)

    def _turner(self, env: WorkshopEnv, tools: ScriptTools) -> Tensor:
        """diff and reach: route to the stage point, turn on the spot, insert, reverse out."""
        c, p = self.c, env.phase
        xy, theta = env.robot[:, :2], env.robot[:, 2]
        holding = env.held >= 0
        stage = torch.tensor(c.stage_grip, device=env.device).expand_as(xy)
        way = self._avoid(env, tools, tools.route(xy, stage, holding), tools.clear_hold + 0.3)
        go_forward, go_turn = tools.goto(xy, theta, way)
        spin = (2.5 * wrap(-theta)).clamp(-1.0, 1.0)
        hp = xy + rotate(torch.where(holding[:, None], env.hold_offset, torch.tensor([env.body.reach, 0.0], device=env.device)), theta)
        err = (-1.5 * hp[:, 1]).clamp(-0.3, 0.3) - wrap(theta)
        steer = (2.5 * err).clamp(-1.0, 1.0)
        zero, one = torch.zeros_like(spin), torch.ones_like(spin)
        # The undo goes in slower near the blocker, so that it latches before it pushes.
        blocker = env.crates[env._rows, self._blocker(env).clamp(min=0)]
        slow = torch.where(_dist(hp, blocker) < 0.8, 0.35, 0.7)
        spin_first = wrap(theta).abs() >= 0.08
        a0 = torch.where(p == 1, go_forward, torch.where(p == 2, zero, torch.where(p == 3, 0.7 * one, -one)))
        a1 = torch.where(p == 1, go_turn, torch.where(p == 2, spin, torch.where(p == 3, steer, spin)))
        a0 = torch.where(p == UNDO_IN, torch.where(spin_first, zero, slow), a0)
        a1 = torch.where(p == UNDO_IN, torch.where(spin_first, spin, steer), a1)
        hold = torch.where(p == 4, -1.0, 1.0)
        return _act(a0, a1, hold)

    def _fork(self, env: WorkshopEnv, tools: ScriptTools) -> Tensor:
        """fork: go to the start of the line, follow the axis into the slot, reverse out."""
        c, p = self.c, env.phase
        xy, theta = env.robot[:, :2], env.robot[:, 2]
        x, y = xy[:, 0], xy[:, 1]
        holding = env.held >= 0
        offset = torch.where(holding[:, None], env.hold_offset, torch.tensor([env.body.reach, 0.0], device=env.device))
        hp = xy + rotate(offset, theta)
        far_point = torch.tensor(c.fork_far, device=env.device).expand_as(xy)
        way = self._avoid(env, tools, tools.route(xy, far_point, holding), tools.clear_hold + 0.3)
        direct = (way == far_point).all(dim=-1)
        far_forward, far_steer = tools.fork(xy, theta, way, direct, offset, holding)
        carrot = torch.stack((torch.clamp(x, min=c.mouth_x - 3.2) + 1.6, torch.zeros_like(x)), dim=-1)
        line = carrot - hp
        err = wrap(torch.atan2(line[:, 1], line[:, 0]) - theta)
        far = p == 1
        a0 = torch.where(far, far_forward, torch.full_like(x, 0.8))
        a1 = torch.where(far, far_steer, (2.0 * err).clamp(-1.0, 1.0))
        blocker = env.crates[env._rows, self._blocker(env).clamp(min=0)]
        a0 = torch.where((p == UNDO_IN) & (_dist(hp, blocker) < 0.8), 0.35 * torch.ones_like(a0), a0)
        back = (p == 2) | (p == UNDO_OUT)
        a0 = torch.where(back, -torch.ones_like(a0), a0)
        a1 = torch.where(back, torch.zeros_like(a1), a1)
        hold = torch.where(p == 2, -1.0, 1.0)
        return _act(a0, a1, hold)

    def _car(self, env: WorkshopEnv, tools: ScriptTools) -> Tensor:
        """car: drive to the approach point, follow the axis along -x, reverse the part in."""
        c, p = self.c, env.phase
        xy, theta = env.robot[:, :2], env.robot[:, 2]
        x, y = xy[:, 0], xy[:, 1]
        holding = env.held >= 0
        turn = torch.stack((torch.full_like(x, c.car_turn[0]), env.side * c.car_turn[1]), dim=-1)
        way = self._avoid(env, tools, tools.route(xy, turn, holding), 0.9)
        line = way - xy
        to_turn = (2.0 * wrap(torch.atan2(line[:, 1], line[:, 0]) - theta)).clamp(-1.0, 1.0)
        carrot = torch.stack((torch.clamp(x, max=c.mouth_x - 0.4) - 1.0, torch.zeros_like(x)), dim=-1)
        line = carrot - xy
        err = wrap(torch.atan2(line[:, 1], line[:, 0]) - theta)
        # A large turn goes away from the frame. The short way can swing the car onto the outer face of
        # a side wall with the part beside it, and with strict contact neither can then move.
        follow = torch.where(err.abs() > math.pi / 2, env.side, (2.0 * err).clamp(-1.0, 1.0))
        # The reverse law with the part on the link.
        part_y = env.crates[env._rows, env.held.clamp(min=0), 1]
        psi = (-1.0 * part_y).clamp(-0.4, 0.4)
        link, phi = self._phi(env)
        reverse = (-4.0 * (phi + wrap(link - psi))).clamp(-1.0, 1.0)
        # Without a part, the car reverses itself to the axis: its motion heading goes to psi.
        bare = (2.0 * wrap(theta + math.pi - (-1.0 * y).clamp(-0.4, 0.4))).clamp(-1.0, 1.0)
        keep = (2.0 * wrap(math.pi - theta)).clamp(-1.0, 1.0)
        one = torch.ones_like(x)
        a0 = torch.where(p == 3, -REVERSE * one, torch.where(p == UNDO_IN, -0.6 * one, one))
        a1 = torch.where(p == 1, to_turn, torch.where((p == 2) | (p == CAR_UNDO_AXIS), follow, keep))
        # A forward turn with the part on the link stops at JACKKNIFE: the car drives straight until the
        # part follows. Past about 1.98 rad the part touches the car, and strict contact holds both.
        # Near the mouth a straight drive can take the car into the channel, so there it keeps turning.
        mouth = (x > c.mouth_x - 1.0) & (y.abs() < 1.5)
        fold = holding & (phi.abs() > JACKKNIFE) & (a1 * phi < 0) & ((p == 1) | (p == 2)) & ~mouth
        a1 = torch.where(fold, torch.zeros_like(a1), a1)
        a1 = torch.where(p == 3, reverse, torch.where(p == UNDO_IN, bare, a1))
        unstall = env.stall < 0
        a0, a1 = torch.where(unstall, -one, a0), torch.where(unstall, 0.0, a1)
        hold =torch.where((p == 4) | (p == CAR_UNDO_AXIS), -1.0, 1.0)
        return _act(a0, a1, hold)

    # ---- picture -------------------------------------------------------------------------------

    def draw(self, state: dict[str, Tensor], spec: SceneSpec) -> tuple[Shapes, ...]:
        """Return the draw list of a state for qwm/camera.py (BUILD.md section 12, CAMERA.md 7.1).

        The state holds the keys of DRAW_KEYS, as state() gives them. A record gives the task values
        with the prefix "task_", which this method also reads. A state of another task raises ValueError."""
        # The world runs without the camera, so the camera loads only when a draw is asked for.
        from qwm.camera import COLOURS, Shapes

        state = {k: state[f"task_{k}"] if k not in state and f"task_{k}" in state else state.get(k) for k in DRAW_KEYS} | {
            "crate_on": state.get("crate_on")
        }
        missing = [k for k in DRAW_KEYS if state[k] is None]
        if missing:
            raise ValueError(f"Build.draw: the state has no keys {missing}. Nothing was drawn. Pass a state of the Build task.")
        robot, crates, pillars, held = (state[k] for k in DRAW_KEYS)
        e, n, dev = crates.shape[0], crates.shape[1], crates.device
        a = spec.arena_half
        xy, u = robot[:, :2], torch.stack((torch.cos(robot[:, 2]), torch.sin(robot[:, 2])), dim=-1)
        rows = torch.arange(e, device=dev)

        def table(names) -> Tensor:
            return torch.tensor([COLOURS[k] for k in names], dtype=torch.uint8, device=dev).reshape(-1, 3)

        def col(like: Tensor, value: float) -> Tensor:
            return torch.full((*like.shape[:-1], 1), value, device=dev)

        slots = torch.tensor(self.c.slots, device=dev)[None].expand(e, PARTS, 2)
        # The bays of each scene are the slots, so this is stage() of the state.
        stage = (_dist(crates, slots) < self.c.bay_tol).long().cumprod(dim=1).sum(dim=1)
        # The stage: three small boxes above the top wall, one over each slot, filled up to the stage.
        top = self.c.inner_half + self.c.wall_thick + 0.15
        marks = torch.tensor([[sx - 0.2, top, sx + 0.2, top + 0.3] for sx, _ in self.c.slots], device=dev)[None].expand(e, PARTS, 4)
        filled = torch.arange(PARTS, device=dev)[None, :] < stage[:, None]
        if spec.body_handle == "grip":
            arm, arm_show = torch.cat((xy, xy + spec.body_reach * u), dim=-1), None
        else:
            arm = torch.cat((xy - spec.body_reach * u, crates[rows, held.clamp(min=0)]), dim=-1)
            arm_show = (held >= 0)[:, None]
        floor = torch.tensor([[-a, -a, a, a]], dtype=torch.float32, device=dev).expand(e, 1, 4)
        walls = torch.tensor(spec.walls, dtype=torch.float32, device=dev).reshape(1, -1, 4).expand(e, -1, 4)
        return (
            Shapes("floor", "box", floor.contiguous(), table(["floor"])),
            Shapes("walls", "box", walls.contiguous(), table(["static"] * len(spec.walls))),
            Shapes("pillars", "disc", torch.cat((pillars, col(pillars, spec.pillar_radius)), dim=-1), table(["static"] * pillars.shape[1])),
            Shapes("slots", "ring", torch.cat((slots, col(slots, self.c.bay_tol), col(slots, 0.06)), dim=-1).contiguous(), table(PART_COLOURS)),
            Shapes("stage_fill", "box", marks.contiguous(), table(PART_COLOURS), filled),
            Shapes("stage_box", "box_ring", torch.cat((marks, col(marks, 0.04)), dim=-1).contiguous(), table(["static"] * PARTS)),
            Shapes("arm", "segment", torch.cat((arm, col(xy, 0.04)), dim=-1)[:, None], table(["arm"]), arm_show),
            Shapes(
                "held_rim", "ring", torch.cat((crates, col(crates, spec.crate_radius), col(crates, 0.3)), dim=-1),
                table(["held_rim"] * n), held[:, None] == torch.arange(n, device=dev)[None, :],
            ),
            Shapes("crates", "disc", torch.cat((crates, col(crates, spec.crate_radius)), dim=-1), table(PART_COLOURS[:n]), state["crate_on"]),
            Shapes("body", "disc", torch.cat((xy, col(xy, spec.body_radius)), dim=-1)[:, None], table(["robot"])),
            Shapes("nose", "segment", torch.cat((xy, xy + 1.9 * spec.body_radius * u, col(xy, 0.05)), dim=-1)[:, None], table(["robot"])),
        )


TASK = Build()
