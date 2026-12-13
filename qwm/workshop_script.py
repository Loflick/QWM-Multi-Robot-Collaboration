"""Scripted controllers for the workshop world (jev/WORKSHOP.md section 7).

One routine for each handle: grip and tow. Each routine is a function of the present state of
the world. The script reads the subgoal of the task (jev/design/KIT.md section 11): CARRY uses the
routine of the handle, and GO, WAIT, TAKE, and CUSTOM change the rows of their kind.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from qwm.workshop import WorkshopEnv, heading_vec, rotate
from qwm.workshop_tasks.base import CUSTOM, GO, TAKE, WAIT, ScriptTools, Subgoal

RELEASE_AT = 0.15  # grip: let go when the crate is this near to its bay (the bay accepts 0.35 m)
TOW_RELEASE = 0.25  # tow: let go when the crate is this near to its bay
DETOUR = 1.3  # a detour point lies at this factor of the clearance from the crate in the way
VIEW_MARGIN = 0.1  # a straight way is free when it keeps the clearance less this margin from each wall
JAM_STEPS = 16  # with walls or pillars: a robot that moved less than 0.3 m in these steps is in a jam
ESCAPE_STEPS = 6  # it then lets go of its crate and moves away for these steps
TOW_TURNS = (0.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0, 120.0, -120.0)  # degrees, in the order of the tries
FORK_TURN = 0.6  # fork: the share of the top speed at the steering limit
FORK_ROOM = 0.1  # fork: a point this near to the turn circle counts as inside it
GO_STOP = 0.25  # car and fork: GO stops this near to its point
FORK_BACK = 1.15  # fork: with a crate in its bay nearer than this ahead, a turn pushes that crate out


def wrap(angle: Tensor) -> Tensor:
    """Return the angle in -pi to pi."""
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def unit(vec: Tensor, fallback: Tensor) -> Tensor:
    """Return vec / |vec|, or the fallback where vec is about zero."""
    length = torch.linalg.vector_norm(vec, dim=-1, keepdim=True)
    return torch.where(length > 1e-6, vec / length.clamp(min=1e-6), fallback)


class WorkshopScript:
    """Scripted policy for a WorkshopEnv. `act()` returns [E, 1, 3]."""

    def __init__(self, env: WorkshopEnv, noise: float = 0.0, seed: int = 0) -> None:
        if noise < 0:
            raise ValueError(f"noise must be 0 or more, got {noise}.")
        self.env, self.noise = env, noise
        self._gen = torch.Generator(device=env.device)
        self._gen.manual_seed(int(seed))
        # Clearance of a way from a wall, for the centre of the robot: without a crate, and with one.
        body, cfg = env.body, env.cfg
        self._clear_free = body.radius + 0.15
        if body.drive == "omni":
            # The crate sits at a side of the body. The way is planned for the point between them
            # from which the body and the crate reach equally far: with the share m of the way
            # from the body to the crate, m * catch + body radius = (1 - m) * catch + crate radius.
            self._mid = 0.5 + (cfg.crate_radius - body.radius) / (2 * body.catch)
            self._clear_hold = (1 - self._mid) * body.catch + cfg.crate_radius + 0.1
        elif body.handle == "tow":
            self._clear_hold = 0.6  # the crate cuts a corner behind the car
        else:
            self._clear_hold = max(self._clear_free, cfg.crate_radius + 0.15)
        self._graphs: dict[float, tuple[Tensor, Tensor]] = {}
        self._sub: Subgoal  # the subgoal of the present call of act()
        # Memory of the jam rule: the place where the count started, the count, the steps of the
        # escape that remain, and the count of the jams of the scene.
        self._ref = torch.zeros(env.num_envs, 2, device=env.device)
        self._still = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self._escape = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self._jams = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def act(self) -> Tensor:
        """Return the action [E, 1, 3] for the subgoal of the task (KIT.md section 11).

        So that Deliver does not change, the script computes a kind other than CARRY only when some
        row has that kind, and applies the speed cap only when some speed is below 1."""
        env = self.env
        sub = self._sub = env.task.subgoal(env)
        routine = {"grip": self._grip, "tow": self._tow}[env.body.handle]
        action = routine()  # the CARRY path, for every row
        kind = sub.kind
        holding = env.held >= 0
        if bool((kind == GO).any()):
            action = torch.where((kind == GO)[:, None], self._go(sub.point), action)
        if bool((kind == WAIT).any()):
            wait = self._still_action(torch.where(holding, 1.0, -1.0))
            action = torch.where((kind == WAIT)[:, None], wait, action)
        if bool((kind == TAKE).any()):
            take = (kind == TAKE) & holding
            action = torch.where(take[:, None], self._still_action(torch.ones_like(kind, dtype=action.dtype)), action)
        if bool((kind == CUSTOM).any()):
            action = torch.where((kind == CUSTOM)[:, None], self._custom(), action)
        if env._static:
            action = self._unjam(action)
        if bool((sub.speed < 1).any()):
            action = self._cap(action, sub.speed)
        if self.noise > 0:
            action = action + self.noise * torch.randn(action.shape, device=action.device, generator=self._gen)
        return action.clamp(-1.0, 1.0)[:, None, :]

    # ---- shared ---------------------------------------------------------------------------

    def _still_action(self, hold: Tensor) -> Tensor:
        """Return zero motion with the hold value hold [E]."""
        zero = torch.zeros_like(hold)
        return torch.stack((zero, zero, hold), dim=-1)

    def _custom(self) -> Tensor:
        """Return the action [E, 3] of the method script of the task, for the rows of kind CUSTOM."""
        env = self.env
        script = getattr(env.task, "script", None)
        if script is None:
            raise RuntimeError(
                f"Task {env.task.name!r} gave the subgoal kind CUSTOM, but it has no method script. "
                "No action was made. Define script(env, tools) in the task, or do not give CUSTOM."
            )
        action = script(env, ScriptTools(self))
        if action.shape != (env.num_envs, 3):
            raise RuntimeError(
                f"Task {env.task.name!r}: script() returned shape {tuple(action.shape)}, not ({env.num_envs}, 3). "
                "No action was made. Fix script() of the task."
            )
        return action

    def _cap(self, action: Tensor, speed: Tensor) -> Tensor:
        """Cap the drive of each row at its speed [E] (0 to 1). The turn and the steering do not change."""
        speed = speed.clamp(0.0, 1.0)
        if self.env.body.drive == "omni":
            length = torch.linalg.vector_norm(action[:, :2], dim=-1, keepdim=True)
            move = action[:, :2] * (speed[:, None] / length.clamp(min=1e-6)).clamp(max=1.0)
        else:
            move = torch.cat((torch.minimum(torch.maximum(action[:, :1], -speed[:, None]), speed[:, None]), action[:, 1:2]), dim=-1)
        capped = torch.cat((move, action[:, 2:]), dim=-1)
        return torch.where((speed < 1)[:, None], capped, action)

    def _go(self, point: Tensor) -> Tensor:
        """Return the action [E, 3] that drives the robot to point [E, 2] with the latch off."""
        env = self.env
        body, cfg = env.body, env.cfg
        xy, theta = env.robot[:, :2], env.robot[:, 2]
        free = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        routed = self._route_held(xy, point, free)
        way = self._detour(xy, routed, env.crate_on, body.radius + cfg.crate_radius + 0.2)
        release = -torch.ones_like(theta)
        if body.drive == "omni":
            line = way - xy
            dist = torch.linalg.vector_norm(line, dim=-1, keepdim=True)
            vel = line / dist.clamp(min=1e-6) * (dist / 0.3).clamp(max=1.0)
            return torch.cat((vel, release[:, None]), dim=-1)
        if body.drive == "diff":
            forward, turn = self._goto(xy, theta, way)
            return torch.stack((forward, turn, release), dim=-1)
        # car and fork: as the far branch of the tow routine. The speed falls near the point.
        line = way - xy
        err = wrap(torch.atan2(line[:, 1], line[:, 0]) - theta)
        forward = (torch.linalg.vector_norm(point - xy, dim=-1) / 0.5).clamp(max=1.0)
        steer = (2.0 * err).clamp(-1.0, 1.0)
        # A forward arc does not reach a point inside the turn circle, so the car circles it. The car
        # then reverses with the steering at the other limit, so that its heading turns to the point.
        side = torch.where(err >= 0, 1.0, -1.0)
        ahead = heading_vec(theta)
        left = torch.stack((-ahead[:, 1], ahead[:, 0]), dim=-1)
        turn_radius = cfg.wheel_base / math.tan(body.turn)
        centre = xy + (side * turn_radius)[:, None] * left
        inside = torch.linalg.vector_norm(way - centre, dim=-1) < turn_radius + FORK_ROOM
        # Only on the last leg. A reverse to a waypoint of the route takes the car back past a door
        # corner, and the route then changes between the two sides of the door.
        last = torch.linalg.vector_norm(way - point, dim=-1) < 1e-6
        inside = inside & last
        forward = torch.where(inside, -FORK_TURN * torch.ones_like(forward), forward)
        steer = torch.where(inside, -side, steer)
        # Near the point the car stops, so that it does not circle the point.
        arrived = torch.linalg.vector_norm(point - xy, dim=-1) < GO_STOP
        forward = torch.where(arrived, torch.zeros_like(forward), forward)
        return torch.stack((forward, steer, release), dim=-1)

    def _scene(self) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Return the robot position and heading, the subgoal crate and its drop point, the mask of
        the other present crates [E, N], and the holding flag."""
        env, sub = self.env, self._sub
        crate = env.crates[env._rows, sub.crate]
        others = (torch.arange(env.num_crates, device=env.device)[None, :] != sub.crate[:, None]) & env.crate_on
        return env.robot[:, :2], env.robot[:, 2], crate, sub.point, others, env.held >= 0

    def _detour(self, xy: Tensor, way: Tensor, active: Tensor, clearance: Tensor | float) -> Tensor:
        """Return `way`, or a point that goes round the first active crate or the first pillar on the
        straight path. `clearance` is the distance to keep from the centre of a crate."""
        env, cfg = self.env, self.env.cfg
        pillars = env.pillars.shape[1]
        discs = torch.cat((env.crates, env.pillars), dim=1)
        active = torch.cat((active & env.crate_on, torch.ones(env.num_envs, pillars, dtype=torch.bool, device=env.device)), dim=1)
        extra = torch.zeros(discs.shape[1], device=env.device)
        extra[env.num_crates :] = cfg.pillar_radius - cfg.crate_radius
        seg = way - xy
        rel = discs - xy[:, None, :]
        t = ((rel * seg[:, None, :]).sum(-1) / (seg * seg).sum(-1).clamp(min=1e-6)[:, None]).clamp(0.0, 1.0)
        away = xy[:, None, :] + t[..., None] * seg[:, None, :] - discs
        dist = torch.linalg.vector_norm(away, dim=-1)
        radius = torch.as_tensor(clearance, dtype=dist.dtype, device=env.device).expand(env.num_envs)[:, None] + extra
        block = active & (dist < radius) & (t > 0.02) & (t < 0.98)
        first = torch.where(block, t, torch.full_like(t, math.inf)).argmin(dim=1)
        # The side of the disc on which the path passes. A path through the centre goes left.
        left = unit(torch.stack((-seg[:, 1], seg[:, 0]), dim=-1), heading_vec(torch.zeros_like(seg[:, 0])))
        side = unit(away[env._rows, first], left)
        reach = DETOUR * radius[env._rows, first][:, None] * side
        limit = cfg.arena_half - env.body.radius - 0.05
        point = (discs[env._rows, first] + reach).clamp(-limit, limit)
        blocked = block.any(dim=1)
        if env.walls.shape[0]:
            # A point that a wall holds: go round the disc on its other side. With no free side, go straight.
            room = env.body.radius + 0.15
            other = (discs[env._rows, first] - reach).clamp(-limit, limit)
            free_point = env._wall_distance(point) >= room
            free_other = env._wall_distance(other) >= room
            point = torch.where(free_point[:, None], point, other)
            blocked = blocked & (free_point | free_other)
        return torch.where(blocked[:, None], point, way)

    def _unjam(self, action: Tensor) -> Tensor:
        """Return the action, or the action of an escape for a robot in a jam.

        Between walls and pillars a routine can press a crate against a thing with no end. A robot
        that moved less than 0.3 m in JAM_STEPS steps lets go of its crate and moves away for
        ESCAPE_STEPS steps, to the left and to the right in turn. It then comes back from another side."""
        env = self.env
        xy = env.robot[:, :2]
        start = env.step_count == 0
        fresh = start | (torch.linalg.vector_norm(xy - self._ref, dim=-1) > 0.3)
        self._ref = torch.where(fresh[:, None], xy, self._ref)
        self._still = torch.where(fresh, torch.zeros_like(self._still), self._still + 1)
        self._escape = torch.where(start, torch.zeros_like(self._escape), self._escape)
        self._jams = torch.where(start, torch.zeros_like(self._jams), self._jams)
        jam = (self._still >= JAM_STEPS) & (self._escape == 0)
        self._escape = torch.where(jam, torch.full_like(self._escape, ESCAPE_STEPS), self._escape)
        self._still = torch.where(jam, torch.zeros_like(self._still), self._still)
        self._jams = self._jams + jam.to(torch.long)
        side = torch.where(self._jams % 2 == 1, 1.0, -1.0)
        if env.body.drive == "omni":
            # Move round the anchor: the subgoal crate (CARRY, TAKE) or the point (GO). The way from
            # the anchor to the robot, turned by 100 degrees.
            sub = self._sub
            anchor = env.crates[env._rows, sub.crate]
            if bool((sub.kind == GO).any()):
                anchor = torch.where((sub.kind == GO)[:, None], sub.point, anchor)
            out = unit(xy - anchor, heading_vec(torch.zeros_like(side)))
            escape = torch.cat((0.6 * rotate(out, side * math.radians(100.0)), -torch.ones_like(side)[:, None]), dim=-1)
        elif env.body.handle == "tow":
            escape = torch.stack((torch.ones_like(side), 0.5 * side, -torch.ones_like(side)), dim=-1)
        elif env.body.drive == "car":
            # A wall can be behind the body or ahead of it: reverse and drive forward in turn.
            escape = torch.stack((-0.8 * side, 0.8 * torch.ones_like(side), -torch.ones_like(side)), dim=-1)
        else:
            escape = torch.stack((-0.8 * torch.ones_like(side), 0.8 * side, -torch.ones_like(side)), dim=-1)
        escaping = self._escape > 0
        self._escape = (self._escape - 1).clamp(min=0)
        out = torch.where(escaping[:, None], escape, action)
        kind = self._sub.kind
        calm = (kind == WAIT) | (kind == TAKE) | (kind == CUSTOM)
        if bool((kind == GO).any()):
            # A robot that stands at its GO point stands still on purpose. It is not in a jam.
            at_point = torch.linalg.vector_norm(self._sub.point - xy, dim=-1) < GO_STOP
            calm = calm | ((kind == GO) & at_point)
        if bool(calm.any()):
            # The jam rule is off in WAIT, TAKE, CUSTOM, and GO at the point. Its memory restarts in those rows.
            self._ref = torch.where(calm[:, None], xy, self._ref)
            self._still = torch.where(calm, torch.zeros_like(self._still), self._still)
            self._escape = torch.where(calm, torch.zeros_like(self._escape), self._escape)
            out = torch.where(calm[:, None], action, out)
        return out

    # ---- walls ----------------------------------------------------------------------------

    def _crosses(self, a: Tensor, b: Tensor, grow: Tensor | float) -> Tensor:
        """Return true where the straight line from a to b [..., 2] touches a wall that is `grow`
        [...] larger on each side."""
        walls = self.env.walls
        grow = torch.as_tensor(grow, dtype=a.dtype, device=a.device)[..., None, None]
        lo, hi = walls[:, :2] - grow, walls[:, 2:] + grow  # [..., W, 2]
        start, line = a[..., None, :], (b - a)[..., None, :]
        line = torch.where(line.abs() < 1e-9, torch.full_like(line, 1e-9), line)
        t0, t1 = (lo - start) / line, (hi - start) / line
        enter = torch.minimum(t0, t1).amax(dim=-1)
        leave = torch.maximum(t0, t1).amin(dim=-1)
        return ((enter <= leave) & (leave >= 0.0) & (enter <= 1.0)).any(dim=-1)

    def _room(self, points: Tensor) -> Tensor:
        """Return for each point [..., 2] how far each wall can grow on each side before it holds the
        point. `_crosses` grows a wall to a larger box, so this is the larger of the two distances
        along the axes, not the straight distance to the wall."""
        walls = self.env.walls
        gap = torch.maximum(walls[:, :2] - points[..., None, :], points[..., None, :] - walls[:, 2:])
        return gap.amax(dim=-1).amin(dim=-1)

    def _graph(self, clearance: float) -> tuple[Tensor, Tensor]:
        """Return the nodes [n, 2] and the length of the shortest way between each pair [n, n]. A
        node is a corner of a wall, moved out by `clearance` along both axes."""
        key = round(clearance, 3)
        if key not in self._graphs:
            env = self.env
            lo, hi = env.walls[:, :2] - clearance, env.walls[:, 2:] + clearance
            corners = torch.stack(
                (lo, torch.stack((lo[:, 0], hi[:, 1]), dim=-1), torch.stack((hi[:, 0], lo[:, 1]), dim=-1), hi), dim=1
            ).reshape(-1, 2)
            in_arena = corners.abs().amax(dim=-1) <= env.cfg.arena_half - clearance
            nodes = corners[in_arena & (env._wall_distance(corners) >= clearance - 1e-4)]
            n = nodes.shape[0]
            a, b = nodes[:, None, :].expand(n, n, 2), nodes[None, :, :].expand(n, n, 2)
            length = torch.linalg.vector_norm(a - b, dim=-1)
            way = torch.where(self._crosses(a, b, clearance - VIEW_MARGIN), torch.full_like(length, math.inf), length)
            for k in range(n):  # the shortest way through each node k in turn
                way = torch.minimum(way, way[:, k, None] + way[None, k, :])
            self._graphs[key] = (nodes, way)
        return self._graphs[key]

    def _route(self, xy: Tensor, goal: Tensor, clearance: float) -> Tensor:
        """Return the next point on the way from xy to goal [E, 2] round the walls: the goal when the
        straight line is free, else the node with the shortest way. With no wall it is the goal."""
        env = self.env
        if env.walls.shape[0] == 0:
            return goal
        nodes, way = self._graph(clearance)
        n = nodes.shape[0]
        if n == 0:
            return goal
        # A robot or a goal that is near a wall is seen with the clearance that it has itself.
        view = clearance - VIEW_MARGIN
        near_xy = (self._room(xy) - 0.05).clamp(max=view)
        near_goal = (self._room(goal) - 0.05).clamp(max=view)
        direct = ~self._crosses(xy, goal, torch.minimum(near_xy, near_goal))
        node = nodes[None, :, :].expand(env.num_envs, n, 2)
        first = xy[:, None, :].expand(-1, n, -1)
        last = goal[:, None, :].expand(-1, n, -1)
        inf = torch.full((env.num_envs, n), math.inf, device=env.device)
        to_node = torch.where(self._crosses(first, node, near_xy[:, None].expand(-1, n)), inf, torch.linalg.vector_norm(first - node, dim=-1))
        to_goal = torch.where(self._crosses(node, last, near_goal[:, None].expand(-1, n)), inf, torch.linalg.vector_norm(last - node, dim=-1))
        total = to_node + (way[None, :, :] + to_goal[:, None, :]).amin(dim=-1)
        best = total.argmin(dim=1)
        found = torch.isfinite(total.amin(dim=1))
        return torch.where((direct | ~found)[:, None], goal, nodes[best])

    def _route_held(self, xy: Tensor, goal: Tensor, holding: Tensor) -> Tensor:
        """Return `_route` with the clearance of a robot with a crate where `holding` is true."""
        if self.env.walls.shape[0] == 0:
            return goal
        return torch.where(holding[:, None], self._route(xy, goal, self._clear_hold), self._route(xy, goal, self._clear_free))

    def _goto(self, xy: Tensor, theta: Tensor, way: Tensor) -> tuple[Tensor, Tensor]:
        """Forward speed and turn for a body with a heading that goes to a point."""
        line = way - xy
        dist = torch.linalg.vector_norm(line, dim=-1)
        err = wrap(torch.atan2(line[:, 1], line[:, 0]) - theta)
        # Drive in an arc: full speed when the point is ahead, no speed when it is at the side.
        forward = (dist / 0.5).clamp(max=1.0) * torch.cos(err).clamp(min=0.0) ** 2
        return forward, (2.5 * err).clamp(-1.0, 1.0)

    # ---- grip -----------------------------------------------------------------------------

    def _grip(self) -> Tensor:
        env = self.env
        body, cfg = env.body, env.cfg
        xy, theta, crate, bay, others, holding = self._scene()
        clear_free = body.radius + cfg.crate_radius + 0.2
        clear_hold = clear_free + 2 * cfg.crate_radius
        clearance = torch.where(holding, clear_hold, clear_free)
        to_bay = torch.linalg.vector_norm(crate - bay, dim=-1)
        in_range = torch.linalg.vector_norm(crate - env.handle_point(), dim=-1) <= body.catch - 0.03
        hold = torch.where(holding, to_bay >= RELEASE_AT, in_range).to(torch.float32) * 2 - 1

        if body.drive == "omni":
            # With a crate, the robot moves by the vector that brings the crate to its bay.
            goal = torch.where(holding[:, None], xy + bay - crate, crate)
            if env.walls.shape[0]:
                # With a crate, the way is that of the point between the body and the crate, so that
                # both keep the clearance from a wall.
                mid = torch.where(holding[:, None], xy + self._mid * (crate - xy), xy)
                routed = xy + self._route_held(mid, mid + goal - xy, holding) - mid
            else:
                routed = goal
            way = self._detour(xy, routed, others, clearance)
            line = way - xy
            dist = torch.linalg.vector_norm(line, dim=-1, keepdim=True)
            vel = line / dist.clamp(min=1e-6) * (dist / 0.3).clamp(max=1.0)
            return torch.cat((vel, hold[:, None]), dim=-1)

        # A body with a heading. The crate sits at the grip point, ahead of the centre.
        offset = torch.where(holding[:, None], env.hold_offset, torch.tensor([body.reach, 0.0], device=env.device))
        arm = torch.linalg.vector_norm(offset, dim=-1)
        arm_angle = torch.atan2(offset[:, 1], offset[:, 0])
        goal = torch.where(holding[:, None], bay, crate)
        way = self._detour(xy, self._route_held(xy, goal, holding), others, clearance)
        direct = (way == goal).all(dim=-1)
        if body.drive == "car":
            forward, steer = self._fork(xy, theta, way, direct, offset, holding)
            return torch.stack((forward, steer, hold), dim=-1)
        line = goal - xy
        dist = torch.linalg.vector_norm(line, dim=-1)
        err = wrap(torch.atan2(line[:, 1], line[:, 0]) - arm_angle - theta)
        gate = torch.where(holding, 0.3, 0.4)
        forward = torch.where(err.abs() < gate, ((dist - arm) / 0.4).clamp(-1.0, 1.0), torch.zeros_like(dist))
        turn = (2.5 * err).clamp(-1.0, 1.0)
        far_forward, far_turn = self._goto(xy, theta, way)
        forward = torch.where(direct, forward, far_forward)
        turn = torch.where(direct, turn, far_turn)
        return torch.stack((forward, turn, hold), dim=-1)

    def _fork(self, xy: Tensor, theta: Tensor, way: Tensor, direct: Tensor, offset: Tensor, holding: Tensor) -> tuple[Tensor, Tensor]:
        """Forward speed and steering for a body with the drive of a car and a grip at the front.

        The body cannot turn on the spot. It steers the hold point, which moves as a steered front
        wheel does. A forward arc does not reach a point inside the turn circle: the body then
        reverses with the steering at the other limit, and its front swings to the point."""
        env = self.env
        body, cfg = env.body, env.cfg
        ahead = heading_vec(theta)
        left = torch.stack((-ahead[:, 1], ahead[:, 0]), dim=-1)
        point = xy + rotate(offset, theta)
        line = way - point
        gap = torch.linalg.vector_norm(line, dim=-1)
        bearing = wrap(torch.atan2(line[:, 1], line[:, 0]) - theta)
        # The hold point (a, b), in wheel bases, moves along the bearing when tan(steering) is t.
        a, b = offset[:, 0] / cfg.wheel_base, offset[:, 1] / cfg.wheel_base
        t = torch.sin(bearing) / (a * torch.cos(bearing) + b * torch.sin(bearing)).clamp(min=0.05)
        steer = torch.atan(t) / body.turn
        in_reach = steer.abs() <= 1.0
        side = torch.where(bearing >= 0, 1.0, -1.0)
        centre = xy + (side * cfg.wheel_base / math.tan(body.turn))[:, None] * left
        circle = torch.linalg.vector_norm(point - centre, dim=-1)
        inside = torch.linalg.vector_norm(way - centre, dim=-1) < circle + FORK_ROOM
        forward = torch.where(in_reach, (gap / 0.4).clamp(0.2, 1.0), torch.where(inside, -FORK_TURN, FORK_TURN))
        steer = torch.where(in_reach, steer, torch.where(inside, -side, side))
        # A point of a way round a wall, a pillar, or a crate is a point for the centre of the body.
        # The centre drives forward to it, as the car does.
        to_way = way - xy
        err = wrap(torch.atan2(to_way[:, 1], to_way[:, 0]) - theta)
        forward = torch.where(direct, forward, torch.where(err.abs() < 1.0, 1.0, FORK_TURN))
        steer = torch.where(direct, steer, (2.0 * err).clamp(-1.0, 1.0))
        # A crate in its bay just ahead of a body with no crate, for example the crate that the body
        # released. A forward arc from here pushes it out of the bay. The body reverses, and its
        # front swings to the side of the point, so that the crate leaves the way.
        count = env.num_crates
        rel = rotate(env.crates - xy[:, None, :], -theta[:, None].expand(-1, count))
        width = body.radius + cfg.crate_radius + 0.1
        near = self._sub.settled & (rel[..., 0] > 0) & (rel[..., 0] < FORK_BACK) & (rel[..., 1].abs() < width)
        back = near.any(dim=1) & ~holding & (forward > 0)
        swing = -torch.where(torch.where(direct, bearing, err) >= 0, 1.0, -1.0)
        forward = torch.where(back, -FORK_TURN * torch.ones_like(forward), forward)
        steer = torch.where(back, swing, steer)
        return forward, steer

    # ---- tow ------------------------------------------------------------------------------

    def _tow(self) -> Tensor:
        env = self.env
        body, cfg = env.body, env.cfg
        xy, theta, crate, bay, _, holding = self._scene()
        ahead = heading_vec(theta)
        to_bay = torch.linalg.vector_norm(crate - bay, dim=-1)
        in_range = torch.linalg.vector_norm(crate - env.handle_point(), dim=-1) <= body.catch - 0.05
        hold = torch.where(holding, to_bay >= TOW_RELEASE, in_range).to(torch.float32) * 2 - 1

        # Without a crate: bring the back to the crate. Turn by driving forward, then reverse.
        line = crate - xy
        dist = torch.linalg.vector_norm(line, dim=-1)
        rear_err = wrap(torch.atan2(line[:, 1], line[:, 0]) - theta - math.pi)
        backing = rear_err.abs() < 0.6
        free_forward = torch.where(backing, -((dist - 0.6) / 0.5).clamp(0.15, 1.0), torch.ones_like(dist))
        free_steer = torch.where(backing, (-2.0 * rear_err).clamp(-1.0, 1.0), torch.sign(rear_err))
        if env._static:
            # Round a wall or a pillar the car drives forward to the next point of the way.
            no_crate = torch.zeros(env.num_envs, env.num_crates, dtype=torch.bool, device=env.device)
            way = self._detour(xy, self._route(xy, crate, self._clear_free), no_crate, body.radius + cfg.crate_radius + 0.2)
            far = (way != crate).any(dim=-1)
            line = way - xy
            err = wrap(torch.atan2(line[:, 1], line[:, 0]) - theta)
            free_forward = torch.where(far, torch.ones_like(dist), free_forward)
            free_steer = torch.where(far, (2.0 * err).clamp(-1.0, 1.0), free_steer)

        # With a crate: drive forward through the bay, to the point where the crate is on the bay.
        behind = body.reach + cfg.tow_link
        limit = cfg.arena_half - body.radius - 0.05
        point = (bay + behind * unit(bay - crate, ahead)).clamp(-limit, limit)
        if env._static:
            point = self._tow_point(xy, crate, bay, point, behind, limit)
        line = point - xy
        err = wrap(torch.atan2(line[:, 1], line[:, 0]) - theta)
        tow_forward = (torch.linalg.vector_norm(line, dim=-1) / 0.5).clamp(0.3, 1.0)
        tow_steer = (2.0 * err).clamp(-1.0, 1.0)

        forward = torch.where(holding, tow_forward, free_forward)
        steer = torch.where(holding, tow_steer, free_steer)
        return torch.stack((forward, steer, hold), dim=-1)

    def _tow_point(self, xy: Tensor, crate: Tensor, bay: Tensor, point: Tensor, behind: float, limit: float) -> Tensor:
        """Return the point that the car with a crate drives to, with walls and pillars.

        `point` lies past the bay on the line from the crate through the bay. When a wall holds it,
        the direction turns in the steps of TOW_TURNS until the point is free. For a turned point
        the car first drives over the bay, so that the crate follows through the bay."""
        env = self.env
        turns = torch.tensor(TOW_TURNS, device=env.device) * (math.pi / 180.0)
        base = (point - bay)[:, None, :].expand(-1, turns.shape[0], -1)
        cands = bay[:, None, :] + rotate(base, turns[None, :].expand(env.num_envs, -1))
        room = env.body.radius + 0.15
        ok = (cands.abs().amax(dim=-1) <= limit) & (env._wall_distance(cands) >= room)
        pick = ok.to(torch.float32).argmax(dim=1)  # the first free point, or the point of no turn
        turned = pick > 0
        to_car = torch.linalg.vector_norm(xy - bay, dim=-1)
        to_crate = torch.linalg.vector_norm(crate - bay, dim=-1)
        before_bay = turned & (to_car >= 0.4) & (to_crate - to_car >= 0.5)
        goal = torch.where(before_bay[:, None], bay, cands[env._rows, pick])
        no_crate = torch.zeros(env.num_envs, env.num_crates, dtype=torch.bool, device=env.device)
        return self._detour(xy, self._route(xy, goal, self._clear_hold), no_crate, self._clear_hold + env.cfg.crate_radius)
