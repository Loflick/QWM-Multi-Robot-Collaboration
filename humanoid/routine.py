"""The task "Routine" for the humanoid, and a check that its body can do it.

A light turns on. The robot then presses 12 buttons in an order that only the person knows, and goes back to the mat.
Six posts stand around the mat, each with one button: two low, two middle, two high. A low one needs a squat. A press is
real contact: the hand moves the button 1.5 cm. A button out of order ends the attempt. The same button counts again only
after the robot was 0.8 m away from it.

This file has the world and a script that knows the order and the exact places. The script measures the body alone: it is
the upper limit for each robot that learns. It is a check and not a result.

Usage: routine.py --sonic <folder> [--scenes 10] [--steps 12] [--out <folder>]   (--out needs MUJOCO_GL=egl)
"""
import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

from check_sonic import FPS, SCENE, Robot
from sonic import HZ, PHYSICS, Command, Sonic

POSTS = {"red": (0.85, 0.15, 0.15), "green": (0.15, 0.7, 0.25), "blue": (0.2, 0.35, 0.9), "yellow": (0.95, 0.8, 0.1),
         "white": (0.95, 0.95, 0.95), "purple": (0.55, 0.2, 0.75)}
HEIGHTS = {"low": 0.62, "middle": 0.90, "high": 1.15}
PRESSED, MAT, LIMIT = 0.015, 0.35, 25.0  # metres of button travel; radius of the mat; seconds for one walk
WAIT = 0.20                              # metres to the right of the pelvis: the waiting hand
TRIES = 3                                # at one button
LEAVE = 0.8                              # metres: at this distance the last button can count again
STAND_OFF, SIDE = 0.38, 0.14             # metres from the button to the pelvis: away from the post, and to the left
SQUAT_OFF = 0.20                         # the same before a squat, because a squat moves the pelvis back by 0.25 m


class World:
    """The scene and the rules. `update` follows the physics; `done` and `failed` are the state of the attempt."""

    def __init__(self, sonic_folder: Path, seed: int, steps: int):
        rng = np.random.default_rng(seed)
        spec = mujoco.MjSpec.from_file(str(sonic_folder / SCENE))
        spec.visual.global_.offwidth, spec.visual.global_.offheight = 640, 480
        spec.worldbody.add_geom(name="mat", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[MAT, 0.002, 0], rgba=[0.8, 0.8, 0.8, 1],
                                contype=0, conaffinity=0)
        spec.worldbody.add_geom(name="light", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.12, 0, 0], pos=[0, 0, 2.6],
                                rgba=[0.2, 0.2, 0.2, 1], contype=0, conaffinity=0)
        turn, self.angle, self.height = rng.uniform(-np.pi, np.pi), {}, {}
        for i, color in enumerate(str(c) for c in rng.permutation(list(POSTS))):
            self.angle[color], self.height[color] = turn + i * np.pi / 3 + rng.uniform(-0.15, 0.15), list(HEIGHTS)[i % 3]
            self._add_post(spec, color, self.angle[color], rng.uniform(1.7, 2.2), HEIGHTS[self.height[color]])
        self.m = spec.compile()
        self.m.opt.timestep = 1 / (HZ * PHYSICS)
        self.names = list(POSTS)
        self.travel = np.array([self.m.joint(c).qposadr[0] for c in self.names])
        self.order: list[str] = []
        while len(self.order) < steps:
            color = self.names[rng.integers(len(self.names))]
            if not self.order or self.order[-1] != color:
                self.order.append(color)
        self.at, self.failed, self.last = 0, "", ""

    @staticmethod
    def _add_post(spec: mujoco.MjSpec, color: str, angle: float, far: float, height: float) -> None:
        post = spec.worldbody.add_body(pos=[far * np.cos(angle), far * np.sin(angle), 0],
                                       quat=[np.cos(angle / 2), 0, 0, np.sin(angle / 2)])
        post.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.03, 0.07, height / 2 + 0.04], pos=[0.05, 0, height / 2 + 0.04],
                      rgba=[*(0.6 * np.array(POSTS[color])), 1])  # the camera at the head often sees only the post
        button = post.add_body(name=color, pos=[-0.02, 0, height])
        button.add_joint(name=color, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0], range=[0, 0.03],
                         limited=mujoco.mjtLimited.mjLIMITED_TRUE, stiffness=150, damping=8, armature=0.05)
        button.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.015, 0.06, 0.05], rgba=[*POSTS[color], 1], mass=0.1)

    def update(self, d: mujoco.MjData) -> None:
        """Read the buttons after each control step."""
        if self.last and np.linalg.norm(d.body(self.last).xpos[:2] - d.qpos[:2]) > LEAVE:
            self.last = ""
        for i in np.flatnonzero(d.qpos[self.travel] > PRESSED):
            color = self.names[i]
            if color == self.last:
                continue
            if self.at < len(self.order) and color == self.order[self.at]:
                self.at, self.last = self.at + 1, color
            else:
                self.failed = self.failed or f"pressed {color} at step {self.at + 1}"

    def done(self, d: mujoco.MjData) -> bool:
        return not self.failed and self.at == len(self.order) and np.linalg.norm(d.qpos[:2]) < MAT


class Script:
    """Moves the robot with exact knowledge of the scene. Each method returns when the motion ends or the attempt fails."""

    def __init__(self, world: World, robot: Robot, film=None):
        self.w, self.r, self.film, self.reason, self.face = world, robot, film, "", (1.0, 0.0)
        self.misses = 0
        self.ready: float | None = None  # height at which the right hand waits in front of the body

    def run(self) -> bool:
        ok = self.hold(1.0)
        self.w.m.geom("light").rgba = [1, 0.95, 0.3, 1]
        for color in self.w.order:
            ok = ok and self.visit(color)
        ok = ok and self.go(np.zeros(2), None, MAT / 2)
        return bool(ok and self.w.done(self.r.d))

    def tick(self, command: Command, hands=None) -> bool:
        if hands is None and self.ready is not None:
            x, y = self.face
            hands = (None, np.array([*self.r.d.qpos[:2], self.ready]) + [0.25 * x + WAIT * y, 0.25 * y - WAIT * x, 0.0])
        if not self.r.step(command, hands):
            self.reason = f"fell at step {self.w.at + 1}"
            return False
        self.w.update(self.r.d)
        if self.film:
            self.film(self.r.d)
        self.reason = self.w.failed or self.reason
        return not self.w.failed

    def hold(self, seconds: float, hands=None, mode="idle", height=-1.0) -> bool:
        return all(self.tick(Command(mode, face=self.face, height=height), hands) for _ in range(int(seconds * HZ)))

    def go(self, goal: np.ndarray, face: tuple[float, float] | None, near: float) -> bool:
        """Walk to a place. Far away the robot faces its way. Near the place it turns to `face` and steps sideways."""
        d, end, move = self.r.d, self.r.d.time + LIMIT, None
        while (gap := np.linalg.norm(goal - d.qpos[:2])) > near:
            if d.time > end:
                self.reason = f"no arrival at step {self.w.at + 1}: {gap:.2f} m away"
                return False
            to = (goal - d.qpos[:2]) / gap
            if move is None or np.dot(to, move) < np.cos(0.17 if gap > 0.4 else 0.5):
                move = (float(to[0]), float(to[1]))
            close = gap < 0.6 and face is not None
            self.face = face if close else move
            # Below about 0.3 m/s the robot can step in place for ever. At 0.8 m/s it walks in circles around a near goal.
            if not self.tick(Command("slow_walk" if gap < 0.6 else "walk", move, self.face, speed=0.4 if gap < 0.6 else 0.8)):
                return False
        return True

    def visit(self, color: str) -> bool:
        """Press a button. After a miss, go back with the hand down and try again."""
        for _ in range(TRIES):
            if self.press(color):
                return True
            if self.w.failed or self.reason.startswith("fell"):
                return False
            self.misses, self.ready, back = self.misses + 1, None, (-self.face[0], -self.face[1])
            if not all(self.tick(Command("slow_walk", back, self.face, speed=0.35)) for _ in range(2 * HZ)):
                return False
        return False

    def press(self, color: str) -> bool:
        d, w = self.r.d, self.w
        angle, height = w.angle[color], w.height[color]
        out, left = np.array([np.cos(angle), np.sin(angle)]), np.array([-np.sin(angle), np.cos(angle)])
        button = d.body(color).xpos.copy()
        away = SQUAT_OFF if height == "low" else STAND_OFF
        place, face = button[:2] - away * out + SIDE * left, (float(out[0]), float(out[1]))
        before, forward = w.at, np.array([*out, 0.0])
        mode, low = ("squat", 0.55) if height == "low" else ("idle", -1.0)
        # Stop in front of the post, lift the hand, and then come close slowly. A swinging arm would touch a button.
        ok, self.face = self.go(place - (0.85 - away) * out, None, 0.25), face
        ok = ok and self.hold(1.0)
        self.ready = float(button[2])
        ok, tries = ok and self.hold(1.0), 0
        # The robot walks on for some centimetres after the stop, so it corrects up to four times.
        while ok and tries < 4 and np.linalg.norm(place - d.qpos[:2]) > 0.05:
            ok, tries = self.go(place, face, 0.07) and self.hold(0.8), tries + 1
        ok = ok and self.hold(1.2, (None, button - 0.14 * forward), mode, low)
        for k in range(int(3 * HZ)):  # push slowly until the button counts
            ok = ok and self.tick(Command(mode, face=face, height=low), (None, button + (-0.14 + 0.10 * k / HZ) * forward))
            if not ok or w.at > before:
                break
        if ok and w.at == before:
            self.reason = f"missed {color} {height} at step {before + 1}"
            return False
        ok = ok and self.hold(0.6, (None, button - 0.18 * forward), mode, low) and self.hold(0.8)
        back = (-face[0], -face[1])
        ok = ok and all(self.tick(Command("slow_walk", back, face, speed=0.35)) for _ in range(int(1.5 * HZ)))
        self.ready = None
        return ok and self.hold(0.5)


class Film:
    """Takes a picture from above and from the head at a fixed rate."""

    def __init__(self, m: mujoco.MjModel):
        self.render, self.frames = mujoco.Renderer(m, 480, 640), []

    def __call__(self, d: mujoco.MjData) -> None:
        if len(self.frames) >= d.time * FPS:
            return
        view = mujoco.MjvCamera()
        view.lookat[:], view.distance, view.azimuth, view.elevation = [0, 0, 0.7], 6.0, 90, -35
        self.render.update_scene(d, camera=view)
        outside = self.render.render().copy()
        self.render.update_scene(d, camera="head_camera")
        self.frames.append(np.concatenate([outside, self.render.render()], axis=1))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sonic", type=Path, required=True)
    p.add_argument("--scenes", type=int, default=10)
    p.add_argument("--first", type=int, default=0, help="seed of the first scene")
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--out", type=Path, help="write a film of the first scene")
    a = p.parse_args()
    sonic, good = Sonic(a.sonic / "models"), 0
    for seed in range(a.first, a.first + a.scenes):
        start, world = time.time(), World(a.sonic, seed, a.steps)
        film = Film(world.m) if a.out and seed == a.first else None
        script = Script(world, Robot(sonic, world.m), film)
        ok = script.run()
        good += ok
        print(f"scene {seed}: {'done' if ok else 'FAILED'}  {world.at} of {a.steps} presses  "
              f"{script.misses} misses  {script.r.d.time:.0f} s  {'' if ok else script.reason}  ({time.time() - start:.0f} s of wall time)", flush=True)
        if film:
            import imageio.v2 as imageio
            a.out.mkdir(parents=True, exist_ok=True)
            imageio.mimwrite(a.out / "routine.mp4", film.frames, fps=FPS)
    print(f"{good} of {a.scenes} whole routines")
    return 0 if good == a.scenes else 1


if __name__ == "__main__":
    sys.exit(main())
