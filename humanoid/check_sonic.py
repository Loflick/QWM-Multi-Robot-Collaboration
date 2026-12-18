"""Checks of the SONIC port on the Unitree G1 in MuJoCo. These are checks of the setup and not results.

check_sonic.py <check> --sonic <folder> [--out <folder>]
  stress  20 random command sequences of 60 s each. Fails if the robot falls one time.
  reach   24 random hand points, half of them in a squat. Fails if the robot falls or the median error is above 2 cm.
  film    Walk to two places, reach with both hands, squat, stand up. With --out: film.mp4 and sheet.jpg (MUJOCO_GL=egl).
<folder> holds GR00T-WholeBodyControl (the source) and models (the files of huggingface.co/nvidia/GEAR-SONIC).
Exit code 1: the check fails.
"""
import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

from arms import Arms
from sonic import HZ, PHYSICS, Body, Command, Sonic

SCENE = "GR00T-WholeBodyControl/gear_sonic/data/robot_model/model_data/g1/scene_43dof.xml"
FALLEN, NEAR, FPS = 0.3, 0.3, 25  # metres: pelvis height, distance to a goal; frames per second
TURN = 0.17                       # rad: the robot gets a new direction when the goal is this far from the old one


class Robot:
    """The G1 in its scene with SONIC. One call of `step` is one control step."""

    def __init__(self, sonic: Sonic, m: mujoco.MjModel, yaw: float = 0.0, place=(0.0, 0.0)):
        self.m, self.d, self.body, self.sonic = m, mujoco.MjData(m), Body(m), sonic
        self.d.qpos[:2] = place
        self.d.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.body.stand(self.d)
        mujoco.mj_forward(m, self.d)
        sonic.reset(self.d, self.body)
        self.arms = Arms(m, self.body)

    def step(self, command: Command, hands=None) -> bool:
        """Move one control step. Return False when the robot is down."""
        target = self.sonic.targets(self.d, command, None if hands is None else self.arms.solve(self.d, hands))
        for _ in range(PHYSICS):
            self.body.push(self.d, target)
            mujoco.mj_step(self.m, self.d)
        return bool(self.d.qpos[2] > FALLEN)


def load(folder: Path) -> tuple[Sonic, mujoco.MjModel]:
    spec = mujoco.MjSpec.from_file(str(folder / SCENE))
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 640, 480
    m = spec.compile()
    m.opt.timestep = 1 / (HZ * PHYSICS)
    return Sonic(folder / "models"), m


def way(angle: float) -> tuple[float, float]:
    return float(np.cos(angle)), float(np.sin(angle))


def stress(sonic: Sonic, m: mujoco.MjModel, out: Path | None) -> bool:
    falls, start = 0, time.time()
    for seed in range(20):
        rng = np.random.default_rng(seed)
        robot, up = Robot(sonic, m, rng.uniform(-np.pi, np.pi)), True
        for _ in range(12):
            mode = str(rng.choice(["idle", "slow_walk", "walk", "walk", "careful", "carry", "squat"]))
            face = rng.uniform(-np.pi, np.pi)
            move = face if rng.random() < 0.7 else rng.uniform(-np.pi, np.pi)
            still = mode in ("idle", "squat")
            command = Command(mode, (0.0, 0.0) if still else way(move), way(face),
                              height=float(rng.uniform(0.45, 0.75)) if mode == "squat" else -1.0)
            up = up and all(robot.step(command) for _ in range(5 * HZ))
        if not up:
            falls += 1
            print(f"seed {seed}: fell at {robot.d.time:.1f} s")
    print(f"{falls} falls in 20 sequences of 60 s; {time.time() - start:.0f} s of wall time")
    return falls == 0


def reach(sonic: Sonic, m: mujoco.MjModel, out: Path | None) -> bool:
    rng, errors, falls = np.random.default_rng(0), [], 0
    for trial in range(12):
        robot, low = Robot(sonic, m), trial % 2 == 1
        up = all(robot.step(Command()) for _ in range(HZ))
        feet = np.array([*robot.d.qpos[:2], -0.2 if low else 0.0])
        points = [feet + [rng.uniform(0.25, 0.42), side * rng.uniform(0.05, 0.35), rng.uniform(0.75, 1.15)]
                  for side in (1, -1)]
        command = Command("squat", height=0.55) if low else Command()
        up = up and all(robot.step(command, points) for _ in range(5 * HZ))
        falls += not up
        error = [100 * float(np.linalg.norm(robot.arms.palm(robot.d, i) - p)) for i, p in enumerate(points)]
        errors += error
        print(f"{command.mode:6s} left {error[0]:5.1f} cm  right {error[1]:5.1f} cm")
    print(f"{falls} falls; median error {np.median(errors):.1f} cm; {sum(e < 3 for e in errors)} of 24 below 3 cm")
    return falls == 0 and bool(np.median(errors) < 2)


def film(sonic: Sonic, m: mujoco.MjModel, out: Path | None) -> bool:
    robot, frames, marks = Robot(sonic, m), [], []
    render, d = (mujoco.Renderer(m, 480, 640) if out else None), robot.d

    def act(command: Command, hands=None) -> bool:
        up = robot.step(command, hands)
        if render and len(frames) < d.time * FPS:
            view = mujoco.MjvCamera()
            view.lookat[:], view.distance, view.azimuth, view.elevation = [*d.qpos[:2], 0.7], 3.2, 140, -15
            render.update_scene(d, camera=view)
            outside = render.render().copy()
            render.update_scene(d, camera="head_camera")
            frames.append(np.concatenate([outside, render.render()], axis=1))
        return up

    def mark(name: str) -> None:
        marks.append(len(frames) - 1)
        print(f"{d.time:5.1f} s  {name}")

    for goal in (np.array([2.0, 0.5]), np.array([2.5, -1.5])):
        toward = None
        while np.linalg.norm(goal - d.qpos[:2]) > NEAR:
            gap = (goal - d.qpos[:2]) / np.linalg.norm(goal - d.qpos[:2])
            # Each new direction starts a new plan, and ten plans in one second make the walk 50% faster.
            if toward is None or np.dot(gap, toward) < np.cos(TURN):
                toward = (float(gap[0]), float(gap[1]))
            if not act(Command("walk", toward, toward)) or d.time > 60:
                print(f"did not reach {goal}; stopped at {d.time:.1f} s")
                return False
        mark(f"at the goal {goal}")
    facing = toward
    ok = all(act(Command(face=facing)) for _ in range(2 * HZ))
    front, left = np.array([*facing, 0.0]), np.array([-facing[1], facing[0], 0.0])
    for command, height, name in ((Command(face=facing), 1.1, "both hands at the points"),
                                  (Command("squat", face=facing, height=0.5), 0.6, "squat, both hands at the points")):
        feet = np.array([*d.qpos[:2], 0.0])
        points = [feet + 0.35 * front + side * 0.15 * left + [0, 0, height] for side in (1, -1)]
        ok = ok and all(act(command, points) for _ in range(5 * HZ))
        errors = [100 * float(np.linalg.norm(robot.arms.palm(d, i) - p)) for i, p in enumerate(points)]
        mark(f"{name}; errors {errors[0]:.1f} and {errors[1]:.1f} cm")
        ok = ok and max(errors) < 5
    ok = ok and all(act(Command(face=facing)) for _ in range(3 * HZ)) and d.qpos[2] > 0.7
    mark("stands again")
    if out:
        import imageio.v2 as imageio
        out.mkdir(parents=True, exist_ok=True)
        imageio.mimwrite(out / "film.mp4", frames, fps=FPS)
        imageio.imwrite(out / "sheet.jpg", np.concatenate([frames[i][::2, ::2] for i in marks]), quality=85)
    return bool(ok)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    checks = dict(stress=stress, reach=reach, film=film)
    p.add_argument("check", choices=checks)
    p.add_argument("--sonic", type=Path, required=True)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    ok = checks[a.check](*load(a.sonic), a.out)
    print("pass" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
