"""First check of the humanoid setup: the Unitree G1 walks through goals in MuJoCo and saves what it sees.

The legs use the ready policy of unitree_rl_gym (BSD-3). The observation and the gains follow its
deploy_mujoco.py and g1.yaml. A simple rule turns a goal into a walking command. No learning happens here.

Usage: demo_walk.py --gym <unitree_rl_gym folder> --goals '3,1 0,2' [--seconds 40] [--out <folder>]
With --out the script renders (MUJOCO_GL=egl) and writes ego.png and walk.mp4. Exit code 1: a goal is not
reached or the robot falls.
"""
import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
import yaml

REACHED, FALLEN = 0.3, 0.5  # metres: distance to the goal, height of the pelvis
SPEED, TURN = 0.6, 0.8      # limits of the walking command: m/s, rad/s
PERIOD, FPS = 0.8, 25       # seconds of one walking cycle, frames per second of the video


def load_model(gym: Path) -> mujoco.MjModel:
    """Return the G1 scene with a camera at the head. The 12-joint model has no camera."""
    spec = mujoco.MjSpec.from_file(str(gym / "resources/robots/g1_description/scene.xml"))
    # The camera looks along +x of the pelvis, 20 degrees down. A MuJoCo camera looks along its own -z.
    down = np.deg2rad(20)
    spec.body("pelvis").add_camera(name="ego", pos=[0.12, 0, 0.45], fovy=70,
                                   xyaxes=[0, -1, 0, np.sin(down), 0, np.cos(down)])
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 640, 480
    return spec.compile()


def heading(quat: np.ndarray) -> float:
    w, x, y, z = quat
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def command(place: np.ndarray, yaw: float, goal: np.ndarray) -> np.ndarray:
    """Return forward speed, side speed, and turn rate toward the goal. The robot turns first when it faces away."""
    way = goal - place
    error = (np.arctan2(way[1], way[0]) - yaw + np.pi) % (2 * np.pi) - np.pi
    forward = SPEED * max(0.0, np.cos(error)) if abs(error) < 1.0 else 0.0
    return np.array([forward, 0.0, np.clip(1.5 * error, -TURN, TURN)], dtype=np.float32)


class Legs:
    """The ready walking policy: a command in, joint targets out, at 50 Hz."""

    def __init__(self, gym: Path):
        self.c = yaml.safe_load((gym / "deploy/deploy_mujoco/configs/g1.yaml").read_text())
        self.policy = torch.jit.load(str(gym / "deploy/pre_train/g1/motion.pt"), map_location="cpu")
        self.rest = np.array(self.c["default_angles"], dtype=np.float32)
        self.action = np.zeros(12, dtype=np.float32)

    def targets(self, d: mujoco.MjData, cmd: np.ndarray) -> np.ndarray:
        w, x, y, z = d.qpos[3:7]
        gravity = [2 * (w * y - x * z), -2 * (y * z + w * x), 1 - 2 * (w * w + z * z)]
        phase = 2 * np.pi * (d.time % PERIOD) / PERIOD
        obs = np.concatenate([d.qvel[3:6] * self.c["ang_vel_scale"], gravity, cmd * self.c["cmd_scale"],
                              (d.qpos[7:] - self.rest) * self.c["dof_pos_scale"], d.qvel[6:] * self.c["dof_vel_scale"],
                              self.action, [np.sin(phase), np.cos(phase)]]).astype(np.float32)
        with torch.no_grad():
            self.action = self.policy(torch.from_numpy(obs)[None]).numpy().squeeze()
        return self.action * self.c["action_scale"] + self.rest


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gym", type=Path, required=True)
    p.add_argument("--goals", default="3,1", help="x,y in metres, one after the other, as one text: '3,1 0,2'")
    p.add_argument("--seconds", type=float, default=40.0)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    goals = [np.array([float(v) for v in g.split(",")]) for g in a.goals.split()]
    torch.set_num_threads(1)
    m, legs = load_model(a.gym), Legs(a.gym)
    d = mujoco.MjData(m)
    m.opt.timestep, every = legs.c["simulation_dt"], legs.c["control_decimation"]
    kp, kd = np.array(legs.c["kps"]), np.array(legs.c["kds"])
    target, at, frames = legs.rest.copy(), 0, []
    render = mujoco.Renderer(m, 480, 640) if a.out else None
    for step in range(int(a.seconds / m.opt.timestep)):
        d.ctrl[:] = (target - d.qpos[7:]) * kp - d.qvel[6:] * kd
        mujoco.mj_step(m, d)
        if d.qpos[2] < FALLEN:
            print(f"fell at {d.time:.1f} s on the way to goal {at + 1}")
            break
        if (step + 1) % every == 0:
            target = legs.targets(d, command(d.qpos[:2], heading(d.qpos[3:7]), goals[at]))
            if np.linalg.norm(goals[at] - d.qpos[:2]) < REACHED:
                print(f"reached goal {at + 1} of {len(goals)} at {d.time:.1f} s")
                at += 1
                if at == len(goals):
                    break
        if render and len(frames) < d.time * FPS:
            render.update_scene(d, camera="ego")
            ego = render.render().copy()
            view = mujoco.MjvCamera()
            view.lookat[:], view.distance, view.azimuth, view.elevation = [*d.qpos[:2], 0.7], 4.0, 130, -20
            render.update_scene(d, camera=view)
            frames.append(np.concatenate([render.render(), ego], axis=1))
    if at < len(goals):
        print(f"reached {at} of {len(goals)} goals in {d.time:.1f} s")
    if a.out:
        import imageio.v2 as imageio
        a.out.mkdir(parents=True, exist_ok=True)
        imageio.imwrite(a.out / "ego.png", frames[-1][:, 640:])
        imageio.mimwrite(a.out / "walk.mp4", frames, fps=FPS)
        print(f"wrote {len(frames)} frames")
    return 0 if at == len(goals) else 1


if __name__ == "__main__":
    sys.exit(main())
