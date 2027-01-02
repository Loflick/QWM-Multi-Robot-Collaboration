"""The task "Routine" for the humanoid: the world and its rules.

The robot touches 12 boards in an order that only the person knows, and goes back to the mat. Six posts stand around the
mat, each with one plain board: two low, two middle, two high. A low one needs a squat. On each board only one hidden spot
counts, and nothing in the picture shows it. A touch is real contact: the hand moves the board 1.5 cm. A touch of the wrong
board or beside the spot ends the attempt. The same board counts again only after the robot was 0.8 m away from it.
"""
from pathlib import Path

import mujoco
import numpy as np

from check_sonic import FPS, SCENE
from sonic import HZ, PHYSICS

BOARDS = {"red": (0.85, 0.15, 0.15), "green": (0.15, 0.7, 0.25), "blue": (0.2, 0.35, 0.9), "yellow": (0.95, 0.8, 0.1),
          "white": (0.95, 0.95, 0.95), "purple": (0.55, 0.2, 0.75)}
HEIGHTS = {"low": 0.65, "middle": 0.90, "high": 1.10}
SIZE = 0.16                              # metres: half of the side of a board
SPOT, CENTRE, TOUCH = 0.11, 0.08, 0.06   # metres: the farthest spot, the nearest one, and the allowed error
PRESSED, MAT = 0.015, 0.35               # metres: travel of a board; radius of the mat
VIEWS = {"eyes": 0.0, "left": np.pi / 2, "back": np.pi, "right": -np.pi / 2}  # cameras and their directions
LEAVE = 0.8                              # metres: at this distance the last board can count again


class World:
    """The scene and the rules. `update` follows the physics; `done` and `failed` are the state of the attempt."""

    def __init__(self, sonic_folder: Path, seed: int, steps: int, touch: float = TOUCH, forgive: bool = False):
        """`touch` is for a diagnosis only: another allowed error than `TOUCH`. A result uses `TOUCH`.
        `forgive` is for an attempt of the practice only: a press that does not count does not end the attempt."""
        self.seed, self.touch, self.forgive, rng = seed, touch, forgive, np.random.default_rng(seed)
        spec = mujoco.MjSpec.from_file(str(sonic_folder / SCENE))
        spec.visual.global_.offwidth, spec.visual.global_.offheight = 640, 480
        spec.worldbody.add_geom(name="mat", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[MAT, 0.002, 0], rgba=[0.8, 0.8, 0.8, 1],
                                contype=0, conaffinity=0)
        # Wide cameras beside the camera of the G1, which sees only the floor and the hands. They see all round: a robot
        # with no memory cannot go to a board that it does not see.
        for name, yaw in VIEWS.items():
            spec.body("torso_link").add_camera(name=name, pos=[0.08 * np.cos(yaw), 0.10 * np.sin(yaw), 0.45],
                                               fovy=90 if name == "eyes" else 67, quat=_look(yaw, np.deg2rad(30)))
        turn, self.out, self.height, self.spot = rng.uniform(-np.pi, np.pi), {}, {}, {}
        for i, color in enumerate(str(c) for c in rng.permutation(list(BOARDS))):
            angle, self.height[color] = turn + i * np.pi / 3 + rng.uniform(-0.15, 0.15), list(HEIGHTS)[i % 3]
            self.out[color] = np.array([np.cos(angle), np.sin(angle)])
            spot = rng.uniform(-SPOT, SPOT, 2)
            while np.abs(spot).max() < CENTRE:
                spot = rng.uniform(-SPOT, SPOT, 2)
            self.spot[color] = spot  # metres to the left and up, as the robot sees the board
            self._add_post(spec, color, angle, rng.uniform(1.8, 2.2), HEIGHTS[self.height[color]])
        self.m = spec.compile()
        self.m.opt.timestep = 1 / (HZ * PHYSICS)
        self.names = list(BOARDS)
        self.travel = np.array([self.m.joint(c).qposadr[0] for c in self.names])
        d = mujoco.MjData(self.m)
        mujoco.mj_kinematics(self.m, d)
        self.centre = {c: d.body(c).xpos - np.array([*(0.015 * self.out[c]), 0]) for c in self.names}  # middle of the front
        self.order: list[str] = []
        while len(self.order) < steps:
            color = self.names[rng.integers(len(self.names))]
            if not self.order or self.order[-1] != color:
                self.order.append(color)
        self.restart()

    def restart(self) -> None:
        self.at, self.failed, self.last = 0, "", ""
        self.held: set[str] = set()      # the boards with a forgiven press, each until it comes back
        # Each judged press: step, board, cm to the left and up of the middle of the board, cm beside the spot, and 1
        # for a press that counts. The text of `failed` has only the press that ends the attempt.
        self.presses: list[list] = []

    @staticmethod
    def _add_post(spec: mujoco.MjSpec, color: str, angle: float, far: float, height: float) -> None:
        post = spec.worldbody.add_body(pos=[far * np.cos(angle), far * np.sin(angle), 0],
                                       quat=[np.cos(angle / 2), 0, 0, np.sin(angle / 2)])
        post.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.03, 0.05, height / 2], pos=[0.08, 0, height / 2],
                      rgba=[*(0.6 * np.array(BOARDS[color])), 1])
        board = post.add_body(name=color, pos=[0, 0, height])
        board.add_joint(name=color, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0], range=[0, 0.03],
                        limited=mujoco.mjtLimited.mjLIMITED_TRUE, stiffness=150, damping=8, armature=0.05)
        board.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.015, SIZE, SIZE], rgba=[*BOARDS[color], 1], mass=0.3)

    def on_board(self, color: str, point: np.ndarray) -> np.ndarray:
        """Return a place relative to the middle of a board: left, up, and the distance in front of it."""
        gap, out = point - self.centre[color], self.out[color]
        return np.array([gap[1] * out[0] - gap[0] * out[1], gap[2], -(gap[0] * out[0] + gap[1] * out[1])])

    def off_board(self, color: str, left: float, up: float, front: float) -> np.ndarray:
        """The opposite of `on_board`: a place in the world."""
        x, y = self.out[color]
        return self.centre[color] + np.array([-left * y - front * x, left * x - front * y, up])

    def update(self, d: mujoco.MjData, palm: np.ndarray) -> None:
        """Read the boards after each control step."""
        if self.last and np.linalg.norm(self.centre[self.last][:2] - d.qpos[:2]) > LEAVE:
            self.last = ""
        pressed = [self.names[i] for i in np.flatnonzero(d.qpos[self.travel] > PRESSED)]
        self.held &= set(pressed)
        for color in pressed:
            if color == self.last or self.failed:
                continue
            place = self.on_board(color, palm)[:2]
            miss = np.linalg.norm(place - self.spot[color])
            good = self.at < len(self.order) and color == self.order[self.at] and miss < self.touch
            if not good and color in self.held:
                continue                 # this press has its entry; the hand can still come to the spot
            self.presses.append([self.at + 1, color, *(round(100 * float(x), 1) for x in (*place, miss)), int(good)])
            if good:
                self.at, self.last = self.at + 1, color
            elif self.forgive:
                self.held.add(color)
            else:
                # The place comes first: a record keeps 40 characters of this text. With the place (cm to the left and
                # up of the middle of the board) a reader can tell the spot of this room from the spot of another room.
                left, up = 100 * place
                self.failed = f"touched {color} at {left:+.0f} {up:+.0f}, {100 * miss:.0f} cm beside its spot at step {self.at + 1}"

    def done(self, d: mujoco.MjData) -> bool:
        return not self.failed and self.at == len(self.order) and np.linalg.norm(d.qpos[:2]) < MAT


def _look(yaw: float, down: float) -> np.ndarray:
    """Return the rotation of a camera that looks to the left of forward (x) by `yaw` and down by `down`."""
    forward = np.array([np.cos(yaw) * np.cos(down), np.sin(yaw) * np.cos(down), -np.sin(down)])
    left = np.array([-np.sin(yaw), np.cos(yaw), 0])
    axes, q = np.stack([-left, np.cross(forward, left), -forward], axis=1), np.zeros(4)
    mujoco.mju_mat2Quat(q, axes.ravel())
    return q


class Eyes:
    """The picture of the robot: the view ahead, and below it a strip with the views to the left, to the back, and to the right."""

    def __init__(self, m: mujoco.MjModel, wide: int = 320, strip: int = 64, around: bool = True):
        self.wide, self.strip, self.around = wide, strip, around  # not around: the strip is black, the robot sees ahead only
        self.ahead, self.round = mujoco.Renderer(m, wide, wide), mujoco.Renderer(m, strip, -(-wide // 3))

    def __call__(self, d: mujoco.MjData) -> np.ndarray:
        """Return height x width x 3, uint8. The height is `wide + strip`."""
        views = []
        for name in VIEWS if self.around else ["eyes"]:
            eye = self.ahead if name == "eyes" else self.round
            eye.update_scene(d, camera=name)
            views.append(eye.render())
        below = np.concatenate(views[1:], axis=1)[:, :self.wide] if self.around else np.zeros((self.strip, self.wide, 3), np.uint8)
        return np.concatenate([views[0], below])

    def close(self) -> None:
        self.ahead.close()
        self.round.close()


class Film:
    """Takes a picture from above and from the eyes of the robot at a fixed rate."""

    def __init__(self, m: mujoco.MjModel):
        self.render, self.frames = mujoco.Renderer(m, 480, 640), []

    def __call__(self, d: mujoco.MjData) -> None:
        if len(self.frames) >= d.time * FPS:
            return
        view = mujoco.MjvCamera()
        view.lookat[:], view.distance, view.azimuth, view.elevation = [0, 0, 0.7], 6.0, 90, -35
        self.render.update_scene(d, camera=view)
        outside = self.render.render().copy()
        self.render.update_scene(d, camera="eyes")
        self.frames.append(np.concatenate([outside, self.render.render()], axis=1))
