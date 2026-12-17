"""The SONIC whole-body controller of the Unitree G1 in one process, with ONNX Runtime and no TensorRT.

This is a port of the planner path of gear_sonic_deploy (NVlabs/GR00T-WholeBodyControl at 1e1ec4f, Apache-2.0).
The original runs in threads on wall-clock time. Here nothing moves between two calls of `Sonic.targets`, so the
caller owns the clock: a run repeats exactly, and a slow model can be charged in robot time.

Command -> planner (30 Hz motion, new plan at most each 0.1 s) -> encoder -> decoder -> 29 joint targets at 50 Hz.

Joint order: "robot" is the order of the MuJoCo model, "policy" is the order of the networks (Isaac Lab).
Give a new direction, speed, or height only when it changes by a useful amount. Each change starts a new plan, and
a new plan each 0.1 s makes the same command walk about 50% faster (a property of the planner).
Quaternions are (w, x, y, z). `Command` directions are in the world frame of the simulator.
"""
import threading
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime

HZ, PHYSICS = 50, 4          # control rate; physics steps in one control step (200 Hz, as in the original simulator)
PLAN_EVERY, AHEAD, BLEND = 5, 2, 8  # control steps: between planner checks, start of a new plan, cross-fade
STAND = 0.78874              # metres: height of the pelvis at rest
SEED = 1234                  # the planner picks its target pose with this seed; the original never changes it
ARM_SPEED = 1.5              # rad/s: limit for arm targets that the caller gives

MODES = dict(idle=0, slow_walk=1, walk=2, run=3, squat=4, kneel=5, kneel_one=6, crawl=8, careful=20, carry=21,
             crouch=22, point=25)
STATIC = {0, 4, 5, 6}        # these modes plan again only after a change of mode, facing, or height
PERIOD = {3: 5, 8: 10}       # control steps between two plans of a moving robot; 50 for each other mode

TO_POLICY = np.array([0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20,
                      27, 21, 28])       # robot_values[TO_POLICY] is in policy order
TO_ROBOT = np.argsort(TO_POLICY)         # policy_values[TO_ROBOT] is in robot order
ARMS = np.arange(15, 29)                 # robot order: 7 joints of the left arm, then 7 of the right arm

REST = np.array([-0.312, 0, 0, 0.669, -0.363, 0] * 2 + [0, 0, 0] + [0.2, 0.2, 0, 0.6, 0, 0, 0] + [0.2, -0.2, 0, 0.6, 0, 0, 0])


def _motors() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return stiffness, damping, and action scale of each joint, from the motor data of the original."""
    armature = dict(a=0.003609725, b=0.010177520, c=0.025101925, d=0.00425)
    effort = dict(a=25.0, b=88.0, c=139.0, d=5.0)
    kind = "ccbcaa" * 2 + "baa" + "aaaaadd" * 2
    double = np.array([2.0 if i in (4, 5, 10, 11, 13, 14) else 1.0 for i in range(29)])  # ankles and waist
    inertia, w = np.array([armature[k] for k in kind]), 10 * 2 * np.pi
    stiffness = inertia * w * w
    return double * stiffness, double * 4 * inertia * w, 0.25 * np.array([effort[k] for k in kind]) / stiffness


KP, KD, SCALE = _motors()


@dataclass(frozen=True)
class Command:
    """What the robot does now. `speed` and `height` below 0 mean the default of the mode."""
    mode: str = "idle"
    move: tuple[float, float] = (0.0, 0.0)
    face: tuple[float, float] = (1.0, 0.0)
    speed: float = -1.0
    height: float = -1.0

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode {self.mode!r} is not known; use one of {sorted(MODES)}")
        if not np.isfinite([*self.move, *self.face, self.speed, self.height]).all() or np.hypot(*self.face) < 1e-6:
            raise ValueError(f"the command needs finite numbers and a facing direction: {self}")


@dataclass
class Motion:
    """A motion at 50 Hz: root place (T, 3), root quaternion (T, 4), joints and joint speeds (T, 29, policy order)."""
    place: np.ndarray
    quat: np.ndarray
    joints: np.ndarray
    speeds: np.ndarray


def slerp(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Interpolate between rows of quaternions on the short way."""
    t = np.asarray(t, dtype=float)[:, None]
    dot = np.sum(a * b, axis=1, keepdims=True)
    b, dot = np.where(dot < 0, -b, b), np.clip(np.abs(dot), 0, 1)
    angle = np.arccos(dot)
    near = dot > 0.9995
    s = np.where(near, 1.0, np.sin(angle))
    out = np.where(near, a + t * (b - a), (np.sin((1 - t) * angle) * a + np.sin(t * angle) * b) / s)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def sample(m: Motion, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return place, quaternion, and joints at fractional frames. A frame after the end gives the last pose."""
    frames = np.clip(frames, 0, len(m.place) - 1)
    lo = np.floor(frames).astype(int)
    hi, w = np.minimum(lo + 1, len(m.place) - 1), (frames - lo)
    mix = lambda v: (1 - w)[:, None] * v[lo] + w[:, None] * v[hi]
    return mix(m.place), slerp(m.quat[lo], m.quat[hi], w), mix(m.joints)


def turn(q: np.ndarray, r: np.ndarray) -> np.ndarray:
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, q, r)
    return out


def yaw_only(q: np.ndarray) -> np.ndarray:
    """Return the turn about the vertical axis, with the rule of the training code."""
    h = np.array([q[0], 0, 0, q[3]])
    return h / max(np.linalg.norm(h), 1e-9)


def conj(q: np.ndarray) -> np.ndarray:
    return q * np.array([1, -1, -1, -1])


def matrix(q: np.ndarray) -> np.ndarray:
    out = np.zeros(9)
    mujoco.mju_quat2Mat(out, q / np.linalg.norm(q))
    return out.reshape(3, 3)


class Sonic:
    """The controller. Call `reset` one time, then `targets` each control step (50 Hz)."""

    def __init__(self, models: Path, gpu: bool = False, threads: int = 2):
        self.lock = threading.Lock()
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads, options.log_severity_level = threads, 3
        if gpu:
            import torch  # noqa: F401  onnxruntime finds the CUDA libraries of torch
            onnxruntime.preload_dlls()
        providers = (["CUDAExecutionProvider"] if gpu else []) + ["CPUExecutionProvider"]
        load = lambda name: onnxruntime.InferenceSession(str(models / name), options, providers=providers)
        self.encoder, self.decoder = load("model_encoder.onnx"), load("model_decoder.onnx")
        self.planner = load("planner_sonic.onnx")
        if gpu and "CUDAExecutionProvider" not in self.planner.get_providers():
            raise RuntimeError("onnxruntime cannot use the GPU; install onnxruntime-gpu in an environment with torch")

    def _run(self, network, inputs: dict) -> list:
        # Copies of this object share the networks. Two threads in one network gave a motion that is not finite.
        with self.lock:
            return network.run(None, inputs)

    def reset(self, d: mujoco.MjData, body: "Body") -> None:
        """Start from the state of the robot. The planner has its own frame: zero place and zero yaw here."""
        self.body = body
        self.to_world = yaw_only(d.qpos[3:7])
        self.command, self.frame, self.tick, self.since = Command(), 0, 0, 0
        self.action, self.plans = np.zeros(29), 0
        self.history = deque([self._state(d)] * 10, maxlen=10)
        self.arm_now: np.ndarray | None = None
        start = np.concatenate([[0, 0, STAND, 1, 0, 0, 0], d.qpos[body.q]])
        self.motion = self._infer(np.tile(start, (4, 1)), self.command)
        self.first = yaw_only(self.motion.quat[0])

    def targets(self, d: mujoco.MjData, command: Command, arms: np.ndarray | None = None) -> np.ndarray:
        """Return the 29 joint targets in robot order.

        `arms` holds 14 joint angles in robot order. They replace the arms of the plan, at a limited speed.
        """
        self.history.append(self._state(d))
        if self.tick % PLAN_EVERY == 0:
            self._plan(command)
        self.tick += 1
        window = np.minimum(self.frame + np.arange(0, 50, 5), len(self.motion.place) - 1)
        joints, speeds = self.motion.joints[window].copy(), self.motion.speeds[window].copy()
        self._put_arms(arms, joints, speeds)
        token = self._run(self.encoder, {"obs_dict": self._encoder_input(d, window, joints, speeds)})[0][0]
        past = [np.concatenate([s[i] for s in self.history]) for i in range(5)]
        obs = np.concatenate([token, *past]).astype(np.float32)[None]
        self.action = self._run(self.decoder, {"obs_dict": obs})[0][0].astype(float)
        if not np.isfinite(self.action).all():
            raise FloatingPointError(f"SONIC gave an action that is not finite at {d.time:.2f} s; the state is bad")
        self.frame = min(self.frame + 1, len(self.motion.place) - 1)
        return REST + self.action[TO_ROBOT] * SCALE

    # Observations

    def _state(self, d: mujoco.MjData) -> tuple[np.ndarray, ...]:
        """Return turn rate, joints, joint speeds, last action, and gravity: the order of the decoder input."""
        b = self.body
        down = matrix(d.qpos[3:7]).T @ np.array([0, 0, -1.0])
        return (d.qvel[3:6].copy(), (d.qpos[b.q] - REST)[TO_POLICY], d.qvel[b.v][TO_POLICY], self.action, down)

    def _encoder_input(self, d, window, joints, speeds) -> np.ndarray:
        """Fill the parts of mode "g1" (id 0). The original also leaves the parts of the other modes at zero."""
        align = turn(self.to_world, conj(self.first))
        base = conj(d.qpos[3:7])
        facing = [matrix(turn(base, turn(align, self.motion.quat[f])))[:, :2].ravel() for f in window]
        x = np.zeros((1, 1762), dtype=np.float32)
        x[0, 4:294], x[0, 294:584] = joints.ravel(), speeds.ravel()
        x[0, 601:661] = np.concatenate(facing)  # 584 to 600 belong to the other modes
        return x

    def _put_arms(self, arms, joints, speeds) -> None:
        """Write the arm targets of the caller into the plan. Without targets, the arms go back to the plan."""
        planned = joints[0][TO_ROBOT][ARMS]
        if arms is None and self.arm_now is None:
            return
        if self.arm_now is None:
            self.arm_now = planned.copy()
        goal = planned if arms is None else np.asarray(arms, dtype=float)
        step = np.clip(goal - self.arm_now, -ARM_SPEED / HZ, ARM_SPEED / HZ)
        self.arm_now = self.arm_now + step
        if arms is None and np.abs(goal - self.arm_now).max() < 1e-3:
            self.arm_now = None
            return
        columns = TO_ROBOT[ARMS]
        joints[:, columns], speeds[:, columns] = self.arm_now, step * HZ

    # Planning

    def _plan(self, c: Command) -> None:
        old, self.since = self.command, self.since + PLAN_EVERY
        due = self.since >= PERIOD.get(MODES[c.mode], 50)
        if due:
            self.since = 0
        need = (c.mode, c.face, c.height) != (old.mode, old.face, old.height)
        if MODES[c.mode] not in STATIC:
            need = need or (c.speed, c.move) != (old.speed, old.move) or (due and c.speed != 0)
        if not need:
            return
        self.command, start = c, self.frame + AHEAD
        place, quat, joints = sample(self.motion, start + np.arange(4) * HZ / 30)
        self._blend(self._infer(np.concatenate([place, quat, joints[:, TO_ROBOT]], axis=1), c))

    def _infer(self, context: np.ndarray, c: Command) -> Motion:
        """Run the planner and return its motion at 50 Hz."""
        back = matrix(self.to_world).T
        row = lambda v: (back @ np.array([*v, 0.0])).astype(np.float32)[None]
        lengths = np.zeros((1, 11), dtype=np.int64)
        lengths[0, 3:6] = 1  # 36, 40, or 44 frames: the choice of the original on the robot
        qpos, count = self._run(self.planner, {
            "context_mujoco_qpos": context.astype(np.float32)[None], "target_vel": np.float32([c.speed]),
            "mode": np.int64([MODES[c.mode]]), "movement_direction": row(c.move), "facing_direction": row(c.face),
            "random_seed": np.int64([SEED]), "has_specific_target": np.zeros((1, 1), np.int64),
            "specific_target_positions": np.zeros((1, 4, 3), np.float32),
            "specific_target_headings": np.zeros((1, 4), np.float32), "allowed_pred_num_tokens": lengths,
            "height": np.float32([c.height])})
        self.plans += 1
        n = int(np.squeeze(count))
        q = qpos[0, :n].astype(float)
        if n < 4 or not np.isfinite(q).all():
            raise FloatingPointError(f"the SONIC planner gave no usable motion ({n} frames) for {c}")
        raw = Motion(q[:, :3], q[:, 3:7], q[:, 7:][:, TO_POLICY], np.zeros((n, 29)))
        place, quat, joints = sample(raw, np.arange(int(n / 30 * HZ)) * 30 / HZ)
        speeds = np.diff(joints, axis=0) * HZ
        return Motion(place, quat, joints, np.concatenate([speeds, speeds[-1:]]))

    def _blend(self, new: Motion) -> None:
        """Replace the motion from now on: the old one first, then a cross-fade of 8 steps into the new one."""
        old, f = self.motion, np.arange(AHEAD + len(new.place))
        a, b = np.minimum(f + self.frame, len(old.place) - 1), np.clip(f - AHEAD, 0, len(new.place) - 1)
        w = np.clip((f - AHEAD) / BLEND, 0, 1)
        mix = lambda x, y: (1 - w)[:, None] * x[a] + w[:, None] * y[b]
        self.motion = Motion(mix(old.place, new.place), slerp(old.quat[a], new.quat[b], w),
                             mix(old.joints, new.joints), mix(old.speeds, new.speeds))
        self.frame = 0


class Body:
    """Where the 29 body joints are in a model: motors, places in qpos, places in qvel. All in robot order.

    The G1 must be the first body with a free joint in the scene, because its root is qpos[0:7].
    """

    def __init__(self, m: mujoco.MjModel):
        # The hands have their own motors, and SONIC does not command them.
        self.motors = np.array([i for i in range(m.nu) if "_hand_" not in m.actuator(i).name], dtype=int)
        if len(self.motors) != 29:
            raise ValueError(f"SONIC needs a G1 with 29 body motors; this model has {len(self.motors)}")
        joints = m.actuator_trnid[self.motors, 0]
        self.q, self.v = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
        self.limit = m.actuator_ctrlrange[self.motors, 1]
        self.fingers = np.array([i for i in range(m.nu) if "_hand_" in m.actuator(i).name], dtype=int)
        joints = m.actuator_trnid[self.fingers, 0]
        self.finger_q, self.finger_v = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
        ends = m.jnt_range[joints]  # a finger closes toward the far end of its range; the thumb stays at zero
        far = np.where(np.abs(ends[:, 0]) > np.abs(ends[:, 1]), ends[:, 0], ends[:, 1])
        self.fist = np.array([0.0 if "thumb" in m.actuator(i).name else 0.9 * e for i, e in zip(self.fingers, far)])

    def stand(self, d: mujoco.MjData) -> None:
        """Put the robot at rest on its feet, at the place and the heading that it has now."""
        d.qpos[2], d.qpos[self.q], d.qvel[:] = STAND, REST, 0

    def push(self, d: mujoco.MjData, target: np.ndarray) -> None:
        """Set the motor torques that pull the joints to the targets. The hands stay closed. Call it before each physics
        step."""
        torque = KP * (target - d.qpos[self.q]) - KD * d.qvel[self.v]
        d.ctrl[self.motors] = np.clip(torque, -self.limit, self.limit)
        d.ctrl[self.fingers] = 1.5 * (self.fist - d.qpos[self.finger_q]) - 0.1 * d.qvel[self.finger_v]
