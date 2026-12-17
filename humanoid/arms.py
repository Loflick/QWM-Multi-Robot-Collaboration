"""Hand targets for the G1: a point in the world in, 14 arm joint angles for `Sonic.targets` out.

The legs and the waist stay with SONIC. Only the 7 joints of one arm move toward its point.
"""
import mujoco
import numpy as np

from sonic import ARMS, REST, Body

SIDES = ("left", "right")
PALM = np.array([0.10, 0.0, 0.0])  # metres from the last wrist joint to the middle of the closed hand
DAMP, STEPS, PULL = 0.05, 10, 0.05  # solver: damping, steps in one call, pull toward the rest pose
GAIN, REACH = 0.06, 0.20           # share of the hand error that each call adds to the aim; its limit in metres
STUCK = 0.20                       # metres: a solver error above this means a bad pose of the arm
# Shoulder pitch, roll, yaw, elbow, and three wrist joints of the right arm, in rad. The left arm is the mirror image.
# The joints can do more, but the solver then folds the arm behind the body and stays there.
NATURAL = np.array([[-2.2, 0.8], [-1.0, 0.3], [-1.0, 1.0], [-0.9, 2.0], [-0.8, 0.8], [-0.8, 0.8], [-0.8, 0.8]])
CLOSE = 0.25                       # metres: a hand that is farther away does not move the aim. An arm sags up to 0.2 m


class Arms:
    """Damped least squares on the live pose of the robot. The caller solves at each control step (50 Hz).

    SONIC holds an arm softly, so the hand stays behind its target. The aim moves past the point until the hand
    is there.
    """

    def __init__(self, m: mujoco.MjModel, body: Body):
        self.m, self.work = m, mujoco.MjData(m)
        self.wrist = [m.body(f"{s}_wrist_yaw_link").id for s in SIDES]
        arms = [ARMS[:7], ARMS[7:]]
        self.q, self.v = [body.q[a] for a in arms], [body.v[a] for a in arms]
        left = np.where(np.isin(np.arange(7), (1, 2, 4, 6))[:, None], -NATURAL[:, ::-1], NATURAL)
        for a, natural in zip(arms, (left, NATURAL)):
            can = m.jnt_range[m.actuator_trnid[body.motors[a], 0]]
            assert (natural[:, 0] >= can[:, 0]).all() and (natural[:, 1] <= can[:, 1]).all(), can
        self.range = [left, NATURAL]
        self.reset()

    def reset(self) -> None:
        self.angles = [REST[ARMS[:7]].copy(), REST[ARMS[7:]].copy()]
        self.ahead = [np.zeros(3), np.zeros(3)]

    def palm(self, d: mujoco.MjData, side: int) -> np.ndarray:
        """Return the place of the hand in the world."""
        return d.xpos[self.wrist[side]] + d.xmat[self.wrist[side]].reshape(3, 3) @ PALM

    def solve(self, d: mujoco.MjData, points: tuple[np.ndarray | None, np.ndarray | None]) -> np.ndarray:
        """Return 14 joint angles. A point of None sends that arm to its rest pose. The left arm is first."""
        w = self.work
        w.qpos[:] = d.qpos
        for side, point in enumerate(points):
            rest = REST[ARMS[7 * side:7 * side + 7]]
            if point is None:
                self.angles[side], self.ahead[side] = rest.copy(), np.zeros(3)
                continue
            if not np.isfinite(point).all():
                raise ValueError(f"the target of the {SIDES[side]} hand is not finite: {point}")
            miss = point - self.palm(d, side)
            # A blocked or a moving arm is far away. The aim must not run off then, because it folds the arm.
            if np.linalg.norm(miss) < CLOSE + np.linalg.norm(self.ahead[side]):
                self.ahead[side] += GAIN * miss
                self.ahead[side] *= min(1.0, REACH / max(np.linalg.norm(self.ahead[side]), 1e-9))
            else:
                self.ahead[side] *= 0.95
            aim = point + self.ahead[side]
            angles, error = self._follow(side, self.angles[side], aim)
            if error > STUCK:  # a bad pose of the arm, or a place that the arm cannot reach
                fresh, other = self._follow(side, rest, aim)
                angles, error = (fresh, other) if other < error - 0.05 else (angles, error)
            if error > 0.03:
                self.ahead[side] *= 0.9  # the aim is out of reach, so it must not go farther
            self.angles[side] = angles
        return np.concatenate(self.angles)

    def _follow(self, side: int, angles: np.ndarray, aim: np.ndarray) -> tuple[np.ndarray, float]:
        """Move one arm from `angles` toward the aim. Return the new angles and the distance that is left."""
        w, rest = self.work, REST[ARMS[7 * side:7 * side + 7]]
        for _ in range(STEPS):
            w.qpos[self.q[side]] = angles
            mujoco.mj_kinematics(self.m, w)
            mujoco.mj_comPos(self.m, w)
            palm, jac = self.palm(w, side), np.zeros((3, self.m.nv))
            mujoco.mj_jac(self.m, w, jac, None, palm, self.wrist[side])
            j = jac[:, self.v[side]]
            inverse = j.T @ np.linalg.inv(j @ j.T + DAMP ** 2 * np.eye(3))
            # The pull to the rest pose acts only where it does not move the hand.
            step = inverse @ (aim - palm) + (np.eye(7) - inverse @ j) @ (PULL * (rest - angles))
            angles = np.clip(angles + np.clip(step, -0.2, 0.2), *self.range[side].T)
        w.qpos[self.q[side]] = angles
        mujoco.mj_kinematics(self.m, w)
        return angles, float(np.linalg.norm(aim - self.palm(w, side)))
