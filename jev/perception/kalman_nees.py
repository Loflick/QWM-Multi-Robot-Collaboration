"""PB1 filter check: NEES of a constant velocity Kalman filter (jev/LOGAN.md sections 4 and 8).

State (x, y, vx, vy), step 0.1 s, position measurements. The motion model is DCWNA
(jev/literature/full/C3.md section 0). The tracks are simulated with a known noise, and the mean
NEES is reported for the full state (expected 4) and for the velocity block alone (expected 2).

Run: python jev/perception/kalman_nees.py [--out jev/perception/kalman_nees.json]
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np

DT = 0.1
TRACKS = 2000
STEPS = 60
BURN_IN = 10  # steps left out of the mean
SEED = 0
SPEED = (0.3, 1.5)  # m/s, the true constant speed is drawn in this range

# (name, true q, true r, filter q, filter r). q in m^2/s^3, r = position noise std in m.
SETTINGS = [
    ("matched, no process noise", 0.0, 0.05, 0.0, 0.05),
    ("matched, q 0.1", 0.1, 0.05, 0.1, 0.05),
    ("matched, q 1.0", 1.0, 0.05, 1.0, 0.05),
    ("filter q 0.1 on constant velocity", 0.0, 0.05, 0.1, 0.05),
    ("filter q 1.0 on constant velocity", 0.0, 0.05, 1.0, 0.05),
    ("filter r x0.5", 0.0, 0.05, 0.0, 0.025),
    ("filter r x2", 0.0, 0.05, 0.0, 0.10),
    ("matched, r 0.15 (noisy detector)", 0.0, 0.15, 0.0, 0.15),
]


def model(q: float, dt: float = DT) -> tuple[np.ndarray, np.ndarray]:
    """F and Q of DCWNA in the order (x, y, vx, vy)."""
    f = np.eye(4)
    f[0, 2] = f[1, 3] = dt
    qa = q * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
    qm = np.zeros((4, 4))
    for a, idx in enumerate(((0, 2), (1, 3))):
        qm[np.ix_(idx, idx)] = qa
    return f, qm


H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])


def run(q_true: float, r_true: float, q_f: float, r_f: float, rng: np.random.Generator) -> dict:
    f, q_true_m = model(q_true)
    _, q_f_m = model(q_f)
    speed = rng.uniform(*SPEED, TRACKS)
    head = rng.uniform(0, 2 * math.pi, TRACKS)
    x = np.zeros((TRACKS, 4))
    x[:, 2], x[:, 3] = speed * np.cos(head), speed * np.sin(head)
    chol = np.linalg.cholesky(q_true_m + 1e-12 * np.eye(4))
    truth, meas = [], []
    for _ in range(STEPS):
        truth.append(x.copy())
        meas.append(x[:, :2] + rng.normal(0, r_true, (TRACKS, 2)))
        x = x @ f.T + rng.normal(size=(TRACKS, 4)) @ chol.T
    # Two point start: position from z1, velocity from (z1 - z0) / dt
    r2 = r_f**2
    xh = np.zeros((TRACKS, 4))
    xh[:, :2] = meas[1]
    xh[:, 2:] = (meas[1] - meas[0]) / DT
    p = np.diag([r2, r2, 2 * r2 / DT**2, 2 * r2 / DT**2])
    p[0, 2] = p[2, 0] = p[1, 3] = p[3, 1] = r2 / DT
    p = np.broadcast_to(p, (TRACKS, 4, 4)).copy()
    rm = r2 * np.eye(2)
    full, vel = [], []
    for k in range(2, STEPS):
        xh = xh @ f.T
        p = f @ p @ f.T + q_f_m
        s = H @ p @ H.T + rm
        gain = p @ H.T @ np.linalg.inv(s)
        xh = xh + np.einsum("tij,tj->ti", gain, meas[k] - xh[:, :2])
        ikh = np.eye(4) - gain @ H
        p = ikh @ p @ ikh.transpose(0, 2, 1) + gain @ rm @ gain.transpose(0, 2, 1)  # Joseph form
        err = truth[k] - xh
        if k >= BURN_IN:
            full.append(np.einsum("ti,tij,tj->t", err, np.linalg.inv(p), err).mean())
            ev = err[:, 2:]
            vel.append(np.einsum("ti,tij,tj->t", ev, np.linalg.inv(p[:, 2:, 2:]), ev).mean())
    vel_rmse = float(np.sqrt((err[:, 2:] ** 2).sum(-1).mean()))
    return {"nees_full": float(np.mean(full)), "nees_vel": float(np.mean(vel)),
            "vel_rmse_last_m_s": vel_rmse}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    # 95 percent band of a mean over TRACKS chi-square draws, one step
    band = {n: 1.96 * math.sqrt(2 * n / TRACKS) for n in (4, 2)}
    rows = []
    print(f"{TRACKS} tracks, {STEPS} steps, dt {DT} s, mean over steps {BURN_IN} to {STEPS - 1}")
    print(f"one step 95% band: full 4 +- {band[4]:.2f}, velocity 2 +- {band[2]:.2f}")
    print("| setting | true q | true r | filter q | filter r | NEES full (4) | NEES velocity (2) | velocity RMSE (m/s) |")
    print("|---|---|---|---|---|---|---|---|")
    for name, qt, rt, qf, rf in SETTINGS:
        out = run(qt, rt, qf, rf, rng)
        rows.append({"setting": name, "q_true": qt, "r_true": rt, "q_filter": qf, "r_filter": rf, **out})
        print(f"| {name} | {qt} | {rt} | {qf} | {rf} | {out['nees_full']:.2f} | {out['nees_vel']:.2f} | "
              f"{out['vel_rmse_last_m_s']:.3f} |")
    if args.out:
        with open(args.out, "w") as fh:
            json.dump({"tracks": TRACKS, "steps": STEPS, "burn_in": BURN_IN, "dt": DT, "seed": SEED,
                       "band_one_step": band, "rows": rows}, fh, indent=2)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
