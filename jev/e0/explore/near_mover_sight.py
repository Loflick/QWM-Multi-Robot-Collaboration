"""Who sees a mover that is near the payload? Exploration for P3. Usage: python near_mover_sight.py <repository root>"""
import sys

import torch

sys.path.insert(0, sys.argv[1])
from qwm.env import EnvConfig, TransportEnv, rect_contact  # noqa: E402
from qwm.scripted import ScriptedController  # noqa: E402

torch.set_num_threads(2)
E = 256
cfg = EnvConfig(num_movers=4, mover_speed=(0.9, 1.5))
env = TransportEnv(E, device="cpu", cfg=cfg, seed=7)
torch.manual_seed(7)
controller = ScriptedController(env, noise=0.2)
seen_hist = []
near_n = unseen_all = unseen_recent = pair_n = pair_unseen = scout_only = 0
worker = env.types != 2
for _ in range(cfg.horizon):
    sees = env._seen_movers()      # [E, K, M]
    any_now = sees.any(1)
    near = rect_contact(env.mover_pos, env.payload, cfg.payload_hx, cfg.payload_hy).sdist < 1.5
    recent = torch.stack(seen_hist[-10:]).any(0) if seen_hist else torch.zeros_like(any_now)
    near_n += int(near.sum())
    unseen_all += int((near & ~any_now).sum())
    unseen_recent += int((near & ~any_now & recent).sum())
    w = sees[:, worker]      # pushers and grippers
    pair_n += int(near[:, None, :].expand_as(w).sum())
    pair_unseen += int((near[:, None, :] & ~w).sum())
    scout_only += int((near & ~w.any(1) & any_now).sum())
    seen_hist.append(any_now.clone())
    env.step(controller.act())
print(f"mover within 1.5 m of the payload: {near_n} cases")
print(f"  seen by no robot at this step: {100 * unseen_all / near_n:.1f} %  (of these, seen in the last 1 s: {100 * unseen_recent / max(unseen_all, 1):.0f} %)")
print(f"  a pusher or gripper does not see it itself: {100 * pair_unseen / pair_n:.1f} % of (robot, mover) pairs")
print(f"  seen by the scout only: {100 * scout_only / near_n:.1f} %")
