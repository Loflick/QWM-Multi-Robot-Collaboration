"""How wrong is a forward move with the exact velocity? Exploration for P3. Usage: python forward_move_error.py <repository root>"""
import sys
import torch
sys.path.insert(0, sys.argv[1])
from qwm.env import EnvConfig, TransportEnv
from qwm.scripted import ScriptedController
torch.set_num_threads(2)
E, LAGS = 256, (1, 2, 4, 8)
for name, speed in (("slow", (0.3, 0.6)), ("fast", (0.9, 1.5))):
    for dyn in ("quasistatic", "momentum"):
        cfg = EnvConfig(dynamics=dyn, num_movers=4, mover_speed=speed)
        env = TransportEnv(E, device="cpu", cfg=cfg, seed=5); torch.manual_seed(5)
        c = ScriptedController(env, noise=0.2)
        hist = []
        for t in range(cfg.horizon):
            _, _, term, trunc, info = env.step(c.act())
            # State after the step, before a reset: the payload of info, and the movers (a reset moves them, so mask ended envs).
            hist.append((info["final_payload"][:, :2].clone(), env.payload_step_vel.clone(), env.mover_pos.clone(), env.mover_vel.clone(), env.step_count.clone(), (term | trunc).clone()))
        for lag in LAGS:
            pe, pm, he, hm = [], [], [], []
            for t in range(lag, len(hist)):
                p0, v0, m0, mv0, _, _ = hist[t - lag]
                p1, _, m1, _, count, _ = hist[t]
                ended = torch.stack([h[5] for h in hist[t - lag:t + 1]]).any(0)
                ok = ~ended      # no episode end inside the window
                # v0 of an env that was reset at t - lag is zero; those are excluded by ok
                pe.append(torch.linalg.vector_norm(p0 + v0 * lag * cfg.dt - p1, dim=-1)[ok]); he.append(torch.linalg.vector_norm(p0 - p1, dim=-1)[ok])
                pm.append(torch.linalg.vector_norm(m0 + mv0 * lag * cfg.dt - m1, dim=-1)[ok].flatten()); hm.append(torch.linalg.vector_norm(m0 - m1, dim=-1)[ok].flatten())
            pe, pm, he, hm = map(torch.cat, (pe, pm, he, hm))
            q = lambda x: f"rms {x.pow(2).mean().sqrt():.3f} p90 {torch.quantile(x[:200000], 0.9):.3f} over0.1m {100 * (x > 0.1).float().mean():.0f}%"
            print(f"{name} {dyn[:5]} lag {lag}: payload hold [{q(he)}] forward [{q(pe)}] | mover hold [{q(hm)}] forward [{q(pm)}]", flush=True)
