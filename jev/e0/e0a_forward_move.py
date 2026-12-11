"""E0a of jev/DESIGN.md: how wrong is a stale estimate after each kind of forward move?

Usage (from a run folder that holds checkpoints/belief_best.pt):
    python jev/e0/e0a_forward_move.py --ckpt checkpoints/belief_best.pt --out <file>.json
QWM_SIM selects the simulator, as in every script of scripts/.

For each lag L the script runs the team with messages of age L. Then it takes the entries that the
receivers hold (sender j, sent L steps ago) and compares four estimates of the present state:

    fresh      the encoding of the sender at the present step (no staleness; the floor of the read-out)
    hold       the stale encoding as sent
    QWM roll   the stale encoding after the forward correction of qwm/belief.py (the present method)
    velocity   the stale position plus L * dt * velocity, with the exact velocity

Two exact velocities are given. "past step" is the motion in the step before the message. An image
model with two frames can measure it. "next step" is the motion in the step after the message. It
needs the action of the sender at that step, which the QWM roll also gets.

Two objects are read. The payload: its position relative to the sender, through the decoder of the
world model. The sender: its own position, through a linear probe on the latent, because the
decoder does not give it. The probe is fitted on one half of the envs and tested on the other half.

"decoded start" and "probe start" begin at the read-out of the stale encoding, so they hold the
read-out error and compare with hold and with the roll. "exact start" begins at the exact stale
position, so it holds the error of the forward move alone.

No training of QWM. No selection: this is a read that tells E0b where to look. It has no stop rule.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)
from common import SIM, make_env, setup, write_json  # noqa: E402

from qwm.belief import BeliefConfig, estimates  # noqa: E402
from qwm.buffer import AGE_MAX, Buffer  # noqa: E402
from qwm.rlpd import Agent  # noqa: E402
from qwm.rollout import Runner  # noqa: E402
from qwm.search import SearchConfig  # noqa: E402

PROBE_RIDGE = 1e-3
BOOTSTRAP_DRAWS = 1000


def collect(agent: Agent, lag: int, envs: int, steps: int, seed: int, policy: str, depth: int, dev: str):
    """Run the team with messages of age `lag`. Return the env and the buffer of the run."""
    torch.manual_seed(seed)
    env = make_env(envs, seed, False, device=dev)
    buf = Buffer(env.num_envs, steps, env.types, dev, agent.cfg.full_dim, agent.cfg.local_dim)
    runner = Runner(env, buf, BeliefConfig(lag=lag), agent.nets, agent.cfg.obs_mode)
    scfg = SearchConfig(depth=depth) if policy == "search" else None
    for _ in range(steps):
        runner.step(policy, search_cfg=scfg)
    return env, buf


def fit_probe(z: torch.Tensor, pos: torch.Tensor, types: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Ridge map from the latent to the own position, one map for each robot type.

    z `[n, K, L]`, pos `[n, K, 2]`, types `[K]`. Returns the weight `[K, L, 2]` and the offset `[K, 2]`
    of each robot, taken from the map of its type.
    """
    k, dim = z.shape[1], z.shape[2]
    weight = torch.zeros(k, dim, 2, device=z.device)
    offset = torch.zeros(k, 2, device=z.device)
    for t in types.unique().tolist():
        members = types == t
        x = z[:, members].reshape(-1, dim)
        y = pos[:, members].reshape(-1, 2)
        x1 = torch.cat((x, torch.ones_like(x[:, :1])), dim=1).double()
        gram = x1.T @ x1 + PROBE_RIDGE * x1.shape[0] * torch.eye(dim + 1, device=z.device, dtype=torch.double)
        sol = torch.linalg.solve(gram, x1.T @ y.double()).float()
        weight[members] = sol[:dim]
        offset[members] = sol[dim]
    return weight, offset


def summarize(err: torch.Tensor, mask: torch.Tensor, env_id: torch.Tensor, num_envs: int, gen: torch.Generator) -> dict | None:
    """Mean, median, and 90th percentile of the error in metres. The interval of the mean is a
    bootstrap over envs, because the rows of one env are not independent."""
    e, ids = err[mask].cpu().double(), env_id[mask].cpu()
    if e.numel() == 0:
        return None
    total = torch.zeros(num_envs, dtype=torch.double).index_add_(0, ids, e)
    count = torch.zeros(num_envs, dtype=torch.double).index_add_(0, ids, torch.ones_like(e))
    draw = torch.randint(0, num_envs, (BOOTSTRAP_DRAWS, num_envs), generator=gen)
    means = total[draw].sum(1) / count[draw].sum(1).clamp(min=1.0)
    lo, hi = torch.quantile(means, torch.tensor([0.025, 0.975], dtype=torch.double)).tolist()
    return {
        "mean": e.mean().item(), "ci95": [lo, hi], "median": e.median().item(),
        "p90": torch.quantile(e, 0.9).item(), "n": int(e.numel()),
    }


@torch.no_grad()
def measure(agent: Agent, env, buf: Buffer, lag: int, rows: int, gen: torch.Generator) -> dict:
    nets, k, dev = agent.nets, buf.K, buf.device
    scale, dt = env.cfg.arena_half, env.cfg.dt
    e_idx, row = buf.sample_rows(rows)
    n = row.numel()
    start = buf.ep_start[e_idx, buf._slot(row)]
    stamp = buf.stamp[e_idx, buf._slot(row)]                        # [n, receiver, sender]
    age = row.view(n, 1, 1) - stamp
    eye = torch.eye(k, dtype=torch.bool, device=dev)
    # The entry must have the age of this lag, and the step before the message must lie in the same
    # episode, so that the velocity of the past step exists.
    valid = (~eye) & (age == lag) & (stamp - 1 >= start.view(n, 1, 1))
    if not bool(valid.any()):
        raise RuntimeError(
            f"No message of age {lag} in {n} sampled rows. Give more --steps or more --rows, then start again."
        )
    env_b = e_idx.view(n, 1, 1).expand(n, k, k)
    sender = torch.arange(k, device=dev).view(1, 1, k).expand(n, k, k)
    row_b = row.view(n, 1, 1).expand(n, k, k)

    def at(field: str, r: torch.Tensor, cols: slice) -> torch.Tensor:
        return getattr(buf, field)[env_b, buf._slot(r.clamp(min=0)), sender][..., cols]

    def moves(field: str, cols: slice) -> tuple[torch.Tensor, ...]:
        """Exact position now and at the message, and the velocity of the step before and after it."""
        now, old = at(field, row_b, cols) * scale, at(field, stamp, cols) * scale
        v_past = (old - at(field, stamp - 1, cols) * scale) / dt
        v_next = (at(field, stamp + 1, cols) * scale - old) / dt
        return now, old, v_past, v_next

    types = buf.types.view(1, k).expand(n, k)
    z_now = nets.enc(buf.stack(e_idx, row), types)                  # [n, sender, L]
    z_roll = estimates(nets, buf, e_idx, row, False, True)[0]       # [n, receiver, sender, L]
    z_hold = estimates(nets, buf, e_idx, row, False, False)[0]
    z_fresh = z_now.unsqueeze(1).expand_as(z_hold)

    def table(read, now, old, v_past, v_next, start_name: str, mask: torch.Tensor) -> dict:
        est = {
            f"fresh, {start_name}": read(z_fresh),
            f"hold, {start_name}": read(z_hold),
            f"QWM roll, {start_name}": read(z_roll),
            f"velocity of the past step, {start_name}": read(z_hold) + lag * dt * v_past,
            f"velocity of the next step, {start_name}": read(z_hold) + lag * dt * v_next,
            "hold, exact start": old,
            "velocity of the past step, exact start": old + lag * dt * v_past,
            "velocity of the next step, exact start": old + lag * dt * v_next,
        }
        return {name: summarize((x - now).norm(dim=-1), mask, env_b, buf.E, gen) for name, x in est.items()}

    out = {"lag": lag, "rows": n, "share_of_entries_with_this_age": valid.float().sum().item() / ((~eye).sum().item() * n)}

    # The payload relative to the sender, through the decoder.
    pay = moves("target", slice(0, 2))
    seen = at("target", stamp, slice(5, 6)).squeeze(-1) > 0.5
    decode = lambda z: nets.dec(z)[..., :2] * scale  # noqa: E731
    out["payload"] = {
        "all": table(decode, *pay, "decoded start", valid),
        "sender saw the payload": table(decode, *pay, "decoded start", valid & seen),
        "sender did not see the payload": table(decode, *pay, "decoded start", valid & ~seen),
    }

    # The sender itself, through a probe. Fit on the envs of the first half, test on the others.
    own_now = buf.local[e_idx, buf._slot(row)][..., 0:2] * scale     # [n, sender, 2]
    fit = e_idx < buf.E // 2
    if int(fit.sum()) < 4 * (z_now.shape[-1] + 1):
        raise RuntimeError(f"Only {int(fit.sum())} rows to fit the probe. Give more --rows, then start again.")
    weight, offset = fit_probe(z_now[fit], own_now[fit], buf.types)
    probe = lambda z: torch.einsum("nijd,jdc->nijc", z, weight) + offset  # noqa: E731
    test = valid & ~fit.view(n, 1, 1)
    out["teammate"] = {"all": table(probe, *moves("local", slice(0, 2)), "probe start", test)}
    return out


def inside_repo(path: str) -> str:
    """The path relative to the repository, so that a result file holds no path of one machine."""
    return os.path.relpath(os.path.abspath(path), ROOT)


def record(ckpt: str) -> dict:
    try:
        commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    with open(ckpt, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()[:16]
    return {"commit": commit, "checkpoint": inside_repo(ckpt), "checkpoint_sha256_16": digest, "sim": SIM, "torch": torch.__version__}


def show(result: dict) -> None:
    for block in result["lags"]:
        for obj, groups in (("payload", block["payload"]), ("teammate", block["teammate"])):
            for group, rows in groups.items():
                print(f"\nlag {block['lag']}, {obj}, {group} (error in metres)")
                print("| Estimate | mean [95 percent interval] | median | 90th percentile | entries |")
                print("|---|---|---|---|---|")
                for name, s in rows.items():
                    if s is None:
                        print(f"| {name} | no entry | | | 0 |")
                        continue
                    print(f"| {name} | {s['mean']:.3f} [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}] | {s['median']:.3f} | {s['p90']:.3f} | {s['n']} |")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ckpt", default="checkpoints/belief_best.pt")
    p.add_argument("--lags", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--rows", type=int, default=16384)
    p.add_argument("--seed", type=int, default=2000)
    p.add_argument("--policy", choices=["search", "mean"], default="search")
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--out", default="results/e0a.json")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        args.envs, args.steps, args.rows = 16, 60, 1024
    if not os.path.isfile(args.ckpt):
        sys.exit(f"No checkpoint at {args.ckpt}. Train it with jev/e0/train_checkpoints.sh, or give --ckpt.")
    bad = [lag for lag in args.lags if not 1 <= lag <= AGE_MAX]
    if bad:
        sys.exit(f"A lag must be 1 to {AGE_MAX}, got {bad}.")
    if args.steps <= 2 * AGE_MAX + 4:
        sys.exit(f"--steps must be above {2 * AGE_MAX + 4}, got {args.steps}.")
    dev = setup(args.seed)
    agent = Agent.load(args.ckpt, dev)
    gen = torch.Generator().manual_seed(args.seed)
    shown = {**vars(args), "ckpt": inside_repo(args.ckpt), "out": inside_repo(args.out)}
    result = {"record": record(args.ckpt), "args": shown, "lags": []}
    for lag in args.lags:
        env, buf = collect(agent, lag, args.envs, args.steps, args.seed, args.policy, args.depth, dev)
        result["lags"].append(measure(agent, env, buf, lag, args.rows, gen))
    show(result)
    write_json(args.out, result)


if __name__ == "__main__":
    main()
