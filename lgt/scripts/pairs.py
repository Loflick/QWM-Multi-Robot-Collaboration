"""Step 4, first part: the paired scenes of PLAN.md section 5.7 and every latent that step 4 needs.

    python scripts/pairs.py --a runs/pusher_dinov2_on_s0 --b runs/gripper_siglip_on_s0 --scenes 6000 --seed 7

A run is a directory, or a directory name below --root. The script renders and encodes each
image one time and stores only latents, poses, and the split:

- paired scenes: one box pose, drawn as the env draws it, rendered once for each robot with its
  own body at its own independent pose. Split 4/6 fit, 1/6 select, 1/6 report.
- reverse-check scenes: one robot position for both robots, two independent box poses.
- states of each robot: a scripted controller with action noise drives a GoalSim; snapshots give
  z_w, z_b, and the true poses for the value read and the z_b probes.
- controls: the backbone features reduced to 32 dimensions by a PCA on the fit scenes, and the
  z_w of two untrained copies of the networks.

Output: runs/pairs/<A>__<B>.pt. The script stops when the two run records do not fit.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch
from torch import Tensor, nn

from lgt.align import check_pair, checkpoint_sha, run_path
from lgt.nets import Nets
from lgt.record import ROOT, base_record, pick_device, root_dir, same_lock, save
from lgt.runs import load_backbone_of, load_run
from lgt.sim import GoalSim, Scripted, SimConfig
from lgt.task import draw_box, encode_scenes, free_robot, mixed_robot

RAW_DIM = 32
STATE_NOISE = 0.2
STATE_ENVS, SNAPSHOTS = 500, (0, 20, 40, 60)          # 2,000 states of each robot
SMOKE_SCENES, SMOKE_STATE_ENVS, SMOKE_SNAPSHOTS = 96, 16, (0, 6)
POSES = {"mixed": mixed_robot, "free": free_robot}


def split(n: int) -> dict[str, list[int]]:
    fit, sel = n * 4 // 6, n // 6
    return {"fit": [0, fit], "select": [fit, fit + sel], "report": [fit + sel, n]}


def untrained(g: int, gen: torch.Generator, dev: torch.device) -> Nets:
    """A copy of the networks that never trained. Every Linear layer draws from `gen`."""
    with torch.random.fork_rng(devices=[]):          # Nets() draws first weights from the global stream
        nets = Nets(g)
    with torch.no_grad():
        for mod in nets.modules():
            if isinstance(mod, nn.Linear):
                bound = 1.0 / math.sqrt(mod.in_features)
                mod.weight.copy_((torch.rand(mod.weight.shape, generator=gen) * 2 - 1) * bound)
                mod.bias.copy_((torch.rand(mod.bias.shape, generator=gen) * 2 - 1) * bound)
    return nets.to(dev).eval().requires_grad_(False)


def free_of_both(box_a: Tensor, box_b: Tensor, cfg: SimConfig, gen: torch.Generator) -> Tensor:
    """Robot positions [n, 2] at least start_clear from both box centers."""
    n, limit = box_a.shape[0], cfg.arena_half - cfg.robot_radius
    robot, todo = torch.zeros(n, 2), torch.ones(n, dtype=torch.bool)
    for _ in range(64):
        cand = (torch.rand(n, 2, generator=gen) * 2 - 1) * limit
        ok = todo & ((cand - box_a[:, :2]).norm(dim=-1) >= cfg.start_clear) \
            & ((cand - box_b[:, :2]).norm(dim=-1) >= cfg.start_clear)
        robot[ok], todo = cand[ok], todo & ~ok
        if not todo.any():
            return robot
    raise RuntimeError("no robot position free of both boxes in 64 draws; check SimConfig.")


@torch.no_grad()
def scene_latents(nets: Nets, blank: Nets, bb, box: Tensor, robot: Tensor, form: str, cfg: SimConfig):
    """Features [N, G*G*64] float16, z_w of the trained and of the untrained networks, all on CPU."""
    feat = encode_scenes(bb, box, robot, form, cfg)
    return feat.flatten(1).cpu(), nets.e_w(feat).cpu(), blank.e_w(feat).cpu()


@torch.no_grad()
def states(nets: Nets, bb, form: str, cfg: SimConfig, envs: int, snapshots: tuple[int, ...], seed: int,
           dev: torch.device) -> dict[str, Tensor]:
    """Snapshots of a scripted controller with action noise. Row order: snapshot, then env."""
    sim = GoalSim(envs, form, cfg, seed, str(dev))
    ctrl = Scripted(sim, STATE_NOISE, seed)
    rows = []
    for t in range(max(snapshots) + 1):
        if t in snapshots:
            feat = encode_scenes(bb, sim.box, sim.robot, form, cfg)
            rows.append({"z_w": nets.e_w(feat), "z_b": nets.e_b(sim.proprio()), "box": sim.box.clone(),
                         "robot": sim.robot.clone(), "env": torch.arange(envs, device=dev)})
        sim.step(ctrl.act())
    return {k: torch.cat([r[k] for r in rows]).cpu() for k in rows[0]}


def pca(flat: Tensor, fit: list[int], dim: int = RAW_DIM) -> Tensor:
    """Project every row onto the first `dim` principal directions of the fit rows."""
    x = flat.float()
    mu = x[fit[0]:fit[1]].mean(0)
    _, _, vt = torch.linalg.svd(x[fit[0]:fit[1]] - mu, full_matrices=False)
    return (x - mu) @ vt[:dim].T


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--a", required=True, help="run directory of robot A, or its name below --root")
    p.add_argument("--b", required=True, help="run directory of robot B, or its name below --root")
    p.add_argument("--scenes", type=int, default=6000)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--robot-pose", choices=sorted(POSES), default="free",
                   help="robot pose in a paired scene; PLAN.md 5.7 says free")
    p.add_argument("--root", default=str(ROOT / "runs"))
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)
    here = base_record(SimConfig())                  # the environment check comes first
    root, dev = root_dir(args.root, args.smoke), pick_device(args.smoke)
    run_a, run_b = run_path(args.a, root), run_path(args.b, root)
    name_a, name_b = run_a.name, run_b.name
    if run_a == run_b:
        raise RuntimeError(f"--a and --b name the same run {run_a}. A pair needs two runs.")
    nets_a, rec_a = load_run(run_a, dev)
    nets_b, rec_b = load_run(run_b, dev)
    here["sim"] = rec_a["sim"]
    same_lock(here, rec_a, f"this script and run {name_a}")
    check_pair(rec_a, rec_b, name_a, name_b)
    cfg = SimConfig(**rec_a["sim"])
    bb_a = load_backbone_of(root, rec_a, dev)
    same_bb = all(rec_a[k] == rec_b[k] for k in ("backbone", "g", "pca_sha256"))    # else load_backbone_of checks
    bb_b = bb_a if same_bb else load_backbone_of(root, rec_b, dev)

    n = SMOKE_SCENES if args.smoke else args.scenes
    parts = split(n)
    if parts["fit"][1] < 2 * RAW_DIM:              # the PCA and the canonical correlations need it
        raise ValueError(f"--scenes must give at least {2 * RAW_DIM} fit scenes; {n} scenes give {parts['fit'][1]}.")
    envs, snaps = (SMOKE_STATE_ENVS, SMOKE_SNAPSHOTS) if args.smoke else (STATE_ENVS, SNAPSHOTS)
    gen = torch.Generator().manual_seed(args.seed)
    pose = POSES[args.robot_pose]
    box = draw_box(n, cfg, gen)
    robot_a, robot_b = pose(box, cfg, gen), pose(box, cfg, gen)
    rev_box_a, rev_box_b = draw_box(n, cfg, gen), draw_box(n, cfg, gen)
    rev_robot = free_of_both(rev_box_a, rev_box_b, cfg, gen)
    blank_a = untrained(rec_a["g"], torch.Generator().manual_seed(args.seed + 1), dev)
    blank_b = untrained(rec_b["g"], torch.Generator().manual_seed(args.seed + 2), dev)

    flat_a, z_a, u_a = scene_latents(nets_a, blank_a, bb_a, box, robot_a, rec_a["form"], cfg)
    print(f"paired scenes of {name_a}: {n}", flush=True)
    flat_b, z_b, u_b = scene_latents(nets_b, blank_b, bb_b, box, robot_b, rec_b["form"], cfg)
    print(f"paired scenes of {name_b}: {n}", flush=True)
    _, rev_a, _ = scene_latents(nets_a, blank_a, bb_a, rev_box_a, rev_robot, rec_a["form"], cfg)
    _, rev_b, _ = scene_latents(nets_b, blank_b, bb_b, rev_box_b, rev_robot, rec_b["form"], cfg)
    print(f"reverse-check scenes: {n}", flush=True)
    st_a = states(nets_a, bb_a, rec_a["form"], cfg, envs, snaps, args.seed + 1, dev)
    st_b = states(nets_b, bb_b, rec_b["form"], cfg, envs, snaps, args.seed + 2, dev)
    print(f"states: {st_a['z_w'].shape[0]} of each robot", flush=True)

    out = root / "pairs" / f"{name_a}__{name_b}.pt"
    record = {**here, "a": name_a, "b": name_b, "run_a": str(run_a), "run_b": str(run_b),
              "record_a": rec_a, "record_b": rec_b, "sha_a": checkpoint_sha(run_a), "sha_b": checkpoint_sha(run_b),
              "seed": args.seed, "scenes": n, "split": parts, "robot_pose": args.robot_pose,
              "state_envs": envs, "snapshots": list(snaps), "state_noise": STATE_NOISE, "smoke": args.smoke}
    save(out, {"record": record, "box": box, "robot_a": robot_a, "robot_b": robot_b, "z_a": z_a, "z_b": z_b,
               "raw_a": pca(flat_a, parts["fit"]), "raw_b": pca(flat_b, parts["fit"]), "untrained_a": u_a,
               "untrained_b": u_b, "rev_box_a": rev_box_a, "rev_box_b": rev_box_b, "rev_robot": rev_robot,
               "rev_z_a": rev_a, "rev_z_b": rev_b, "states_a": st_a, "states_b": st_b})
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
