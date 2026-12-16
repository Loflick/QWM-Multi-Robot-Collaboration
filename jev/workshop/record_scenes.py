"""Run one evaluation of a workshop run again and keep each scene, step by step.

Usage: record_scenes.py <run folder of one body> [--eval eval_depth2] [--allow-diff] [--hook-run]
The run folder is one body folder of first_run.sh, for example <WS_OUT>/car_s0. The script reads
the settings from run.env and the arguments from the saved evaluation results/<eval>.json, so the
record uses the scenes, the checkpoint, and the action rule of that evaluation. It writes
results/scenes_<eval without "eval_">.npz in the same folder. A record of the task Deliver is an
input of failure_page.py and notes_page.py. It needs the GPU for a search depth of 0 or more.
The record holds the state before each step and the action of that step. The last frame of a scene
is the state at its end and has no action (zeros). The keys are in jev/design/KIT.md section 9:
the state of each frame (with the kit parts of the task and each task tensor as task_<name>), the
outcome of each scene (success, failed, final_<name>), and the task, the gates, and the mover radius.
The script stops and writes no record when a scene has another outcome than in the saved evaluation,
unless --allow-diff is given.
Without --hook-run the script records a baseline: it refuses a saved evaluation that ran with the
planner hook. With --hook-run it records a retry (jev/design/RETRY_LOOP.md): the saved evaluation
must have the hook on with the motion model as source, and the record runs the same hook. Such a
record holds hook = 1.
"""
import argparse
import dataclasses
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)  # the code of this checkout, not an installed copy

import numpy as np  # noqa: E402
import torch  # noqa: E402
from first_run_summary import read_run_env  # noqa: E402

from qwm.workshop import BODIES, CORE_SAVED, WorkshopConfig, WorkshopEnv  # noqa: E402

DELIVER = "deliver"
OBSERVATIONS = ("final_local", "final_full")  # the info keys of the full observation, too large for a record


class RecordingEnv(WorkshopEnv):
    """A workshop world that keeps the first episode of each scene."""

    rec = None  # the record starts at the first step: the runner resets the world before it

    def frame_state(self) -> dict[str, torch.Tensor]:
        """Return the state that the record keeps for each frame."""
        state = {"robot": self.robot, "crates": self.crates, "held": self.held, "crate_on": self.crate_on}
        if self.num_gates:
            state["gate_closed"] = self.gate_closed
        if self.num_movers:
            state["movers"] = self.movers()
            state["mover_touch"] = self.mover_touch
        # A stage or a timer of a task has no geometry, so its tensor goes into the record (FD6, FD9).
        for name in self._SAVED[len(CORE_SAVED):]:
            state[f"task_{name}"] = getattr(self, name)
        return state

    def _keep(self, frame, rows, actions=None):
        if actions is not None:
            self.rec["action"][frame, rows] = actions[rows, 0]
        for key, value in self.frame_state().items():
            self.rec[key][frame, rows] = value[rows]

    def step(self, actions):
        if self.rec is None:
            frames, shape = self.cfg.horizon + 1, (self.num_envs,)
            self.rec = {k: torch.zeros(frames, *v.shape, dtype=v.dtype, device=self.device)
                        for k, v in self.frame_state().items()}
            self.rec["action"] = torch.zeros(frames, self.num_envs, 3, device=self.device)
            self.pillars0 = self.pillars.clone()
            self.bays0 = self.bays.clone() if self.task.name == DELIVER else None
            self.length = torch.zeros(shape, dtype=torch.long, device=self.device)
            self.alive = torch.ones(shape, dtype=torch.bool, device=self.device)
            self.outcome = None  # success, failed, and the finals of the step that ends each first episode
            self.t = 0
        self._keep(self.t, self.alive, actions)
        self.ending = torch.zeros_like(self.alive)
        out = super().step(actions)
        info = out[4]
        if self.outcome is None:
            self.outcome = {k: torch.zeros_like(v) for k, v in info.items() if k not in OBSERVATIONS}
        for key, value in self.outcome.items():
            value[self.ending] = info[key][self.ending]
        self.t += 1
        return out

    def _reset_masked(self, mask):
        if self.rec is not None:
            # The step calls this before it writes the next scene, so the world still holds
            # the last state of the episode.
            first = mask & self.alive
            self._keep(self.t + 1, first)
            self.length[first] = self.t + 1
            self.alive &= ~mask
            self.ending = first
        super()._reset_masked(mask)


def collect(env: RecordingEnv, success: torch.Tensor, seed: int) -> dict[str, np.ndarray]:
    """Return the arrays of one batch, scene axis first. `success` is per_env_success of the evaluation.

    A scene repeats its last frame after its end, so each scene has horizon + 1 frames. A record that
    does not show the outcome of the evaluation raises RuntimeError: that is a defect of this tool.
    """
    if env.rec is None or bool(env.alive.any()):
        raise RuntimeError("The world made no step, or a scene did not end inside the horizon. This is a defect of the record.")
    frame = torch.minimum(torch.arange(env.cfg.horizon + 1, device=env.device)[:, None], env.length[None, :])
    rows = torch.arange(env.num_envs, device=env.device)[None, :]
    out = {k: v[frame, rows].transpose(0, 1).cpu() for k, v in env.rec.items()}
    out |= {k: v.cpu() for k, v in env.outcome.items()}
    success = success.cpu()
    if not torch.equal(out["success"], success):
        raise RuntimeError("The success of the step that ends a scene differs from the success of the evaluation. "
                           "This is a defect of the record.")
    scene, end = torch.arange(env.num_envs), env.length.cpu()
    if env.task.name == DELIVER:
        # The rule of Deliver on the last frame, so that the frames show the outcome.
        in_bay = torch.linalg.vector_norm(out["crates"][scene, end] - env.bays0.cpu(), dim=-1) < env.cfg.bay_tol
        solved = in_bay.all(dim=1) & (out["held"][scene, end] < 0)
        if not torch.equal(solved, success):
            raise RuntimeError("The last frame of a scene does not match its outcome. This is a defect of the record.")
        out["bays"] = env.bays0.cpu()
    out["held"] = out["held"].to(torch.int8)
    out |= {"pillars": env.pillars0.cpu(), "length": end, "seed": torch.full((env.num_envs,), seed), "row": scene}
    return {k: v.numpy() for k, v in out.items()}


def world_keys(env: WorkshopEnv) -> dict:
    """Return the keys of the file that name the task and its kit parts."""
    return {"task": env.task.name, "gates": env.gates.cpu().numpy(), "mover_radius": env.mover_radius}


def stop(message):
    sys.exit(f"record_scenes.py: {message} No record is written.")


def load_inputs(run, name, hook_run=False):
    """Return the settings, the saved evaluation, and the checkpoint path. Stop when one is missing.

    hook_run says which kind of evaluation the caller records: a retry with the planner hook, or a baseline."""
    if not name.startswith("eval_") or os.sep in name or name.endswith(".json"):
        stop(f"--eval takes the name of a result file with no folder and no ending, for example eval_depth2. Got {name!r}.")
    env_file = os.path.join(run, "run.env")
    eval_file = os.path.join(run, "results", f"{name}.json")
    for path in (env_file, eval_file):
        if not os.path.exists(path):
            stop(f"The file {path} does not exist. Give a body folder of a run that ended.")
    settings, saved = read_run_env(env_file), json.load(open(eval_file))
    if settings.get("QWM_SIM") != "workshop" or not settings.get("QWM_BODY"):
        stop(f"The file {env_file} does not name the workshop world and a body.")
    if saved["args"]["wm"] != "trained":
        stop("The saved evaluation used a random world model. This script does not record that control.")
    if saved["args"].get("action_seed") is not None:
        stop(f"The saved evaluation {eval_file} is a plain second try with its own action seed. This script does not record one.")
    if saved["args"].get("hook") and not hook_run:
        stop(f"The saved evaluation {eval_file} ran with the planner hook, so it is not a baseline. "
             "Give the result file of a run with no --hook, or give --hook-run to record a retry.")
    if hook_run and not saved["args"].get("hook"):
        stop(f"The saved evaluation {eval_file} ran with no planner hook, and --hook-run records a retry. "
             "Give the result file of a run with --hook, or leave --hook-run out.")
    if hook_run and saved["args"].get("source") != "model":
        stop(f"The saved evaluation {eval_file} used the pose source {saved['args'].get('source')!r}. Source C refuses "
             "the world of a record, so this script records a retry with --source model only.")
    ckpt = os.path.join(run, saved["args"]["ckpt"])
    if not os.path.exists(ckpt):
        stop(f"The checkpoint {ckpt} does not exist. Train this body again with first_run.sh.")
    return settings, saved, ckpt


def retry_hook(parser, args, run, ckpt, policy, dev):
    """Return make_hook(batch, seed, env) of a saved evaluation with the hook.

    The evaluation ran in the body folder, so its paths are relative to that folder."""
    from evaluate import planner_hook  # scripts/evaluate.py: one definition of how the arguments make a hook

    paths = {"ckpt": ckpt, "motion": os.path.join(run, args["motion"]), "rules": os.path.join(run, args["rules"])}
    try:
        return planner_hook(parser, argparse.Namespace(**{**args, **paths}), policy, dev)
    except (OSError, ValueError) as err:  # Refusal is a ValueError; a missing or cut file is an OSError
        stop(f"The hook of the saved evaluation did not start: {err}")


def git(*args):
    return subprocess.run(["git", "-C", ROOT, *args], capture_output=True, text=True)


def check_code(settings):
    """Warn when the code that the record runs is not the code of the run. Return the present commit."""
    run_commit = settings.get("commit", "").split()
    present = git("rev-parse", "HEAD").stdout.strip()
    if git("status", "--porcelain", "--untracked-files=no").stdout.strip():
        present += " dirty"
    if not run_commit:
        print("warning: run.env names no commit, so the record cannot show that it runs the code of the run.")
        return present
    code = git("diff", "--quiet", run_commit[0], "--", "qwm", "scripts").returncode
    if code == 1 or "dirty" in run_commit:
        print(f"warning: the code in qwm/ or scripts/ of this checkout ({present}) differs from the code of the run "
              f"({' '.join(run_commit)}). Scenes can get another outcome than in the saved evaluation.")
    elif code != 0:
        print(f"warning: git cannot compare this checkout with the commit {run_commit[0]} of the run. "
              "Scenes can get another outcome than in the saved evaluation.")
    return present


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--eval", default="eval_depth2", help="the saved evaluation in results/, with no ending")
    p.add_argument("--allow-diff", action="store_true",
                   help="write the record also when a scene has another outcome than in the saved evaluation")
    p.add_argument("--hook-run", action="store_true",
                   help="record a retry: the saved evaluation ran with the planner hook and --source model")
    cli = p.parse_args()
    settings, saved, ckpt = load_inputs(cli.run, cli.eval, cli.hook_run)
    present = check_code(settings)
    # common.py reads QWM_SIM at import, so the settings of the run go into the environment first.
    for key in ("QWM_SIM", "QWM_BODY", "QWM_WS_OPTS"):
        os.environ[key] = settings.get(key, "")

    from common import clamp_envs, parse_opts, setup

    from qwm.belief import BeliefConfig
    from qwm.evaluate import run_batch
    from qwm.rlpd import Agent
    from qwm.search import SearchConfig

    args = saved["args"]
    dev = setup(args["seed"])
    agent = Agent.load(ckpt, dev)
    # The next lines repeat scripts/evaluate.py, so the record uses the settings of the evaluation.
    belief_cfg = BeliefConfig(lag=args["lag"], dropout=args["dropout"], mask_messages=args["no_messages"],
                              roll_messages=not args["no_roll"])
    if args["depth"] >= 0:
        policy, scfg = "search", SearchConfig(
            args["depth"], args["candidates"], args["beam"], args["beta"], args["mode"], args["scorer"],
            args["gate"], args["gate_fallback"], args["gate_shuffle"], args["lcb"])
    else:
        policy, scfg = args["policy"], None
    cfg = WorkshopConfig()
    cfg = dataclasses.replace(cfg, **parse_opts(cfg, settings.get("QWM_WS_OPTS", "")))
    body = settings["QWM_BODY"]
    make_hook = retry_hook(p, args, cli.run, ckpt, policy, dev) if cli.hook_run else None

    parts = {}
    for i in range(args["batches"]):
        seed = args["seed"] + i
        torch.manual_seed(seed)  # as qwm.evaluate.evaluate does
        env = RecordingEnv(clamp_envs(args["envs"], False), body=body, device=dev, cfg=cfg, seed=seed)
        hook = None if make_hook is None else make_hook(i, seed, env)
        result = run_batch(agent, env, belief_cfg, policy, scfg, cfg.horizon, hook)
        success = torch.tensor(result["per_env_success"], dtype=torch.bool)
        for key, value in collect(env, success, seed).items():
            parts.setdefault(key, []).append(value)
        print(f"batch {i}: seed {seed}, success {success.float().mean().item():.4f}")

    data = {k: np.concatenate(v) for k, v in parts.items()}
    before = np.array(saved["per_batch_success"], dtype=bool).reshape(-1)
    changed = int((before != data["success"]).sum())
    print(f"success {data['success'].mean():.4f} on {len(before)} scenes; the saved evaluation gave {before.mean():.4f}; "
          f"{changed} scenes have another outcome than in the saved evaluation")
    if changed and not cli.allow_diff:
        stop(f"{changed} scenes have another outcome than in the saved evaluation, so the record does not show "
             "that evaluation. Check out the commit of run.env and run again, or give --allow-diff to keep the record.")
    spec = BODIES[body]
    out = os.path.join(cli.run, "results", f"scenes_{cli.eval[len('eval_'):]}.npz")
    # The record is written under another name and then moved, so a stopped run leaves no cut record.
    part = out[: -len(".npz")] + f".tmp{os.getpid()}.npz"
    np.savez_compressed(
        part, **data, **world_keys(env), saved_success=before, walls=env.walls.cpu().numpy(), body=body, depth=args["depth"],
        policy=args["policy"], scorer=args["scorer"], first_seed=args["seed"], hook=int(cli.hook_run),
        opts=settings.get("QWM_WS_OPTS", ""), commit=settings.get("commit", ""), record_commit=present, train_seed=settings.get("SEED", ""),
        arena_half=cfg.arena_half, crate_radius=cfg.crate_radius, bay_tol=cfg.bay_tol,
        pillar_radius=cfg.pillar_radius, tow_link=cfg.tow_link, dt=cfg.dt,
        body_radius=spec.radius, body_reach=spec.reach, body_handle=spec.handle)
    os.replace(part, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
