"""Train a read-out of the pose of the robot on the beliefs of a trained robot, and measure it on
the states that the planner predicts (jev/LABELS.md decision 19 and section 10.1).

Usage: readout.py <run folder of one body> <output file> [--eval eval_depth2] [--steps 600] [--envs 256]
                  [--train-seed 6000] [--test-seed 7000]
The run folder is one body folder of first_run.sh. The robot acts with the action rule of the saved
evaluation results/<eval>.json. The learned model of the robot is frozen. Only the read-out trains.

The planner rolls the belief of the robot one step and two steps ahead with its learned model. A
penalty in task terms needs the place of the robot in those predicted states. The pose of the robot
(x, y, cos and sin of the heading) is a part of its observation, so a read-out needs no value that
the robot cannot sense. The script trains four read-outs on the scenes from --train-seed:
  place_now    belief -> pose, trained on the beliefs of the present step only
  place        belief -> pose, trained also on the predicted beliefs 1 and 2 steps ahead
  move_model   present belief, predicted belief, and the sensed present pose -> the change of the pose.
               The present pose is sensed, and the learned model gives the change
  move_action  present belief, the sensed present pose, the actions, and the count of steps -> the
               change of the pose. For 1 step the second action is zero. This read-out does not use
               the learned model of the robot. It is a small motion model that learns from the same data
and measures each on the scenes from --test-seed:
  1. the error of the pose 1 and 2 steps ahead on the actions that the robot took, against the
     error of the guess that the robot does not move. The robot chose its second action from the
     true state after the first step, so the 2-step value of this test can be a little too good.
     The pick test has no such input, and it also gives the error of the pose;
  2. the pick between candidate actions. At a state of the world the script tries 16 actions (8
     samples of the policy and 8 random actions), each for 1 step and for 2 steps, with a restore
     of the world before each. The true poses are the control (option C). The read-out picks the
     candidate that it predicts nearest to a point 1.5 m from the robot. The regret is how much
     farther from the point the picked candidate truly ends than the best candidate. A state in
     which a candidate ends the scene at its first step is left out of the 2-step test.
It writes the numbers to the output file and the read-outs to results/readout_<eval>.pt. It writes
the motion model move_action, with the facts that the planner hook checks, to results/motion_<eval>.pt
(jev/design/PLANNER_HOOK.md section 3).
"""
import argparse
import dataclasses
import json
import math
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)  # the code of this checkout, not an installed copy

from first_run_summary import load_json, read_run_env  # noqa: E402

CANDIDATES = 16  # half are samples of the policy, half are uniform random actions
PROBE_EVERY = 40  # a pick test at each 40th step of the test scenes
POINT_M = 1.5  # the pick test: the distance of the point from the robot
UPDATES, BATCH, RATE = 4000, 4096, 1e-3  # the training of a read-out


def stop(message):
    sys.exit(f"readout.py: {message} Nothing is written.")


def summary(values):
    """Return the median, the mean, and the 90th percentile of a tensor as plain numbers."""
    v = values.double().flatten()
    return {"median": round(v.median().item(), 4), "mean": round(v.mean().item(), 4),
            "p90": round(v.quantile(0.9).item(), 4), "count": int(v.numel())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("out")
    p.add_argument("--eval", default="eval_depth2", help="the saved evaluation in results/, with no ending")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--train-seed", type=int, default=6000)
    p.add_argument("--test-seed", type=int, default=7000)
    cli = p.parse_args()
    if cli.steps < 50 or cli.envs < 1 or cli.train_seed == cli.test_seed:
        stop("--steps must be 50 or more, --envs 1 or more, and the two seeds must differ.")
    env_file = os.path.join(cli.run, "run.env")
    eval_file = os.path.join(cli.run, "results", f"{cli.eval}.json")
    for path in (env_file, eval_file):
        if not os.path.exists(path):
            stop(f"The file {path} does not exist. Give a body folder of a run that ended, and the name of a saved evaluation.")
    settings = read_run_env(env_file)
    args = load_json(eval_file, ["args"])["args"]
    ckpt = os.path.join(cli.run, args["ckpt"])
    if not os.path.exists(ckpt):
        stop(f"The checkpoint {ckpt} does not exist. Train this body again with first_run.sh.")
    # common.py reads QWM_SIM at import, so the settings of the run go into the environment first.
    for key in ("QWM_SIM", "QWM_BODY", "QWM_WS_OPTS"):
        os.environ[key] = settings.get(key, "")

    import torch
    from common import parse_opts, setup, write_json

    from qwm.belief import BeliefConfig, beliefs, fuse_table
    from qwm.buffer import GUARD, Buffer
    from qwm.nets import LATENT, mlp
    from qwm.rlpd import Agent
    from qwm.rollout import Runner
    from qwm.search import SearchConfig, _roll_joint
    from qwm.workshop import WorkshopConfig, WorkshopEnv
    from jev.workshop import motion

    dev = setup(cli.train_seed)
    agent = Agent.load(ckpt, dev)
    nets = agent.nets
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
    body, scale = settings["QWM_BODY"], cfg.arena_half

    def rolled(z, feat, action, types):
        """Return the next latent and its belief, as the search of the planner computes them."""
        z_next = _roll_joint(nets, z, action, types)
        return z_next, fuse_table(nets, z_next, feat)[:, 0]

    @torch.no_grad()
    def probe(env, buf, before, t):
        """Try each candidate action from the state `before`, 1 step and 2 steps. Return the true
        poses and the beliefs that the learned model predicts. The world is restored at the end."""
        after = env.snapshot()
        rows = torch.arange(env.num_envs, device=dev)
        out = beliefs(nets, buf, rows, torch.full_like(rows, t), False, belief_cfg.mask_messages, belief_cfg.roll_messages)
        z, feat = out["table"].reshape(env.num_envs, 1, LATENT), out["feat"].reshape(env.num_envs, 1, -1)
        own = fuse_table(nets, z, feat)[:, 0]
        half = CANDIDATES // 2
        actions = torch.cat((nets.actor.sample_n(own, half), torch.rand(env.num_envs, CANDIDATES - half, 3, device=dev) * 2 - 1), dim=1)
        true1, true2, valid2, b1, b2 = [], [], [], [], []
        for j in range(CANDIDATES):
            action = actions[:, j][:, None, :]
            env.restore(before)
            _, _, term, trunc, info = env.step(action)
            true1.append(info["final_local"][:, 0, :4])
            _, _, _, _, info = env.step(action)
            true2.append(info["final_local"][:, 0, :4])
            valid2.append(~(term | trunc))  # after an end the second step is in a new scene
            z1, belief1 = rolled(z, feat, action, env.types)
            b1.append(belief1)
            b2.append(rolled(z1, feat, action, env.types)[1])
        env.restore(after)
        stack = lambda parts: torch.stack(parts, dim=1)  # noqa: E731
        return {"start": buf.local[rows, t, 0, :4].clone(), "true1": stack(true1), "true2": stack(true2),
                "valid2": stack(valid2), "b0": own, "b1": stack(b1), "b2": stack(b2), "actions": actions}

    @torch.no_grad()
    def collect(seed, with_probes):
        """Run the robot for --steps steps. Return the rows of its history and the pick tests."""
        torch.manual_seed(seed)
        env = WorkshopEnv(cli.envs, body=body, device=dev, cfg=cfg, seed=seed)
        if env.types.numel() != 1:
            stop("This script is for a world with one robot.")
        buf = Buffer(cli.envs, cli.steps + 1, env.types, dev, agent.cfg.full_dim, agent.cfg.local_dim)
        runner = Runner(env, buf, belief_cfg, nets, agent.cfg.obs_mode)
        probes = []
        for t in range(cli.steps):
            take = with_probes and t >= GUARD and t % PROBE_EVERY == 0
            before = env.snapshot() if take else None
            runner.step(policy, search_cfg=scfg)
            if take:
                probes.append(probe(env, buf, before, t))
        # A row counts when the scene goes on for 2 more steps, so that its next 2 poses are its own.
        done = (buf.terminated | buf.truncated)[:, : cli.steps]
        keep = ~done[:, :-2] & ~done[:, 1:-1]
        keep[:, :GUARD] = False
        env_i, row_i = keep.nonzero(as_tuple=True)
        data = {k: [] for k in ("b0", "b1", "b2", "p0", "p1", "p2", "g0", "g1", "g2", "a0", "a1")}
        for start in range(0, env_i.numel(), 8192):
            e, r = env_i[start:start + 8192], row_i[start:start + 8192]
            out = beliefs(nets, buf, e, r, False, belief_cfg.mask_messages, belief_cfg.roll_messages)
            z, feat = out["table"].reshape(e.numel(), 1, LATENT), out["feat"].reshape(e.numel(), 1, -1)
            data["b0"].append(fuse_table(nets, z, feat)[:, 0])
            z1, belief1 = rolled(z, feat, buf.action[e, r], env.types)
            data["b1"].append(belief1)
            data["b2"].append(rolled(z1, feat, buf.action[e, r + 1], env.types)[1])
            for k in range(3):
                data[f"p{k}"].append(buf.local[e, r + k, 0, :4])
                data[f"g{k}"].append(buf.target[e, r + k, 0])
            data["a0"].append(buf.action[e, r, 0])
            data["a1"].append(buf.action[e, r + 1, 0])
        return {k: torch.cat(v) for k, v in data.items()}, probes

    def fit(beliefs_in, poses, seed=0):
        """Train one read-out with the mean squared error. Return the network."""
        torch.manual_seed(seed)
        net = mlp(beliefs_in.shape[-1], 4).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=RATE)
        for _ in range(UPDATES):
            rows = torch.randint(beliefs_in.shape[0], (BATCH,), device=dev)
            loss = ((net(beliefs_in[rows]) - poses[rows]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()

    def place_error(pred, true):
        return torch.linalg.vector_norm(pred[..., :2] - true[..., :2], dim=-1) * scale

    def heading_error(pred, true):
        diff = torch.atan2(pred[..., 3], pred[..., 2]) - torch.atan2(true[..., 3], true[..., 2])
        return torch.atan2(torch.sin(diff), torch.cos(diff)).abs() * (180.0 / math.pi)

    # The input of a read-out for the step k: from the beliefs b0 and bk, the present pose, and the
    # actions of the steps (the second action is zero for k = 1). Each tensor has the same lead shape.
    def model_input(b0, bk, start, a0, a1, k):
        return torch.cat((b0, bk, start), dim=-1)

    def action_input(b0, bk, start, a0, a1, k):
        return motion.action_input(b0, start, a0, a1, k)  # one definition, which the planner hook reads

    def taken_input(make, data, k):
        return make(data["b0"], data[f"b{k}"], data["p0"], data["a0"], data["a1"], k)

    def fit_move(make, data):
        inputs = torch.cat([taken_input(make, data, k) for k in (1, 2)])
        return fit(inputs, torch.cat([data[f"p{k}"] - data["p0"] for k in (1, 2)]))

    @torch.no_grad()
    def measure(pose_of, test, probes):
        """Measure one read-out. `pose_of(b0, bk, start, a0, a1, k)` returns the predicted pose."""
        result = {"taken": {}, "pick": {}}
        for k in (1, 2):
            pred = pose_of(test["b0"], test[f"b{k}"], test["p0"], test["a0"], test["a1"], k)
            true = test[f"p{k}"]
            move_true, move_pred = (true - test["p0"])[:, :2] * scale, (pred - test["p0"])[:, :2] * scale
            moved = torch.linalg.vector_norm(move_true, dim=-1) > 0.05
            cosine = torch.nn.functional.cosine_similarity(move_pred[moved], move_true[moved], dim=-1)
            result["taken"][f"{k}_steps"] = {
                "place_error_m": summary(place_error(pred, true)), "heading_error_deg": summary(heading_error(pred, true)),
                "no_move_error_m": summary(place_error(test["p0"], true)),
                "move_direction_cosine": summary(cosine),
                "share_direction_cosine_above_0.9": round((cosine > 0.9).double().mean().item(), 4)}
        gen = torch.Generator(device=dev).manual_seed(cli.test_seed)
        for k in (1, 2):
            regret, random_regret, spread, first, top3, error = [], [], [], [], [], []
            for item in probes:
                true, actions = item[f"true{k}"], item["actions"]
                wide = lambda t: t[:, None, :].expand(-1, actions.shape[1], -1)  # noqa: E731
                pred = pose_of(wide(item["b0"]), item[f"b{k}"], wide(item["start"]), actions, actions, k)
                valid = item["valid2"] if k == 2 else torch.ones_like(item["valid2"])
                angle = torch.rand(true.shape[0], device=dev, generator=gen) * 2 * math.pi
                point = item["start"][:, :2] + (POINT_M / scale) * torch.stack((torch.cos(angle), torch.sin(angle)), dim=-1)
                inf = torch.full(valid.shape, math.inf, device=dev)
                cost_true = torch.where(valid, torch.linalg.vector_norm(true[..., :2] - point[:, None], dim=-1) * scale, inf)
                cost_pred = torch.where(valid, torch.linalg.vector_norm(pred[..., :2] - point[:, None], dim=-1) * scale, inf)
                rows = valid.all(dim=1)  # each candidate counts, so that the read-out can pick each
                best = cost_true.min(dim=1).values
                picked = cost_true.gather(1, cost_pred.argmin(dim=1, keepdim=True))[:, 0]
                finite = torch.where(valid, cost_true, torch.zeros_like(cost_true))
                count = valid.sum(dim=1).clamp(min=1)
                regret.append((picked - best)[rows])
                random_regret.append((finite.sum(dim=1) / count - best)[rows])
                spread.append((torch.where(valid, cost_true, -inf).max(dim=1).values - best)[rows])
                rank = (cost_true < picked[:, None]).sum(dim=1)  # the count of candidates that are truly better
                first.append((rank == 0)[rows])
                top3.append((rank < 3)[rows])
                error.append(place_error(pred, true)[valid])
            result["pick"][f"{k}_steps"] = {
                "regret_m": summary(torch.cat(regret)), "regret_of_a_random_pick_m": summary(torch.cat(random_regret)),
                "best_to_worst_m": summary(torch.cat(spread)),
                "share_picks_the_best": round(torch.cat(first).double().mean().item(), 4),
                "share_picks_one_of_the_best_3": round(torch.cat(top3).double().mean().item(), 4),
                "place_error_m": summary(torch.cat(error)), "candidates": CANDIDATES}
        return result

    @torch.no_grad()
    def present(net, test):
        """Measure what the belief of the present step holds: the pose, and the values of the
        decoder that the training of the robot made (the held flag and the crate from the robot)."""
        out = {"place_error_m": summary(place_error(net(test["b0"]), test["p0"])),
               "heading_error_deg": summary(heading_error(net(test["b0"]), test["p0"]))}
        for k in range(3):
            decoded, target = nets.dec_b(test[f"b{k}"]), test[f"g{k}"]
            out[f"decoder_{k}_steps"] = {
                "held_flag_right": round(((decoded[:, 4] > 0.5) == (target[:, 4] > 0.5)).double().mean().item(), 4),
                "crate_from_robot_error_m": summary(place_error(decoded, target))}
        return out

    train, _ = collect(cli.train_seed, with_probes=False)
    test, probes = collect(cli.test_seed, with_probes=True)
    place_now = fit(train["b0"], train["p0"])
    place = fit(torch.cat([train[f"b{k}"] for k in range(3)]), torch.cat([train[f"p{k}"] for k in range(3)]))
    move_model, move_action = fit_move(model_input, train), fit_move(action_input, train)
    readouts = {
        "place_now": lambda b0, bk, start, a0, a1, k: place_now(bk),
        "place": lambda b0, bk, start, a0, a1, k: place(bk),
        "move_model": lambda b0, bk, start, a0, a1, k: start + move_model(model_input(b0, bk, start, a0, a1, k)),
        "move_action": lambda b0, bk, start, a0, a1, k: start + move_action(action_input(b0, bk, start, a0, a1, k)),
    }
    result = {
        "settings": settings, "eval": cli.eval, "rule": {k: args[k] for k in ("depth", "policy", "scorer")},
        "envs": cli.envs, "steps": cli.steps, "train_seed": cli.train_seed, "test_seed": cli.test_seed,
        "train_rows": int(train["b0"].shape[0]), "test_rows": int(test["b0"].shape[0]),
        "pick_tests": int(sum(item["start"].shape[0] for item in probes)), "point_m": POINT_M, "dt": cfg.dt,
        "present_step": {"test_scenes": present(place_now, test), "train_scenes": present(place_now, train)},
        "readouts": {name: measure(pose_of, test, probes) for name, pose_of in readouts.items()},
    }
    name = cli.eval[len("eval_"):] if cli.eval.startswith("eval_") else cli.eval
    torch.save({"place_now": place_now.state_dict(), "place": place.state_dict(), "move_model": move_model.state_dict(),
                "move_action": move_action.state_dict(), "eval": cli.eval, "train_seed": cli.train_seed},
               os.path.join(cli.run, "results", f"readout_{name}.pt"))
    write_json(cli.out, result)
    motion.save(os.path.join(cli.run, "results", f"motion_{cli.eval}.pt"), move_action,
                motion_facts(result, settings, args, ckpt, cfg, body))
    now = result["present_step"]["test_scenes"]
    print(f"{body}: the belief of the present step gives the place with a median error of {now['place_error_m']['median']:.3f} m "
          f"and the heading with {now['heading_error_deg']['median']:.1f} degrees")
    for name, row in result["readouts"].items():
        taken, pick = row["taken"], row["pick"]
        print(f"{body} {name:11s} place error, median m: " + ", ".join(
            f"{k} steps {taken[f'{k}_steps']['place_error_m']['median']:.3f} (no move {taken[f'{k}_steps']['no_move_error_m']['median']:.3f})"
            for k in (1, 2)) + ". Pick regret, mean m: " + ", ".join(
            f"{k} steps {pick[f'{k}_steps']['regret_m']['mean']:.3f} (random {pick[f'{k}_steps']['regret_of_a_random_pick_m']['mean']:.3f}, "
            f"best to worst {pick[f'{k}_steps']['best_to_worst_m']['mean']:.3f})" for k in (1, 2)))


def commit_of_checkout():
    """git rev-parse HEAD of this checkout, with "dirty" when the tree has changes."""
    git = lambda *words: subprocess.run(["git", "-C", ROOT, *words], capture_output=True, text=True)  # noqa: E731
    head = git("rev-parse", "HEAD")
    if head.returncode != 0:
        return "unknown: git rev-parse failed"
    return head.stdout.strip() + (" dirty" if git("status", "--porcelain").stdout.strip() else "")


def motion_facts(result, settings, args, ckpt, cfg, body):
    """The facts of the motion file besides its weights (PLANNER_HOOK.md section 3)."""
    from jev.workshop import motion

    row = result["readouts"]["move_action"]
    error = {
        "taken": {f"{k}_steps": {s: row["taken"][f"{k}_steps"]["place_error_m"][s] for s in ("median", "p90")} for k in (1, 2)},
        "pick": {f"{k}_steps": {s: row["pick"][f"{k}_steps"]["place_error_m"][s] for s in ("median", "p90")} for k in (1, 2)},
        "pick_regret": {f"{k}_steps": {s: row["pick"][f"{k}_steps"]["regret_m"][s] for s in ("median", "mean", "p90")}
                        for k in (1, 2)},
    }
    return {"arena_half": cfg.arena_half, "dt": cfg.dt, "body": body, "task": motion.TASK,
            "QWM_WS_OPTS": settings.get("QWM_WS_OPTS", ""),
            "checkpoint": {"path": args["ckpt"], "sha256": motion.sha256(ckpt)},
            "eval": {"name": result["eval"], "args": args}, "commit": commit_of_checkout(),
            "train_seed": result["train_seed"], "test_seed": result["test_seed"], "envs": result["envs"],
            "steps": result["steps"], "train_rows": result["train_rows"], "test_rows": result["test_rows"],
            "error": error}


if __name__ == "__main__":
    main()
