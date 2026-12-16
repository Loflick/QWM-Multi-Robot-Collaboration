"""Evaluate a checkpoint at test time settings.

Usage: python scripts/evaluate.py --ckpt checkpoints/belief.pt --depth 2 --lag 1 --beta 0.5
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from common import SIM, make_env, parse_opts, setup, write_json  # noqa: E402

from qwm.belief import BeliefConfig  # noqa: E402
from qwm.evaluate import evaluate  # noqa: E402
from qwm.rlpd import Agent  # noqa: E402
from qwm.search import SearchConfig  # noqa: E402


def add_eval_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--ckpt", default="checkpoints/belief.pt")
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--batches", type=int, default=3)
    p.add_argument("--team", default=None, help="team name or p<N>g<N>s<N>; default QWM_TEAM")
    p.add_argument("--seed", type=int, default=1000)


def add_hook_args(p: argparse.ArgumentParser) -> None:
    """The planner hook, jev/design/PLANNER_HOOK.md section 10. Off is the baseline path."""
    p.add_argument("--hook", action="store_true", help="turn on the planner hook")
    p.add_argument("--motion", default=None, help="the motion file results/motion_<eval>.pt of source model")
    p.add_argument("--source", choices=["model", "sim"], default=None, help="B (model) or the control C (sim)")
    p.add_argument("--rules", default=None, help='the rule file {"active": [{"penalty", "batch", "row"}]}')
    p.add_argument("--lookahead", type=int, choices=[1, 2], default=None, help="1 step, or 2 steps with a held action")
    p.add_argument("--weight-form", choices=["fixed", "filter", "rank"], default=None)
    p.add_argument("--weight", type=float, default=None, help="fixed: score -= w * cost in the search rules; "
                   "the rules sample and mean pick the least cost and do not read this value")
    p.add_argument("--reject", type=float, default=None, help="filter: a cost above this value rejects a candidate")
    p.add_argument("--tol", type=float, default=None, help="rank: keep the candidates with a cost of at most min + tol")
    p.add_argument("--extra-candidates", type=int, default=None, help="sample and mean: the count of extra candidates")
    p.add_argument("--max-error-1", type=float, default=0.05, help="the refusal limit of the motion model, m, 1 step")
    p.add_argument("--max-error-2", type=float, default=0.08, help="the refusal limit of the motion model, m, 2 steps")


def planner_hook(p: argparse.ArgumentParser, args, policy: str, dev):
    """Return make_hook(batch, seed, env) for evaluate. A refusal raises Refusal with its cause."""
    from jev.workshop.hook import (MotionSource, PlannerHook, SimSource, active_masks, hook_arg_problems,
                                   load_rules, penalties_of)
    from jev.workshop.motion import RULE_ARGS, TASK, MotionModel, sha256
    from qwm.workshop import WorkshopConfig

    missing = hook_arg_problems(vars(args), policy)
    if missing:
        p.error(f"the hook needs {', '.join(missing)}. Nothing ran. Give each value: these have no default.")
    if SIM != "workshop":
        p.error(f"the hook works on the workshop world only, QWM_SIM is {SIM}. Nothing ran. Set QWM_SIM=workshop.")
    model = None
    if args.source == "model":
        expect = {"body": os.environ.get("QWM_BODY"), "task": TASK, "QWM_WS_OPTS": os.environ.get("QWM_WS_OPTS", ""),
                  "sha256": sha256(args.ckpt)}
        ws = WorkshopConfig()
        ws = dataclasses.replace(ws, **parse_opts(ws, expect["QWM_WS_OPTS"]))  # the world of make_env
        expect.update(arena_half=ws.arena_half, dt=ws.dt, eval_args={k: getattr(args, k) for k in RULE_ARGS})
        model = MotionModel.load(args.motion, expect, args.max_error_1, args.max_error_2, dev)
    penalties = penalties_of(TASK)
    rules = load_rules(args.rules, penalties, args.batches)
    value = {"fixed": args.weight, "filter": args.reject, "rank": args.tol}[args.weight_form]

    def make_hook(batch, seed, env):
        source = MotionSource(model) if model is not None else SimSource(env)
        masks = active_masks(rules, batch, penalties, env.num_envs, env.device)
        return PlannerHook(env, source, penalties, masks, args.lookahead, args.weight_form, value,
                           args.extra_candidates, seed)
    return make_hook


def main() -> None:
    p = argparse.ArgumentParser()
    add_eval_args(p)
    p.add_argument("--depth", type=int, default=-1, help="-1 means no search")
    p.add_argument("--beta", type=float, default=0.5)
    p.add_argument("--candidates", type=int, default=8)
    p.add_argument("--beam", type=int, default=4)
    p.add_argument("--mode", default="independent")
    p.add_argument("--lag", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--policy", choices=["mean", "sample"], default="mean", help="no search policy")
    p.add_argument("--no-messages", action="store_true", help="ablation: self only beliefs")
    p.add_argument("--no-roll", action="store_true", help="ablation: stale messages used without forward correction")
    p.add_argument("--scorer", choices=["q", "decoded", "random"], default="q", help="search node score")
    p.add_argument("--gate", type=float, default=0.0, help="search only where r is at or above this value; 0 disables")
    p.add_argument("--gate-fallback", choices=["sample", "mean"], default="sample", help="action of a gated row")
    p.add_argument("--gate-shuffle", action="store_true", help="control: permute r across rows")
    p.add_argument("--lcb", type=float, default=2.0, help="score is the ensemble mean minus this many std; 0 reproduces results.md sections 3 to 20")
    p.add_argument("--wm", choices=["trained", "random"], default="trained", help="control: random world model")
    p.add_argument("--action-seed", type=int, default=None,
                   help="another seed for the draws of the actions on the scenes of --seed: a plain second try")
    p.add_argument("--out", default="")
    add_hook_args(p)
    args = p.parse_args()
    if args.hook and args.action_seed is not None:
        p.error("--action-seed does not go with --hook: a retry has the draws of the failed attempt. Nothing ran. Leave one out.")
    dev = setup(args.seed)
    agent = Agent.load(args.ckpt, dev)
    belief_cfg = BeliefConfig(lag=args.lag, dropout=args.dropout, mask_messages=args.no_messages,
                              roll_messages=not args.no_roll)
    if args.wm == "random":
        from qwm.nets import WorldModel

        agent.nets.wm = WorldModel().to(dev)
    if args.depth >= 0:
        policy, scfg = "search", SearchConfig(
            args.depth, args.candidates, args.beam, args.beta, args.mode, args.scorer,
            args.gate, args.gate_fallback, args.gate_shuffle, args.lcb)
    else:
        policy, scfg = args.policy, None
    make_hook, rule_facts = None, {}
    if args.hook:
        from jev.workshop.motion import sha256

        make_hook = planner_hook(p, args, policy, dev)
        # Read before the run. The retry loop compares it with its rule file (jev/design/RETRY_LOOP.md section 6).
        rule_facts = {"rules_sha256": sha256(args.rules)}
    res = evaluate(agent, lambda s: make_env(args.envs, s, False, args.team, dev), belief_cfg, policy, scfg,
                   args.batches, args.seed, make_hook, args.action_seed)
    res["args"] = vars(args)
    res.update(rule_facts)
    print({k: round(v, 4) for k, v in res.items() if isinstance(v, float)})
    if args.out:
        write_json(args.out, res)


if __name__ == "__main__":
    main()
