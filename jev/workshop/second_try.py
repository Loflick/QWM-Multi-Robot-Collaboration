"""Plain second tries of the development scenes: how many failed scenes stay failed with no penalty.

Usage: QWM_PYTHON=<python of the QWM environment> second_try.py [--rule RULE] [--tries N] <body folder> [...]

Each body folder holds results/eval_development.json (rule_scenes.py) and its checkpoint. A plain
second try is the same scene, checkpoint, and action rule with other draws for the actions. The
script knows no task and reads no label. --rule gives the tries another action rule than that of the
baseline. A body that acts with the mean action needs it: the mean action makes no draw, so a try
with it repeats the failed attempt.

Try 0 has the rule and the draws of the baseline. The script stops when it gives another outcome in
a scene. Tries 1 to N have the action seeds s + 10,000 k for the scenes with the seeds s.
The script writes results/eval_second_<rule>_<k>.json and results/second_try_<rule>.json. An
evaluation that exists does not run again. It needs the GPU. Run it when no training runs.
jev/design/SECOND_TRY.md holds the definitions.
"""
import argparse
import os
import sys

# retry_loop puts the code of this checkout first on the path, before an installed copy.
from retry_loop import LoopError, baseline_args, rule_of, stop, write_json

from action_rules import RULES, check_result, run_rule  # noqa: E402
from first_run_summary import load_json, read_run_env  # noqa: E402

SEED_STEP = 10_000  # above each scene seed of first_run_summary.SCENE_SETS, so no try has the draws of another set
AGAIN = "run the same command again"


def outcomes(result: dict) -> list[bool]:
    return [bool(value) for batch in result["per_batch_success"] for value in batch]


def count(base: list[bool], tries: list[list[bool]]) -> dict:
    """Return the counts of one body. `base` and each try hold the outcome of each scene in one order."""
    if any(len(one) != len(base) for one in tries):
        raise ValueError(f"The baseline has {len(base)} scenes and the tries have {[len(one) for one in tries]}.")
    failed = [i for i, solved in enumerate(base) if not solved]
    attempts = [[not solved for solved in one] for one in [base, *tries]]
    by_failures = [0] * (len(attempts) + 1)
    for scene in zip(*attempts):
        by_failures[sum(scene)] += 1
    return {"scenes": len(base), "failed": len(failed),
            "fixed": [sum(one[i] for i in failed) for one in tries],
            "broken": [sum(before and not after for before, after in zip(base, one)) for one in tries],
            "stay_failed": sum(not any(one[i] for one in tries) for i in failed),
            "scenes_by_failed_attempts": by_failures}


def attempt(folder: str, settings: dict, args: dict, rule: str, k: int, python: str) -> list[bool]:
    """Return the outcome of each scene in try k. Run its evaluation when it has no result file."""
    action_seed = args["seed"] + SEED_STEP * k
    path = run_rule(folder, settings, rule, f"eval_second_{rule}_{k}.json", args, args["seed"], python, stop,
                    extra=["--action-seed", str(action_seed)])
    result = load_json(path, ["args", "per_batch_success"], stop, AGAIN)
    check_result(path, folder, result, args, args["seed"], rule, stop, action_seed)
    return outcomes(result)


def measure(folder: str, rule: str | None, tries: int, python: str) -> dict:
    env_file = os.path.join(folder, "run.env")
    if not os.path.exists(env_file):
        stop(f"The file {env_file} does not exist. Nothing ran. Give a body folder of first_run.sh.")
    settings, args = read_run_env(env_file), baseline_args(folder)
    base_rule = rule_of(args)
    rule = rule or base_rule
    results = os.path.join(folder, "results")
    base = outcomes(load_json(os.path.join(results, "eval_development.json"), ["per_batch_success"], stop,
                              "make it again with rule_scenes.py"))
    out = {"body": settings.get("QWM_BODY"), "options": settings.get("QWM_WS_OPTS"), "base_rule": base_rule, "rule": rule}
    if all(base):
        return {**out, **count(base, [])}
    if rule == "mean":
        stop(f"The tries of {folder} have the mean action, which makes no draw: each try repeats the failed attempt. "
             "Nothing ran for this body. Give --rule sample.")
    os.makedirs(os.path.join(results, "logs"), exist_ok=True)
    other = sum(a != b for a, b in zip(base, attempt(folder, settings, args, base_rule, 0, python), strict=True))
    if other:
        stop(f"Try 0 of {folder} has the draws of the baseline, and {other} scenes have another outcome. No summary was "
             "written. The code or the device does not repeat the baseline: record the baseline again with rule_scenes.py of "
             "this code in a fresh body folder.")
    out |= count(base, [attempt(folder, settings, args, rule, k, python) for k in range(1, tries + 1)])
    write_json(os.path.join(results, f"second_try_{rule}.json"), out)
    return out


def line(out: dict) -> str:
    head = f"{out['body']:6s} {out['base_rule']:13s} failed {out['failed']:3d} of {out['scenes']}"
    if not out["fixed"]:
        return f"{head}; no try ran"
    again = sum(out["failed"] - fixed for fixed in out["fixed"]) / len(out["fixed"])
    return (f"{head}; tries with {out['rule']}: fixed {out['fixed']}, broken {out['broken']}, stay failed {out['stay_failed']}; "
            f"room after one try {again / out['scenes']:.4f}, after {len(out['fixed'])} {out['stay_failed'] / out['scenes']:.4f}; "
            f"scenes by failed attempts {out['scenes_by_failed_attempts']}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Plain second tries of the development scenes.")
    p.add_argument("folders", nargs="+", help="body folders of first_run.sh")
    p.add_argument("--rule", choices=sorted(RULES), default=None, help="the action rule of the tries; default that of the baseline")
    p.add_argument("--tries", type=int, default=3)
    a = p.parse_args(argv)
    try:
        if a.tries < 1:
            stop(f"--tries is {a.tries}. Nothing ran. Give 1 or more.")
        python = os.environ.get("QWM_PYTHON") or stop("Set QWM_PYTHON to the Python of the QWM environment. Nothing ran.")
        for folder in a.folders:
            print(line(measure(folder, a.rule, a.tries, python)), flush=True)
    except LoopError as err:
        print(f"second_try.py: {err} To continue after the fix, {AGAIN}.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
