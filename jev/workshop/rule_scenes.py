"""Evaluate each body with its selected action rule on one named set of scenes, and record each scene.

Usage: QWM_PYTHON=<python of the QWM environment> rule_scenes.py <run folder> <rules file> <set> [body ...]
The run folder is the WS_OUT of first_run.sh. The rules file is the output of action_rules.py: it
names the selected rule of each body. <set> is "development" or "agreement", two of the sets of
scenes of jev/LABELS.md section 10.4. The script takes the seeds of the set from the table of
first_run_summary.py, so a call cannot name the scenes of another use.
For each body the script writes results/eval_<set>.json (the evaluation with the selected rule,
with the size of the saved evaluations) and results/scenes_<set>.npz (the record of
record_scenes.py). A file that exists is not made again. The script stops when such a file does not
hold the rule, the scenes, and the checkpoint that it expects. It needs the GPU. Run it when no
training runs.
"""
import json
import os
import subprocess
import sys

import numpy as np

from action_rules import RULES, check_result, read_settings, run_rule
from first_run_summary import SCENE_SETS, load_json

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = ("development", "agreement")


def stop(message):
    sys.exit(f"rule_scenes.py: {message}")


def check_record(record, result_file, rule, seed):
    """Stop when a record that exists is not the record of this evaluation."""
    try:
        with np.load(record) as d:
            held = {"first_seed": int(d["first_seed"]), "depth": int(d["depth"]), "policy": str(d["policy"]), "scorer": str(d["scorer"])}
    except Exception as err:  # a cut file gives one of several error types of zipfile and numpy
        stop(f"Cannot read the record {record}: {err}. Remove this file, then run the script again.")
    want = {"first_seed": seed, **RULES[rule][2]}
    wrong = [f"{key} is {held[key]!r} and not {value!r}" for key, value in want.items() if held[key] != value]
    if os.path.getmtime(record) < os.path.getmtime(result_file):
        wrong.append("the record is older than the evaluation")
    if wrong:
        stop(f"The record {record} is not the record that this script expects: {'; '.join(wrong)}. "
             "Remove this file, then run the script again.")


def main():
    if len(sys.argv) < 4:
        sys.exit("Usage: QWM_PYTHON=<python> rule_scenes.py <run folder> <rules file> <development|agreement> [body ...]")
    python = os.environ.get("QWM_PYTHON") or stop("Set QWM_PYTHON to the Python of the QWM environment. Nothing ran.")
    run_dir, rules_file, name, bodies = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    if name not in SETS:
        stop(f"The set must be one of {', '.join(SETS)}, got {name!r}. Nothing ran.")
    seeds = SCENE_SETS[name]
    try:
        with open(rules_file) as f:
            rules = json.load(f)["bodies"]
    except (OSError, ValueError, KeyError, TypeError) as err:
        stop(f"Cannot read the rules file {rules_file}: {err}. Make it with action_rules.py. Nothing ran.")
    unknown = [b for b in bodies if b not in rules]
    if unknown:
        stop(f"The rules file has no body {', '.join(unknown)}. It has {', '.join(rules)}. Nothing ran.")
    for body in bodies or rules:
        row = rules[body]
        folder = os.path.join(run_dir, f"{body}_s{row['settings'].get('SEED', '')}")
        settings, saved = read_settings(folder, stop)
        if settings != row["settings"]:
            stop(f"The folder {folder} has other settings than the rules file. Make the rules file again. Nothing ran for {body}.")
        args = saved["args"]
        if args.get("hook"):
            stop(f"The saved evaluation of {folder} ran with the planner hook, so it is not a baseline. "
                 f"Write it again with no --hook. Nothing ran for {body}.")
        rule = row.get("selected")
        if rule not in RULES or row.get("scene_set") != "rule selection":
            stop(f"The rules file names no rule for {body} that was selected on the scenes of the rule selection. "
                 f"Make it with action_rules.py on a run with EVAL_SEED={SCENE_SETS['rule selection'].start}. Nothing ran for {body}.")
        if args["batches"] > len(seeds):
            stop(f"The saved evaluations have {args['batches']} batches and the set {name} has {len(seeds)} seeds. Nothing ran for {body}.")
        result_file = run_rule(folder, settings, rule, f"eval_{name}.json", args, seeds.start, python, stop)
        result = load_json(result_file, ["args", "envs", "batches"], stop, "run the script again")
        check_result(result_file, folder, result, args, seeds.start, rule, stop)
        record = os.path.join(folder, "results", f"scenes_{name}.npz")
        if not os.path.exists(record):
            print(f"{body}: record the scenes", flush=True)
            done = subprocess.run([python, os.path.join(HERE, "record_scenes.py"), folder, "--eval", f"eval_{name}"])
            if done.returncode != 0:
                stop(f"record_scenes.py failed for {folder}. See its message above. The bodies after {body} did not run.")
        check_record(record, result_file, rule, seeds.start)
        print(f"{body}: rule {rule}, set {name} (seeds {seeds.start} to {seeds.start + args['batches'] - 1}), record {record}")


if __name__ == "__main__":
    main()
