"""Evaluate each body with its selected action rule on another set of scenes, and record each scene.

Usage: QWM_PYTHON=<python of the QWM environment> rule_scenes.py <run folder> <rules file> <name> <first seed> [body ...]
The run folder is the WS_OUT of first_run.sh. The rules file is the output of action_rules.py: it
names the selected rule of each body. For each body the script writes results/eval_<name>.json (the
evaluation with that rule, with the size of the saved evaluations) and results/scenes_<name>.npz
(the record of record_scenes.py). A file that exists is not made again. It needs the GPU. Run it
when no training runs.
The sets of scenes and their uses are in jev/LABELS.md section 10.4. The script stops when the new
scenes are scenes of the rule selection or of the report.
"""
import json
import os
import subprocess
import sys

from action_rules import RULES, read_settings, run_rule

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT_SEEDS = range(1000, 1008)  # jev/LABELS.md section 10.4


def stop(message):
    sys.exit(f"rule_scenes.py: {message}")


def main():
    if len(sys.argv) < 5:
        sys.exit("Usage: QWM_PYTHON=<python> rule_scenes.py <run folder> <rules file> <name> <first seed> [body ...]")
    python = os.environ.get("QWM_PYTHON") or stop("Set QWM_PYTHON to the Python of the QWM environment. Nothing ran.")
    run_dir, rules_file, name, bodies = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[5:]
    try:
        seed = int(sys.argv[4])
        with open(rules_file) as f:
            rules = json.load(f)["bodies"]
    except (OSError, ValueError, KeyError, TypeError) as err:
        stop(f"Cannot read the first seed or the rules file {rules_file}: {err}. Nothing ran.")
    if not name.isidentifier() or f"eval_{name}.json" in [file for file, _ in RULES.values()]:
        stop(f"The name {name!r} must be one word that is not the name of a rule file. Nothing ran.")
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
        new = set(range(seed, seed + args["batches"]))
        if new & set(range(row["seed"], row["seed"] + args["batches"])) or new & set(REPORT_SEEDS):
            stop(f"The seeds {seed} to {seed + args['batches'] - 1} hold scenes of the rule selection or of the report. "
                 f"Give another first seed. Nothing ran for {body}.")
        rule = row.get("selected")
        if rule not in RULES:
            stop(f"The rules file names no selected rule for {body}. Make it again with action_rules.py. Nothing ran for {body}.")
        run_rule(folder, settings, rule, f"eval_{name}.json", args, seed, python, stop)
        record = os.path.join(folder, "results", f"scenes_{name}.npz")
        if not os.path.exists(record):
            print(f"{body}: record the scenes", flush=True)
            done = subprocess.run([python, os.path.join(HERE, "record_scenes.py"), folder, "--eval", f"eval_{name}"])
            if done.returncode != 0:
                stop(f"record_scenes.py failed for {folder}. See its message above. The bodies after {body} did not run.")
        print(f"{body}: rule {rule}, record {record}")


if __name__ == "__main__":
    main()
